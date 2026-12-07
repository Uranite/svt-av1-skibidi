/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// compiled -mavx512f,bw,dq,vl / /arch:AVX512 (Source/Lib/ASM_AVX512/CMakeLists.txt); scalar mc_denoise_*.c is the oracle, dispatch in common_dsp_rtcd.c
// integer kernels bit-identical to scalar (lane-wise int, order-independent); dfttest float lane-wise IEEE, no FMA/reassociation
// MCD_NO_SIMD forces every dispatch to scalar

#include <immintrin.h>
// for the CRT secure-API macros on Windows
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "svt_threads.h"
#define mcd_merge_plane512 mcd_avx512_merge_plane512

#if EN_AVX512_SUPPORT
static inline __m512 mcd_merge_mask512(__m512 yv, __m512 vlow, __m512 vspan, __m512 v1, __m512 v0) {
    const __m512 m = _mm512_div_ps(_mm512_sub_ps(yv, vlow), vspan);
    return _mm512_min_ps(_mm512_max_ps(m, v0), v1);
}

static inline __m512i mcd_merge_out512(__m512 sv, __m512 fv, __m512 m, __m512 vhalf, __m512i vpmaxi) {
    const __m512 v  = _mm512_add_ps(sv, _mm512_mul_ps(m, _mm512_sub_ps(fv, sv)));
    __m512i      iv = _mm512_cvttps_epi32(_mm512_add_ps(v, vhalf));
    iv              = _mm512_max_epi32(iv, _mm512_setzero_si512());
    return _mm512_min_epi32(iv, vpmaxi);
}

// same per-element op sequence as scalar mcd_merge_mask_f
static void mcd_merge_mask_row512(const McdPlane* yl, uint32_t ly, float* dst, float lower, float span) {
    const __m512 vlow  = _mm512_set1_ps(lower);
    const __m512 vspan = _mm512_set1_ps(span);
    const __m512 v1    = _mm512_set1_ps(1.0f);
    const __m512 v0    = _mm512_setzero_ps();
    uint32_t     x     = 0;
    for (; x + 16 <= yl->w; x += 16) {
        __m512 yv;
        if (yl->highbd) {
            yv = _mm512_cvtepu32_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)((const uint16_t*)yl->data + (size_t)ly * yl->stride + x))));
        } else {
            yv = _mm512_cvtepu32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)((const uint8_t*)yl->data + (size_t)ly * yl->stride + x))));
        }
        _mm512_storeu_ps(dst + x, mcd_merge_mask512(yv, vlow, vspan, v1, v0));
    }
    for (; x < yl->w; x++) {
        dst[x] = mcd_merge_mask_f(yl, x, ly, lower, span);
    }
}

static inline __m512 mcd_h3_row512(const float* mrow, __m512i xxl, __m512i xxc, __m512i xxr, __m512 c25, __m512 c50) {
    const __m512 gl = _mm512_i32gather_ps(xxl, mrow, 4);
    const __m512 gc = _mm512_i32gather_ps(xxc, mrow, 4);
    const __m512 gr = _mm512_i32gather_ps(xxr, mrow, 4);
    return _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(c25, gl), _mm512_mul_ps(c50, gc)), _mm512_mul_ps(c25, gr));
}

// chroma 4:2:0 only; mrows = 3*yl->w floats
void mcd_merge_plane512(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, int is_luma,
                        float* mrows, float lower, float span, uint32_t pmax, uint32_t chroma_loc) {
    const __m512   vlow   = _mm512_set1_ps(lower);
    const __m512   vspan  = _mm512_set1_ps(span);
    const __m512   v1     = _mm512_set1_ps(1.0f);
    const __m512   v0     = _mm512_setzero_ps();
    const __m512   c25    = _mm512_set1_ps(0.25f);
    const __m512   c50    = _mm512_set1_ps(0.5f);
    const __m512   vhal   = _mm512_set1_ps(0.5f);
    const __m512i  vpmaxi = _mm512_set1_epi32((int)pmax);
    const __m512i  vzeroi = _mm512_setzero_si512();
    const uint32_t lhm1   = yl->h - 1;
    const uint32_t lwm1   = yl->w - 1;
    const __m512i  vlwm1  = _mm512_set1_epi32((int)lwm1);
    const __m512i  v1i    = _mm512_set1_epi32(1);

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t* srow  = (const uint8_t*)s->data + (size_t)y * s->stride * (s->highbd ? 2 : 1);
        const uint8_t* frow  = (const uint8_t*)f->data + (size_t)y * f->stride * (s->highbd ? 2 : 1);
        uint8_t*       orow  = (uint8_t*)o->data + (size_t)y * o->stride * (s->highbd ? 2 : 1);
        const float *  mrow0 = NULL, *mrow1 = NULL, *mrow2 = NULL;
        if (!is_luma) {
            const uint32_t twoy = 2u * y;
            if (chroma_loc == 2u) {
                const uint32_t yt = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
                const uint32_t yc = twoy < lhm1 ? twoy : lhm1;
                const uint32_t yb = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                mcd_merge_mask_row512(yl, yt, mrows, lower, span);
                mcd_merge_mask_row512(yl, yc, mrows + yl->w, lower, span);
                mcd_merge_mask_row512(yl, yb, mrows + 2u * yl->w, lower, span);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
                mrow2 = mrows + 2u * yl->w;
            } else {
                const uint32_t r0 = twoy < lhm1 ? twoy : lhm1;
                const uint32_t r1 = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                mcd_merge_mask_row512(yl, r0, mrows, lower, span);
                mcd_merge_mask_row512(yl, r1, mrows + yl->w, lower, span);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
            }
        }
        uint32_t x = 0;
        for (; x + 16 <= s->w; x += 16) {
            __m512 m;
            if (is_luma) {
                __m512 yv;
                if (s->highbd) {
                    yv = _mm512_cvtepu32_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                        (const __m256i*)(const void*)((const uint16_t*)yl->data + (size_t)y * yl->stride + x))));
                } else {
                    yv = _mm512_cvtepu32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                        (const __m128i*)(const void*)((const uint8_t*)yl->data + (size_t)y * yl->stride + x))));
                }
                m = mcd_merge_mask512(yv, vlow, vspan, v1, v0);
            } else {
                const __m512i twox = _mm512_add_epi32(
                    _mm512_set1_epi32((int)(2 * x)),
                    _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
                const __m512i xxl = _mm512_min_epi32(_mm512_max_epi32(_mm512_sub_epi32(twox, v1i), vzeroi), vlwm1);
                const __m512i xxc = _mm512_min_epi32(twox, vlwm1);
                const __m512i xxr = _mm512_min_epi32(_mm512_add_epi32(twox, v1i), vlwm1);
                const __m512  mh0 = mcd_h3_row512(mrow0, xxl, xxc, xxr, c25, c50);
                const __m512  mh1 = mcd_h3_row512(mrow1, xxl, xxc, xxr, c25, c50);
                if (chroma_loc == 2u) {
                    const __m512 mh2 = mcd_h3_row512(mrow2, xxl, xxc, xxr, c25, c50);
                    m = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(c25, mh0), _mm512_mul_ps(c50, mh1)),
                                      _mm512_mul_ps(c25, mh2));
                } else {
                    m = _mm512_mul_ps(c50, _mm512_add_ps(mh0, mh1));
                }
            }
            __m512 sv, fv;
            if (s->highbd) {
                sv = _mm512_cvtepu32_ps(_mm512_cvtepu16_epi32(
                    _mm256_loadu_si256((const __m256i*)(const void*)(((const uint16_t*)srow) + x))));
                fv = _mm512_cvtepu32_ps(_mm512_cvtepu16_epi32(
                    _mm256_loadu_si256((const __m256i*)(const void*)(((const uint16_t*)frow) + x))));
            } else {
                sv = _mm512_cvtepu32_ps(
                    _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)((const uint8_t*)srow + x))));
                fv = _mm512_cvtepu32_ps(
                    _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)(const void*)((const uint8_t*)frow + x))));
            }
            const __m512i iv = mcd_merge_out512(sv, fv, m, vhal, vpmaxi);
            if (s->highbd) {
                _mm256_storeu_si256((__m256i*)(void*)(((uint16_t*)orow) + x), _mm512_cvtusepi32_epi16(iv));
            } else {
                const __m256i p16 = _mm512_cvtusepi32_epi16(iv);
                _mm_storeu_si128((__m128i*)(void*)((uint8_t*)orow + x),
                                 _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm256_extracti128_si256(p16, 1)));
            }
        }
        for (; x < s->w; x++) {
            // chroma here always 4:2:0 (dispatcher gate)
            const float m = is_luma ? mcd_merge_mask_f(yl, x, y, lower, span)
                                    : mcd_merge_chroma_f(yl, x, y, 1u, 1u, lower, span, chroma_loc);
            mcd_merge_pix(s, f, o, x, y, m, pmax);
        }
    }
}

#endif /* EN_AVX512_SUPPORT */


#if EN_AVX512_SUPPORT
int mcd_avx512_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                          uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth, bool full_range,
                          uint32_t chroma_loc) {
    if (n_planes != 1 && n_planes != 3) {
        return MCD_ERR_PARAM;
    }
    if (n_planes == 3 && !(x_ss == 1 && y_ss == 1)) {
        return MCD_ERR_PARAM;
    }
    if (bitdepth != 8 && bitdepth != 10 && bitdepth != 12) {
        return MCD_ERR_PARAM;
    }
    for (uint32_t p = 0; p < n_planes; p++) {
        const McdPlane* s = &src_planes[p];
        const McdPlane* f = &filt_planes[p];
        const McdPlane* o = &out_planes[p];
        if (!s->data || !f->data || !o->data || s->w == 0 || s->h == 0 || s->stride < s->w || f->w != s->w ||
            f->h != s->h || f->stride < f->w || o->w != s->w || o->h != s->h || o->stride < o->w ||
            s->highbd != (bitdepth > 8) || f->highbd != s->highbd || o->highbd != s->highbd) {
            return MCD_ERR_PARAM;
        }
    }
    const uint32_t  pmax  = (1u << bitdepth) - 1;
    float           lower = 0.0f, span = 1.0f;
    mcd_merge_thresholds(bitdepth, full_range, &lower, &span);
    const McdPlane* yl    = &src_planes[0];
    float*          mrows = n_planes == 3 ? (float*)malloc(3 * (size_t)yl->w * sizeof(float)) : NULL;
    if (n_planes == 3 && !mrows) {
        return MCD_ERR_NOMEM;
    }
    for (uint32_t p = 0; p < n_planes; p++) {
        mcd_avx512_merge_plane512(&src_planes[p], &filt_planes[p], &out_planes[p], yl, p == 0, mrows, lower, span, pmax,
                                  chroma_loc);
    }
    free(mrows);
    return MCD_SUCCESS;
}
#endif /* EN_AVX512_SUPPORT */
