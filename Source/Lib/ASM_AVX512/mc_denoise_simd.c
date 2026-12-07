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
void mcd_avx512_fetch_u8_row(const uint8_t* row, uint16_t* dst, uint32_t w) {
    uint32_t x = 0;
    for (; x + 32u <= w; x += 32u) {
        _mm512_storeu_si512((void*)(dst + x),
                            _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(const void*)(row + x))));
    }
    if (x + 16u <= w) {
        _mm256_storeu_si256((__m256i*)(void*)(dst + x),
                            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(row + x))));
        x += 16u;
    }
    for (; x < w; ++x) {
        dst[x] = (uint16_t)row[x];
    }
}

static void mcd_merge_mask_row512(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut, uint32_t pmax) {
    if (yl->highbd) {
        const uint16_t* row = (const uint16_t*)yl->data + (size_t)ly * yl->stride;
        for (uint32_t x = 0; x < yl->w; ++x) {
            const uint32_t yv = row[x];
            dst[x]            = (uint32_t)lut[yv <= pmax ? yv : pmax];
        }
    } else {
        const uint8_t* row = (const uint8_t*)yl->data + (size_t)ly * yl->stride;
        for (uint32_t x = 0; x < yl->w; ++x) {
            const uint32_t yv = row[x];
            dst[x]            = (uint32_t)lut[yv <= pmax ? yv : pmax];
        }
    }
}

static inline __m512i mcd_h3_row512(const uint32_t* mrow, __m512i xxl, __m512i xxc, __m512i xxr) {
    const __m512i gl = _mm512_i32gather_epi32(xxl, mrow, 4);
    const __m512i gc = _mm512_i32gather_epi32(xxc, mrow, 4);
    const __m512i gr = _mm512_i32gather_epi32(xxr, mrow, 4);
    return _mm512_add_epi32(_mm512_add_epi32(gl, _mm512_slli_epi32(gc, 1)), gr);
}

// chroma 4:2:0 only; mrows = 4*yl->w uint32_t (1*yl->w for luma-only)
void mcd_merge_plane512(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, int is_luma,
                        uint32_t* mrows, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth, uint32_t chroma_loc) {
    const __m512i  vpmaxi = _mm512_set1_epi32((int)pmax);
    const __m512i  vhalf  = _mm512_set1_epi32((int)(pmax >> 1));
    const __m512i  vzeroi = _mm512_setzero_si512();
    const uint32_t lhm1   = yl->h - 1u;
    const uint32_t lwm1   = yl->w - 1u;
    const __m512i  vlwm1  = _mm512_set1_epi32((int)lwm1);
    const __m512i  v1i    = _mm512_set1_epi32(1);
    const __m512i  v8i    = _mm512_set1_epi32(8);
    const __m512i  v16i   = _mm512_set1_epi32(16);

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t*  srow  = (const uint8_t*)s->data + (size_t)y * s->stride * (s->highbd ? 2 : 1);
        const uint8_t*  frow  = (const uint8_t*)f->data + (size_t)y * f->stride * (s->highbd ? 2 : 1);
        uint8_t*        orow  = (uint8_t*)o->data + (size_t)y * o->stride * (s->highbd ? 2 : 1);
        const uint32_t *mrow0 = NULL, *mrow1 = NULL, *mrow2 = NULL, *mrow3 = NULL;
        if (is_luma) {
            mcd_merge_mask_row512(yl, y, mrows, lut, pmax);
        } else {
            const uint32_t twoy = 2u * y;
            if (chroma_loc == 2u) {
                const uint32_t yt = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
                const uint32_t yc = twoy < lhm1 ? twoy : lhm1;
                const uint32_t yb = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                mcd_merge_mask_row512(yl, yt, mrows, lut, pmax);
                mcd_merge_mask_row512(yl, yc, mrows + yl->w, lut, pmax);
                mcd_merge_mask_row512(yl, yb, mrows + 2u * yl->w, lut, pmax);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
                mrow2 = mrows + 2u * yl->w;
            } else {
                const uint32_t y0 = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
                const uint32_t y1 = twoy < lhm1 ? twoy : lhm1;
                const uint32_t y2 = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                const uint32_t y3 = (twoy + 2u < lhm1) ? (twoy + 2u) : lhm1;
                mcd_merge_mask_row512(yl, y0, mrows, lut, pmax);
                mcd_merge_mask_row512(yl, y1, mrows + yl->w, lut, pmax);
                mcd_merge_mask_row512(yl, y2, mrows + 2u * yl->w, lut, pmax);
                mcd_merge_mask_row512(yl, y3, mrows + 3u * yl->w, lut, pmax);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
                mrow2 = mrows + 2u * yl->w;
                mrow3 = mrows + 3u * yl->w;
            }
        }
        uint32_t x = 0;
        for (; x + 16 <= s->w; x += 16) {
            __m512i m;
            if (is_luma) {
                m = _mm512_loadu_si512((const void*)(mrows + x));
            } else {
                const __m512i twox = _mm512_add_epi32(
                    _mm512_set1_epi32((int)(2 * x)),
                    _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
                const __m512i xxl = _mm512_min_epi32(_mm512_max_epi32(_mm512_sub_epi32(twox, v1i), vzeroi), vlwm1);
                const __m512i xxc = _mm512_min_epi32(twox, vlwm1);
                const __m512i xxr = _mm512_min_epi32(_mm512_add_epi32(twox, v1i), vlwm1);
                const __m512i mh0 = mcd_h3_row512(mrow0, xxl, xxc, xxr);
                const __m512i mh1 = mcd_h3_row512(mrow1, xxl, xxc, xxr);
                const __m512i mh2 = mcd_h3_row512(mrow2, xxl, xxc, xxr);
                if (chroma_loc == 2u) {
                    const __m512i mv = _mm512_add_epi32(_mm512_add_epi32(mh0, _mm512_slli_epi32(mh1, 1)), mh2);
                    m                = _mm512_srli_epi32(_mm512_add_epi32(mv, v8i), 4);
                } else {
                    const __m512i mh3  = mcd_h3_row512(mrow3, xxl, xxc, xxr);
                    const __m512i mid  = _mm512_add_epi32(mh1, mh2);
                    const __m512i mid3 = _mm512_add_epi32(mid, _mm512_slli_epi32(mid, 1));
                    const __m512i mv   = _mm512_add_epi32(_mm512_add_epi32(mh0, mid3), mh3);
                    m                  = _mm512_srli_epi32(_mm512_add_epi32(mv, v16i), 5);
                }
            }
            __m512i sv, fv;
            if (s->highbd) {
                sv = _mm512_min_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                          (const __m256i*)(const void*)(((const uint16_t*)srow) + x))),
                                      vpmaxi);
                fv = _mm512_min_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                                          (const __m256i*)(const void*)(((const uint16_t*)frow) + x))),
                                      vpmaxi);
            } else {
                sv = _mm512_cvtepu8_epi32(
                    _mm_loadu_si128((const __m128i*)(const void*)((const uint8_t*)srow + x)));
                fv = _mm512_cvtepu8_epi32(
                    _mm_loadu_si128((const __m128i*)(const void*)((const uint8_t*)frow + x)));
            }
            const __m512i inv_m = _mm512_sub_epi32(vpmaxi, m);
            const __m512i num   = _mm512_add_epi32(
                _mm512_add_epi32(_mm512_mullo_epi32(fv, inv_m), _mm512_mullo_epi32(sv, m)), vhalf);
            __m512i iv = _mm512_srli_epi32(
                _mm512_add_epi32(_mm512_add_epi32(num, v1i), _mm512_srli_epi32(num, (int)bitdepth)), (int)bitdepth);
            iv = _mm512_min_epi32(iv, vpmaxi);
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
            const uint32_t m = is_luma ? mcd_merge_mask_u(yl, x, y, lut, pmax)
                                       : mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(s, f, o, x, y, m, pmax, bitdepth);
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
    const uint32_t pmax = (1u << bitdepth) - 1;
    uint16_t       mask_lut[4096];
    mcd_merge_build_lut(mask_lut, bitdepth, full_range);
    const McdPlane* yl    = &src_planes[0];
    uint32_t*       mrows = (uint32_t*)malloc((n_planes == 3u ? 4u : 1u) * (size_t)yl->w * sizeof(uint32_t));
    if (!mrows) {
        return MCD_ERR_NOMEM;
    }
    for (uint32_t p = 0; p < n_planes; p++) {
        mcd_avx512_merge_plane512(
            &src_planes[p], &filt_planes[p], &out_planes[p], yl, p == 0, mrows, mask_lut, pmax, bitdepth, chroma_loc);
    }
    free(mrows);
    return MCD_SUCCESS;
}
#endif /* EN_AVX512_SUPPORT */
