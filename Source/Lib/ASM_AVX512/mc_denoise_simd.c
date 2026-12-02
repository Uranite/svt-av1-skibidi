/*
 * Copyright (c) 2026, Simulp
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */
/*
 * mc_denoise_simd.c - AVX-512 kernels for the motion-compensated denoiser.
 *
 * This translation unit is compiled with -mavx512f,bw,dq,vl / /arch:AVX512 by the build system (see
 * Source/Lib/ASM_AVX512/CMakeLists.txt), so the instructions are available
 * unconditionally here. The scalar implementations in mc_denoise_*.c stay the
 * default compile path and the correctness oracle; dispatching happens in
 * common_dsp_rtcd.c.
 *
 * Exactness contract:
 *   - Integer kernels (SAD, SATD, half-pel filters, degrain helpers) are
 *     BIT-IDENTICAL to the scalar versions: lane-wise integer operations
 *     only, accumulation order changes are associative-safe.
 *   - Float kernel (dfttest) is BIT-IDENTICAL to the scalar version: pure
 *     lane-wise IEEE-754 operations (mul/add/sub/div/compare/sqrt-free),
 *     NO fused multiply-adds and NO reassociation, so every element takes
 *     exactly the scalar operation sequence. (The library is compiled for
 *     generic x86-64 without FMA, so the scalar reference has no contractions
 *     to match — verified by disassembly.)
 *
 * Testing hook: environment variable MCD_NO_SIMD (any value) forces every
 * dispatch to the scalar path (see svt_mcd_simd_disabled).
 */

/* AVX-512 kernels: compiled with -mavx512f/... / /arch:AVX512 by the build system. */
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
static inline __m512 mcd_merge_mask512(__m512 yv, __m512 kK, __m512 v16, __m512 v59, __m512 v1, __m512 v0) {
    const __m512 y8 = _mm512_mul_ps(yv, kK);
    const __m512 m  = _mm512_div_ps(_mm512_sub_ps(y8, v16), v59);
    return _mm512_min_ps(_mm512_max_ps(m, v0), v1);
}

static inline __m512i mcd_merge_out512(__m512 sv, __m512 fv, __m512 m, __m512 vhalf, __m512i vpmaxi) {
    const __m512 v  = _mm512_add_ps(sv, _mm512_mul_ps(m, _mm512_sub_ps(fv, sv)));
    __m512i      iv = _mm512_cvttps_epi32(_mm512_add_ps(v, vhalf));
    iv              = _mm512_max_epi32(iv, _mm512_setzero_si512());
    return _mm512_min_epi32(iv, vpmaxi);
}

/* Luma-mask row: dst[x] = mask of luma pixel (x, ly), for x in [0, yl->w).
 * Same per-element op sequence as the scalar mcd_merge_mask. */
static void mcd_merge_mask_row512(const McdPlane* yl, uint32_t ly, float* dst, float kK) {
    const __m512 vK  = _mm512_set1_ps(kK);
    const __m512 v16 = _mm512_set1_ps(16.0f);
    const __m512 v59 = _mm512_set1_ps(59.0f);
    const __m512 v1  = _mm512_set1_ps(1.0f);
    const __m512 v0  = _mm512_setzero_ps();
    uint32_t     x   = 0;
    for (; x + 16 <= yl->w; x += 16) {
        __m512 yv;
        if (yl->highbd) {
            yv = _mm512_cvtepu32_ps(_mm512_cvtepu16_epi32(_mm256_loadu_si256(
                (const __m256i*)(const void*)((const uint16_t*)yl->data + (size_t)ly * yl->stride + x))));
        } else {
            yv = _mm512_cvtepu32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)((const uint8_t*)yl->data + (size_t)ly * yl->stride + x))));
        }
        _mm512_storeu_ps(dst + x, mcd_merge_mask512(yv, vK, v16, v59, v1, v0));
    }
    for (; x < yl->w; x++) {
        dst[x] = mcd_merge_mask(yl, x, ly, kK);
    }
}

/* One plane, 16 lanes per chunk. For the luma plane (is_luma) the mask is
 * the pixel's own luma mask; chroma (4:2:0 only) gathers precomputed luma
 * mask rows kept in `mrows` (2 * yl->w floats; rows min(2y(+1), h-1),
 * values = the same luma mask formula), keeping the scalar box tap order
 * ((m00 + m01) + m10) + m11. */
void mcd_merge_plane512(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, int is_luma,
                        float* mrows, float inv_pmax, uint32_t pmax) {
    const float    kK     = 255.0f * inv_pmax;
    const __m512   vK     = _mm512_set1_ps(kK);
    const __m512   v16    = _mm512_set1_ps(16.0f);
    const __m512   v59    = _mm512_set1_ps(59.0f);
    const __m512   v1     = _mm512_set1_ps(1.0f);
    const __m512   v0     = _mm512_setzero_ps();
    const __m512   vhal   = _mm512_set1_ps(0.5f);
    const __m512i  vpmaxi = _mm512_set1_epi32((int)pmax);
    const uint32_t lhm1   = yl->h - 1;

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t* srow  = (const uint8_t*)s->data + (size_t)y * s->stride * (s->highbd ? 2 : 1);
        const uint8_t* frow  = (const uint8_t*)f->data + (size_t)y * f->stride * (s->highbd ? 2 : 1);
        uint8_t*       orow  = (uint8_t*)o->data + (size_t)y * o->stride * (s->highbd ? 2 : 1);
        const float *  mrow0 = NULL, *mrow1 = NULL;
        if (!is_luma) {
            /* each chroma row reads its own pair of luma rows (clamped at
             * the bottom edge), matching the scalar box mask */
            const uint32_t r0 = (2 * y < lhm1) ? 2 * y : lhm1;
            const uint32_t r1 = (2 * y + 1 < lhm1) ? 2 * y + 1 : lhm1;
            mcd_merge_mask_row512(yl, r0, mrows, kK);
            mcd_merge_mask_row512(yl, r1, mrows + yl->w, kK);
            mrow0 = mrows;
            mrow1 = mrows + yl->w;
        }
        const uint32_t lwm1 = yl->w - 1;
        uint32_t       x    = 0;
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
                m = mcd_merge_mask512(yv, vK, v16, v59, v1, v0);
            } else {
                /* box mask over the 2x2 luma footprint, tap order
                 * ((m00 + m01) + m10) + m11, per-lane clamped indices */
                const __m512i twox = _mm512_add_epi32(
                    _mm512_set1_epi32((int)(2 * x)),
                    _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30));
                const __m512i xx0 = _mm512_min_epi32(twox, _mm512_set1_epi32((int)lwm1));
                const __m512i xx1 = _mm512_min_epi32(_mm512_add_epi32(twox, _mm512_set1_epi32(1)),
                                                     _mm512_set1_epi32((int)lwm1));
                const __m512  g00 = _mm512_i32gather_ps(xx0, mrow0, 4);
                const __m512  g01 = _mm512_i32gather_ps(xx1, mrow0, 4);
                const __m512  g10 = _mm512_i32gather_ps(xx0, mrow1, 4);
                const __m512  g11 = _mm512_i32gather_ps(xx1, mrow1, 4);
                m                 = _mm512_div_ps(_mm512_add_ps(_mm512_add_ps(_mm512_add_ps(g00, g01), g10), g11),
                                                  _mm512_set1_ps(4.0f));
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
            /* chroma reaching here is always 4:2:0 (dispatcher gate) */
            const float m = is_luma ? mcd_merge_mask(yl, x, y, kK) : mcd_merge_box(yl, x, y, 1u, 1u, kK);
            mcd_merge_pix(s, f, o, x, y, m, pmax);
        }
    }
}

#endif /* EN_AVX512_SUPPORT */


#if EN_AVX512_SUPPORT
/* Mask-merge RTCD kernel: validates the call and drives the per-plane
 * vector merge. Returns MCD_ERR_PARAM without writing when unsupported. */
int mcd_avx512_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                          uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth) {
    if (n_planes != 1 && n_planes != 3) {
        return MCD_ERR_PARAM;
    }
    if (n_planes == 3 && !(x_ss == 1 && y_ss == 1)) {
        return MCD_ERR_PARAM;
    }
    if (bitdepth != 8 && bitdepth != 10) {
        return MCD_ERR_PARAM;
    }
    for (uint32_t p = 0; p < n_planes; p++) {
        const McdPlane* s = &src_planes[p];
        const McdPlane* f = &filt_planes[p];
        const McdPlane* o = &out_planes[p];
        if (!s->data || !f->data || !o->data || s->w == 0 || s->h == 0 || s->stride < s->w || f->w != s->w ||
            f->h != s->h || f->stride < f->w || o->w != s->w || o->h != s->h || o->stride < o->w ||
            f->highbd != s->highbd || o->highbd != s->highbd) {
            return MCD_ERR_PARAM;
        }
    }
    const uint32_t  pmax     = (1u << bitdepth) - 1;
    const float     inv_pmax = 1.0f / (float)pmax;
    const McdPlane* yl       = &src_planes[0];
    float*          mrows    = n_planes == 3 ? (float*)malloc(2 * (size_t)yl->w * sizeof(float)) : NULL;
    if (n_planes == 3 && !mrows) {
        return MCD_ERR_NOMEM;
    }
    for (uint32_t p = 0; p < n_planes; p++) {
        mcd_avx512_merge_plane512(&src_planes[p], &filt_planes[p], &out_planes[p], yl, p == 0, mrows, inv_pmax, pmax);
    }
    free(mrows);
    return MCD_SUCCESS;
}
#endif /* EN_AVX512_SUPPORT */
