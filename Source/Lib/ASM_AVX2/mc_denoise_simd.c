/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// compiled -mavx2 / /arch:AVX2 (Source/Lib/ASM_AVX2/CMakeLists.txt); scalar mc_denoise_*.c is the oracle, dispatch in common_dsp_rtcd.c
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
#define svt_mcd_simd_fetch_u8_row mcd_avx2_fetch_u8_row
#define mcd_merge_plane256 mcd_avx2_merge_plane256

void svt_mcd_simd_fetch_u8_row(const uint8_t* row, uint16_t* dst, uint32_t w) {
    uint32_t x = 0;
    for (; x + 16 <= w; x += 16) {
        _mm256_storeu_si256((__m256i*)(void*)(dst + x),
                            _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(const void*)(row + x))));
    }
    for (; x < w; x++) {
        dst[x] = (uint16_t)row[x];
    }
}

// luma-masked merge: out = src + m*(filt-src), m from source luma
// exactness: lane-wise IEEE float in scalar per-pixel order; no FMA/reassociation
// planes 0,1,2; chroma taps summed (((m00+m01)+m10)+m11); chroma mask reads caller's source luma, snapshotted on alias

static void mcd_merge_mask_row256(const McdPlane* yl, uint32_t ly, float* dst, float kK) {
    const __m256 vK  = _mm256_set1_ps(kK);
    const __m256 v16 = _mm256_set1_ps(16.0f);
    const __m256 v59 = _mm256_set1_ps(59.0f);
    const __m256 v1  = _mm256_set1_ps(1.0f);
    const __m256 v0  = _mm256_setzero_ps();
    uint32_t     x   = 0;
    for (; x + 8 <= yl->w; x += 8) {
        __m256 yv;
        if (yl->highbd) {
            yv = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                (const __m128i*)(const void*)((const uint16_t*)yl->data + (size_t)ly * yl->stride + x))));
        } else {
            yv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                (const __m128i*)(const void*)((const uint8_t*)yl->data + (size_t)ly * yl->stride + x))));
        }
        _mm256_storeu_ps(
            dst + x,
            _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_sub_ps(_mm256_mul_ps(yv, vK), v16), v59), v0), v1));
    }
    for (; x < yl->w; x++) {
        dst[x] = mcd_merge_mask(yl, x, ly, kK);
    }
}

void mcd_merge_plane256(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, int is_luma,
                        float* mrows, float inv_pmax, uint32_t pmax) {
    const float    kK     = 255.0f * inv_pmax;
    const __m256   vK     = _mm256_set1_ps(kK);
    const __m256   v16    = _mm256_set1_ps(16.0f);
    const __m256   v59    = _mm256_set1_ps(59.0f);
    const __m256   v1     = _mm256_set1_ps(1.0f);
    const __m256   v0     = _mm256_setzero_ps();
    const __m256   vhal   = _mm256_set1_ps(0.5f);
    const __m256i  vpmaxi = _mm256_set1_epi32((int)pmax);
    const __m256i  vzeroi = _mm256_setzero_si256();
    const uint32_t lhm1   = yl->h - 1;

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t* srow  = (const uint8_t*)s->data + (size_t)y * s->stride * (s->highbd ? 2 : 1);
        const uint8_t* frow  = (const uint8_t*)f->data + (size_t)y * f->stride * (s->highbd ? 2 : 1);
        uint8_t*       orow  = (uint8_t*)o->data + (size_t)y * o->stride * (s->highbd ? 2 : 1);
        const float *  mrow0 = NULL, *mrow1 = NULL;
        if (!is_luma) {
            const uint32_t r0 = (2 * y < lhm1) ? 2 * y : lhm1;
            const uint32_t r1 = (2 * y + 1 < lhm1) ? 2 * y + 1 : lhm1;
            mcd_merge_mask_row256(yl, r0, mrows, kK);
            mcd_merge_mask_row256(yl, r1, mrows + yl->w, kK);
            mrow0 = mrows;
            mrow1 = mrows + yl->w;
        }
        const uint32_t lwm1 = yl->w - 1;
        uint32_t       x    = 0;
        for (; x + 8 <= s->w; x += 8) {
            __m256 m;
            if (is_luma) {
                __m256 yv;
                if (s->highbd) {
                    yv = _mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128(
                        (const __m128i*)(const void*)((const uint16_t*)yl->data + (size_t)y * yl->stride + x))));
                } else {
                    yv = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(
                        (const __m128i*)(const void*)((const uint8_t*)yl->data + (size_t)y * yl->stride + x))));
                }
                m = _mm256_min_ps(_mm256_max_ps(_mm256_div_ps(_mm256_sub_ps(_mm256_mul_ps(yv, vK), v16), v59), v0), v1);
            } else {
                const __m256i twox = _mm256_add_epi32(_mm256_set1_epi32((int)(2 * x)),
                                                      _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14));
                const __m256i xx0  = _mm256_min_epi32(twox, _mm256_set1_epi32((int)lwm1));
                const __m256i xx1  = _mm256_min_epi32(_mm256_add_epi32(twox, _mm256_set1_epi32(1)),
                                                      _mm256_set1_epi32((int)lwm1));
                const __m256  g00  = _mm256_i32gather_ps(mrow0, xx0, 4);
                const __m256  g01  = _mm256_i32gather_ps(mrow0, xx1, 4);
                const __m256  g10  = _mm256_i32gather_ps(mrow1, xx0, 4);
                const __m256  g11  = _mm256_i32gather_ps(mrow1, xx1, 4);
                m                  = _mm256_div_ps(_mm256_add_ps(_mm256_add_ps(_mm256_add_ps(g00, g01), g10), g11),
                                                   _mm256_set1_ps(4.0f));
            }
            __m256 sv, fv;
            if (s->highbd) {
                sv = _mm256_cvtepi32_ps(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)((const uint16_t*)srow + x))));
                fv = _mm256_cvtepi32_ps(
                    _mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)(const void*)((const uint16_t*)frow + x))));
            } else {
                sv = _mm256_cvtepi32_ps(
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)srow + x))));
                fv = _mm256_cvtepi32_ps(
                    _mm256_cvtepu8_epi32(_mm_loadl_epi64((const __m128i*)(const void*)((const uint8_t*)frow + x))));
            }
            const __m256 v  = _mm256_add_ps(sv, _mm256_mul_ps(m, _mm256_sub_ps(fv, sv)));
            __m256i      iv = _mm256_cvttps_epi32(_mm256_add_ps(v, vhal));
            iv              = _mm256_max_epi32(iv, vzeroi);
            iv              = _mm256_min_epi32(iv, vpmaxi);
            if (s->highbd) {
                // 8x i32 -> 8x u16; [0,pmax] fits u16
                __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(iv, iv), _MM_SHUFFLE(3, 1, 2, 0));
                _mm_storeu_si128((__m128i*)(void*)((uint16_t*)orow + x), _mm256_castsi256_si128(pk));
            } else {
                __m256i pk = _mm256_permute4x64_epi64(_mm256_packs_epi32(iv, iv), _MM_SHUFFLE(3, 1, 2, 0));
                __m128i b  = _mm_packus_epi16(_mm256_castsi256_si128(pk), _mm256_extracti128_si256(pk, 1));
                _mm_storel_epi64((__m128i*)(void*)((uint8_t*)orow + x), b);
            }
        }
        for (; x < s->w; x++) {
            // chroma here always 4:2:0 (dispatcher gate)
            const float m = is_luma ? mcd_merge_mask(yl, x, y, kK) : mcd_merge_box(yl, x, y, 1u, 1u, kK);
            mcd_merge_pix(s, f, o, x, y, m, pmax);
        }
    }
}

int mcd_avx2_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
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
        mcd_avx2_merge_plane256(&src_planes[p], &filt_planes[p], &out_planes[p], yl, p == 0, mrows, inv_pmax, pmax);
    }
    free(mrows);
    return MCD_SUCCESS;
}

