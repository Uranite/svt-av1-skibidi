/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// compiled -msse2 (Source/Lib/ASM_SSE2/CMakeLists.txt); scalar mc_denoise_*.c is the oracle

#include <emmintrin.h>
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

static inline __m128i mullo_epi32_sse2(__m128i a, __m128i b) {
    const __m128i p02 = _mm_mul_epu32(a, b);
    const __m128i p13 = _mm_mul_epu32(_mm_srli_si128(a, 4), _mm_srli_si128(b, 4));
    return _mm_unpacklo_epi32(_mm_shuffle_epi32(p02, _MM_SHUFFLE(0, 0, 2, 0)),
                              _mm_shuffle_epi32(p13, _MM_SHUFFLE(0, 0, 2, 0)));
}

static inline __m128i min_epi32_sse2(__m128i a, __m128i b) {
    const __m128i mask = _mm_cmpgt_epi32(a, b);
    return _mm_or_si128(_mm_and_si128(mask, b), _mm_andnot_si128(mask, a));
}

static inline __m128i packus_epi32_sse2(__m128i v) {
    const __m128i bias = _mm_set1_epi32(0x8000);
    const __m128i xorb = _mm_set1_epi16((short)0x8000);
    return _mm_xor_si128(_mm_packs_epi32(_mm_sub_epi32(v, bias), _mm_sub_epi32(v, bias)), xorb);
}

void svt_mcd_simd_fetch_u8_row_sse2(const uint8_t* row, uint16_t* dst, uint32_t w) {
    const __m128i z = _mm_setzero_si128();
    uint32_t      x = 0;
    for (; x + 8u <= w; x += 8u) {
        _mm_storeu_si128((__m128i*)(void*)(dst + x),
                         _mm_unpacklo_epi8(_mm_loadl_epi64((const __m128i*)(const void*)(row + x)), z));
    }
    for (; x < w; ++x) {
        dst[x] = (uint16_t)row[x];
    }
}

static void mcd_merge_mask_row128_sse2(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut,
                                       uint32_t pmax) {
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

static inline __m128i mcd_h3_row128_sse2(const uint32_t* mrow, uint32_t twox_base, uint32_t lwm1) {
    const uint32_t x0 = twox_base;
    const uint32_t x1 = twox_base + 2u;
    const uint32_t x2 = twox_base + 4u;
    const uint32_t x3 = twox_base + 6u;
#define MCD_CLAMP_X(xx) ((xx) < lwm1 ? (xx) : lwm1)
    const uint32_t s0 =
        mrow[x0 > 0u ? MCD_CLAMP_X(x0 - 1u) : 0u] + 2u * mrow[MCD_CLAMP_X(x0)] + mrow[MCD_CLAMP_X(x0 + 1u)];
    const uint32_t s1 = mrow[MCD_CLAMP_X(x1 - 1u)] + 2u * mrow[MCD_CLAMP_X(x1)] + mrow[MCD_CLAMP_X(x1 + 1u)];
    const uint32_t s2 = mrow[MCD_CLAMP_X(x2 - 1u)] + 2u * mrow[MCD_CLAMP_X(x2)] + mrow[MCD_CLAMP_X(x2 + 1u)];
    const uint32_t s3 = mrow[MCD_CLAMP_X(x3 - 1u)] + 2u * mrow[MCD_CLAMP_X(x3)] + mrow[MCD_CLAMP_X(x3 + 1u)];
#undef MCD_CLAMP_X
    return _mm_setr_epi32((int)s0, (int)s1, (int)s2, (int)s3);
}

static void mcd_sse2_merge_plane128(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, int is_luma,
                                    uint32_t* mrows, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth,
                                    uint32_t chroma_loc) {
    const __m128i  z      = _mm_setzero_si128();
    const __m128i  vpmaxi = _mm_set1_epi32((int)pmax);
    const __m128i  vhalf  = _mm_set1_epi32((int)(pmax >> 1));
    const uint32_t lhm1   = yl->h - 1u;
    const uint32_t lwm1   = yl->w - 1u;
    const __m128i  v1i    = _mm_set1_epi32(1);
    const __m128i  v8i    = _mm_set1_epi32(8);
    const __m128i  v16i   = _mm_set1_epi32(16);

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t*  srow  = (const uint8_t*)s->data + (size_t)y * s->stride * (s->highbd ? 2 : 1);
        const uint8_t*  frow  = (const uint8_t*)f->data + (size_t)y * f->stride * (s->highbd ? 2 : 1);
        uint8_t*        orow  = (uint8_t*)o->data + (size_t)y * o->stride * (s->highbd ? 2 : 1);
        const uint32_t *mrow0 = NULL, *mrow1 = NULL, *mrow2 = NULL, *mrow3 = NULL;
        if (is_luma) {
            mcd_merge_mask_row128_sse2(yl, y, mrows, lut, pmax);
        } else {
            const uint32_t twoy = 2u * y;
            if (chroma_loc == 2u) {
                const uint32_t yt = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
                const uint32_t yc = twoy < lhm1 ? twoy : lhm1;
                const uint32_t yb = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                mcd_merge_mask_row128_sse2(yl, yt, mrows, lut, pmax);
                mcd_merge_mask_row128_sse2(yl, yc, mrows + yl->w, lut, pmax);
                mcd_merge_mask_row128_sse2(yl, yb, mrows + 2u * yl->w, lut, pmax);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
                mrow2 = mrows + 2u * yl->w;
            } else {
                const uint32_t y0 = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
                const uint32_t y1 = twoy < lhm1 ? twoy : lhm1;
                const uint32_t y2 = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                const uint32_t y3 = (twoy + 2u < lhm1) ? (twoy + 2u) : lhm1;
                mcd_merge_mask_row128_sse2(yl, y0, mrows, lut, pmax);
                mcd_merge_mask_row128_sse2(yl, y1, mrows + yl->w, lut, pmax);
                mcd_merge_mask_row128_sse2(yl, y2, mrows + 2u * yl->w, lut, pmax);
                mcd_merge_mask_row128_sse2(yl, y3, mrows + 3u * yl->w, lut, pmax);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
                mrow2 = mrows + 2u * yl->w;
                mrow3 = mrows + 3u * yl->w;
            }
        }
        uint32_t x = 0;
        for (; x + 4u <= s->w; x += 4u) {
            __m128i m;
            if (is_luma) {
                m = _mm_loadu_si128((const __m128i*)(const void*)(mrows + x));
            } else {
                const uint32_t twox = 2u * x;
                const __m128i  mh0  = mcd_h3_row128_sse2(mrow0, twox, lwm1);
                const __m128i  mh1  = mcd_h3_row128_sse2(mrow1, twox, lwm1);
                const __m128i  mh2  = mcd_h3_row128_sse2(mrow2, twox, lwm1);
                if (chroma_loc == 2u) {
                    const __m128i mv = _mm_add_epi32(_mm_add_epi32(mh0, _mm_slli_epi32(mh1, 1)), mh2);
                    m                = _mm_srli_epi32(_mm_add_epi32(mv, v8i), 4);
                } else {
                    const __m128i mh3  = mcd_h3_row128_sse2(mrow3, twox, lwm1);
                    const __m128i mid  = _mm_add_epi32(mh1, mh2);
                    const __m128i mid3 = _mm_add_epi32(mid, _mm_slli_epi32(mid, 1));
                    const __m128i mv   = _mm_add_epi32(_mm_add_epi32(mh0, mid3), mh3);
                    m                  = _mm_srli_epi32(_mm_add_epi32(mv, v16i), 5);
                }
            }
            __m128i sv, fv;
            if (s->highbd) {
                sv = min_epi32_sse2(
                    _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)((const uint16_t*)srow + x)), z),
                    vpmaxi);
                fv = min_epi32_sse2(
                    _mm_unpacklo_epi16(_mm_loadl_epi64((const __m128i*)(const void*)((const uint16_t*)frow + x)), z),
                    vpmaxi);
            } else {
                uint32_t sr, fr;
                memcpy(&sr, (const uint8_t*)srow + x, sizeof(sr));
                memcpy(&fr, (const uint8_t*)frow + x, sizeof(fr));
                sv = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int32_t)sr), z), z);
                fv = _mm_unpacklo_epi16(_mm_unpacklo_epi8(_mm_cvtsi32_si128((int32_t)fr), z), z);
            }
            const __m128i inv_m = _mm_sub_epi32(vpmaxi, m);
            const __m128i num =
                _mm_add_epi32(_mm_add_epi32(mullo_epi32_sse2(fv, inv_m), mullo_epi32_sse2(sv, m)), vhalf);
            __m128i iv = _mm_srli_epi32(_mm_add_epi32(_mm_add_epi32(num, v1i), _mm_srli_epi32(num, (int)bitdepth)),
                                        (int)bitdepth);
            iv         = min_epi32_sse2(iv, vpmaxi);
            if (s->highbd) {
                _mm_storel_epi64((__m128i*)(void*)((uint16_t*)orow + x), packus_epi32_sse2(iv));
            } else {
                const __m128i  p16  = _mm_packs_epi32(iv, iv);
                const uint32_t out4 = (uint32_t)_mm_cvtsi128_si32(_mm_packus_epi16(p16, p16));
                memcpy((uint8_t*)orow + x, &out4, sizeof(out4));
            }
        }
        for (; x < s->w; x++) {
            const uint32_t m = is_luma ? mcd_merge_mask_u(yl, x, y, lut, pmax)
                                       : mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(s, f, o, x, y, m, pmax, bitdepth);
        }
    }
}

int svt_mcd_simd_mask_merge_sse2(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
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
        mcd_sse2_merge_plane128(
            &src_planes[p], &filt_planes[p], &out_planes[p], yl, p == 0, mrows, mask_lut, pmax, bitdepth, chroma_loc);
    }
    free(mrows);
    return MCD_SUCCESS;
}
