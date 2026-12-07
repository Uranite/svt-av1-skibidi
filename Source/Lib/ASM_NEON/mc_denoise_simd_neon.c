/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// NEON fetch and mask_merge; scalar mc_denoise_*.c is the oracle

#include <arm_neon.h>
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

void svt_mcd_simd_fetch_u8_row_neon(const uint8_t* row, uint16_t* dst, uint32_t w) {
    uint32_t x = 0;
    for (; x + 16u <= w; x += 16u) {
        const uint8x16_t v = vld1q_u8(row + x);
        vst1q_u16(dst + x, vmovl_u8(vget_low_u8(v)));
        vst1q_u16(dst + x + 8u, vmovl_high_u8(v));
    }
    for (; x + 8u <= w; x += 8u) {
        vst1q_u16(dst + x, vmovl_u8(vld1_u8(row + x)));
    }
    for (; x < w; ++x) {
        dst[x] = (uint16_t)row[x];
    }
}

static void mcd_merge_mask_row128_neon(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut,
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

static inline uint32x4_t mcd_h3_row128_neon(const uint32_t* mrow, uint32_t twox_base, uint32_t lwm1) {
    const uint32_t x0 = twox_base;
    const uint32_t x1 = twox_base + 2u;
    const uint32_t x2 = twox_base + 4u;
    const uint32_t x3 = twox_base + 6u;
#define MCD_CLAMP_X(xx) ((xx) < lwm1 ? (xx) : lwm1)
    const uint32_t s[4] = {
        mrow[x0 > 0u ? MCD_CLAMP_X(x0 - 1u) : 0u] + 2u * mrow[MCD_CLAMP_X(x0)] + mrow[MCD_CLAMP_X(x0 + 1u)],
        mrow[MCD_CLAMP_X(x1 - 1u)] + 2u * mrow[MCD_CLAMP_X(x1)] + mrow[MCD_CLAMP_X(x1 + 1u)],
        mrow[MCD_CLAMP_X(x2 - 1u)] + 2u * mrow[MCD_CLAMP_X(x2)] + mrow[MCD_CLAMP_X(x2 + 1u)],
        mrow[MCD_CLAMP_X(x3 - 1u)] + 2u * mrow[MCD_CLAMP_X(x3)] + mrow[MCD_CLAMP_X(x3 + 1u)],
    };
#undef MCD_CLAMP_X
    return vld1q_u32(s);
}

static void mcd_neon_merge_plane128(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, int is_luma,
                                    uint32_t* mrows, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth,
                                    uint32_t chroma_loc) {
    const uint32x4_t vpmax = vdupq_n_u32(pmax);
    const uint32x4_t vhalf = vdupq_n_u32(pmax >> 1);
    const uint32_t   lhm1  = yl->h - 1u;
    const uint32_t   lwm1  = yl->w - 1u;
    const uint32x4_t v1u   = vdupq_n_u32(1);
    const uint32x4_t v8u   = vdupq_n_u32(8);
    const uint32x4_t v16u  = vdupq_n_u32(16);
    const int32x4_t  vnegbd = vdupq_n_s32(-(int32_t)bitdepth);

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t*  srow  = (const uint8_t*)s->data + (size_t)y * s->stride * (s->highbd ? 2 : 1);
        const uint8_t*  frow  = (const uint8_t*)f->data + (size_t)y * f->stride * (s->highbd ? 2 : 1);
        uint8_t*        orow  = (uint8_t*)o->data + (size_t)y * o->stride * (s->highbd ? 2 : 1);
        const uint32_t *mrow0 = NULL, *mrow1 = NULL, *mrow2 = NULL, *mrow3 = NULL;
        if (is_luma) {
            mcd_merge_mask_row128_neon(yl, y, mrows, lut, pmax);
        } else {
            const uint32_t twoy = 2u * y;
            if (chroma_loc == 2u) {
                const uint32_t yt = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
                const uint32_t yc = twoy < lhm1 ? twoy : lhm1;
                const uint32_t yb = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                mcd_merge_mask_row128_neon(yl, yt, mrows, lut, pmax);
                mcd_merge_mask_row128_neon(yl, yc, mrows + yl->w, lut, pmax);
                mcd_merge_mask_row128_neon(yl, yb, mrows + 2u * yl->w, lut, pmax);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
                mrow2 = mrows + 2u * yl->w;
            } else {
                const uint32_t y0 = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
                const uint32_t y1 = twoy < lhm1 ? twoy : lhm1;
                const uint32_t y2 = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
                const uint32_t y3 = (twoy + 2u < lhm1) ? (twoy + 2u) : lhm1;
                mcd_merge_mask_row128_neon(yl, y0, mrows, lut, pmax);
                mcd_merge_mask_row128_neon(yl, y1, mrows + yl->w, lut, pmax);
                mcd_merge_mask_row128_neon(yl, y2, mrows + 2u * yl->w, lut, pmax);
                mcd_merge_mask_row128_neon(yl, y3, mrows + 3u * yl->w, lut, pmax);
                mrow0 = mrows;
                mrow1 = mrows + yl->w;
                mrow2 = mrows + 2u * yl->w;
                mrow3 = mrows + 3u * yl->w;
            }
        }
        uint32_t x = 0;
        for (; x + 4u <= s->w; x += 4u) {
            uint32x4_t m;
            if (is_luma) {
                m = vld1q_u32(mrows + x);
            } else {
                const uint32_t   twox = 2u * x;
                const uint32x4_t mh0  = mcd_h3_row128_neon(mrow0, twox, lwm1);
                const uint32x4_t mh1  = mcd_h3_row128_neon(mrow1, twox, lwm1);
                const uint32x4_t mh2  = mcd_h3_row128_neon(mrow2, twox, lwm1);
                if (chroma_loc == 2u) {
                    const uint32x4_t mv = vaddq_u32(vaddq_u32(mh0, vshlq_n_u32(mh1, 1)), mh2);
                    m                   = vshrq_n_u32(vaddq_u32(mv, v8u), 4);
                } else {
                    const uint32x4_t mh3  = mcd_h3_row128_neon(mrow3, twox, lwm1);
                    const uint32x4_t mid  = vaddq_u32(mh1, mh2);
                    const uint32x4_t mid3 = vaddq_u32(mid, vshlq_n_u32(mid, 1));
                    const uint32x4_t mv   = vaddq_u32(vaddq_u32(mh0, mid3), mh3);
                    m                     = vshrq_n_u32(vaddq_u32(mv, v16u), 5);
                }
            }
            uint32x4_t sv, fv;
            if (s->highbd) {
                sv = vminq_u32(vmovl_u16(vld1_u16((const uint16_t*)srow + x)), vpmax);
                fv = vminq_u32(vmovl_u16(vld1_u16((const uint16_t*)frow + x)), vpmax);
            } else {
                const uint8_t* sp  = (const uint8_t*)srow + x;
                const uint8_t* fp  = (const uint8_t*)frow + x;
                const uint32_t sa[4] = {sp[0], sp[1], sp[2], sp[3]};
                const uint32_t fa[4] = {fp[0], fp[1], fp[2], fp[3]};
                sv                   = vld1q_u32(sa);
                fv                   = vld1q_u32(fa);
            }
            const uint32x4_t inv_m = vsubq_u32(vpmax, m);
            const uint32x4_t num   = vaddq_u32(vaddq_u32(vmulq_u32(fv, inv_m), vmulq_u32(sv, m)), vhalf);
            uint32x4_t       iv    = vshlq_u32(vaddq_u32(vaddq_u32(num, v1u), vshlq_u32(num, vnegbd)), vnegbd);
            iv                     = vminq_u32(iv, vpmax);
            if (s->highbd) {
                vst1_u16((uint16_t*)orow + x, vmovn_u32(iv));
            } else {
                const uint16x4_t p16 = vmovn_u32(iv);
                const uint8x8_t  p8  = vmovn_u16(vcombine_u16(p16, p16));
                uint8_t*         op  = (uint8_t*)orow + x;
                op[0]                = vget_lane_u8(p8, 0);
                op[1]                = vget_lane_u8(p8, 1);
                op[2]                = vget_lane_u8(p8, 2);
                op[3]                = vget_lane_u8(p8, 3);
            }
        }
        for (; x < s->w; x++) {
            const uint32_t m = is_luma ? mcd_merge_mask_u(yl, x, y, lut, pmax)
                                       : mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(s, f, o, x, y, m, pmax, bitdepth);
        }
    }
}

int svt_mcd_simd_mask_merge_neon(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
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
        mcd_neon_merge_plane128(
            &src_planes[p], &filt_planes[p], &out_planes[p], yl, p == 0, mrows, mask_lut, pmax, bitdepth, chroma_loc);
    }
    free(mrows);
    return MCD_SUCCESS;
}
