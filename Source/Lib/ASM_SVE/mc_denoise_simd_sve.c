/*
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// SVE fetch and mask_merge; scalar mc_denoise_*.c is the oracle

#include "definitions.h"
#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE

#include <arm_sve.h>
#if defined(_WIN32) && !defined(_CRT_SECURE_NO_WARNINGS)
#define _CRT_SECURE_NO_WARNINGS
#endif
#include <stdlib.h>

void svt_mcd_simd_fetch_u8_row_sve(const uint8_t* row, uint16_t* dst, uint32_t w) {
    const uint32_t vl16 = (uint32_t)svcnth();
    for (uint32_t x = 0; x < w; x += vl16) {
        const svbool_t pg = svwhilelt_b16(x, w);
        svst1_u16(pg, dst + x, svld1ub_u16(pg, row + x));
    }
}

static void mcd_merge_mask_row_sve(const McdPlane* yl, uint32_t ly, uint32_t* dst, const uint16_t* lut,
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

static inline svuint32_t mcd_h3_row_sve(svbool_t pg, const uint32_t* mrow, uint32_t twox_base) {
    const svuint32x2_t d0 = svld2_u32(pg, mrow + twox_base - 1u);
    const svuint32x2_t d1 = svld2_u32(pg, mrow + twox_base + 1u);
    const svuint32_t   ml = svget2_u32(d0, 0);
    const svuint32_t   mc = svget2_u32(d0, 1);
    const svuint32_t   mr = svget2_u32(d1, 0);
    return svadd_u32_x(pg, svadd_u32_x(pg, ml, svlsl_n_u32_x(pg, mc, 1)), mr);
}

static inline uint32_t mcd_h3_scalar_sve(const uint32_t* mrow, uint32_t twox, uint32_t lwm1) {
    const uint32_t xl = (twox > 0u) ? ((twox - 1u < lwm1) ? (twox - 1u) : lwm1) : 0u;
    const uint32_t xc = (twox < lwm1) ? twox : lwm1;
    const uint32_t xr = (twox + 1u < lwm1) ? (twox + 1u) : lwm1;
    return mrow[xl] + 2u * mrow[xc] + mrow[xr];
}

static void mcd_sve_merge_pix_step(svbool_t pg, const McdPlane* s, McdPlane* o, const uint8_t* srow,
                                   const uint8_t* frow, uint8_t* orow, uint32_t x, svuint32_t m, uint32_t pmax,
                                   uint32_t bitdepth) {
    svuint32_t sv, fv;
    if (s->highbd) {
        sv = svmin_n_u32_x(pg, svld1uh_u32(pg, (const uint16_t*)srow + x), pmax);
        fv = svmin_n_u32_x(pg, svld1uh_u32(pg, (const uint16_t*)frow + x), pmax);
    } else {
        sv = svld1ub_u32(pg, srow + x);
        fv = svld1ub_u32(pg, frow + x);
    }
    const svuint32_t inv_m = svsubr_n_u32_x(pg, m, pmax);
    const svuint32_t num =
        svadd_n_u32_x(pg, svadd_u32_x(pg, svmul_u32_x(pg, fv, inv_m), svmul_u32_x(pg, sv, m)), pmax >> 1);
    const svuint32_t vbd = svdup_u32(bitdepth);
    svuint32_t       iv  = svlsr_u32_x(pg, svadd_n_u32_x(pg, svadd_u32_x(pg, num, svlsr_u32_x(pg, num, vbd)), 1u), vbd);
    iv                   = svmin_n_u32_x(pg, iv, pmax);
    if (o->highbd) {
        svst1h_u32(pg, (uint16_t*)orow + x, iv);
    } else {
        svst1b_u32(pg, orow + x, iv);
    }
}

static void mcd_sve_merge_plane(const McdPlane* s, const McdPlane* f, McdPlane* o, const McdPlane* yl, int is_luma,
                                uint32_t* mrows, const uint16_t* lut, uint32_t pmax, uint32_t bitdepth,
                                uint32_t chroma_loc) {
    const uint32_t lhm1 = yl->h - 1u;
    const uint32_t lwm1 = yl->w - 1u;
    const uint32_t vl32 = (uint32_t)svcntw();

    for (uint32_t y = 0; y < s->h; y++) {
        const uint8_t*  srow  = (const uint8_t*)s->data + (size_t)y * s->stride * (s->highbd ? 2 : 1);
        const uint8_t*  frow  = (const uint8_t*)f->data + (size_t)y * f->stride * (s->highbd ? 2 : 1);
        uint8_t*        orow  = (uint8_t*)o->data + (size_t)y * o->stride * (s->highbd ? 2 : 1);
        const uint32_t *mrow0 = NULL, *mrow1 = NULL, *mrow2 = NULL, *mrow3 = NULL;
        if (is_luma) {
            mcd_merge_mask_row_sve(yl, y, mrows, lut, pmax);
            for (uint32_t x = 0; x < s->w; x += vl32) {
                const svbool_t pg = svwhilelt_b32(x, s->w);
                mcd_sve_merge_pix_step(pg, s, o, srow, frow, orow, x, svld1_u32(pg, mrows + x), pmax, bitdepth);
            }
            continue;
        }

        const uint32_t twoy = 2u * y;
        if (chroma_loc == 2u) {
            const uint32_t yt = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
            const uint32_t yc = twoy < lhm1 ? twoy : lhm1;
            const uint32_t yb = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
            mcd_merge_mask_row_sve(yl, yt, mrows, lut, pmax);
            mcd_merge_mask_row_sve(yl, yc, mrows + yl->w, lut, pmax);
            mcd_merge_mask_row_sve(yl, yb, mrows + 2u * yl->w, lut, pmax);
            mrow0 = mrows;
            mrow1 = mrows + yl->w;
            mrow2 = mrows + 2u * yl->w;
        } else {
            const uint32_t y0 = (twoy > 0u) ? ((twoy - 1u < lhm1) ? (twoy - 1u) : lhm1) : 0u;
            const uint32_t y1 = twoy < lhm1 ? twoy : lhm1;
            const uint32_t y2 = (twoy + 1u < lhm1) ? (twoy + 1u) : lhm1;
            const uint32_t y3 = (twoy + 2u < lhm1) ? (twoy + 2u) : lhm1;
            mcd_merge_mask_row_sve(yl, y0, mrows, lut, pmax);
            mcd_merge_mask_row_sve(yl, y1, mrows + yl->w, lut, pmax);
            mcd_merge_mask_row_sve(yl, y2, mrows + 2u * yl->w, lut, pmax);
            mcd_merge_mask_row_sve(yl, y3, mrows + 3u * yl->w, lut, pmax);
            mrow0 = mrows;
            mrow1 = mrows + yl->w;
            mrow2 = mrows + 2u * yl->w;
            mrow3 = mrows + 3u * yl->w;
        }

        uint32_t x = 0;
        if (s->w > 0u) {
            const uint32_t mh0 = mcd_h3_scalar_sve(mrow0, 0u, lwm1);
            const uint32_t mh1 = mcd_h3_scalar_sve(mrow1, 0u, lwm1);
            const uint32_t mh2 = mcd_h3_scalar_sve(mrow2, 0u, lwm1);
            uint32_t       m0;
            if (chroma_loc == 2u) {
                m0 = (mh0 + 2u * mh1 + mh2 + 8u) >> 4;
            } else {
                const uint32_t mh3 = mcd_h3_scalar_sve(mrow3, 0u, lwm1);
                m0                 = (mh0 + 3u * (mh1 + mh2) + mh3 + 16u) >> 5;
            }
            mcd_merge_pix_u(s, f, o, 0u, y, m0, pmax, bitdepth);
            x = 1u;
        }
        const svbool_t pgfull = svptrue_b32();
        for (; x + vl32 <= s->w && 2u * (x + vl32) <= lwm1; x += vl32) {
            const uint32_t   twox = 2u * x;
            const svuint32_t mh0  = mcd_h3_row_sve(pgfull, mrow0, twox);
            const svuint32_t mh1  = mcd_h3_row_sve(pgfull, mrow1, twox);
            const svuint32_t mh2  = mcd_h3_row_sve(pgfull, mrow2, twox);
            svuint32_t       m;
            if (chroma_loc == 2u) {
                const svuint32_t mv = svadd_u32_x(pgfull, svadd_u32_x(pgfull, mh0, svlsl_n_u32_x(pgfull, mh1, 1)), mh2);
                m                   = svlsr_n_u32_x(pgfull, svadd_n_u32_x(pgfull, mv, 8u), 4);
            } else {
                const svuint32_t mh3 = mcd_h3_row_sve(pgfull, mrow3, twox);
                const svuint32_t mid = svadd_u32_x(pgfull, mh1, mh2);
                const svuint32_t mv =
                    svadd_u32_x(pgfull, svadd_u32_x(pgfull, mh0, svmul_n_u32_x(pgfull, mid, 3u)), mh3);
                m = svlsr_n_u32_x(pgfull, svadd_n_u32_x(pgfull, mv, 16u), 5);
            }
            mcd_sve_merge_pix_step(pgfull, s, o, srow, frow, orow, x, m, pmax, bitdepth);
        }
        for (; x < s->w; ++x) {
            const uint32_t m = mcd_merge_chroma_u(yl, x, y, 1u, 1u, lut, pmax, chroma_loc);
            mcd_merge_pix_u(s, f, o, x, y, m, pmax, bitdepth);
        }
    }
}

int svt_mcd_simd_mask_merge_sve(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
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
        mcd_sve_merge_plane(
            &src_planes[p], &filt_planes[p], &out_planes[p], yl, p == 0, mrows, mask_lut, pmax, bitdepth, chroma_loc);
    }
    free(mrows);
    return MCD_SUCCESS;
}

#endif /* HAVE_SVE */
