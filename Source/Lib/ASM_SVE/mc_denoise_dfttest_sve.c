/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// bit-exact vs-dfttest2 SVE kernel (up to 16 lanes); compiled with -ffp-contract=off (no FMA)
#include <arm_sve.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#if HAVE_SVE
#define MCD_SVE_DFT_EPS (1e-15f)
#define MCD_SVE_DFT_MAX_LANES 16u

static inline uint32_t mcd_sve_dft_lanes(void) {
    const uint32_t vl = (uint32_t)svcntw();
    return vl < MCD_SVE_DFT_MAX_LANES ? vl : MCD_SVE_DFT_MAX_LANES;
}

static int32_t mcd_sve_dft_mirror(int32_t i, uint32_t w) {
    if (w <= 1u) {
        return 0;
    }
    while (i < 0 || i >= (int32_t)w) {
        if (i < 0) {
            i = -i;
        } else {
            i = 2 * (int32_t)w - 2 - i;
        }
    }
    return i;
}

static inline void mcd_fft16_sve(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride,
                                 svbool_t pg) {
    for (uint32_t i = 0; i < MCD_DFT_N; i++) {
        const uint32_t j = ctx->brev[i];
        if (j > i) {
            const svfloat32_t r = svld1_f32(pg, re + i * stride);
            const svfloat32_t s = svld1_f32(pg, re + j * stride);
            svst1_f32(pg, re + i * stride, s);
            svst1_f32(pg, re + j * stride, r);
            const svfloat32_t ri = svld1_f32(pg, im + i * stride);
            const svfloat32_t si = svld1_f32(pg, im + j * stride);
            svst1_f32(pg, im + i * stride, si);
            svst1_f32(pg, im + j * stride, ri);
        }
    }

    for (uint32_t len = 2; len <= MCD_DFT_N; len <<= 1) {
        const uint32_t half = len >> 1;
        const uint32_t step = MCD_DFT_N / len;
        for (uint32_t base = 0; base < MCD_DFT_N; base += len) {
            for (uint32_t j = 0; j < half; j++) {
                const svfloat32_t wr   = svdup_n_f32(ctx->twr[j * step]);
                const svfloat32_t wi   = svdup_n_f32(inverse ? -ctx->twi[j * step] : ctx->twi[j * step]);
                float*            p_re = re + (base + j) * stride;
                float*            p_im = im + (base + j) * stride;
                float*            q_re = re + (base + j + half) * stride;
                float*            q_im = im + (base + j + half) * stride;
                const svfloat32_t ar   = svld1_f32(pg, p_re);
                const svfloat32_t ai   = svld1_f32(pg, p_im);
                const svfloat32_t br   = svld1_f32(pg, q_re);
                const svfloat32_t bi   = svld1_f32(pg, q_im);
                const svfloat32_t tr   = svsub_f32_x(pg, svmul_f32_x(pg, br, wr), svmul_f32_x(pg, bi, wi));
                const svfloat32_t ti   = svadd_f32_x(pg, svmul_f32_x(pg, br, wi), svmul_f32_x(pg, bi, wr));
                svst1_f32(pg, p_re, svadd_f32_x(pg, ar, tr));
                svst1_f32(pg, p_im, svadd_f32_x(pg, ai, ti));
                svst1_f32(pg, q_re, svsub_f32_x(pg, ar, tr));
                svst1_f32(pg, q_im, svsub_f32_x(pg, ai, ti));
            }
        }
    }
}

static inline void mcd_fft2d_sve(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t lanes,
                                 svbool_t pg) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16_sve(re + y * MCD_DFT_N * lanes, im + y * MCD_DFT_N * lanes, ctx, inverse, lanes, pg);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_sve(re + x * lanes, im + x * lanes, ctx, inverse, MCD_DFT_N * lanes, pg);
    }
}

static void mcd_dfttest_group_sve(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx, int32_t by,
                                  int32_t off_x, int32_t off_y, uint32_t active, uint32_t lanes, uint32_t w,
                                  uint32_t y_start, uint32_t y_end, float* acc, float* re, float* im) {
    const int32_t   st       = ctx->step;
    const svbool_t  pg       = svwhilelt_b32(0u, lanes);
    const svbool_t  pg_act   = svwhilelt_b32(0u, active);
    const svint32_t lane_idx = svindex_s32(0, st);

    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
        for (uint32_t x = 0; x < MCD_DFT_N; x++) {
            const svfloat32_t src  = svld1_gather_s32index_f32(pg_act, prow + x, lane_idx);
            const svfloat32_t v    = svmul_f32_x(pg_act, src, svdup_n_f32(ctx->win[y * MCD_DFT_N + x]));
            const size_t      slot = (size_t)(y * MCD_DFT_N + x) * lanes;
            svst1_f32(pg, re + slot, v);
            svst1_f32(pg, im + slot, svdup_n_f32(0.0f));
        }
    }

    mcd_fft2d_sve(re, im, ctx, 0, lanes, pg);

    if (!ctx->bypass) {
        const bool        zm    = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const svfloat32_t gf    = zm ? svdiv_f32_x(pg, svld1_f32(pg, re), svdup_n_f32(ctx->wfre[0])) : svdup_n_f32(0.0f);
        const svfloat32_t eps   = svdup_n_f32(MCD_SVE_DFT_EPS);
        const svfloat32_t zero  = svdup_n_f32(0.0f);
        const svfloat32_t one   = svdup_n_f32(1.0f);
        const svfloat32_t vsig2 = svdup_n_f32(ctx->sigma2_s);
        const svfloat32_t vpmin = svdup_n_f32(ctx->pmin_s);
        const svfloat32_t vpmax = svdup_n_f32(ctx->pmax_s);
        const int32_t     ft    = ctx->filter_type;

        for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
            const size_t      slot = (size_t)k * lanes;
            const svfloat32_t wr   = zm ? svmul_f32_x(pg, gf, svdup_n_f32(ctx->wfre[k])) : zero;
            const svfloat32_t wi   = zm ? svmul_f32_x(pg, gf, svdup_n_f32(ctx->wfim[k])) : zero;
            const svfloat32_t real = svsub_f32_x(pg, svld1_f32(pg, re + slot), wr);
            const svfloat32_t imag = svsub_f32_x(pg, svld1_f32(pg, im + slot), wi);
            const svfloat32_t vsig = svdup_n_f32(ctx->sigma2[k]);
            svfloat32_t       mult = one;

            if (ft == 2) {
                mult = vsig;
            } else {
                const svfloat32_t psd = svadd_f32_x(pg, svmul_f32_x(pg, real, real), svmul_f32_x(pg, imag, imag));
                if (ft == 0) {
                    const svfloat32_t num = svsub_f32_x(pg, psd, vsig);
                    const svfloat32_t div = svdiv_f32_x(pg, num, svadd_f32_x(pg, psd, eps));
                    mult                  = svsel_f32(svcmpgt_f32(pg, num, zero), div, zero);
                } else if (ft == 1) {
                    mult = svsel_f32(svcmplt_f32(pg, psd, vsig), zero, one);
                } else if (ft == 3) {
                    const svbool_t ge = svcmpge_f32(pg, psd, vpmin);
                    const svbool_t le = svcmple_f32(pg, psd, vpmax);
                    mult              = svsel_f32(svand_b_z(pg, ge, le), vsig, vsig2);
                } else if (ft == 4) {
                    const svfloat32_t den =
                        svadd_f32_x(pg, svmul_f32_x(pg, svadd_f32_x(pg, psd, vpmin), svadd_f32_x(pg, psd, vpmax)), eps);
                    const svfloat32_t ratio = svmul_f32_x(pg, psd, svdiv_f32_x(pg, vpmax, den));
                    mult                    = svmul_f32_x(pg, vsig, svsqrt_f32_x(pg, svmaxnm_f32_x(pg, ratio, zero)));
                } else if (ft == 6) {
                    const svfloat32_t num = svsub_f32_x(pg, psd, vsig);
                    const svfloat32_t div = svdiv_f32_x(pg, num, svadd_f32_x(pg, psd, eps));
                    mult = svsel_f32(svcmpgt_f32(pg, num, zero), svsqrt_f32_x(pg, svmaxnm_f32_x(pg, div, zero)), zero);
                } else if (ft == 5) {
                    float num_a[MCD_SVE_DFT_MAX_LANES], den_a[MCD_SVE_DFT_MAX_LANES], out_a[MCD_SVE_DFT_MAX_LANES];
                    svst1_f32(pg, num_a, svsub_f32_x(pg, psd, vsig));
                    svst1_f32(pg, den_a, svadd_f32_x(pg, psd, eps));
                    for (uint32_t lane = 0; lane < lanes; ++lane) {
                        out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                    }
                    mult = svld1_f32(pg, out_a);
                }
            }
            svst1_f32(pg, re + slot, svadd_f32_x(pg, svmul_f32_x(pg, real, mult), wr));
            svst1_f32(pg, im + slot, svadd_f32_x(pg, svmul_f32_x(pg, imag, mult), wi));
        }
    }

    mcd_fft2d_sve(re, im, ctx, 1, lanes, pg);

    for (uint32_t b = 0; b < active; b++) {
        const int32_t obx = bx + st * (int32_t)b;
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const int32_t oy = by + (int32_t)y - off_y;
            if (oy < (int32_t)y_start || oy >= (int32_t)y_end) {
                continue;
            }
            float* ar = acc + (size_t)oy * w;
            for (uint32_t x = 0; x < MCD_DFT_N; x++) {
                const int32_t ox = obx + (int32_t)x - off_x;
                if (ox >= 0 && ox < (int32_t)w) {
                    const size_t slot = (size_t)(y * MCD_DFT_N + x) * lanes + b;
                    ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                }
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_sve(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw, uint32_t ph,
                           int32_t off_x, int32_t off_y, uint32_t w, uint32_t y_start, uint32_t y_end, float* acc,
                           float* fft_buf) {
    if (ctx->sbsize != MCD_DFT_N) {
        svt_mcd_simd_dfttest_band_c(ctx, pad, pdw, pw, ph, off_x, off_y, w, y_start, y_end, acc, fft_buf);
        return;
    }
    const uint32_t lanes  = mcd_sve_dft_lanes();
    const int32_t  st     = ctx->step;
    const int32_t  min_by = (int32_t)y_start + off_y - (MCD_DFT_N - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + st - 1) / st) * st);
    const int32_t  max_by = (int32_t)y_end + off_y;
    float*         re     = fft_buf;
    float*         im     = fft_buf + (size_t)MCD_DFT_N2 * lanes;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < lanes && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                active++;
            }
            mcd_dfttest_group_sve(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, lanes, w, y_start, y_end, acc, re, im);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_plane_with_ctx_sve(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth) {
    if (!ctx || !src || !dst || !src->data || (bitdepth != 8 && bitdepth != 10 && bitdepth != 12) ||
        src->highbd != (bitdepth > 8)) {
        return MCD_ERR_PARAM;
    }
    if (ctx->sbsize != MCD_DFT_N) {
        return svt_mcd_simd_dfttest_plane_with_ctx_c(ctx, src, dst, bitdepth);
    }
    const uint32_t w = src->w;
    const uint32_t h = src->h;
    if (w == 0 || h == 0 || src->stride < w || w > INT32_MAX || h > INT32_MAX) {
        return MCD_ERR_PARAM;
    }

    const uint32_t pmax      = (1u << bitdepth) - 1;
    const float    iscale    = 1.0f / (float)(1u << (bitdepth - 8));
    const float    oscale    = (float)(1u << (bitdepth - 8));
    const size_t   elem_size = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    if ((size_t)w > SIZE_MAX / h / elem_size) {
        return MCD_ERR_NOMEM;
    }

    if (!dst->data) {
        dst->data = malloc((size_t)w * h * elem_size);
        if (!dst->data) {
            return MCD_ERR_NOMEM;
        }
        dst->w      = w;
        dst->h      = h;
        dst->stride = w;
        dst->highbd = src->highbd;
    } else if (dst->w != w || dst->h != h || dst->stride < w || dst->highbd != src->highbd) {
        return MCD_ERR_PARAM;
    }

    const uint32_t lanes  = mcd_sve_dft_lanes();
    const int32_t  st     = ctx->step;
    const uint32_t margin = (uint32_t)(((MCD_DFT_N - st) > st) ? (MCD_DFT_N - st) : st);
    const uint32_t rem_w  = w % MCD_DFT_N;
    const uint32_t rem_h  = h % MCD_DFT_N;
    const uint32_t pw     = w + (rem_w ? MCD_DFT_N - rem_w : 0u) + 2u * margin;
    const uint32_t ph     = h + (rem_h ? MCD_DFT_N - rem_h : 0u) + 2u * margin;
    const int32_t  off_x  = (int32_t)((pw - w) / 2u);
    const int32_t  off_y  = (int32_t)((ph - h) / 2u);
    const uint32_t pdw    = pw + (uint32_t)st * (lanes - 1u);
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    McdDftScratch* sc = svt_mcd_dft_scratch_acquire(ctx, pdw, ph, w, h, 2u * MCD_DFT_N2 * lanes);
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    int32_t* xmap    = sc->xmap;
    int32_t* ymap    = sc->ymap;
    float*   pad     = sc->pad;
    float*   acc     = sc->acc;
    float*   scratch = sc->fft;

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_sve_dft_mirror((int32_t)x - off_x, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_sve_dft_mirror((int32_t)y - off_y, h);
    }

    for (uint32_t y = 0; y < ph; y++) {
        const size_t srow = (size_t)ymap[y] * src->stride;
        float*       prow = pad + (size_t)y * pdw;
        if (src->highbd) {
            const uint16_t* s = (const uint16_t*)src->data;
            for (uint32_t x = 0; x < pdw; x++) {
                prow[x] = (float)s[srow + (uint32_t)xmap[x]] * iscale;
            }
        } else {
            const uint8_t* s = (const uint8_t*)src->data;
            for (uint32_t x = 0; x < pdw; x++) {
                prow[x] = (float)s[srow + (uint32_t)xmap[x]] * iscale;
            }
        }
    }

    {
        float* re = scratch;
        float* im = scratch + (size_t)MCD_DFT_N2 * lanes;
        for (uint32_t by = 0; by + MCD_DFT_N <= ph; by += (uint32_t)st) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
                uint32_t active = 0;
                while (active < lanes && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                    active++;
                }
                mcd_dfttest_group_sve(
                    ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, lanes, w, 0u, h, acc, re, im);
                bx += (uint32_t)st * active;
            }
        }
    }

    if (dst->highbd) {
        uint16_t* d = (uint16_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint16_t*    dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x++) {
                int32_t v = (int32_t)(ar[x] * oscale + 0.5f);
                if (v < 0) {
                    v = 0;
                } else if (v > (int32_t)pmax) {
                    v = (int32_t)pmax;
                }
                dr[x] = (uint16_t)v;
            }
        }
    } else {
        uint8_t* d = (uint8_t*)dst->data;
        for (uint32_t y = 0; y < h; y++) {
            uint8_t*     dr = d + (size_t)y * dst->stride;
            const float* ar = acc + (size_t)y * w;
            for (uint32_t x = 0; x < w; x++) {
                int32_t v = (int32_t)(ar[x] * oscale + 0.5f);
                if (v < 0) {
                    v = 0;
                } else if (v > (int32_t)pmax) {
                    v = (int32_t)pmax;
                }
                dr[x] = (uint8_t)v;
            }
        }
    }

    svt_mcd_dft_scratch_release(ctx, sc);
    return MCD_SUCCESS;
}
#endif // HAVE_SVE
