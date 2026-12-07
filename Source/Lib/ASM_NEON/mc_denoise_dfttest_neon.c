/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-3.0-or-later
 */
// bit-exact vs-dfttest2 4-block NEON kernel; compiled with -ffp-contract=off (no FMA)
#include <arm_neon.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#define MCD_NEON_DFT_EPS (1e-15f)
#define MCD_NEON_DFT_LANES 4

static int32_t mcd_neon_dft_mirror(int32_t i, uint32_t w) {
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

static inline void mcd_fft16_neon(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride) {
    for (uint32_t i = 0; i < MCD_DFT_N; i++) {
        const uint32_t j = ctx->brev[i];
        if (j > i) {
            const float32x4_t r = vld1q_f32(re + i * stride);
            const float32x4_t s = vld1q_f32(re + j * stride);
            vst1q_f32(re + i * stride, s);
            vst1q_f32(re + j * stride, r);
            const float32x4_t ri = vld1q_f32(im + i * stride);
            const float32x4_t si = vld1q_f32(im + j * stride);
            vst1q_f32(im + i * stride, si);
            vst1q_f32(im + j * stride, ri);
        }
    }

    for (uint32_t len = 2; len <= MCD_DFT_N; len <<= 1) {
        const uint32_t half = len >> 1;
        const uint32_t step = MCD_DFT_N / len;
        for (uint32_t base = 0; base < MCD_DFT_N; base += len) {
            for (uint32_t j = 0; j < half; j++) {
                const float32x4_t wr   = vdupq_n_f32(ctx->twr[j * step]);
                const float32x4_t wi   = vdupq_n_f32(inverse ? -ctx->twi[j * step] : ctx->twi[j * step]);
                float*            p_re = re + (base + j) * stride;
                float*            p_im = im + (base + j) * stride;
                float*            q_re = re + (base + j + half) * stride;
                float*            q_im = im + (base + j + half) * stride;
                const float32x4_t ar   = vld1q_f32(p_re);
                const float32x4_t ai   = vld1q_f32(p_im);
                const float32x4_t br   = vld1q_f32(q_re);
                const float32x4_t bi   = vld1q_f32(q_im);
                const float32x4_t tr   = vsubq_f32(vmulq_f32(br, wr), vmulq_f32(bi, wi));
                const float32x4_t ti   = vaddq_f32(vmulq_f32(br, wi), vmulq_f32(bi, wr));
                vst1q_f32(p_re, vaddq_f32(ar, tr));
                vst1q_f32(p_im, vaddq_f32(ai, ti));
                vst1q_f32(q_re, vsubq_f32(ar, tr));
                vst1q_f32(q_im, vsubq_f32(ai, ti));
            }
        }
    }
}

static inline void mcd_fft2d_neon(float* re, float* im, const struct McdDftCtx* ctx, int inverse) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16_neon(re + y * MCD_DFT_N * MCD_NEON_DFT_LANES,
                       im + y * MCD_DFT_N * MCD_NEON_DFT_LANES,
                       ctx,
                       inverse,
                       MCD_NEON_DFT_LANES);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_neon(
            re + x * MCD_NEON_DFT_LANES, im + x * MCD_NEON_DFT_LANES, ctx, inverse, MCD_DFT_N * MCD_NEON_DFT_LANES);
    }
}

static void mcd_dfttest_group_neon(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx, int32_t by,
                                   int32_t off_x, int32_t off_y, uint32_t active, uint32_t w, uint32_t y_start,
                                   uint32_t y_end, float* acc, float* re, float* im) {
    const int32_t st = ctx->step;
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
        for (uint32_t x = 0; x < MCD_DFT_N; x++) {
            const float* p   = prow + x;
            const float  arr[4] = {p[0], p[st], p[2 * st], p[3 * st]};
            const float32x4_t v = vmulq_f32(vld1q_f32(arr), vdupq_n_f32(ctx->win[y * MCD_DFT_N + x]));
            const size_t      slot = (size_t)(y * MCD_DFT_N + x) * MCD_NEON_DFT_LANES;
            vst1q_f32(re + slot, v);
            vst1q_f32(im + slot, vdupq_n_f32(0.0f));
        }
    }

    mcd_fft2d_neon(re, im, ctx, 0);

    if (!ctx->bypass) {
        const bool        zm    = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const float32x4_t gf    = zm ? vdivq_f32(vld1q_f32(re), vdupq_n_f32(ctx->wfre[0])) : vdupq_n_f32(0.0f);
        const float32x4_t eps   = vdupq_n_f32(MCD_NEON_DFT_EPS);
        const float32x4_t zero  = vdupq_n_f32(0.0f);
        const float32x4_t one   = vdupq_n_f32(1.0f);
        const float32x4_t vsig2 = vdupq_n_f32(ctx->sigma2_s);
        const float32x4_t vpmin = vdupq_n_f32(ctx->pmin_s);
        const float32x4_t vpmax = vdupq_n_f32(ctx->pmax_s);
        const int32_t     ft    = ctx->filter_type;

        for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
            const size_t      slot = (size_t)k * MCD_NEON_DFT_LANES;
            const float32x4_t wr   = zm ? vmulq_f32(gf, vdupq_n_f32(ctx->wfre[k])) : zero;
            const float32x4_t wi   = zm ? vmulq_f32(gf, vdupq_n_f32(ctx->wfim[k])) : zero;
            const float32x4_t real = vsubq_f32(vld1q_f32(re + slot), wr);
            const float32x4_t imag = vsubq_f32(vld1q_f32(im + slot), wi);
            const float32x4_t vsig = vdupq_n_f32(ctx->sigma2[k]);
            float32x4_t       mult = one;

            if (ft == 2) {
                mult = vsig;
            } else {
                const float32x4_t psd = vaddq_f32(vmulq_f32(real, real), vmulq_f32(imag, imag));
                if (ft == 0) {
                    const float32x4_t num = vsubq_f32(psd, vsig);
                    const float32x4_t div = vdivq_f32(num, vaddq_f32(psd, eps));
                    mult                  = vbslq_f32(vcgtq_f32(num, zero), div, zero);
                } else if (ft == 1) {
                    mult = vbslq_f32(vcltq_f32(psd, vsig), zero, one);
                } else if (ft == 3) {
                    const uint32x4_t ge = vcgeq_f32(psd, vpmin);
                    const uint32x4_t le = vcleq_f32(psd, vpmax);
                    mult                = vbslq_f32(vandq_u32(ge, le), vsig, vsig2);
                } else if (ft == 4) {
                    const float32x4_t den   = vaddq_f32(vmulq_f32(vaddq_f32(psd, vpmin), vaddq_f32(psd, vpmax)), eps);
                    const float32x4_t ratio = vmulq_f32(psd, vdivq_f32(vpmax, den));
                    mult                    = vmulq_f32(vsig, vsqrtq_f32(vmaxnmq_f32(ratio, zero)));
                } else if (ft == 6) {
                    const float32x4_t num = vsubq_f32(psd, vsig);
                    const float32x4_t div = vdivq_f32(num, vaddq_f32(psd, eps));
                    mult                  = vbslq_f32(vcgtq_f32(num, zero), vsqrtq_f32(vmaxnmq_f32(div, zero)), zero);
                } else if (ft == 5) {
                    float num_a[4], den_a[4], out_a[4];
                    vst1q_f32(num_a, vsubq_f32(psd, vsig));
                    vst1q_f32(den_a, vaddq_f32(psd, eps));
                    for (int lane = 0; lane < 4; ++lane) {
                        out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                    }
                    mult = vld1q_f32(out_a);
                }
            }
            vst1q_f32(re + slot, vaddq_f32(vmulq_f32(real, mult), wr));
            vst1q_f32(im + slot, vaddq_f32(vmulq_f32(imag, mult), wi));
        }
    }

    mcd_fft2d_neon(re, im, ctx, 1);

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
                    const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_NEON_DFT_LANES + b;
                    ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                }
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_neon(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw, uint32_t ph,
                            int32_t off_x, int32_t off_y, uint32_t w, uint32_t y_start, uint32_t y_end, float* acc,
                            float* fft_buf) {
    if (ctx->sbsize != MCD_DFT_N) {
        svt_mcd_simd_dfttest_band_c(ctx, pad, pdw, pw, ph, off_x, off_y, w, y_start, y_end, acc, fft_buf);
        return;
    }
    const int32_t  st     = ctx->step;
    const int32_t  min_by = (int32_t)y_start + off_y - (MCD_DFT_N - 1);
    const uint32_t by_lo  = (min_by <= 0) ? 0u : (uint32_t)(((min_by + st - 1) / st) * st);
    const int32_t  max_by = (int32_t)y_end + off_y;
    float*         re     = fft_buf;
    float*         im     = fft_buf + (size_t)MCD_DFT_N2 * MCD_NEON_DFT_LANES;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_NEON_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                active++;
            }
            mcd_dfttest_group_neon(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, y_start, y_end, acc, re, im);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_plane_with_ctx_neon(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth) {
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

    const int32_t  st     = ctx->step;
    const uint32_t margin = (uint32_t)(((MCD_DFT_N - st) > st) ? (MCD_DFT_N - st) : st);
    const uint32_t rem_w  = w % MCD_DFT_N;
    const uint32_t rem_h  = h % MCD_DFT_N;
    const uint32_t pw     = w + (rem_w ? MCD_DFT_N - rem_w : 0u) + 2u * margin;
    const uint32_t ph     = h + (rem_h ? MCD_DFT_N - rem_h : 0u) + 2u * margin;
    const int32_t  off_x  = (int32_t)((pw - w) / 2u);
    const int32_t  off_y  = (int32_t)((ph - h) / 2u);
    const uint32_t pdw    = pw + (uint32_t)st * (MCD_NEON_DFT_LANES - 1u);
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    McdDftScratch* sc = svt_mcd_dft_scratch_acquire(ctx, pdw, ph, w, h, 2u * MCD_DFT_N2 * MCD_NEON_DFT_LANES);
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    int32_t* xmap    = sc->xmap;
    int32_t* ymap    = sc->ymap;
    float*   pad     = sc->pad;
    float*   acc     = sc->acc;
    float*   scratch = sc->fft;

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_neon_dft_mirror((int32_t)x - off_x, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_neon_dft_mirror((int32_t)y - off_y, h);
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
        float* im = scratch + (size_t)MCD_DFT_N2 * MCD_NEON_DFT_LANES;
        for (uint32_t by = 0; by + MCD_DFT_N <= ph; by += (uint32_t)st) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
                uint32_t active = 0;
                while (active < MCD_NEON_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                    active++;
                }
                mcd_dfttest_group_neon(
                    ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, 0u, h, acc, re, im);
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
