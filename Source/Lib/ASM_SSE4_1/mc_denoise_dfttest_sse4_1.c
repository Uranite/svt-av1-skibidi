/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Uranite
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */
// bit-exact vs-dfttest2 4-block kernel; -msse4.1 -ffp-contract=off
#include <smmintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"
#include "common_dsp_rtcd.h"

#define MCD_SSE41_DFT_EPS (1e-15f)
#define MCD_SSE41_DFT_LANES 4

static int32_t mcd_sse4_1_dft_mirror(int32_t i, uint32_t w) {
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

static inline void mcd_fft16_sse4_1(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride) {
    for (uint32_t i = 0; i < MCD_DFT_N; i++) {
        const uint32_t j = ctx->brev[i];
        if (j > i) {
            const __m128 r = _mm_loadu_ps(re + i * stride);
            const __m128 s = _mm_loadu_ps(re + j * stride);
            _mm_storeu_ps(re + i * stride, s);
            _mm_storeu_ps(re + j * stride, r);
            const __m128 ri = _mm_loadu_ps(im + i * stride);
            const __m128 si = _mm_loadu_ps(im + j * stride);
            _mm_storeu_ps(im + i * stride, si);
            _mm_storeu_ps(im + j * stride, ri);
        }
    }

    for (uint32_t len = 2; len <= MCD_DFT_N; len <<= 1) {
        const uint32_t half = len >> 1;
        const uint32_t step = MCD_DFT_N / len;
        for (uint32_t base = 0; base < MCD_DFT_N; base += len) {
            for (uint32_t j = 0; j < half; j++) {
                const __m128 wr   = _mm_set1_ps(ctx->twr[j * step]);
                const __m128 wi   = _mm_set1_ps(inverse ? -ctx->twi[j * step] : ctx->twi[j * step]);
                float*       p_re = re + (base + j) * stride;
                float*       p_im = im + (base + j) * stride;
                float*       q_re = re + (base + j + half) * stride;
                float*       q_im = im + (base + j + half) * stride;
                const __m128 ar   = _mm_loadu_ps(p_re);
                const __m128 ai   = _mm_loadu_ps(p_im);
                const __m128 br   = _mm_loadu_ps(q_re);
                const __m128 bi   = _mm_loadu_ps(q_im);
                const __m128 tr   = _mm_sub_ps(_mm_mul_ps(br, wr), _mm_mul_ps(bi, wi));
                const __m128 ti   = _mm_add_ps(_mm_mul_ps(br, wi), _mm_mul_ps(bi, wr));
                _mm_storeu_ps(p_re, _mm_add_ps(ar, tr));
                _mm_storeu_ps(p_im, _mm_add_ps(ai, ti));
                _mm_storeu_ps(q_re, _mm_sub_ps(ar, tr));
                _mm_storeu_ps(q_im, _mm_sub_ps(ai, ti));
            }
        }
    }
}

static inline void mcd_fft2d_sse4_1(float* re, float* im, const struct McdDftCtx* ctx, int inverse) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16_sse4_1(re + y * MCD_DFT_N * MCD_SSE41_DFT_LANES,
                         im + y * MCD_DFT_N * MCD_SSE41_DFT_LANES,
                         ctx,
                         inverse,
                         MCD_SSE41_DFT_LANES);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_sse4_1(re + x * MCD_SSE41_DFT_LANES,
                         im + x * MCD_SSE41_DFT_LANES,
                         ctx,
                         inverse,
                         MCD_DFT_N * MCD_SSE41_DFT_LANES);
    }
}

static void mcd_dfttest_group_sse4_1(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx,
                                     int32_t by, int32_t off_x, int32_t off_y, uint32_t active, uint32_t w,
                                     uint32_t y_start, uint32_t y_end, float* acc, float* re, float* im) {
    const int32_t st = ctx->step;
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        const float* prow = pad + (size_t)(by + (int32_t)y) * pdw + bx;
        for (uint32_t x = 0; x < MCD_DFT_N; x++) {
            const float* p   = prow + x;
            const __m128 src = _mm_setr_ps(p[0], p[st], p[2 * st], p[3 * st]);
            const __m128 v   = _mm_mul_ps(src, _mm_set1_ps(ctx->win[y * MCD_DFT_N + x]));
            const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_SSE41_DFT_LANES;
            _mm_storeu_ps(re + slot, v);
            _mm_storeu_ps(im + slot, _mm_setzero_ps());
        }
    }

    mcd_fft2d_sse4_1(re, im, ctx, 0);

    if (!ctx->bypass) {
        const bool    zm    = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const __m128  gf    = zm ? _mm_div_ps(_mm_loadu_ps(re), _mm_set1_ps(ctx->wfre[0])) : _mm_setzero_ps();
        const __m128  eps   = _mm_set1_ps(MCD_SSE41_DFT_EPS);
        const __m128  zero  = _mm_setzero_ps();
        const __m128  one   = _mm_set1_ps(1.0f);
        const __m128  vsig2 = _mm_set1_ps(ctx->sigma2_s);
        const __m128  vpmin = _mm_set1_ps(ctx->pmin_s);
        const __m128  vpmax = _mm_set1_ps(ctx->pmax_s);
        const int32_t ft    = ctx->filter_type;

        for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
            const size_t slot = (size_t)k * MCD_SSE41_DFT_LANES;
            const __m128 wr   = zm ? _mm_mul_ps(gf, _mm_set1_ps(ctx->wfre[k])) : zero;
            const __m128 wi   = zm ? _mm_mul_ps(gf, _mm_set1_ps(ctx->wfim[k])) : zero;
            const __m128 real = _mm_sub_ps(_mm_loadu_ps(re + slot), wr);
            const __m128 imag = _mm_sub_ps(_mm_loadu_ps(im + slot), wi);
            const __m128 vsig = _mm_set1_ps(ctx->sigma2[k]);
            __m128       mult = one;

            if (ft == 2) {
                mult = vsig;
            } else {
                const __m128 psd = _mm_add_ps(_mm_mul_ps(real, real), _mm_mul_ps(imag, imag));
                if (ft == 0) {
                    const __m128 num = _mm_sub_ps(psd, vsig);
                    const __m128 div = _mm_div_ps(num, _mm_add_ps(psd, eps));
                    mult             = _mm_blendv_ps(zero, div, _mm_cmpgt_ps(num, zero));
                } else if (ft == 1) {
                    mult = _mm_blendv_ps(one, zero, _mm_cmplt_ps(psd, vsig));
                } else if (ft == 3) {
                    const __m128 ge = _mm_cmpge_ps(psd, vpmin);
                    const __m128 le = _mm_cmple_ps(psd, vpmax);
                    mult            = _mm_blendv_ps(vsig2, vsig, _mm_and_ps(ge, le));
                } else if (ft == 4) {
                    const __m128 den   = _mm_add_ps(_mm_mul_ps(_mm_add_ps(psd, vpmin), _mm_add_ps(psd, vpmax)), eps);
                    const __m128 ratio = _mm_mul_ps(psd, _mm_div_ps(vpmax, den));
                    mult               = _mm_mul_ps(vsig, _mm_sqrt_ps(_mm_max_ps(ratio, zero)));
                } else if (ft == 6) {
                    const __m128 num = _mm_sub_ps(psd, vsig);
                    const __m128 div = _mm_div_ps(num, _mm_add_ps(psd, eps));
                    mult             = _mm_blendv_ps(zero, _mm_sqrt_ps(_mm_max_ps(div, zero)), _mm_cmpgt_ps(num, zero));
                } else if (ft == 5) {
                    float num_a[4], den_a[4], out_a[4];
                    _mm_storeu_ps(num_a, _mm_sub_ps(psd, vsig));
                    _mm_storeu_ps(den_a, _mm_add_ps(psd, eps));
                    for (int lane = 0; lane < 4; ++lane) {
                        out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                    }
                    mult = _mm_loadu_ps(out_a);
                }
            }
            _mm_storeu_ps(re + slot, _mm_add_ps(_mm_mul_ps(real, mult), wr));
            _mm_storeu_ps(im + slot, _mm_add_ps(_mm_mul_ps(imag, mult), wi));
        }
    }

    mcd_fft2d_sse4_1(re, im, ctx, 1);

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
                    const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_SSE41_DFT_LANES + b;
                    ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                }
            }
        }
    }
}

void svt_mcd_simd_dfttest_band_sse4_1(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, uint32_t pw, uint32_t ph,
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
    float*         im     = fft_buf + (size_t)MCD_DFT_N2 * MCD_SSE41_DFT_LANES;

    for (uint32_t by = by_lo; (int32_t)by < max_by && by + MCD_DFT_N <= ph; by += (uint32_t)st) {
        for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
            uint32_t active = 0;
            while (active < MCD_SSE41_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                active++;
            }
            mcd_dfttest_group_sse4_1(
                ctx, pad, pdw, (int32_t)bx, (int32_t)by, off_x, off_y, active, w, y_start, y_end, acc, re, im);
            bx += (uint32_t)st * active;
        }
    }
}

int svt_mcd_simd_dfttest_plane_with_ctx_sse4_1(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                      uint32_t bitdepth) {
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
    const uint32_t pdw    = pw + (uint32_t)st * (MCD_SSE41_DFT_LANES - 1u);
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    McdDftScratch* sc = svt_mcd_dft_scratch_acquire(ctx, pdw, ph, w, h, 2u * MCD_DFT_N2 * MCD_SSE41_DFT_LANES);
    if (!sc) {
        return MCD_ERR_NOMEM;
    }
    int32_t* xmap    = sc->xmap;
    int32_t* ymap    = sc->ymap;
    float*   pad     = sc->pad;
    float*   acc     = sc->acc;
    float*   scratch = sc->fft;

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_sse4_1_dft_mirror((int32_t)x - off_x, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_sse4_1_dft_mirror((int32_t)y - off_y, h);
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
        float* im = scratch + (size_t)MCD_DFT_N2 * MCD_SSE41_DFT_LANES;
        for (uint32_t by = 0; by + MCD_DFT_N <= ph; by += (uint32_t)st) {
            for (uint32_t bx = 0; bx + MCD_DFT_N <= pw;) {
                uint32_t active = 0;
                while (active < MCD_SSE41_DFT_LANES && bx + (uint32_t)st * active + MCD_DFT_N <= pw) {
                    active++;
                }
                mcd_dfttest_group_sse4_1(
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
