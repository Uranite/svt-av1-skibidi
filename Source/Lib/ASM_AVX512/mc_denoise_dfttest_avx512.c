/*
 * Copyright (c) 2022-2025 AmusementClub (vs-dfttest2)
 * Copyright (c) 2026 Simulp (SVT-AV1-Tritium integration)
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
/*
 * mc_denoise_dfttest_avx512.c — Bit-exact AVX-512 16-block parallel
 * vs-dfttest2 kernel (direct 16-wide mirror of mc_denoise_dfttest_avx2.c).
 * Compiled with -mavx512f,bw,dq,vl -ffp-contract=off.
 */
#include <immintrin.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "mc_denoise_dfttest_ctx.h"

#if EN_AVX512_SUPPORT

#define MCD_AVX512_DFT_EPS (1e-15f)
#define MCD_AVX512_DFT_LANES 16

static int32_t mcd_avx512_dft_mirror(int32_t i, uint32_t w) {
    if (w == 1) {
        return 0;
    }
    while (i < 0 || i >= (int32_t)w) {
        if (i < 0) {
            i = -i - 1;
        } else {
            i = 2 * (int32_t)w - 1 - i;
        }
    }
    return i;
}

static inline void mcd_fft16_avx512(float* re, float* im, const struct McdDftCtx* ctx, int inverse, uint32_t stride) {
    for (uint32_t i = 0; i < MCD_DFT_N; i++) {
        const uint32_t j = ctx->brev[i];
        if (j > i) {
            const __m512 r = _mm512_loadu_ps(re + i * stride);
            const __m512 s = _mm512_loadu_ps(re + j * stride);
            _mm512_storeu_ps(re + i * stride, s);
            _mm512_storeu_ps(re + j * stride, r);
            const __m512 ri = _mm512_loadu_ps(im + i * stride);
            const __m512 si = _mm512_loadu_ps(im + j * stride);
            _mm512_storeu_ps(im + i * stride, si);
            _mm512_storeu_ps(im + j * stride, ri);
        }
    }

    for (uint32_t len = 2; len <= MCD_DFT_N; len <<= 1) {
        const uint32_t half = len >> 1;
        const uint32_t step = MCD_DFT_N / len;
        for (uint32_t base = 0; base < MCD_DFT_N; base += len) {
            for (uint32_t j = 0; j < half; j++) {
                const __m512 wr   = _mm512_set1_ps(ctx->twr[j * step]);
                const __m512 wi   = _mm512_set1_ps(inverse ? -ctx->twi[j * step] : ctx->twi[j * step]);
                float*       p_re = re + (base + j) * stride;
                float*       p_im = im + (base + j) * stride;
                float*       q_re = re + (base + j + half) * stride;
                float*       q_im = im + (base + j + half) * stride;
                const __m512 ar   = _mm512_loadu_ps(p_re);
                const __m512 ai   = _mm512_loadu_ps(p_im);
                const __m512 br   = _mm512_loadu_ps(q_re);
                const __m512 bi   = _mm512_loadu_ps(q_im);
                const __m512 tr   = _mm512_sub_ps(_mm512_mul_ps(br, wr), _mm512_mul_ps(bi, wi));
                const __m512 ti   = _mm512_add_ps(_mm512_mul_ps(br, wi), _mm512_mul_ps(bi, wr));
                _mm512_storeu_ps(p_re, _mm512_add_ps(ar, tr));
                _mm512_storeu_ps(p_im, _mm512_add_ps(ai, ti));
                _mm512_storeu_ps(q_re, _mm512_sub_ps(ar, tr));
                _mm512_storeu_ps(q_im, _mm512_sub_ps(ai, ti));
            }
        }
    }
}

static inline void mcd_fft2d_avx512(float* re, float* im, const struct McdDftCtx* ctx, int inverse) {
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        mcd_fft16_avx512(re + y * MCD_DFT_N * MCD_AVX512_DFT_LANES,
                         im + y * MCD_DFT_N * MCD_AVX512_DFT_LANES,
                         ctx,
                         inverse,
                         MCD_AVX512_DFT_LANES);
    }
    for (uint32_t x = 0; x < MCD_DFT_N; x++) {
        mcd_fft16_avx512(re + x * MCD_AVX512_DFT_LANES,
                         im + x * MCD_AVX512_DFT_LANES,
                         ctx,
                         inverse,
                         MCD_DFT_N * MCD_AVX512_DFT_LANES);
    }
}

static void mcd_dfttest_group_avx512(const struct McdDftCtx* ctx, const float* pad, uint32_t pdw, int32_t bx,
                                     int32_t by, uint32_t active, uint32_t w, uint32_t h, float* acc, float* re,
                                     float* im) {
    const int32_t st           = ctx->step;
    const __m512i lane_offsets = _mm512_setr_epi32(0, st, 2 * st, 3 * st, 4 * st, 5 * st, 6 * st, 7 * st, 8 * st,
                                                   9 * st, 10 * st, 11 * st, 12 * st, 13 * st, 14 * st, 15 * st);
    for (uint32_t y = 0; y < MCD_DFT_N; y++) {
        const float* prow = pad + (size_t)(by + (int32_t)y + MCD_DFT_PAD) * pdw + (bx + MCD_DFT_PAD);
        for (uint32_t x = 0; x < MCD_DFT_N; x++) {
            const __m512i ix   = _mm512_add_epi32(lane_offsets, _mm512_set1_epi32((int)x));
            const __m512  v    = _mm512_mul_ps(_mm512_i32gather_ps(ix, prow, 4),
                                               _mm512_set1_ps(ctx->win[y * MCD_DFT_N + x]));
            const size_t  slot = (size_t)(y * MCD_DFT_N + x) * MCD_AVX512_DFT_LANES;
            _mm512_storeu_ps(re + slot, v);
            _mm512_storeu_ps(im + slot, _mm512_setzero_ps());
        }
    }

    mcd_fft2d_avx512(re, im, ctx, 0);

    if (!ctx->bypass) {
        const bool    zm    = ctx->zmean && (ctx->wfre[0] != 0.0f);
        const __m512  gf    = zm ? _mm512_div_ps(_mm512_loadu_ps(re), _mm512_set1_ps(ctx->wfre[0])) : _mm512_setzero_ps();
        const __m512  eps   = _mm512_set1_ps(MCD_AVX512_DFT_EPS);
        const __m512  zero  = _mm512_setzero_ps();
        const __m512  one   = _mm512_set1_ps(1.0f);
        const __m512  vsig2 = _mm512_set1_ps(ctx->sigma2_s);
        const __m512  vpmin = _mm512_set1_ps(ctx->pmin_s);
        const __m512  vpmax = _mm512_set1_ps(ctx->pmax_s);
        const int32_t ft    = ctx->filter_type;

        for (uint32_t k = 0; k < MCD_DFT_N2; k++) {
            const size_t slot = (size_t)k * MCD_AVX512_DFT_LANES;
            const __m512 wr   = zm ? _mm512_mul_ps(gf, _mm512_set1_ps(ctx->wfre[k])) : zero;
            const __m512 wi   = zm ? _mm512_mul_ps(gf, _mm512_set1_ps(ctx->wfim[k])) : zero;
            const __m512 real = _mm512_sub_ps(_mm512_loadu_ps(re + slot), wr);
            const __m512 imag = _mm512_sub_ps(_mm512_loadu_ps(im + slot), wi);
            const __m512 vsig = _mm512_set1_ps(ctx->sigma2[k]);
            __m512       mult = one;

            if (ft == 2) {
                mult = vsig;
            } else {
                const __m512 psd = _mm512_add_ps(_mm512_mul_ps(real, real), _mm512_mul_ps(imag, imag));
                if (ft == 0) {
                    const __m512    num  = _mm512_sub_ps(psd, vsig);
                    const __mmask16 mask = _mm512_cmp_ps_mask(num, zero, _CMP_GT_OQ);
                    mult                 = _mm512_mask_blend_ps(mask, zero, _mm512_div_ps(num, _mm512_add_ps(psd, eps)));
                } else if (ft == 1) {
                    const __mmask16 mask = _mm512_cmp_ps_mask(psd, vsig, _CMP_LT_OQ);
                    mult                 = _mm512_mask_blend_ps(mask, one, zero);
                } else if (ft == 3) {
                    const __mmask16 ge = _mm512_cmp_ps_mask(psd, vpmin, _CMP_GE_OQ);
                    const __mmask16 le = _mm512_cmp_ps_mask(psd, vpmax, _CMP_LE_OQ);
                    mult               = _mm512_mask_blend_ps((__mmask16)(ge & le), vsig2, vsig);
                } else if (ft == 4) {
                    const __m512 den =
                        _mm512_add_ps(_mm512_mul_ps(_mm512_add_ps(psd, vpmin), _mm512_add_ps(psd, vpmax)), eps);
                    const __m512 ratio = _mm512_mul_ps(psd, _mm512_div_ps(vpmax, den));
                    mult               = _mm512_mul_ps(vsig, _mm512_sqrt_ps(_mm512_max_ps(ratio, zero)));
                } else if (ft == 6) {
                    const __m512    num  = _mm512_sub_ps(psd, vsig);
                    const __mmask16 mask = _mm512_cmp_ps_mask(num, zero, _CMP_GT_OQ);
                    const __m512    div  = _mm512_div_ps(num, _mm512_add_ps(psd, eps));
                    mult                 = _mm512_mask_blend_ps(mask, zero, _mm512_sqrt_ps(_mm512_max_ps(div, zero)));
                } else if (ft == 5) {
                    float num_a[16], den_a[16], out_a[16];
                    _mm512_storeu_ps(num_a, _mm512_sub_ps(psd, vsig));
                    _mm512_storeu_ps(den_a, _mm512_add_ps(psd, eps));
                    for (int lane = 0; lane < 16; ++lane) {
                        out_a[lane] = (num_a[lane] > 0.0f) ? powf(num_a[lane] / den_a[lane], ctx->pmin_s) : 0.0f;
                    }
                    mult = _mm512_loadu_ps(out_a);
                }
            }
            _mm512_storeu_ps(re + slot, _mm512_add_ps(_mm512_mul_ps(real, mult), wr));
            _mm512_storeu_ps(im + slot, _mm512_add_ps(_mm512_mul_ps(imag, mult), wi));
        }
    }

    mcd_fft2d_avx512(re, im, ctx, 1);

    for (uint32_t b = 0; b < active; b++) {
        const int32_t obx = bx + st * (int32_t)b;
        for (uint32_t y = 0; y < MCD_DFT_N; y++) {
            const int32_t oy = by + (int32_t)y;
            if (oy < 0 || oy >= (int32_t)h) {
                continue;
            }
            float* ar = acc + (size_t)oy * w;
            for (uint32_t x = 0; x < MCD_DFT_N; x++) {
                const int32_t ox = obx + (int32_t)x;
                if (ox >= 0 && ox < (int32_t)w) {
                    const size_t slot = (size_t)(y * MCD_DFT_N + x) * MCD_AVX512_DFT_LANES + b;
                    ar[ox] += re[slot] * ctx->win[y * MCD_DFT_N + x];
                }
            }
        }
    }
}

int mcd_avx512_dfttest_plane_with_ctx(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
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

    const int32_t  st  = ctx->step;
    const uint32_t pw  = w + 2u * MCD_DFT_PAD;
    const uint32_t ph  = h + 2u * MCD_DFT_PAD;
    const uint32_t pdw = pw + (uint32_t)st * (MCD_AVX512_DFT_LANES - 1u) + MCD_DFT_N;
    if ((size_t)pdw > SIZE_MAX / ph / sizeof(float)) {
        return MCD_ERR_NOMEM;
    }

    int32_t* xmap    = (int32_t*)malloc(sizeof(*xmap) * pdw);
    int32_t* ymap    = (int32_t*)malloc(sizeof(*ymap) * ph);
    float*   pad     = (float*)malloc(sizeof(*pad) * (size_t)pdw * ph);
    float*   acc     = (float*)calloc((size_t)w * h, sizeof(*acc));
    float*   scratch = (float*)malloc(2 * MCD_DFT_N2 * MCD_AVX512_DFT_LANES * sizeof(*scratch));
    int      ret     = MCD_SUCCESS;
    if (!xmap || !ymap || !pad || !acc || !scratch) {
        ret = MCD_ERR_NOMEM;
        goto cleanup;
    }

    for (uint32_t x = 0; x < pdw; x++) {
        xmap[x] = mcd_avx512_dft_mirror((int32_t)x - MCD_DFT_PAD, w);
    }
    for (uint32_t y = 0; y < ph; y++) {
        ymap[y] = mcd_avx512_dft_mirror((int32_t)y - MCD_DFT_PAD, h);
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
        const int32_t xmax = (int32_t)w - 1;
        const int32_t ymax = (int32_t)h - 1;
        float*        re   = scratch;
        float*        im   = scratch + (size_t)MCD_DFT_N2 * MCD_AVX512_DFT_LANES;
        for (int32_t by = -(MCD_DFT_N - st); by <= ymax; by += st) {
            for (int32_t bx = -(MCD_DFT_N - st); bx <= xmax;) {
                uint32_t active = 0;
                while (active < MCD_AVX512_DFT_LANES && bx + st * (int32_t)active <= xmax) {
                    active++;
                }
                mcd_dfttest_group_avx512(ctx, pad, pdw, bx, by, active, w, h, acc, re, im);
                bx += st * (int32_t)active;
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

cleanup:
    free(xmap);
    free(ymap);
    free(pad);
    free(acc);
    free(scratch);
    return ret;
}

#endif /* EN_AVX512_SUPPORT */
