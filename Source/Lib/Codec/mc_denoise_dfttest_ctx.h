/*
 * Copyright (c) 2022-2025, AmusementClub (vs-dfttest2)
 * Copyright (c) 2026, Simulp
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
/*
 * mc_denoise_dfttest_ctx.h — internal (shared scalar/SIMD) definition of the
 * vs-dfttest2 constant-table context.
 */
#ifndef MC_DENOISE_DFTTEST_CTX_H_
#define MC_DENOISE_DFTTEST_CTX_H_

#include <stdbool.h>
#include <stdint.h>

#include "mc_denoise.h"

#define MCD_DFT_N 16 /* fast-path SIMD block size   */
#define MCD_DFT_STEP 4 /* default stepping (75% ov)   */
#define MCD_DFT_PAD 16 /* mirror padding per side     */
#define MCD_DFT_N2 (MCD_DFT_N * MCD_DFT_N)

/* vs-dfttest2 internal filter_type mapping:
 *   0: Wiener (ftype=0, f0beta == 1.0)
 *   1: Hard threshold (ftype=1)
 *   2: Constant multiplier (ftype=2)
 *   3: PSD range switch (ftype=3: sigma if pmin<=psd<=pmax else sigma2)
 *   4: Smooth PSD range multiplier (ftype=4)
 *   5: Generalized Wiener (ftype=0, general f0beta stored in pmin_s)
 *   6: Square-root Wiener (ftype=0, f0beta == 0.5) */
struct McdDftCtx {
    /* Fast-path sbsize == 16 inline tables (read directly by AVX2/AVX-512) */
    float    twr[8], twi[8]; /* fwd twiddles e^{-2*pi*i*k/16}        */
    uint8_t  brev[MCD_DFT_N]; /* bit-reversal permutation             */
    float    win[MCD_DFT_N2]; /* analysis = synthesis window          */
    float    wscale; /* sum of win^2 over the block          */
    float    wfre[MCD_DFT_N2]; /* DFT(win): zmean profile, real part   */
    float    wfim[MCD_DFT_N2]; /* DFT(win): imaginary part             */
    float    sigma2[MCD_DFT_N2]; /* per-coefficient sigma (scaled)       */
    uint32_t sigma_pct; /* legacy indicator (non-zero = active) */

    /* Full vs-dfttest2 configuration & general-sbsize tables */
    McdDftCfg cfg;
    int32_t   sbsize;
    int32_t   step;
    int32_t   filter_type; /* 0..6 as above                        */
    bool      zmean;
    bool      bypass; /* true when filter is exact identity   */
    float     sigma2_s; /* wscale-scaled sigma2                 */
    float     pmin_s; /* wscale-scaled pmin (or raw f0beta for ft=5) */
    float     pmax_s; /* wscale-scaled pmax                   */
    float*    win_dyn; /* sbsize^2 (NULL if sbsize == 16)      */
    float*    wfre_dyn; /* sbsize^2 (NULL if sbsize == 16)      */
    float*    wfim_dyn; /* sbsize^2 (NULL if sbsize == 16)      */
    float*    sigma_dyn; /* sbsize^2 (NULL if sbsize == 16)      */
};

#endif // MC_DENOISE_DFTTEST_CTX_H_
