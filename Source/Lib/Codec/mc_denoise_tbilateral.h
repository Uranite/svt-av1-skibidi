/*
 * Copyright (c) 2005-2006 Kevin Stone (tritical)
 * Copyright (c) 2015-2024 dubhater (vapoursynth-tbilateral)
 * Copyright (c) 2026 Simulp (SVT-AV1-Tritium integration)
 *
 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation; either version 2 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program; if not, write to the Free Software
 * Foundation, Inc., 51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.
 */
#ifndef MC_DENOISE_TBILATERAL_H_
#define MC_DENOISE_TBILATERAL_H_

#include <stdbool.h>
#include <stdint.h>

#include "mc_denoise.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct McdTbilCtx {
    McdTbilCfg cfg;
    uint32_t   bitdepth;
    int32_t    pixel_max;
    double*    spatial_weights[3];
    double*    diff_weights[3];
    double     cw_weight[3];
} McdTbilCtx;

int  svt_mcd_tbil_ctx_create(const McdTbilCfg* cfg, uint32_t bitdepth, McdTbilCtx** out);
void svt_mcd_tbil_ctx_destroy(McdTbilCtx** ctx);

/* Apply TBilateral to one plane (plane_idx in 0..2 selects per-plane tables).
 * src and dst must have identical dimensions and must not alias. */
int svt_mcd_tbil_plane_with_ctx(const McdTbilCtx* ctx, uint32_t plane_idx, const McdPlane* src, McdPlane* dst);

/* Scalar C inner-row RTCD defaults (interior x in [radius, width - radius)). */
void svt_mcd_simd_tbil_mean_row_u8_c(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                     uint32_t width, int32_t diameter, const double* spatial_w,
                                     const double* diff_w_center, bool d2);
void svt_mcd_simd_tbil_mean_row_u16_c(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst, uint32_t stride,
                                      uint32_t width, int32_t diameter, const double* spatial_w,
                                      const double* diff_w_center, bool d2);
void svt_mcd_simd_tbil_med3_row_u8_c(const uint8_t* src_top, const uint8_t* src_cur, uint8_t* dst, uint32_t stride,
                                     uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                     bool cw, double cw_weight);
void svt_mcd_simd_tbil_med3_row_u16_c(const uint16_t* src_top, const uint16_t* src_cur, uint16_t* dst, uint32_t stride,
                                      uint32_t width, const double* spatial_w, const double* diff_w_center, bool d2,
                                      bool cw, double cw_weight);

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_TBILATERAL_H_
