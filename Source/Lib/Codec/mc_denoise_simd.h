/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
/*
 * mc_denoise_simd.h — runtime dispatch layer for the mc_denoise SIMD kernels.
 *
 * The scalar implementations in mc_denoise_*.c remain the reference (and the
 * fallback); each hot kernel gains a SIMD twin in mc_denoise_simd.c selected
 * at runtime by CPU feature. Dispatch is a cheap feature check, no state.
 *
 * Exactness contract (see mc_denoise.h and the simd .c file):
 *   - integer kernels are bit-identical to the scalar versions;
 *   - float kernels (dfttest) are bit-identical: lane-wise IEEE operations,
 *     no FMA contraction, no reassociation, same operation order.
 *
 * Environment override for testing: setting MCD_NO_SIMD (any value) forces
 * the scalar paths everywhere (checked once per process). This is a debug/test
 * hook only; the encoder CLI is unchanged.
 */
#ifndef MC_DENOISE_SIMD_H_
#define MC_DENOISE_SIMD_H_

#include <stdint.h>
#include "mc_denoise.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ---- forced-scalar test hook (1 = use scalar paths) ------------------- */
int svt_mcd_simd_disabled(void);

/* The dfttest context struct is shared with the scalar implementation; the
 * definition lives in mc_denoise_dfttest.c. */
struct McdDftCtx;

/* Per-ISA mask-merge kernels */
int mcd_avx2_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                        uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth);
int mcd_avx512_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                          uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth);
int svt_mcd_avx2_dfttest_plane_with_ctx(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                        uint32_t bitdepth);
int mcd_avx512_dfttest_plane_with_ctx(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                      uint32_t bitdepth);

/* Scalar C implementations (RTCD defaults) */
uint64_t svt_mcd_simd_sad_u8u8_c(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                 uint64_t bound);
uint64_t svt_mcd_simd_sad_u16u16_c(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                                   uint64_t bound);
uint64_t svt_mcd_simd_sad_u8u16_c(const uint8_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w, uint32_t h,
                                  uint64_t bound);
uint64_t svt_mcd_simd_sad_u16u8_c(const uint16_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                  uint64_t bound);
uint64_t svt_mcd_simd_satd_u8u8_c(const uint8_t* a, int32_t sa, const uint8_t* b, int32_t sb, uint32_t w, uint32_t h,
                                  uint64_t bound);
uint64_t svt_mcd_simd_satd_u16u16_c(const uint16_t* a, int32_t sa, const uint16_t* b, int32_t sb, uint32_t w,
                                    uint32_t h, uint64_t bound);
typedef enum McdPelRefineMode {
    MCD_PEL_BILIN_H  = 0,
    MCD_PEL_BILIN_V  = 1,
    MCD_PEL_BILIN_D  = 2,
    MCD_PEL_BICUB_H  = 3,
    MCD_PEL_BICUB_V  = 4,
    MCD_PEL_WIENER_H = 5,
    MCD_PEL_WIENER_V = 6,
} McdPelRefineMode;

void     svt_mcd_simd_halfpel_h_u8_c(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                     uint8_t* dst, uint32_t dstride, uint32_t maxval);
void     svt_mcd_simd_halfpel_v_u8_c(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                     uint8_t* dst, uint32_t dstride, uint32_t maxval);
void     svt_mcd_simd_halfpel_h_u16_c(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                      uint16_t* dst, uint32_t dstride, uint32_t maxval);
void     svt_mcd_simd_halfpel_v_u16_c(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                      uint16_t* dst, uint32_t dstride, uint32_t maxval);
void     svt_mcd_simd_reduce_row_u8_c(const uint8_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                      uint32_t w2, uint32_t h2, int32_t rfilter, uint8_t* dst, uint8_t* tmp);
void     svt_mcd_simd_reduce_row_u16_c(const uint16_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h,
                                       uint32_t y, uint32_t w2, uint32_t h2, int32_t rfilter, uint16_t* dst,
                                       uint16_t* tmp);
void     svt_mcd_simd_pel_refine_u8_c(const uint8_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint8_t* dst,
                                      uint32_t dstride, uint32_t maxval, int32_t mode);
void     svt_mcd_simd_pel_refine_u16_c(const uint16_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint16_t* dst,
                                       uint32_t dstride, uint32_t maxval, int32_t mode);
void     svt_mcd_simd_pel_quarters_u8_c(uint8_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th);
void     svt_mcd_simd_pel_quarters_u16_c(uint16_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th);
void     svt_mcd_simd_fetch_u8_row_c(const uint8_t* row, uint16_t* dst, uint32_t w);
void     svt_mcd_simd_degrain_blk_u8_c(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                       const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                       uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh);
void     svt_mcd_simd_degrain_blk_u16_c(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                        const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                        uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh);
void     svt_mcd_simd_overlap_add_u8_c(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                       const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh);
void     svt_mcd_simd_overlap_add_u16_c(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                        const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh);
void     svt_mcd_simd_to_pixels_u8_c(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                     int32_t lim);
void     svt_mcd_simd_to_pixels_u16_c(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w,
                                      uint32_t pmax, int32_t lim);
int svt_mcd_simd_mask_merge_c(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                              uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth);
int svt_mcd_simd_dfttest_plane_with_ctx_c(const struct McdDftCtx* ctx, const McdPlane* src, McdPlane* dst,
                                          uint32_t bitdepth);

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_SIMD_H_
