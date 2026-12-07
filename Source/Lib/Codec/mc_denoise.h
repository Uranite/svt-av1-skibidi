/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#ifndef MC_DENOISE_H_
#define MC_DENOISE_H_

#include <stdint.h>
#include <stdbool.h>

#include "EbSvtAv1.h"
#include "mc_denoise_chain.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MCD_MAX_PLANES 3

#define MCD_PI 3.14159265358979323846

// MCD_* are EbErrorType values; results cross the encoder API boundary unchanged
#define MCD_SUCCESS EB_ErrorNone
#define MCD_ERR_NOMEM EB_ErrorInsufficientResources
#define MCD_ERR_PARAM EB_ErrorBadParameter

typedef struct McdConfig {
    uint8_t  tr;
    uint32_t thsad; // normalized sad units
    uint32_t blksize;
    bool     prefilter;
    uint32_t sigma_pct;
    uint32_t thscd1;
    uint32_t thscd2_pct;
    uint32_t limit; // max output delta vs source, normalized 8-bit scale; 0 = unlimited
    bool     satd;
} McdConfig;

typedef struct McdPlane {
    uint32_t w, h;
    uint32_t stride; // samples per row (not bytes; uint16 units if highbd)
    bool     highbd;
    void*    data; // owns nothing; input planes -> encoder memory (read-only), module planes -> malloc'd
} McdPlane;

typedef struct McdFrame {
    McdPlane planes[3]; // [0]=Y, [1]=Cb, [2]=Cr
    uint32_t num_planes;
    uint32_t x_ss, y_ss;
    uint32_t bitdepth;
    // module caches, owned by mc_denoise.c glue
    bool     pre_done;
    McdPlane fplanes[3];
    bool     prefiltered;
    void*    pyr; // McdPyramid* over fplanes, for ME
    bool     pyr_valid;
    void*    pel; // McdPelSet* over comp or original pixels, for degrain
    bool     pel_valid;
    bool     pel_aliased; // true when pel shares me_pel (do not double-destroy)
    bool     comp_applied; // true when comp branch modified pixels in pel
    void*    me_pel; // McdPelSet* over prefiltered planes, shared read-only; built by glue, may be NULL
    bool     me_pel_valid;
} McdFrame;

// raw sad -> 8-bit-eq per-64-luma-sample units
static inline int32_t mcd_norm_sad(uint64_t sad_raw, uint32_t blk_area_luma, uint32_t x_ss, uint32_t y_ss,
                                   uint32_t bitdepth) {
    const uint64_t s    = (uint64_t)1 << (x_ss + y_ss);
    const uint64_t num  = s + 2;
    const uint64_t den  = s;
    const uint64_t pmax = (1ull << bitdepth) - 1;
    return (int32_t)((sad_raw * 255ull * 64ull * den + (pmax * blk_area_luma * num) / 2) /
                     (pmax * (uint64_t)blk_area_luma * num));
}

// mvtools degrain weight, r = sad/thsad in q16
static inline uint32_t mcd_degrain_weight(int32_t sad_norm, uint32_t thsad) {
    if (thsad == 0 || sad_norm >= (int32_t)thsad || sad_norm < 0) {
        return 0;
    }
    const uint64_t r  = ((uint64_t)(uint32_t)sad_norm << 16) / thsad;
    const uint64_t r2 = (r * r) >> 16;
    const uint64_t n  = 65536ull - r2;
    const uint64_t d  = 65536ull + r2;
    return (uint32_t)((256ull * n + d / 2) / d);
}

// scene-change: changed*100 > pct*n (strict > matching MVUtensils sum > th2; 100 disables SCD; pct==0 needs >=1)
static inline bool mcd_scene_change_decision(uint32_t changed, uint32_t n, uint32_t thscd2_pct) {
    if (!changed || !n) {
        return false;
    }
    return ((uint64_t)changed * 100 > (uint64_t)thscd2_pct * n);
}

static inline uint32_t mcd_block_aligned_dim(uint32_t dim, uint32_t blk, uint32_t ov) {
    if (blk <= ov || dim <= blk) {
        return blk;
    }
    const uint32_t step = blk - ov;
    const uint32_t n    = (dim - ov + step - 1u) / step;
    return ov + n * step;
}

typedef struct McdPyramid McdPyramid;

// bilinear pyramid (1,3,3,1)/8; level 0 aliases src unpadded, >=1 allocated with pad margin; _mvu aligns & subsamples padding per MVUtensils
int             svt_mcd_pyramid_create(const McdPlane* src_planes, uint32_t n_planes, uint32_t pad, uint32_t max_levels,
                                       McdPyramid** out);
int             svt_mcd_pyramid_create_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t hpad, uint32_t vpad,
                                          uint32_t max_levels, int32_t rfilter, McdPyramid** out);
int             svt_mcd_pyramid_create_mvu(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                                           uint32_t blk_w, uint32_t blk_h, uint32_t hpad, uint32_t vpad,
                                           uint32_t max_levels, int32_t rfilter, McdPyramid** out);
void            svt_mcd_pyramid_destroy(McdPyramid** p);
const McdPlane* svt_mcd_pyramid_get(const McdPyramid* p, uint32_t plane, uint32_t level);
uint32_t        svt_mcd_pyramid_levels(const McdPyramid* p);
uint32_t        svt_mcd_pyramid_hpad(const McdPyramid* p);
uint32_t        svt_mcd_pyramid_vpad(const McdPyramid* p);
uint32_t        svt_mcd_pyramid_plane_hpad(const McdPyramid* p, uint32_t plane);
uint32_t        svt_mcd_pyramid_plane_vpad(const McdPyramid* p, uint32_t plane);

typedef struct McdPelSet McdPelSet;

// sub-pel planes (pel 1/2/4; sharp 0=bilinear,1=bicubic,2=wiener); interp and fetch clamp to bitdepth/padded region
int svt_mcd_pelset_create(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t pad,
                          McdPelSet** out);
int svt_mcd_pelset_create_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t hpad,
                             uint32_t vpad, uint32_t pel, int32_t sharp, const McdPlane* borrow0, McdPelSet** out);
int svt_mcd_pelset_create_mvu(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                              uint32_t bitdepth, uint32_t hpad, uint32_t vpad, uint32_t pel, int32_t sharp,
                              const McdPlane* borrow_planes, McdPelSet** out);

// adopts caller's padded plane-0 integer-phase buffer; caller owns it, must outlive pelset; NULL == plain create
int      svt_mcd_pelset_create_borrow0(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t pad,
                                       const McdPlane* borrow0, McdPelSet** out);
void     svt_mcd_pelset_destroy(McdPelSet** p);
uint32_t svt_mcd_pelset_pel(const McdPelSet* s);
uint32_t svt_mcd_pelset_hpad(const McdPelSet* s);
uint32_t svt_mcd_pelset_vpad(const McdPelSet* s);
uint32_t svt_mcd_pelset_plane_hpad(const McdPelSet* s, uint32_t plane);
uint32_t svt_mcd_pelset_plane_vpad(const McdPelSet* s, uint32_t plane);

// dst = uint16_t[w*h] native-depth; (x,y) in pelset sub-pel units
void svt_mcd_pelset_fetch(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                          uint32_t h, uint16_t* dst);

void svt_mcd_pelset_fetch_pad(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                              uint32_t h, uint32_t eff_pad, uint16_t* dst);

void svt_mcd_pelset_locate(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                           uint32_t h, uint32_t eff_pad, const void** row0, int32_t* stride);

void svt_mcd_pelset_locate_hv(const McdPelSet* s, uint32_t plane, int32_t x_pel, int32_t y_pel, uint32_t w, uint32_t h,
                              uint32_t eff_hpad, uint32_t eff_vpad, const void** row0, int32_t* stride);

// dfttest prefilter: 16x16 block, step 4, hann window; sigma curve (0,4)(0.2,9)(1,15) scaled by sigma_pct/100; dst must not alias src
int svt_mcd_dfttest_plane(const McdPlane* src, McdPlane* dst, uint32_t sigma_pct, uint32_t bitdepth);

// tables depend only on sigma_pct; read-only, shareable across threads
typedef struct McdDftCtx McdDftCtx;
int                      svt_mcd_dfttest_ctx_create(uint32_t sigma_pct, McdDftCtx** out);
int                      svt_mcd_dfttest_ctx_create_cfg(const McdDftCfg* cfg, McdDftCtx** out);
void                     svt_mcd_dfttest_ctx_destroy(McdDftCtx** ctx);
// ctx must match the sigma_pct of the plain call
int svt_mcd_dfttest_plane_with_ctx(const McdDftCtx* ctx, const McdPlane* src, McdPlane* dst, uint32_t bitdepth);

// luma-masked merge (Option B): out=src+m*(filt-src), m=clamp((Y-lower)/span,0,1) from source luma,
// chroma-location-aware bilinear mask downsampling; out may alias src/filt (luma snapshotted on alias)
int svt_mcd_prefilter_mask_merge(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                 uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth);
int svt_mcd_prefilter_mask_merge_ex(const McdPlane* src_planes, const McdPlane* filt_planes, McdPlane* out_planes,
                                    uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth,
                                    bool full_range, uint32_t chroma_loc);

typedef struct McdVector {
    int32_t x, y; // sub-pel luma units (pel 1/2/4), relative to block origin
    int32_t sad_norm; // normalized sad (legacy compat)
    int64_t sad; // exact mvutensils raw sad (or satd+chroma sad when satd)
} McdVector;

typedef struct McdMeResult {
    uint32_t   blk_w, blk_h, overlap, overlap_v;
    uint32_t   pel;
    bool       chroma; // chroma sad included in vecs[].sad
    uint32_t   n_blks_x, n_blks_y;
    McdVector* vecs; // n_blks_x*n_blks_y, row-major
    bool       scene_change;
} McdMeResult;

int svt_mcd_me_analyze(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdConfig* cfg,
                       McdMeResult** out);

typedef struct McdMeScratch McdMeScratch;
int                         svt_mcd_me_scratch_create(McdMeScratch** out);
void                        svt_mcd_me_scratch_destroy(McdMeScratch** s);
int svt_mcd_me_analyze_s(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdConfig* cfg,
                         McdMeScratch* scratch, McdMeResult** out);
int svt_mcd_me_analyze_cfg(const McdFrame* cur, const McdFrame* ref, int32_t delta, const McdAnalyseCfg* acfg,
                           const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdMeResult** out);

int  svt_mcd_me_recalculate(const McdFrame* cur, const McdFrame* ref, const McdConfig* cfg, McdMeResult* inout);
int  svt_mcd_me_recalculate_s(const McdFrame* cur, const McdFrame* ref, const McdConfig* cfg, McdMeScratch* scratch,
                              McdMeResult* inout);
int  svt_mcd_me_recalculate_cfg(const McdFrame* cur, const McdFrame* ref, const McdRecalcCfg* rcfg,
                                const McdDegrainCfg* dcfg, McdMeScratch* scratch, McdMeResult* inout);
void svt_mcd_me_result_free(McdMeResult** r);

typedef struct McdOverlapCache McdOverlapCache;
int                            svt_mcd_overlap_cache_create(McdOverlapCache** out);
void                           svt_mcd_overlap_cache_destroy(McdOverlapCache** c);

// temporal degrain of center vs n_refs; per-block w=mcd_degrain_weight(sad,thsad), 0 on scene change; raised-cosine^2 overlap grid sums 2048; limit clamps |out-src|; dst must not alias the ref planes it reads, and may alias center only after refs' pel are built
int svt_mcd_degrain_frame(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                          uint32_t n_refs, const McdConfig* cfg, McdPlane* dst_planes);
int svt_mcd_degrain_frame_cfg(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                              const int32_t* ref_deltas, uint32_t n_refs, const McdDegrainCfg* dcfg,
                              McdPlane* dst_planes);
int svt_mcd_degrain_frame_cfg_cached(const McdFrame* center, const McdFrame* const* refs,
                                     const McdMeResult* const* results, const int32_t* ref_deltas, uint32_t n_refs,
                                     const McdDegrainCfg* dcfg, McdOverlapCache* ov_cache, McdPlane* dst_planes);

static inline int32_t mcd_simd_clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline float mcd_merge_getf(const McdPlane* p, uint32_t x, uint32_t y) {
    return p->highbd ? (float)((const uint16_t*)p->data)[(size_t)y * p->stride + x]
                     : (float)((const uint8_t*)p->data)[(size_t)y * p->stride + x];
}

static inline void mcd_merge_thresholds(uint32_t bitdepth, bool full_range, float* lower_out, float* span_out) {
    if (full_range) {
        const uint32_t pmax = (1u << bitdepth) - 1u;
        *lower_out          = 0.0f;
        *span_out           = (float)((59u * pmax + 109u) / 219u);
    } else {
        *lower_out = (float)(16u << (bitdepth - 8u));
        *span_out  = (float)(59u << (bitdepth - 8u));
    }
}

static inline float mcd_merge_mask_f(const McdPlane* yl, uint32_t x, uint32_t y, float lower, float span) {
    const float yv = mcd_merge_getf(yl, x, y);
    const float m  = (yv - lower) / span;
    return m < 0.0f ? 0.0f : (m > 1.0f ? 1.0f : m);
}

static inline float mcd_merge_mask_h3(const McdPlane* yl, uint32_t cx, uint32_t ly, uint32_t x_ss, float lower,
                                      float span) {
    const uint32_t wm1 = yl->w - 1u;
    if (x_ss == 0u) {
        const uint32_t x = cx < wm1 ? cx : wm1;
        return mcd_merge_mask_f(yl, x, ly, lower, span);
    }
    const uint32_t two = 2u * cx;
    const uint32_t xl  = (two > 0u) ? ((two - 1u < wm1) ? (two - 1u) : wm1) : 0u;
    const uint32_t xc  = two < wm1 ? two : wm1;
    const uint32_t xr  = (two + 1u < wm1) ? (two + 1u) : wm1;
    const float    ml  = mcd_merge_mask_f(yl, xl, ly, lower, span);
    const float    mc  = mcd_merge_mask_f(yl, xc, ly, lower, span);
    const float    mr  = mcd_merge_mask_f(yl, xr, ly, lower, span);
    return (0.25f * ml + 0.5f * mc) + 0.25f * mr;
}

static inline float mcd_merge_chroma_f(const McdPlane* yl, uint32_t cx, uint32_t cy, uint32_t x_ss, uint32_t y_ss,
                                       float lower, float span, uint32_t chroma_loc) {
    const uint32_t hm1 = yl->h - 1u;
    if (y_ss == 0u) {
        const uint32_t ly = cy < hm1 ? cy : hm1;
        return mcd_merge_mask_h3(yl, cx, ly, x_ss, lower, span);
    }
    const uint32_t twoy = 2u * cy;
    if (chroma_loc == 2u) {
        const uint32_t yt = (twoy > 0u) ? ((twoy - 1u < hm1) ? (twoy - 1u) : hm1) : 0u;
        const uint32_t yc = twoy < hm1 ? twoy : hm1;
        const uint32_t yb = (twoy + 1u < hm1) ? (twoy + 1u) : hm1;
        const float    mt = mcd_merge_mask_h3(yl, cx, yt, x_ss, lower, span);
        const float    mc = mcd_merge_mask_h3(yl, cx, yc, x_ss, lower, span);
        const float    mb = mcd_merge_mask_h3(yl, cx, yb, x_ss, lower, span);
        return (0.25f * mt + 0.5f * mc) + 0.25f * mb;
    }
    const uint32_t y0 = twoy < hm1 ? twoy : hm1;
    const uint32_t y1 = (twoy + 1u < hm1) ? (twoy + 1u) : hm1;
    const float    m0 = mcd_merge_mask_h3(yl, cx, y0, x_ss, lower, span);
    const float    m1 = mcd_merge_mask_h3(yl, cx, y1, x_ss, lower, span);
    return 0.5f * (m0 + m1);
}

static inline float mcd_merge_mask(const McdPlane* yl, uint32_t x, uint32_t y, float kK) {
    const float y8 = mcd_merge_getf(yl, x, y) * kK;
    const float m  = (y8 - 16.0f) / 59.0f;
    return m < 0.0f ? 0.0f : (m > 1.0f ? 1.0f : m);
}

static inline float mcd_merge_box(const McdPlane* yl, uint32_t cx, uint32_t cy, uint32_t x_ss, uint32_t y_ss,
                                  float kK) {
    const uint32_t span_x = 1u << x_ss;
    const uint32_t span_y = 1u << y_ss;
    float          sum    = 0.0f;
    for (uint32_t dy = 0; dy < span_y; dy++) {
        uint32_t yy = cy * span_y + dy;
        if (yy >= yl->h) {
            yy = yl->h - 1;
        }
        for (uint32_t dx = 0; dx < span_x; dx++) {
            uint32_t xx = cx * span_x + dx;
            if (xx >= yl->w) {
                xx = yl->w - 1;
            }
            sum += mcd_merge_mask(yl, xx, yy, kK);
        }
    }
    return sum / (float)(span_x * span_y);
}

static inline void mcd_merge_pix(const McdPlane* s, const McdPlane* f, McdPlane* o, uint32_t x, uint32_t y, float m,
                                 uint32_t pmax) {
    const float sv = mcd_merge_getf(s, x, y);
    const float fv = mcd_merge_getf(f, x, y);
    const float v  = sv + m * (fv - sv);
    uint32_t    iv = (v <= 0.0f) ? 0 : (uint32_t)(v + 0.5f);
    if (iv > pmax) {
        iv = pmax;
    }
    if (o->highbd) {
        ((uint16_t*)o->data)[(size_t)y * o->stride + x] = (uint16_t)iv;
    } else {
        ((uint8_t*)o->data)[(size_t)y * o->stride + x] = (uint8_t)iv;
    }
}

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_H_
