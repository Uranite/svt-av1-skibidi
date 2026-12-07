/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 *
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"
#include "svt_threads.h"

#define MCD_MAX_REFS (2u * MCD_MAX_TR)
#define MCD_OV_CACHE_SLOTS 8

typedef struct McdOverlapEntry {
    uint32_t nx;
    uint32_t ny;
    uint32_t ox;
    uint32_t oy;
    int16_t* wins;
} McdOverlapEntry;

struct McdOverlapCache {
    EbHandle        mutex;
    McdOverlapEntry entries[MCD_OV_CACHE_SLOTS];
    uint32_t        count;
};

static inline int32_t mcd_floor_shr(int32_t v, uint32_t s) {
    if (s == 0u) {
        return v;
    }
    const int32_t m = (int32_t)(1u << s) - 1;
    return (v >= 0) ? (v >> s) : -((m - v) >> s);
}

static inline int32_t mcd_round_even(double v) {
    const double f = floor(v);
    const double d = v - f;
    int64_t      i = (int64_t)f;
    if (d > 0.5 || (d == 0.5 && (i & 1) != 0)) {
        ++i;
    }
    return (int32_t)i;
}

static inline uint32_t mcd_minu(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static inline int64_t mcd_interp_thsad(int64_t thsad, int64_t thsad2, int32_t d, int32_t tr) {
    if (d <= 1 || tr <= 1 || thsad == thsad2) {
        return thsad;
    }
    if (d > tr) {
        d = tr;
    }
    const double x    = (double)(d - 1) * MCD_PI / (double)(tr - 1);
    const double lerp = (1.0 - cos(x)) * 0.5;
    return (int64_t)floor((double)thsad + lerp * (double)(thsad2 - thsad) + 0.5);
}

static inline uint16_t mcd_mvu_degrain_weight(int64_t thsad, int64_t block_sad) {
    if (thsad <= 0 || block_sad < 0 || block_sad >= thsad) {
        return 0u;
    }
    const double r = (double)block_sad / (double)thsad;
    return (uint16_t)(256.0 * (1.0 - r * r) / (1.0 + r * r));
}

static bool mcd_mvu_is_scene_change(const McdMeResult* g, int32_t thscd1, float thscd2, double thscd_scale) {
    const size_t n_blks = (size_t)g->n_blks_x * g->n_blks_y;
    if (n_blks == 0u) {
        return false;
    }
    const int64_t th1     = (int64_t)((double)thscd1 * thscd_scale + 0.5);
    const float   th2     = (float)((double)thscd2 * (double)n_blks / 100.0);
    size_t        changed = 0u;
    for (size_t i = 0; i < n_blks; ++i) {
        int64_t bsad = g->vecs[i].sad;
        if (bsad == 0 && g->vecs[i].sad_norm > 0) {
            bsad = (int64_t)((double)g->vecs[i].sad_norm * thscd_scale + 0.5);
        }
        if (bsad > th1) {
            ++changed;
        }
    }
    return (float)changed > th2;
}

static inline void mcd_mvu_normalise_weights(uint16_t* wsrc_out, uint16_t* wrefs, uint32_t n_refs) {
    int32_t wsrc = 256;
    int32_t wsum = 256 + 1;
    for (uint32_t r = 0; r < n_refs; ++r) {
        wsum += (int32_t)wrefs[r];
    }
    const double scale = 256.0 / (double)wsum;
    for (uint32_t r = 0; r < n_refs; ++r) {
        const int32_t w = (int32_t)((double)wrefs[r] * scale);
        wrefs[r]        = (uint16_t)w;
        wsrc -= w;
    }
    *wsrc_out = (uint16_t)(wsrc < 0 ? 0 : wsrc);
}

static int16_t* mcd_build_overlap_windows(uint32_t nx, uint32_t ny, uint32_t ox, uint32_t oy) {
    const size_t size = (size_t)nx * ny;
    int16_t*     wins = (int16_t*)malloc(size * 9u * sizeof(int16_t));
    float*       wx   = (float*)malloc((size_t)nx * 3u * sizeof(float));
    float*       wy   = (float*)malloc((size_t)ny * 3u * sizeof(float));
    if (!wins || !wx || !wy) {
        free(wins);
        free(wx);
        free(wy);
        return NULL;
    }

    float* wx_mid   = wx;
    float* wx_first = wx + nx;
    float* wx_last  = wx + 2u * nx;
    for (uint32_t i = 0; i < ox; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)ox + 0.5f) / (float)(ox * 2u));
        wx_mid[i]     = c * c;
        wx_first[i]   = 1.0f;
        wx_last[i]    = wx_mid[i];
    }
    for (uint32_t i = ox; i < nx - ox; ++i) {
        wx_mid[i]   = 1.0f;
        wx_first[i] = 1.0f;
        wx_last[i]  = 1.0f;
    }
    for (uint32_t i = nx - ox; i < nx; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)nx + (float)ox + 0.5f) / (float)(ox * 2u));
        wx_mid[i]     = c * c;
        wx_first[i]   = wx_mid[i];
        wx_last[i]    = 1.0f;
    }

    float* wy_mid   = wy;
    float* wy_first = wy + ny;
    float* wy_last  = wy + 2u * ny;
    for (uint32_t i = 0; i < oy; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)oy + 0.5f) / (float)(oy * 2u));
        wy_mid[i]     = c * c;
        wy_first[i]   = 1.0f;
        wy_last[i]    = wy_mid[i];
    }
    for (uint32_t i = oy; i < ny - oy; ++i) {
        wy_mid[i]   = 1.0f;
        wy_first[i] = 1.0f;
        wy_last[i]  = 1.0f;
    }
    for (uint32_t i = ny - oy; i < ny; ++i) {
        const float c = cosf((float)MCD_PI * ((float)i - (float)ny + (float)oy + 0.5f) / (float)(oy * 2u));
        wy_mid[i]     = c * c;
        wy_first[i]   = wy_mid[i];
        wy_last[i]    = 1.0f;
    }

    int16_t* w[9];
    for (int k = 0; k < 9; ++k) {
        w[k] = wins + (size_t)k * size;
    }
    for (uint32_t j = 0; j < ny; ++j) {
        for (uint32_t i = 0; i < nx; ++i) {
            const size_t idx = (size_t)j * nx + i;
            w[0][idx]        = (int16_t)(int)(wy_first[j] * wx_first[i] * 2048.0f + 0.5f);
            w[1][idx]        = (int16_t)(int)(wy_first[j] * wx_mid[i] * 2048.0f + 0.5f);
            w[2][idx]        = (int16_t)(int)(wy_first[j] * wx_last[i] * 2048.0f + 0.5f);
            w[3][idx]        = (int16_t)(int)(wy_mid[j] * wx_first[i] * 2048.0f + 0.5f);
            w[4][idx]        = (int16_t)(int)(wy_mid[j] * wx_mid[i] * 2048.0f + 0.5f);
            w[5][idx]        = (int16_t)(int)(wy_mid[j] * wx_last[i] * 2048.0f + 0.5f);
            w[6][idx]        = (int16_t)(int)(wy_last[j] * wx_first[i] * 2048.0f + 0.5f);
            w[7][idx]        = (int16_t)(int)(wy_last[j] * wx_mid[i] * 2048.0f + 0.5f);
            w[8][idx]        = (int16_t)(int)(wy_last[j] * wx_last[i] * 2048.0f + 0.5f);
        }
    }

    free(wx);
    free(wy);
    return wins;
}

int svt_mcd_overlap_cache_create(McdOverlapCache** out) {
    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out               = NULL;
    McdOverlapCache* c = (McdOverlapCache*)calloc(1, sizeof(*c));
    if (!c) {
        return MCD_ERR_NOMEM;
    }
    c->mutex = svt_create_mutex();
    if (!c->mutex) {
        free(c);
        return MCD_ERR_NOMEM;
    }
    *out = c;
    return MCD_SUCCESS;
}

void svt_mcd_overlap_cache_destroy(McdOverlapCache** c) {
    if (!c || !*c) {
        return;
    }
    for (uint32_t i = 0; i < (*c)->count; ++i) {
        free((*c)->entries[i].wins);
    }
    if ((*c)->mutex) {
        svt_destroy_mutex((*c)->mutex);
    }
    free(*c);
    *c = NULL;
}

static const int16_t* mcd_overlap_cache_get(McdOverlapCache* c, uint32_t nx, uint32_t ny, uint32_t ox, uint32_t oy,
                                            int16_t** own_out) {
    *own_out = NULL;
    if (c) {
        svt_block_on_mutex(c->mutex);
        for (uint32_t i = 0; i < c->count; ++i) {
            const McdOverlapEntry* e = &c->entries[i];
            if (e->nx == nx && e->ny == ny && e->ox == ox && e->oy == oy) {
                const int16_t* w = e->wins;
                svt_release_mutex(c->mutex);
                return w;
            }
        }
        svt_release_mutex(c->mutex);
    }

    int16_t* built = mcd_build_overlap_windows(nx, ny, ox, oy);
    if (!built) {
        return NULL;
    }
    if (c) {
        svt_block_on_mutex(c->mutex);
        for (uint32_t i = 0; i < c->count; ++i) {
            const McdOverlapEntry* e = &c->entries[i];
            if (e->nx == nx && e->ny == ny && e->ox == ox && e->oy == oy) {
                const int16_t* w = e->wins;
                svt_release_mutex(c->mutex);
                free(built);
                return w;
            }
        }
        if (c->count < MCD_OV_CACHE_SLOTS) {
            McdOverlapEntry* e = &c->entries[c->count++];
            e->nx              = nx;
            e->ny              = ny;
            e->ox              = ox;
            e->oy              = oy;
            e->wins            = built;
            svt_release_mutex(c->mutex);
            return built;
        }
        svt_release_mutex(c->mutex);
    }
    *own_out = built;
    return built;
}

static void mcd_copy_plane(const McdPlane* sp, McdPlane* dp) {
    if (sp->data == dp->data && sp->stride == dp->stride) {
        return;
    }
    const size_t   esz = sp->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    const uint8_t* s   = (const uint8_t*)sp->data;
    uint8_t*       d   = (uint8_t*)dp->data;
    for (uint32_t y = 0; y < sp->h; ++y) {
        memcpy(d + (size_t)y * dp->stride * esz, s + (size_t)y * sp->stride * esz, (size_t)sp->w * esz);
    }
}

static void mcd_limit_copy_u8(uint8_t* dst, int32_t dst_stride, const uint8_t* tmp, int32_t tmp_stride,
                              const uint8_t* src, int32_t src_stride, uint32_t bw, uint32_t bh, uint32_t pmax,
                              int32_t lim) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* trow = tmp + (ptrdiff_t)y * tmp_stride;
        if (lim < 0) {
            memcpy(drow, trow, bw);
        } else {
            const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
            for (uint32_t x = 0; x < bw; ++x) {
                int32_t       v  = (int32_t)trow[x];
                const int32_t s  = (int32_t)srow[x];
                const int32_t lo = (s > lim) ? (s - lim) : 0;
                const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
                if (v < lo) v = lo;
                else if (v > hi) v = hi;
                drow[x] = (uint8_t)v;
            }
        }
    }
}

static void mcd_limit_copy_u16(uint16_t* dst, int32_t dst_stride, const uint16_t* tmp, int32_t tmp_stride,
                               const uint16_t* src, int32_t src_stride, uint32_t bw, uint32_t bh, uint32_t pmax,
                               int32_t lim) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* trow = tmp + (ptrdiff_t)y * tmp_stride;
        if (lim < 0) {
            memcpy(drow, trow, (size_t)bw * sizeof(uint16_t));
        } else {
            const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
            for (uint32_t x = 0; x < bw; ++x) {
                int32_t       v  = (int32_t)trow[x];
                const int32_t s  = (int32_t)srow[x];
                const int32_t lo = (s > lim) ? (s - lim) : 0;
                const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
                if (v < lo) v = lo;
                else if (v > hi) v = hi;
                drow[x] = (uint16_t)v;
            }
        }
    }
}

int svt_mcd_degrain_frame_cfg_cached(const McdFrame* center, const McdFrame* const* refs,
                                     const McdMeResult* const* results, const int32_t* ref_deltas, uint32_t n_refs,
                                     const McdDegrainCfg* dcfg, McdOverlapCache* ov_cache, McdPlane* dst_planes) {
    uint32_t       blk_w = 0, blk_h = 0, ov_x = 0, ov_y = 0, nbx = 0, nby = 0;
    uint16_t*      weights[MCD_MAX_PLANES]      = {NULL, NULL, NULL};
    int16_t*       over_win_own[MCD_MAX_PLANES] = {NULL, NULL, NULL};
    const int16_t* over_win[MCD_MAX_PLANES]     = {NULL, NULL, NULL};
    void*          tmp_blk                      = NULL;
    void*          strip                        = NULL;
    int            ret                          = MCD_SUCCESS;

    if (!center || !dcfg || !dst_planes || n_refs > MCD_MAX_REFS) {
        return MCD_ERR_PARAM;
    }
    if (n_refs != 0u && (!refs || !results)) {
        return MCD_ERR_PARAM;
    }

    const uint32_t n_planes = center->num_planes;
    if (n_planes != 1u && n_planes != 3u) {
        return MCD_ERR_PARAM;
    }
    const uint32_t bd = center->bitdepth;
    if (bd != 8u && bd != 10u && bd != 12u) {
        return MCD_ERR_PARAM;
    }
    if (center->x_ss > 1u || center->y_ss > 1u) {
        return MCD_ERR_PARAM;
    }
    const uint32_t pmax       = (1u << bd) - 1u;
    const bool     highbd     = (bd > 8u);
    const uint8_t  plane_mask = dcfg->plane_mask ? dcfg->plane_mask : 0x7u;

    for (uint32_t p = 0; p < n_planes; ++p) {
        const McdPlane* sp = &center->planes[p];
        const McdPlane* dp = &dst_planes[p];
        if (!sp->w || !sp->h || sp->stride < sp->w || !sp->data) {
            return MCD_ERR_PARAM;
        }
        if (dp->w != sp->w || dp->h != sp->h || dp->stride < dp->w || !dp->data) {
            return MCD_ERR_PARAM;
        }
        if (sp->highbd != highbd || dp->highbd != highbd) {
            return MCD_ERR_PARAM;
        }
    }

    if (n_refs == 0u) {
        for (uint32_t p = 0; p < n_planes; ++p) {
            mcd_copy_plane(&center->planes[p], &dst_planes[p]);
        }
        return MCD_SUCCESS;
    }

    for (uint32_t i = 0; i < n_refs; ++i) {
        const McdFrame*    r = refs[i];
        const McdMeResult* g = results[i];
        if (!r || !g || !r->pel_valid || !r->pel || !g->vecs) {
            return MCD_ERR_PARAM;
        }
        if (r->num_planes != n_planes || r->bitdepth != bd || r->x_ss != center->x_ss || r->y_ss != center->y_ss) {
            return MCD_ERR_PARAM;
        }
        for (uint32_t p = 0; p < n_planes; ++p) {
            const McdPlane* sp = &center->planes[p];
            const McdPlane* rp = &r->planes[p];
            if (rp->w != sp->w || rp->h != sp->h || rp->stride < rp->w || !rp->data || rp->highbd != highbd) {
                return MCD_ERR_PARAM;
            }
        }
        const uint32_t g_ov_y = g->overlap_v;
        if (i == 0u) {
            blk_w = g->blk_w;
            blk_h = g->blk_h;
            ov_x  = g->overlap;
            ov_y  = g_ov_y;
            nbx   = g->n_blks_x;
            nby   = g->n_blks_y;
            if (!blk_w || !blk_h || !nbx || !nby || ov_x >= blk_w || ov_y >= blk_h) {
                return MCD_ERR_PARAM;
            }
            if (n_planes == 3u &&
                ((ov_x & ((1u << center->x_ss) - 1u)) != 0 || (ov_y & ((1u << center->y_ss) - 1u)) != 0)) {
                return MCD_ERR_PARAM;
            }
            const uint32_t step_w = blk_w - ov_x;
            const uint32_t step_h = blk_h - ov_y;
            if ((uint64_t)(nbx - 1u) * step_w + blk_w < center->planes[0].w ||
                (uint64_t)(nby - 1u) * step_h + blk_h < center->planes[0].h) {
                return MCD_ERR_PARAM;
            }
        } else {
            if (g->blk_w != blk_w || g->blk_h != blk_h || g->overlap != ov_x || g_ov_y != ov_y || g->n_blks_x != nbx ||
                g->n_blks_y != nby || g->chroma != results[0]->chroma) {
                return MCD_ERR_PARAM;
            }
        }
    }

    const bool    chroma_sad = results[0]->chroma && (n_planes == 3u);
    const double  thscd_scale =
        ((double)blk_w * (double)blk_h / 64.0) *
        (chroma_sad ? (1.0 + 2.0 / (double)((1u << center->x_ss) * (1u << center->y_ss))) : 1.0) *
        ((double)pmax / 255.0);

    int64_t thsad_r[MCD_MAX_REFS][3];
    for (uint32_t p = 0; p < 3u; ++p) {
        const int64_t t1 = (int64_t)((double)dcfg->thsad[p] * thscd_scale + 0.5);
        const int64_t t2 = (int64_t)((double)(dcfg->has_thsad2 ? dcfg->thsad2[p] : dcfg->thsad[p]) * thscd_scale + 0.5);
        for (uint32_t r = 0; r < n_refs; ++r) {
            const int32_t d = ref_deltas ? (ref_deltas[r] < 0 ? -ref_deltas[r] : ref_deltas[r]) : (int32_t)(r / 2u + 1u);
            thsad_r[r][p]   = mcd_interp_thsad(t1, t2, d, (int32_t)dcfg->tr);
        }
    }

    bool ref_sc[MCD_MAX_REFS];
    for (uint32_t r = 0; r < n_refs; ++r) {
        ref_sc[r] = mcd_mvu_is_scene_change(results[r], dcfg->thscd1, dcfg->thscd2, thscd_scale);
    }

    uint32_t       weight_set[3] = {0, 0, 0};
    const uint32_t n_weights     = n_refs + 1u;
    const size_t   n_blks        = (size_t)nbx * nby;
    for (uint32_t p = 0; p < n_planes; ++p) {
        if (!(plane_mask & (1u << p))) {
            continue;
        }
        weight_set[p] = p;
        for (uint32_t q = 0; q < p; ++q) {
            if (!(plane_mask & (1u << q))) {
                continue;
            }
            bool same = true;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (thsad_r[r][q] != thsad_r[r][p]) {
                    same = false;
                    break;
                }
            }
            if (same) {
                weight_set[p] = weight_set[q];
                break;
            }
        }
        if (weight_set[p] == p) {
            weights[p] = (uint16_t*)malloc(n_blks * n_weights * sizeof(uint16_t));
            if (!weights[p]) {
                ret = MCD_ERR_NOMEM;
                goto cleanup;
            }
            uint16_t* out = weights[p];
            for (size_t b = 0; b < n_blks; ++b, out += n_weights) {
                for (uint32_t r = 0; r < n_refs; ++r) {
                    const McdMeResult* g = results[r];
                    if (ref_sc[r]) {
                        out[1u + r] = 0u;
                    } else {
                        const McdVector* v    = &g->vecs[b];
                        int64_t          bsad = v->sad;
                        if (bsad == 0 && v->sad_norm > 0) {
                            bsad = (int64_t)((double)v->sad_norm * thscd_scale + 0.5);
                        }
                        out[1u + r] = mcd_mvu_degrain_weight(thsad_r[r][p], bsad);
                    }
                }
                mcd_mvu_normalise_weights(&out[0], out + 1u, n_refs);
            }
        }
    }

    const size_t esz = highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    tmp_blk          = malloc((size_t)blk_w * blk_h * esz);
    if (!tmp_blk) {
        ret = MCD_ERR_NOMEM;
        goto cleanup;
    }

    const uint32_t max_strip_w = ((center->planes[0].w + blk_w + 15u) & ~15u);
    const size_t   acc_esz     = highbd ? sizeof(uint32_t) : sizeof(uint16_t);
    if (ov_x > 0u || ov_y > 0u) {
        strip = malloc((size_t)max_strip_w * blk_h * acc_esz);
        if (!strip) {
            ret = MCD_ERR_NOMEM;
            goto cleanup;
        }
    }

    uint32_t ref_pel_val[MCD_MAX_REFS];
    uint32_t ref_lpel[MCD_MAX_REFS];
    uint32_t ref_vpel[MCD_MAX_REFS];
    for (uint32_t r = 0; r < n_refs; ++r) {
        const McdPelSet* ps = (const McdPelSet*)refs[r]->pel;
        ref_pel_val[r]      = svt_mcd_pelset_pel(ps);
        ref_lpel[r]         = (ref_pel_val[r] == 1u) ? 0u : ((ref_pel_val[r] == 2u) ? 1u : 2u);
        ref_vpel[r] =
            (results[r]->pel == 1u || results[r]->pel == 2u || results[r]->pel == 4u) ? results[r]->pel : ref_pel_val[r];
    }

    for (uint32_t p = 0; p < n_planes; ++p) {
        const McdPlane* sp = &center->planes[p];
        McdPlane*       dp = &dst_planes[p];

        if (!(plane_mask & (1u << p))) {
            mcd_copy_plane(sp, dp);
            continue;
        }

        uint32_t ref_hpad[MCD_MAX_REFS];
        uint32_t ref_vpad[MCD_MAX_REFS];
        for (uint32_t r = 0; r < n_refs; ++r) {
            const McdPelSet* ps = (const McdPelSet*)refs[r]->pel;
            ref_hpad[r]         = svt_mcd_pelset_plane_hpad(ps, p);
            ref_vpad[r]         = svt_mcd_pelset_plane_vpad(ps, p);
        }

        const uint32_t ssx      = p ? center->x_ss : 0u;
        const uint32_t ssy      = p ? center->y_ss : 0u;
        const uint32_t bw_p     = (blk_w >> ssx) > 0u ? (blk_w >> ssx) : 1u;
        const uint32_t bh_p     = (blk_h >> ssy) > 0u ? (blk_h >> ssy) : 1u;
        const uint32_t ox_p     = (nbx > 1u) ? (ov_x >> ssx) : 0u;
        const uint32_t oy_p     = (nby > 1u) ? (ov_y >> ssy) : 0u;
        const uint32_t step_x_p = bw_p - ox_p;
        const uint32_t step_y_p = bh_p - oy_p;
        const uint32_t step_x_l = blk_w - ov_x;
        const uint32_t step_y_l = blk_h - ov_y;

        int32_t lim_p = -1;
        if (dcfg->has_limit[p]) {
            const double scale = dcfg->full_range ? ((double)pmax / 255.0) : (double)(1u << (bd - 8u));
            lim_p              = mcd_round_even((double)dcfg->limit[p] * scale);
            if (lim_p < 0) {
                lim_p = 0;
            } else if (lim_p >= (int32_t)pmax) {
                lim_p = -1;
            }
        }

        const uint16_t* wtable = weights[weight_set[p]];

        if (ox_p == 0u && oy_p == 0u) {
            for (uint32_t by = 0; by < nby; ++by) {
                const uint32_t y0_p = by * step_y_p;
                if (y0_p >= sp->h) {
                    break;
                }
                const uint32_t y0_l    = by * step_y_l;
                const uint32_t valid_h = mcd_minu(bh_p, sp->h - y0_p);

                for (uint32_t bx = 0; bx < nbx; ++bx) {
                    const uint32_t x0_p = bx * step_x_p;
                    if (x0_p >= sp->w) {
                        break;
                    }
                    const uint32_t  x0_l    = bx * step_x_l;
                    const uint32_t  valid_w = mcd_minu(bw_p, sp->w - x0_p);
                    const size_t    bidx    = (size_t)by * nbx + bx;
                    const uint16_t* w       = wtable + bidx * n_weights;

                    const void* ref_ptrs[MCD_MAX_REFS];
                    int32_t     ref_strides[MCD_MAX_REFS];
                    for (uint32_t r = 0; r < n_refs; ++r) {
                        if (!w[1u + r]) {
                            ref_ptrs[r]    = NULL;
                            ref_strides[r] = 0;
                            continue;
                        }
                        const McdVector* v  = &results[r]->vecs[bidx];
                        const int32_t    vx = (ref_vpel[r] == ref_pel_val[r])
                               ? v->x
                               : (v->x * (int32_t)ref_pel_val[r]) / (int32_t)ref_vpel[r];
                        const int32_t    vy = (ref_vpel[r] == ref_pel_val[r])
                               ? v->y
                               : (v->y * (int32_t)ref_pel_val[r]) / (int32_t)ref_vpel[r];
                        const int32_t    fx = mcd_floor_shr(((int32_t)x0_l << ref_lpel[r]) + vx, ssx);
                        const int32_t    fy = mcd_floor_shr(((int32_t)y0_l << ref_lpel[r]) + vy, ssy);
                        svt_mcd_pelset_locate_hv((const McdPelSet*)refs[r]->pel,
                                                 p,
                                                 fx,
                                                 fy,
                                                 valid_w,
                                                 valid_h,
                                                 ref_hpad[r],
                                                 ref_vpad[r],
                                                 &ref_ptrs[r],
                                                 &ref_strides[r]);
                    }

                    if (!highbd) {
                        const uint8_t* sptr = (const uint8_t*)sp->data + (size_t)y0_p * sp->stride + x0_p;
                        uint8_t*       dptr = (uint8_t*)dp->data + (size_t)y0_p * dp->stride + x0_p;
                        if (lim_p < 0) {
                            svt_mcd_simd_degrain_blk_u8(dptr,
                                                        (int32_t)dp->stride,
                                                        sptr,
                                                        (int32_t)sp->stride,
                                                        (const uint8_t* const*)ref_ptrs,
                                                        ref_strides,
                                                        n_refs,
                                                        w[0],
                                                        w + 1u,
                                                        valid_w,
                                                        valid_h);
                        } else {
                            svt_mcd_simd_degrain_blk_u8((uint8_t*)tmp_blk,
                                                        (int32_t)bw_p,
                                                        sptr,
                                                        (int32_t)sp->stride,
                                                        (const uint8_t* const*)ref_ptrs,
                                                        ref_strides,
                                                        n_refs,
                                                        w[0],
                                                        w + 1u,
                                                        valid_w,
                                                        valid_h);
                            mcd_limit_copy_u8(dptr,
                                              (int32_t)dp->stride,
                                              (const uint8_t*)tmp_blk,
                                              (int32_t)bw_p,
                                              sptr,
                                              (int32_t)sp->stride,
                                              valid_w,
                                              valid_h,
                                              pmax,
                                              lim_p);
                        }
                    } else {
                        const uint16_t* sptr = (const uint16_t*)sp->data + (size_t)y0_p * sp->stride + x0_p;
                        uint16_t*       dptr = (uint16_t*)dp->data + (size_t)y0_p * dp->stride + x0_p;
                        if (lim_p < 0) {
                            svt_mcd_simd_degrain_blk_u16(dptr,
                                                         (int32_t)dp->stride,
                                                         sptr,
                                                         (int32_t)sp->stride,
                                                         (const uint16_t* const*)ref_ptrs,
                                                         ref_strides,
                                                         n_refs,
                                                         w[0],
                                                         w + 1u,
                                                         valid_w,
                                                         valid_h);
                        } else {
                            svt_mcd_simd_degrain_blk_u16((uint16_t*)tmp_blk,
                                                         (int32_t)bw_p,
                                                         sptr,
                                                         (int32_t)sp->stride,
                                                         (const uint16_t* const*)ref_ptrs,
                                                         ref_strides,
                                                         n_refs,
                                                         w[0],
                                                         w + 1u,
                                                         valid_w,
                                                         valid_h);
                            mcd_limit_copy_u16(dptr,
                                               (int32_t)dp->stride,
                                               (const uint16_t*)tmp_blk,
                                               (int32_t)bw_p,
                                               sptr,
                                               (int32_t)sp->stride,
                                               valid_w,
                                               valid_h,
                                               pmax,
                                               lim_p);
                        }
                    }
                }
            }
        } else {
            if (p == 2u && over_win[1]) {
                over_win[2] = over_win[1]; // u,v share windows
            } else {
                over_win[p] = mcd_overlap_cache_get(ov_cache, bw_p, bh_p, ox_p, oy_p, &over_win_own[p]);
                if (!over_win[p]) {
                    ret = MCD_ERR_NOMEM;
                    goto cleanup;
                }
            }

            const uint32_t strip_stride = ((sp->w + bw_p + 15u) & ~15u);
            const size_t   win_stride   = (size_t)bw_p * bh_p;
            memset(strip, 0, (size_t)strip_stride * bh_p * acc_esz);

            for (uint32_t by = 0; by < nby; ++by) {
                const uint32_t y0_p = by * step_y_p;
                if (y0_p >= sp->h) {
                    break;
                }
                const uint32_t y0_l    = by * step_y_l;
                const uint32_t valid_h = mcd_minu(bh_p, sp->h - y0_p);
                const uint32_t wby     = (by == 0u) ? 0u : ((by == nby - 1u) ? 6u : 3u);

                if (by > 0u) {
                    memset((uint8_t*)strip + (size_t)oy_p * strip_stride * acc_esz,
                           0,
                           (size_t)step_y_p * strip_stride * acc_esz);
                }

                for (uint32_t bx = 0; bx < nbx; ++bx) {
                    const uint32_t x0_p = bx * step_x_p;
                    if (x0_p >= sp->w) {
                        break;
                    }
                    const uint32_t  x0_l    = bx * step_x_l;
                    const uint32_t  valid_w = mcd_minu(bw_p, sp->w - x0_p);
                    const uint32_t  wbx     = (bx == 0u) ? 0u : ((bx == nbx - 1u) ? 2u : 1u);
                    const int16_t*  win_ptr = over_win[p] + (size_t)(wby + wbx) * win_stride;
                    const size_t    bidx    = (size_t)by * nbx + bx;
                    const uint16_t* w       = wtable + bidx * n_weights;

                    const void* ref_ptrs[MCD_MAX_REFS];
                    int32_t     ref_strides[MCD_MAX_REFS];
                    for (uint32_t r = 0; r < n_refs; ++r) {
                        if (!w[1u + r]) {
                            ref_ptrs[r]    = NULL;
                            ref_strides[r] = 0;
                            continue;
                        }
                        const McdVector* v  = &results[r]->vecs[bidx];
                        const int32_t    vx = (ref_vpel[r] == ref_pel_val[r])
                               ? v->x
                               : (v->x * (int32_t)ref_pel_val[r]) / (int32_t)ref_vpel[r];
                        const int32_t    vy = (ref_vpel[r] == ref_pel_val[r])
                               ? v->y
                               : (v->y * (int32_t)ref_pel_val[r]) / (int32_t)ref_vpel[r];
                        const int32_t    fx = mcd_floor_shr(((int32_t)x0_l << ref_lpel[r]) + vx, ssx);
                        const int32_t    fy = mcd_floor_shr(((int32_t)y0_l << ref_lpel[r]) + vy, ssy);
                        svt_mcd_pelset_locate_hv((const McdPelSet*)refs[r]->pel,
                                                 p,
                                                 fx,
                                                 fy,
                                                 valid_w,
                                                 valid_h,
                                                 ref_hpad[r],
                                                 ref_vpad[r],
                                                 &ref_ptrs[r],
                                                 &ref_strides[r]);
                    }

                    if (!highbd) {
                        const uint8_t* sptr = (const uint8_t*)sp->data + (size_t)y0_p * sp->stride + x0_p;
                        svt_mcd_simd_degrain_blk_u8((uint8_t*)tmp_blk,
                                                    (int32_t)bw_p,
                                                    sptr,
                                                    (int32_t)sp->stride,
                                                    (const uint8_t* const*)ref_ptrs,
                                                    ref_strides,
                                                    n_refs,
                                                    w[0],
                                                    w + 1u,
                                                    valid_w,
                                                    valid_h);
                        svt_mcd_simd_overlap_add_u8((uint16_t*)strip + x0_p,
                                                    (int32_t)strip_stride,
                                                    (const uint8_t*)tmp_blk,
                                                    (int32_t)bw_p,
                                                    win_ptr,
                                                    (int32_t)bw_p,
                                                    valid_w,
                                                    valid_h);
                    } else {
                        const uint16_t* sptr = (const uint16_t*)sp->data + (size_t)y0_p * sp->stride + x0_p;
                        svt_mcd_simd_degrain_blk_u16((uint16_t*)tmp_blk,
                                                     (int32_t)bw_p,
                                                     sptr,
                                                     (int32_t)sp->stride,
                                                     (const uint16_t* const*)ref_ptrs,
                                                     ref_strides,
                                                     n_refs,
                                                     w[0],
                                                     w + 1u,
                                                     valid_w,
                                                     valid_h);
                        svt_mcd_simd_overlap_add_u16((uint32_t*)strip + x0_p,
                                                     (int32_t)strip_stride,
                                                     (const uint16_t*)tmp_blk,
                                                     (int32_t)bw_p,
                                                     win_ptr,
                                                     (int32_t)bw_p,
                                                     valid_w,
                                                     valid_h);
                    }
                }

                const uint32_t rows_out = (by == nby - 1u) ? bh_p : step_y_p;
                const uint32_t out_h    = mcd_minu(rows_out, sp->h - y0_p);
                for (uint32_t ry = 0; ry < out_h; ++ry) {
                    const uint32_t y = y0_p + ry;
                    if (!highbd) {
                        svt_mcd_simd_to_pixels_u8((uint8_t*)dp->data + (size_t)y * dp->stride,
                                                  (const uint16_t*)strip + (size_t)ry * strip_stride,
                                                  (const uint8_t*)sp->data + (size_t)y * sp->stride,
                                                  sp->w,
                                                  pmax,
                                                  lim_p);
                    } else {
                        svt_mcd_simd_to_pixels_u16((uint16_t*)dp->data + (size_t)y * dp->stride,
                                                   (const uint32_t*)strip + (size_t)ry * strip_stride,
                                                   (const uint16_t*)sp->data + (size_t)y * sp->stride,
                                                   sp->w,
                                                   pmax,
                                                   lim_p);
                    }
                }

                if (by + 1u < nby && oy_p > 0u) {
                    memmove(strip,
                            (const uint8_t*)strip + (size_t)step_y_p * strip_stride * acc_esz,
                            (size_t)oy_p * strip_stride * acc_esz);
                }
            }
        }
    }

cleanup:
    for (uint32_t p = 0; p < MCD_MAX_PLANES; ++p) {
        free(weights[p]);
        free(over_win_own[p]);
    }
    free(tmp_blk);
    free(strip);
    return ret;
}

int svt_mcd_degrain_frame_cfg(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                              const int32_t* ref_deltas, uint32_t n_refs, const McdDegrainCfg* dcfg,
                              McdPlane* dst_planes) {
    return svt_mcd_degrain_frame_cfg_cached(center, refs, results, ref_deltas, n_refs, dcfg, NULL, dst_planes);
}

int svt_mcd_degrain_frame(const McdFrame* center, const McdFrame* const* refs, const McdMeResult* const* results,
                          uint32_t n_refs, const McdConfig* cfg, McdPlane* dst_planes) {
    if (!cfg) {
        return MCD_ERR_PARAM;
    }
    McdDegrainCfg dcfg;
    memset(&dcfg, 0, sizeof(dcfg));
    dcfg.tr         = (uint8_t)(cfg->tr ? cfg->tr : 1u);
    dcfg.plane_mask = 0x7u;
    for (int p = 0; p < 3; ++p) {
        dcfg.thsad[p]     = (int32_t)cfg->thsad;
        dcfg.thsad2[p]    = (int32_t)cfg->thsad;
        dcfg.limit[p]     = (float)cfg->limit;
        dcfg.has_limit[p] = (cfg->limit > 0u && cfg->limit <= 255u);
    }
    dcfg.thscd1 = (int32_t)cfg->thscd1;
    dcfg.thscd2 = (float)cfg->thscd2_pct;
    return svt_mcd_degrain_frame_cfg(center, refs, results, NULL, n_refs, &dcfg, dst_planes);
}


void svt_mcd_simd_degrain_blk_u8_c(uint8_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                   const uint8_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                   uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        uint8_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            uint16_t sum = (uint16_t)(128u + (uint16_t)srow[x] * wsrc);
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint8_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum                 = (uint16_t)(sum + (uint16_t)rptr[x] * wrefs[r]);
                }
            }
            drow[x] = (uint8_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_degrain_blk_u16_c(uint16_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                    const uint16_t* const* refs, const int32_t* ref_strides, uint32_t n_refs,
                                    uint16_t wsrc, const uint16_t* wrefs, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        uint16_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            uint32_t sum = 128u + (uint32_t)srow[x] * wsrc;
            for (uint32_t r = 0; r < n_refs; ++r) {
                if (wrefs[r]) {
                    const uint16_t* rptr = refs[r] + (ptrdiff_t)y * ref_strides[r];
                    sum += (uint32_t)rptr[x] * wrefs[r];
                }
            }
            drow[x] = (uint16_t)(sum >> 8);
        }
    }
}

void svt_mcd_simd_overlap_add_u8_c(uint16_t* dst, int32_t dst_stride, const uint8_t* src, int32_t src_stride,
                                   const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint16_t*      drow = dst + (ptrdiff_t)y * dst_stride;
        const uint8_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t* wrow = win + (ptrdiff_t)y * win_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            drow[x] = (uint16_t)(drow[x] + (uint16_t)(((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6));
        }
    }
}

void svt_mcd_simd_overlap_add_u16_c(uint32_t* dst, int32_t dst_stride, const uint16_t* src, int32_t src_stride,
                                    const int16_t* win, int32_t win_stride, uint32_t bw, uint32_t bh) {
    for (uint32_t y = 0; y < bh; ++y) {
        uint32_t*       drow = dst + (ptrdiff_t)y * dst_stride;
        const uint16_t* srow = src + (ptrdiff_t)y * src_stride;
        const int16_t*  wrow = win + (ptrdiff_t)y * win_stride;
        for (uint32_t x = 0; x < bw; ++x) {
            drow[x] += ((uint32_t)srow[x] * (uint32_t)(uint16_t)wrow[x]) >> 6;
        }
    }
}

void svt_mcd_simd_to_pixels_u8_c(uint8_t* dst, const uint16_t* acc, const uint8_t* src, uint32_t w, uint32_t pmax,
                                 int32_t lim) {
    for (uint32_t x = 0; x < w; ++x) {
        uint32_t v = ((uint32_t)acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) v = (uint32_t)lo;
            else if ((int32_t)v > hi) v = (uint32_t)hi;
        }
        dst[x] = (uint8_t)v;
    }
}

void svt_mcd_simd_to_pixels_u16_c(uint16_t* dst, const uint32_t* acc, const uint16_t* src, uint32_t w, uint32_t pmax,
                                  int32_t lim) {
    for (uint32_t x = 0; x < w; ++x) {
        uint32_t v = (acc[x] + 16u) >> 5;
        if (v > pmax) {
            v = pmax;
        }
        if (lim >= 0) {
            const int32_t s  = (int32_t)src[x];
            const int32_t lo = (s > lim) ? (s - lim) : 0;
            const int32_t hi = (s + lim < (int32_t)pmax) ? (s + lim) : (int32_t)pmax;
            if ((int32_t)v < lo) v = (uint32_t)lo;
            else if ((int32_t)v > hi) v = (uint32_t)hi;
        }
        dst[x] = (uint16_t)v;
    }
}
