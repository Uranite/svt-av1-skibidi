/*
 * Copyright (c) 2006, A.G.Balakhnin aka Fizick (MVTools)
 * Copyright (c) 2024-2026, Fredrik Mellbin (MVUtensils)
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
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

#include <stdlib.h>
#include <string.h>

#include "mc_denoise.h"
#include "mc_denoise_simd.h"
#include "common_dsp_rtcd.h"

#define MCD_PYR_MAX_LEVELS 12
#define MCD_STRIDE_ALIGN 16
#define MCD_PYR_MIN_DIM 8

static inline int32_t mcd_clampi(int32_t v, int32_t lo, int32_t hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

static inline uint32_t mcd_minu(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

static uint32_t mcd_align_stride(uint32_t samples) {
    return (samples + (MCD_STRIDE_ALIGN - 1u)) & ~(uint32_t)(MCD_STRIDE_ALIGN - 1u);
}

static size_t mcd_plane_bytes(uint32_t stride, uint32_t rows, bool highbd) {
    return (size_t)stride * rows * (highbd ? 2u : 1u);
}

static void mcd_pad_fill_u8(uint8_t* data, uint32_t stride, uint32_t w, uint32_t h, uint32_t hpad, uint32_t vpad) {
    const uint32_t full = w + 2u * hpad;
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t*      row   = data + (size_t)(vpad + y) * stride;
        const uint8_t left  = row[hpad];
        const uint8_t right = row[hpad + w - 1u];
        if (hpad) {
            memset(row, left, hpad);
            memset(row + hpad + w, right, hpad);
        }
    }
    const uint8_t* first = data + (size_t)vpad * stride;
    const uint8_t* last  = data + (size_t)(vpad + h - 1u) * stride;
    for (uint32_t y = 0; y < vpad; ++y) {
        memcpy(data + (size_t)y * stride, first, full);
        memcpy(data + (size_t)(vpad + h + y) * stride, last, full);
    }
}

static void mcd_pad_fill_u16(uint16_t* data, uint32_t stride, uint32_t w, uint32_t h, uint32_t hpad, uint32_t vpad) {
    const uint32_t full = w + 2u * hpad;
    for (uint32_t y = 0; y < h; ++y) {
        uint16_t*      row   = data + (size_t)(vpad + y) * stride;
        const uint16_t left  = row[hpad];
        const uint16_t right = row[hpad + w - 1u];
        for (uint32_t x = 0; x < hpad; ++x) {
            row[x]            = left;
            row[hpad + w + x] = right;
        }
    }
    const uint16_t* first = data + (size_t)vpad * stride;
    const uint16_t* last  = data + (size_t)(vpad + h - 1u) * stride;
    for (uint32_t y = 0; y < vpad; ++y) {
        memcpy(data + (size_t)y * stride, first, full * sizeof(uint16_t));
        memcpy(data + (size_t)(vpad + h + y) * stride, last, full * sizeof(uint16_t));
    }
}

static void mcd_plane_copy_in_u8(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint8_t* dst,
                                 uint32_t dstride, uint32_t hpad, uint32_t vpad) {
    for (uint32_t y = 0; y < h; ++y) {
        memcpy(dst + (size_t)(vpad + y) * dstride + hpad, src + (size_t)y * sstride, w);
    }
}

static void mcd_plane_copy_in_u16(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint16_t* dst,
                                  uint32_t dstride, uint32_t hpad, uint32_t vpad) {
    for (uint32_t y = 0; y < h; ++y) {
        memcpy(dst + (size_t)(vpad + y) * dstride + hpad, src + (size_t)y * sstride, w * sizeof(uint16_t));
    }
}

// rfilter 0=simple 1=bilinear 2=cubic (>=3 aliases cubic), per SuperPyramid.cpp

void svt_mcd_simd_reduce_row_u8_c(const uint8_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                  uint32_t w2, uint32_t h2, int32_t rfilter, uint8_t* dst, uint8_t* tmp) {
    const uint32_t y0 = mcd_minu(2u * y, src_h - 1u);
    const uint32_t y1 = mcd_minu(2u * y + 1u, src_h - 1u);
    const uint8_t* r0 = src + (size_t)y0 * sstride;
    const uint8_t* r1 = src + (size_t)y1 * sstride;

    if (rfilter == 0) {
        // RFilterParam::Simple: 2x2 box avg
        for (uint32_t x = 0; x < w2; ++x) {
            const uint32_t x0 = mcd_minu(2u * x, src_w - 1u);
            const uint32_t x1 = mcd_minu(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint8_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        // RFilterParam::Bilinear: separable (1,3,3,1)/8
        if (y == 0 || y + 1u >= h2) {
            for (uint32_t x = 0; x < src_w; ++x) {
                tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
            }
        } else {
            const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint8_t* r2  = src + (size_t)mcd_minu(2u * y + 2u, src_h - 1u) * sstride;
            for (uint32_t x = 0; x < src_w; ++x) {
                const uint32_t v = (uint32_t)rm1[x] + 3u * ((uint32_t)r0[x] + r1[x]) + r2[x];
                tmp[x]           = (uint8_t)((v + 4u) >> 3);
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0] = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        for (uint32_t x = 1; x + 1u < w2; ++x) {
            const uint32_t v =
                (uint32_t)tmp[2u * x - 1u] + 3u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]) + tmp[2u * x + 2u];
            dst[x] = (uint8_t)((v + 4u) >> 3);
        }
        if (w2 > 1u) {
            const uint32_t last = (w2 - 1u) * 2u;
            dst[w2 - 1u]        = (uint8_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
        }
        return;
    }

    // RFilterParam::Cubic (rfilter>=2): separable (1,5,10,10,5,1)/32
    if (y == 0 || y + 1u >= h2) {
        for (uint32_t x = 0; x < src_w; ++x) {
            tmp[x] = (uint8_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
        }
    } else {
        const uint8_t* rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint8_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint8_t* r2  = src + (size_t)mcd_minu(2u * y + 2u, src_h - 1u) * sstride;
        const uint8_t* r3  = src + (size_t)mcd_minu(2u * y + 3u, src_h - 1u) * sstride;
        for (uint32_t x = 0; x < src_w; ++x) {
            const uint32_t v =
                (uint32_t)rm2[x] + r3[x] + 5u * ((uint32_t)rm1[x] + r2[x]) + 10u * ((uint32_t)r0[x] + r1[x]);
            tmp[x] = (uint8_t)((v + 16u) >> 5);
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0] = (uint8_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    for (uint32_t x = 1; x + 1u < w2; ++x) {
        const uint32_t v = (uint32_t)tmp[2u * x - 2u] + tmp[2u * x + 3u] +
            5u * ((uint32_t)tmp[2u * x - 1u] + tmp[2u * x + 2u]) + 10u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]);
        dst[x] = (uint8_t)((v + 16u) >> 5);
    }
    if (w2 > 1u) {
        const uint32_t last = (w2 - 1u) * 2u;
        dst[w2 - 1u]        = (uint8_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
    }
}

void svt_mcd_simd_reduce_row_u16_c(const uint16_t* src, uint32_t sstride, uint32_t src_w, uint32_t src_h, uint32_t y,
                                   uint32_t w2, uint32_t h2, int32_t rfilter, uint16_t* dst, uint16_t* tmp) {
    const uint32_t  y0 = mcd_minu(2u * y, src_h - 1u);
    const uint32_t  y1 = mcd_minu(2u * y + 1u, src_h - 1u);
    const uint16_t* r0 = src + (size_t)y0 * sstride;
    const uint16_t* r1 = src + (size_t)y1 * sstride;

    if (rfilter == 0) {
        for (uint32_t x = 0; x < w2; ++x) {
            const uint32_t x0 = mcd_minu(2u * x, src_w - 1u);
            const uint32_t x1 = mcd_minu(2u * x + 1u, src_w - 1u);
            dst[x]            = (uint16_t)(((uint32_t)r0[x0] + r0[x1] + r1[x0] + r1[x1] + 2u) >> 2);
        }
        return;
    }

    const uint32_t sw2 = w2 * 2u;
    if (rfilter == 1) {
        if (y == 0 || y + 1u >= h2) {
            for (uint32_t x = 0; x < src_w; ++x) {
                tmp[x] = (uint16_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
            }
        } else {
            const uint16_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
            const uint16_t* r2  = src + (size_t)mcd_minu(2u * y + 2u, src_h - 1u) * sstride;
            for (uint32_t x = 0; x < src_w; ++x) {
                const uint32_t v = (uint32_t)rm1[x] + 3u * ((uint32_t)r0[x] + r1[x]) + r2[x];
                tmp[x]           = (uint16_t)((v + 4u) >> 3);
            }
        }
        for (uint32_t x = src_w; x < sw2; ++x) {
            tmp[x] = tmp[src_w - 1u];
        }
        dst[0] = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
        for (uint32_t x = 1; x + 1u < w2; ++x) {
            const uint32_t v =
                (uint32_t)tmp[2u * x - 1u] + 3u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]) + tmp[2u * x + 2u];
            dst[x] = (uint16_t)((v + 4u) >> 3);
        }
        if (w2 > 1u) {
            const uint32_t last = (w2 - 1u) * 2u;
            dst[w2 - 1u]        = (uint16_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
        }
        return;
    }

    if (y == 0 || y + 1u >= h2) {
        for (uint32_t x = 0; x < src_w; ++x) {
            tmp[x] = (uint16_t)(((uint32_t)r0[x] + r1[x] + 1u) >> 1);
        }
    } else {
        const uint16_t* rm2 = src + (size_t)(2u * y - 2u) * sstride;
        const uint16_t* rm1 = src + (size_t)(2u * y - 1u) * sstride;
        const uint16_t* r2  = src + (size_t)mcd_minu(2u * y + 2u, src_h - 1u) * sstride;
        const uint16_t* r3  = src + (size_t)mcd_minu(2u * y + 3u, src_h - 1u) * sstride;
        for (uint32_t x = 0; x < src_w; ++x) {
            const uint32_t v =
                (uint32_t)rm2[x] + r3[x] + 5u * ((uint32_t)rm1[x] + r2[x]) + 10u * ((uint32_t)r0[x] + r1[x]);
            tmp[x] = (uint16_t)((v + 16u) >> 5);
        }
    }
    for (uint32_t x = src_w; x < sw2; ++x) {
        tmp[x] = tmp[src_w - 1u];
    }
    dst[0] = (uint16_t)(((uint32_t)tmp[0] + tmp[1] + 1u) >> 1);
    for (uint32_t x = 1; x + 1u < w2; ++x) {
        const uint32_t v = (uint32_t)tmp[2u * x - 2u] + tmp[2u * x + 3u] +
            5u * ((uint32_t)tmp[2u * x - 1u] + tmp[2u * x + 2u]) + 10u * ((uint32_t)tmp[2u * x] + tmp[2u * x + 1u]);
        dst[x] = (uint16_t)((v + 16u) >> 5);
    }
    if (w2 > 1u) {
        const uint32_t last = (w2 - 1u) * 2u;
        dst[w2 - 1u]        = (uint16_t)(((uint32_t)tmp[last] + tmp[last + 1u] + 1u) >> 1);
    }
}

struct McdPyramid {
    uint32_t n_planes;
    uint32_t n_levels;
    uint32_t hpad;
    uint32_t vpad;
    uint32_t hpad_p[MCD_MAX_PLANES];
    uint32_t vpad_p[MCD_MAX_PLANES];
    McdPlane planes[MCD_MAX_PLANES][MCD_PYR_MAX_LEVELS];
    void*    bufs[MCD_MAX_PLANES][MCD_PYR_MAX_LEVELS]; // null at level 0
};

static inline uint32_t mcd_plane_dim_luma(uint32_t num_pixels, uint32_t ratio_uv, uint32_t pad) {
    const uint32_t base = num_pixels / ratio_uv;
    const uint32_t res  = (pad >= ratio_uv) ? ((base + 1u) / 2u) * ratio_uv : (base / 2u) * ratio_uv;
    return res > 0u ? res : 1u;
}

static int mcd_pyramid_create_internal(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                                       uint32_t blk_w, uint32_t blk_h, uint32_t hpad, uint32_t vpad,
                                       uint32_t max_levels, int32_t rfilter, bool mvu_mode, McdPyramid** out) {
    McdPyramid* p;
    uint32_t    i, level, n_levels;
    uint32_t    cur_w, cur_h;
    size_t      max_row_tmp;
    void*       scratch = NULL;

    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out = NULL;
    if (!src_planes || n_planes < 1 || n_planes > MCD_MAX_PLANES || hpad < 1 || vpad < 1 || max_levels < 1 ||
        x_ss > 1 || y_ss > 1) {
        return MCD_ERR_PARAM;
    }
    for (i = 0; i < n_planes; ++i) {
        if (!src_planes[i].data || src_planes[i].w < 1 || src_planes[i].h < 1 ||
            src_planes[i].stride < src_planes[i].w) {
            return MCD_ERR_PARAM;
        }
    }
    if (max_levels > MCD_PYR_MAX_LEVELS) {
        max_levels = MCD_PYR_MAX_LEVELS;
    }
    if (rfilter < 0) {
        rfilter = 0;
    }

    p = (McdPyramid*)calloc(1, sizeof(*p));
    if (!p) {
        return MCD_ERR_NOMEM;
    }
    p->n_planes = n_planes;
    p->hpad     = hpad;
    p->vpad     = vpad;

    const uint32_t x_ratio = (mvu_mode && n_planes > 1u) ? (1u << x_ss) : 1u;
    const uint32_t y_ratio = (mvu_mode && n_planes > 1u) ? (1u << y_ss) : 1u;
    for (i = 0; i < n_planes; ++i) {
        if (mvu_mode && i > 0u) {
            const uint32_t ch = hpad >> x_ss;
            const uint32_t cv = vpad >> y_ss;
            p->hpad_p[i]      = ch > 0u ? ch : 1u;
            p->vpad_p[i]      = cv > 0u ? cv : 1u;
        } else {
            p->hpad_p[i] = hpad;
            p->vpad_p[i] = vpad;
        }
    }

    cur_w = src_planes[0].w;
    cur_h = src_planes[0].h;
    if (mvu_mode) {
        n_levels = 0;
        while (n_levels < max_levels && cur_w >= blk_w && cur_h >= blk_h) {
            n_levels++;
            cur_w = mcd_plane_dim_luma(cur_w, x_ratio, hpad);
            cur_h = mcd_plane_dim_luma(cur_h, y_ratio, vpad);
        }
        if (n_levels < 1u) {
            n_levels = 1u;
        }
    } else {
        n_levels = 1;
        while (n_levels < max_levels && cur_w >= MCD_PYR_MIN_DIM && cur_h >= MCD_PYR_MIN_DIM) {
            cur_w = (cur_w + 1u) >> 1;
            cur_h = (cur_h + 1u) >> 1;
            n_levels++;
        }
    }
    p->n_levels = n_levels;

    for (i = 0; i < n_planes; ++i) {
        p->planes[i][0] = src_planes[i];
    }

    if (n_levels > 1) {
        max_row_tmp = 0;
        for (i = 0; i < n_planes; ++i) {
            const size_t sw2 = (size_t)src_planes[i].w + 64u;
            if (sw2 > max_row_tmp) {
                max_row_tmp = sw2;
            }
        }
        scratch = malloc(max_row_tmp * sizeof(uint16_t));
        if (!scratch) {
            svt_mcd_pyramid_destroy(&p);
            return MCD_ERR_NOMEM;
        }
    }

    for (level = 1; level < n_levels; ++level) {
        for (i = 0; i < n_planes; ++i) {
            const McdPlane* sp     = &p->planes[i][level - 1u];
            const uint32_t  phpad  = p->hpad_p[i];
            const uint32_t  pvpad  = p->vpad_p[i];
            const uint32_t  w2     = mvu_mode ? mcd_plane_dim_luma(sp->w, x_ratio, phpad) : ((sp->w + 1u) >> 1);
            const uint32_t  h2     = mvu_mode ? mcd_plane_dim_luma(sp->h, y_ratio, pvpad) : ((sp->h + 1u) >> 1);
            const uint32_t  stride = mcd_align_stride(w2 + 2u * phpad);
            const uint32_t  rows   = h2 + 2u * pvpad;
            uint8_t*        buf    = (uint8_t*)malloc(mcd_plane_bytes(stride, rows, sp->highbd));
            McdPlane*       dp;

            if (!buf) {
                free(scratch);
                svt_mcd_pyramid_destroy(&p);
                return MCD_ERR_NOMEM;
            }
            dp                = &p->planes[i][level];
            dp->w             = w2;
            dp->h             = h2;
            dp->stride        = stride;
            dp->highbd        = sp->highbd;
            dp->data          = sp->highbd ? (void*)((uint16_t*)buf + (size_t)pvpad * stride + phpad)
                                           : (void*)(buf + (size_t)pvpad * stride + phpad);
            p->bufs[i][level] = buf;

            if (!sp->highbd) {
                uint8_t* vis = buf + (size_t)pvpad * stride + phpad;
                for (uint32_t y = 0; y < h2; ++y) {
                    svt_mcd_simd_reduce_row_u8((const uint8_t*)sp->data,
                                               sp->stride,
                                               sp->w,
                                               sp->h,
                                               y,
                                               w2,
                                               h2,
                                               rfilter,
                                               vis + (size_t)y * stride,
                                               (uint8_t*)scratch);
                }
                mcd_pad_fill_u8(buf, stride, w2, h2, phpad, pvpad);
            } else {
                uint16_t* vis = (uint16_t*)buf + (size_t)pvpad * stride + phpad;
                for (uint32_t y = 0; y < h2; ++y) {
                    svt_mcd_simd_reduce_row_u16((const uint16_t*)sp->data,
                                                sp->stride,
                                                sp->w,
                                                sp->h,
                                                y,
                                                w2,
                                                h2,
                                                rfilter,
                                                vis + (size_t)y * stride,
                                                (uint16_t*)scratch);
                }
                mcd_pad_fill_u16((uint16_t*)buf, stride, w2, h2, phpad, pvpad);
            }
        }
    }
    free(scratch);
    *out = p;
    return MCD_SUCCESS;
}

int svt_mcd_pyramid_create_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t hpad, uint32_t vpad,
                              uint32_t max_levels, int32_t rfilter, McdPyramid** out) {
    return mcd_pyramid_create_internal(
        src_planes, n_planes, 0u, 0u, MCD_PYR_MIN_DIM, MCD_PYR_MIN_DIM, hpad, vpad, max_levels, rfilter, false, out);
}

int svt_mcd_pyramid_create_mvu(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                               uint32_t blk_w, uint32_t blk_h, uint32_t hpad, uint32_t vpad, uint32_t max_levels,
                               int32_t rfilter, McdPyramid** out) {
    return mcd_pyramid_create_internal(
        src_planes, n_planes, x_ss, y_ss, blk_w, blk_h, hpad, vpad, max_levels, rfilter, true, out);
}

int svt_mcd_pyramid_create(const McdPlane* src_planes, uint32_t n_planes, uint32_t pad, uint32_t max_levels,
                           McdPyramid** out) {
    return svt_mcd_pyramid_create_ex(src_planes, n_planes, pad, pad, max_levels, 1, out);
}

void svt_mcd_pyramid_destroy(McdPyramid** p) {
    if (!p || !*p) {
        return;
    }
    for (uint32_t i = 0; i < (*p)->n_planes; ++i) {
        for (uint32_t l = 1; l < (*p)->n_levels; ++l) {
            free((*p)->bufs[i][l]);
        }
    }
    free(*p);
    *p = NULL;
}

const McdPlane* svt_mcd_pyramid_get(const McdPyramid* p, uint32_t plane, uint32_t level) {
    if (!p || plane >= p->n_planes || level >= p->n_levels) {
        return NULL;
    }
    return &p->planes[plane][level];
}

uint32_t svt_mcd_pyramid_levels(const McdPyramid* p) {
    return p ? p->n_levels : 0;
}

uint32_t svt_mcd_pyramid_hpad(const McdPyramid* p) {
    return p ? p->hpad : 0;
}

uint32_t svt_mcd_pyramid_vpad(const McdPyramid* p) {
    return p ? p->vpad : 0;
}

uint32_t svt_mcd_pyramid_plane_hpad(const McdPyramid* p, uint32_t plane) {
    if (!p || plane >= p->n_planes) {
        return 0;
    }
    return p->hpad_p[plane];
}

uint32_t svt_mcd_pyramid_plane_vpad(const McdPyramid* p, uint32_t plane) {
    if (!p || plane >= p->n_planes) {
        return 0;
    }
    return p->vpad_p[plane];
}

// MVUtensils sharp 0=bilinear 1=bicubic 2=wiener; pel=4 quarters

void svt_mcd_simd_pel_refine_u8_c(const uint8_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint8_t* dst,
                                  uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t imax = (int32_t)maxval;

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw);
        break;
    case MCD_PEL_BILIN_D:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint8_t* s0 = src + (size_t)y * sstride;
            const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint8_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s0[x + 1u] + s1[x] + s1[x + 1u] + 2u) >> 2);
            }
            d[tw - 1u] = (uint8_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint8_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint8_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint8_t)(((uint32_t)s0[x] + s0[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    case MCD_PEL_BICUB_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                for (uint32_t x = 1u; x < tw - 3u; ++x) {
                    const int32_t v =
                        (-(int32_t)s[x - 1u] - (int32_t)s[x + 2u] + 9 * ((int32_t)s[x] + (int32_t)s[x + 1u]) + 8) >> 4;
                    d[x] = (uint8_t)mcd_clampi(v, 0, imax);
                }
                for (uint32_t x = tw - 3u; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_BICUB_V:
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 1u || y + 3u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r1 = src + (size_t)y * sstride;
                const uint8_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r3 = src + (size_t)(y + 2u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    const int32_t v = (-(int32_t)r0[x] - (int32_t)r3[x] + 9 * ((int32_t)r1[x] + (int32_t)r2[x]) + 8) >> 4;
                    d[x]            = (uint8_t)mcd_clampi(v, 0, imax);
                }
            }
        }
        break;
    case MCD_PEL_WIENER_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint8_t* s = src + (size_t)y * sstride;
            uint8_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint8_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1] = (uint8_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                for (uint32_t x = 2u; x < tw - 4u; ++x) {
                    const int32_t v = ((int32_t)s[x - 2u] - 5 * (int32_t)s[x - 1u] +
                                       20 * ((int32_t)s[x] + (int32_t)s[x + 1u]) - 5 * (int32_t)s[x + 2u] +
                                       (int32_t)s[x + 3u] + 16) >>
                        5;
                    d[x] = (uint8_t)mcd_clampi(v, 0, imax);
                }
                for (uint32_t x = tw - 4u; x + 1u < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_WIENER_V:
    default:
        for (uint32_t y = 0; y < th; ++y) {
            uint8_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw);
            } else if (y < 2u || y + 4u >= th) {
                const uint8_t* s0 = src + (size_t)y * sstride;
                const uint8_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    d[x] = (uint8_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint8_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint8_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint8_t* r2 = src + (size_t)y * sstride;
                const uint8_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint8_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint8_t* r5 = src + (size_t)(y + 3u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    const int32_t v = ((int32_t)r0[x] - 5 * (int32_t)r1[x] + 20 * (int32_t)r2[x] + 20 * (int32_t)r3[x] -
                                       5 * (int32_t)r4[x] + (int32_t)r5[x] + 16) >>
                        5;
                    d[x] = (uint8_t)mcd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
}

void svt_mcd_simd_pel_refine_u16_c(const uint16_t* src, uint32_t sstride, uint32_t tw, uint32_t th, uint16_t* dst,
                                   uint32_t dstride, uint32_t maxval, int32_t mode) {
    const int32_t imax = (int32_t)maxval;

    switch (mode) {
    case MCD_PEL_BILIN_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s[tw - 1u];
        }
        break;
    case MCD_PEL_BILIN_V:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
            }
        }
        memcpy(dst + (size_t)(th - 1u) * dstride, src + (size_t)(th - 1u) * sstride, tw * sizeof(uint16_t));
        break;
    case MCD_PEL_BILIN_D:
        for (uint32_t y = 0; y + 1u < th; ++y) {
            const uint16_t* s0 = src + (size_t)y * sstride;
            const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
            uint16_t*       d  = dst + (size_t)y * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s0[x + 1u] + s1[x] + s1[x + 1u] + 2u) >> 2);
            }
            d[tw - 1u] = (uint16_t)(((uint32_t)s0[tw - 1u] + s1[tw - 1u] + 1u) >> 1);
        }
        {
            const uint16_t* s0 = src + (size_t)(th - 1u) * sstride;
            uint16_t*       d  = dst + (size_t)(th - 1u) * dstride;
            for (uint32_t x = 0; x + 1u < tw; ++x) {
                d[x] = (uint16_t)(((uint32_t)s0[x] + s0[x + 1u] + 1u) >> 1);
            }
            d[tw - 1u] = s0[tw - 1u];
        }
        break;
    case MCD_PEL_BICUB_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 4u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                for (uint32_t x = 1u; x < tw - 3u; ++x) {
                    const int32_t v =
                        (-(int32_t)s[x - 1u] - (int32_t)s[x + 2u] + 9 * ((int32_t)s[x] + (int32_t)s[x + 1u]) + 8) >> 4;
                    d[x] = (uint16_t)mcd_clampi(v, 0, imax);
                }
                for (uint32_t x = tw - 3u; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_BICUB_V:
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 1u || y + 3u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r1 = src + (size_t)y * sstride;
                const uint16_t* r2 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r3 = src + (size_t)(y + 2u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    const int32_t v = (-(int32_t)r0[x] - (int32_t)r3[x] + 9 * ((int32_t)r1[x] + (int32_t)r2[x]) + 8) >> 4;
                    d[x]            = (uint16_t)mcd_clampi(v, 0, imax);
                }
            }
        }
        break;
    case MCD_PEL_WIENER_H:
        for (uint32_t y = 0; y < th; ++y) {
            const uint16_t* s = src + (size_t)y * sstride;
            uint16_t*       d = dst + (size_t)y * dstride;
            if (tw <= 6u) {
                for (uint32_t x = 0; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            } else {
                d[0] = (uint16_t)(((uint32_t)s[0] + s[1] + 1u) >> 1);
                d[1] = (uint16_t)(((uint32_t)s[1] + s[2] + 1u) >> 1);
                for (uint32_t x = 2u; x < tw - 4u; ++x) {
                    const int32_t v = ((int32_t)s[x - 2u] - 5 * (int32_t)s[x - 1u] +
                                       20 * ((int32_t)s[x] + (int32_t)s[x + 1u]) - 5 * (int32_t)s[x + 2u] +
                                       (int32_t)s[x + 3u] + 16) >>
                        5;
                    d[x] = (uint16_t)mcd_clampi(v, 0, imax);
                }
                for (uint32_t x = tw - 4u; x + 1u < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s[x] + s[x + 1u] + 1u) >> 1);
                }
                d[tw - 1u] = s[tw - 1u];
            }
        }
        break;
    case MCD_PEL_WIENER_V:
    default:
        for (uint32_t y = 0; y < th; ++y) {
            uint16_t* d = dst + (size_t)y * dstride;
            if (y + 1u == th) {
                memcpy(d, src + (size_t)y * sstride, tw * sizeof(uint16_t));
            } else if (y < 2u || y + 4u >= th) {
                const uint16_t* s0 = src + (size_t)y * sstride;
                const uint16_t* s1 = src + (size_t)(y + 1u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    d[x] = (uint16_t)(((uint32_t)s0[x] + s1[x] + 1u) >> 1);
                }
            } else {
                const uint16_t* r0 = src + (size_t)(y - 2u) * sstride;
                const uint16_t* r1 = src + (size_t)(y - 1u) * sstride;
                const uint16_t* r2 = src + (size_t)y * sstride;
                const uint16_t* r3 = src + (size_t)(y + 1u) * sstride;
                const uint16_t* r4 = src + (size_t)(y + 2u) * sstride;
                const uint16_t* r5 = src + (size_t)(y + 3u) * sstride;
                for (uint32_t x = 0; x < tw; ++x) {
                    const int32_t v = ((int32_t)r0[x] - 5 * (int32_t)r1[x] + 20 * (int32_t)r2[x] + 20 * (int32_t)r3[x] -
                                       5 * (int32_t)r4[x] + (int32_t)r5[x] + 16) >>
                        5;
                    d[x] = (uint16_t)mcd_clampi(v, 0, imax);
                }
            }
        }
        break;
    }
}

void svt_mcd_simd_pel_quarters_u8_c(uint8_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    for (uint32_t y = 0; y < th; ++y) {
        const size_t   off = (size_t)y * stride;
        const uint8_t* p0  = p[0] + off;
        const uint8_t* p2  = p[2] + off;
        const uint8_t* p8  = p[8] + off;
        const uint8_t* p10 = p[10] + off;
        uint8_t*       d1  = p[1] + off;
        uint8_t*       d9  = p[9] + off;
        uint8_t*       d4  = p[4] + off;
        uint8_t*       d6  = p[6] + off;
        uint8_t*       d5  = p[5] + off;
        uint8_t*       d3  = p[3] + off;
        uint8_t*       d11 = p[11] + off;
        uint8_t*       d7  = p[7] + off;
        uint8_t*       d12 = p[12] + off;
        uint8_t*       d14 = p[14] + off;
        uint8_t*       d13 = p[13] + off;
        uint8_t*       d15 = p[15] + off;

        for (uint32_t x = 0; x < tw; ++x) {
            d1[x] = (uint8_t)(((uint32_t)p0[x] + p2[x] + 1u) >> 1);
            d9[x] = (uint8_t)(((uint32_t)p8[x] + p10[x] + 1u) >> 1);
            d4[x] = (uint8_t)(((uint32_t)p0[x] + p8[x] + 1u) >> 1);
            d6[x] = (uint8_t)(((uint32_t)p2[x] + p10[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < tw; ++x) {
            d5[x] = (uint8_t)(((uint32_t)d4[x] + d6[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < last; ++x) {
            d3[x]  = (uint8_t)(((uint32_t)p0[x + 1u] + p2[x] + 1u) >> 1);
            d11[x] = (uint8_t)(((uint32_t)p8[x + 1u] + p10[x] + 1u) >> 1);
            d7[x]  = (uint8_t)(((uint32_t)d4[x + 1u] + d6[x] + 1u) >> 1);
        }
        d3[last]  = (uint8_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint8_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint8_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint8_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint8_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        for (uint32_t x = 0; x < tw; ++x) {
            d12[x] = (uint8_t)(((uint32_t)p0n[x] + p8[x] + 1u) >> 1);
            d14[x] = (uint8_t)(((uint32_t)p2n[x] + p10[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < tw; ++x) {
            d13[x] = (uint8_t)(((uint32_t)d12[x] + d14[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < last; ++x) {
            d15[x] = (uint8_t)(((uint32_t)d12[x + 1u] + d14[x] + 1u) >> 1);
        }
        d15[last] = (uint8_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

void svt_mcd_simd_pel_quarters_u16_c(uint16_t* const p[16], uint32_t stride, uint32_t tw, uint32_t th) {
    const uint32_t last = tw - 1u;
    for (uint32_t y = 0; y < th; ++y) {
        const size_t    off = (size_t)y * stride;
        const uint16_t* p0  = p[0] + off;
        const uint16_t* p2  = p[2] + off;
        const uint16_t* p8  = p[8] + off;
        const uint16_t* p10 = p[10] + off;
        uint16_t*       d1  = p[1] + off;
        uint16_t*       d9  = p[9] + off;
        uint16_t*       d4  = p[4] + off;
        uint16_t*       d6  = p[6] + off;
        uint16_t*       d5  = p[5] + off;
        uint16_t*       d3  = p[3] + off;
        uint16_t*       d11 = p[11] + off;
        uint16_t*       d7  = p[7] + off;
        uint16_t*       d12 = p[12] + off;
        uint16_t*       d14 = p[14] + off;
        uint16_t*       d13 = p[13] + off;
        uint16_t*       d15 = p[15] + off;

        for (uint32_t x = 0; x < tw; ++x) {
            d1[x] = (uint16_t)(((uint32_t)p0[x] + p2[x] + 1u) >> 1);
            d9[x] = (uint16_t)(((uint32_t)p8[x] + p10[x] + 1u) >> 1);
            d4[x] = (uint16_t)(((uint32_t)p0[x] + p8[x] + 1u) >> 1);
            d6[x] = (uint16_t)(((uint32_t)p2[x] + p10[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < tw; ++x) {
            d5[x] = (uint16_t)(((uint32_t)d4[x] + d6[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < last; ++x) {
            d3[x]  = (uint16_t)(((uint32_t)p0[x + 1u] + p2[x] + 1u) >> 1);
            d11[x] = (uint16_t)(((uint32_t)p8[x + 1u] + p10[x] + 1u) >> 1);
            d7[x]  = (uint16_t)(((uint32_t)d4[x + 1u] + d6[x] + 1u) >> 1);
        }
        d3[last]  = (uint16_t)(((uint32_t)p0[last] + p2[last] + 1u) >> 1);
        d11[last] = (uint16_t)(((uint32_t)p8[last] + p10[last] + 1u) >> 1);
        d7[last]  = (uint16_t)(((uint32_t)d4[last] + d6[last] + 1u) >> 1);

        const uint16_t* p0n = (y + 1u < th) ? p0 + stride : p0;
        const uint16_t* p2n = (y + 1u < th) ? p2 + stride : p2;
        for (uint32_t x = 0; x < tw; ++x) {
            d12[x] = (uint16_t)(((uint32_t)p0n[x] + p8[x] + 1u) >> 1);
            d14[x] = (uint16_t)(((uint32_t)p2n[x] + p10[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < tw; ++x) {
            d13[x] = (uint16_t)(((uint32_t)d12[x] + d14[x] + 1u) >> 1);
        }
        for (uint32_t x = 0; x < last; ++x) {
            d15[x] = (uint16_t)(((uint32_t)d12[x + 1u] + d14[x] + 1u) >> 1);
        }
        d15[last] = (uint16_t)(((uint32_t)d12[last] + d14[last] + 1u) >> 1);
    }
}

// legacy wiener half-pel entry points, kept for direct RTCD callers/tests
void svt_mcd_simd_halfpel_h_u8_c(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                 uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_c(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u8_c(const uint8_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                 uint8_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u8_c(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}

void svt_mcd_simd_halfpel_h_u16_c(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                  uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_c(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_H);
}

void svt_mcd_simd_halfpel_v_u16_c(const uint16_t* src, uint32_t sstride, uint32_t w, uint32_t h, uint32_t pad,
                                  uint16_t* dst, uint32_t dstride, uint32_t maxval) {
    svt_mcd_simd_pel_refine_u16_c(src, sstride, w + 2u * pad, h + 2u * pad, dst, dstride, maxval, MCD_PEL_WIENER_V);
}

struct McdPelSet {
    uint32_t n_planes;
    uint32_t pel;
    uint32_t log_pel;
    uint32_t hpad;
    uint32_t vpad;
    uint32_t hpad_p[MCD_MAX_PLANES];
    uint32_t vpad_p[MCD_MAX_PLANES];
    McdPlane ph[MCD_MAX_PLANES][16];
    void*    bufs[MCD_MAX_PLANES];
};

static int mcd_pelset_build_plane(McdPelSet* s, uint32_t i, const McdPlane* src, uint32_t hpad, uint32_t vpad,
                                  uint32_t pel, int32_t sharp, uint32_t maxval, const McdPlane* borrow) {
    const uint32_t w        = src->w;
    const uint32_t h        = src->h;
    const uint32_t tw       = w + 2u * hpad;
    const uint32_t th       = h + 2u * vpad;
    const uint32_t stride   = mcd_align_stride(tw);
    const size_t   pb       = mcd_plane_bytes(stride, th, src->highbd);
    const size_t   esz      = src->highbd ? 2u : 1u;
    const uint32_t n_phases = pel * pel;
    uint8_t*       buf      = NULL;
    uint8_t*       src0     = NULL;

    if (borrow) {
        if (borrow->w != w || borrow->h != h || borrow->stride != stride || borrow->highbd != src->highbd) {
            return MCD_ERR_PARAM;
        }
        src0             = (uint8_t*)borrow->data - ((size_t)vpad * stride + hpad) * esz;
        s->ph[i][0].data = src0;
        if (n_phases > 1u) {
            buf = (uint8_t*)malloc(pb * (n_phases - 1u));
            if (!buf) {
                return MCD_ERR_NOMEM;
            }
        }
        s->bufs[i] = buf;
    } else {
        buf = (uint8_t*)malloc(pb * n_phases);
        if (!buf) {
            return MCD_ERR_NOMEM;
        }
        s->bufs[i]       = buf;
        s->ph[i][0].data = buf;
        if (!src->highbd) {
            mcd_plane_copy_in_u8((const uint8_t*)src->data, src->stride, w, h, buf, stride, hpad, vpad);
            mcd_pad_fill_u8(buf, stride, w, h, hpad, vpad);
        } else {
            mcd_plane_copy_in_u16((const uint16_t*)src->data, src->stride, w, h, (uint16_t*)buf, stride, hpad, vpad);
            mcd_pad_fill_u16((uint16_t*)buf, stride, w, h, hpad, vpad);
        }
        src0 = buf;
    }

    const size_t wbase = borrow ? 0u : pb;
    for (uint32_t k = 0; k < n_phases; ++k) {
        McdPlane* ph = &s->ph[i][k];
        ph->w        = w;
        ph->h        = h;
        ph->stride   = stride;
        ph->highbd   = src->highbd;
        if (k > 0u) {
            ph->data = buf + (size_t)(k - 1u) * pb + wbase;
        }
    }

    if (pel == 1u) {
        return MCD_SUCCESS;
    }

    int32_t mode_h, mode_v, mode_xy;
    if (sharp == 0) {
        mode_h  = MCD_PEL_BILIN_H;
        mode_v  = MCD_PEL_BILIN_V;
        mode_xy = MCD_PEL_BILIN_D;
    } else if (sharp == 1) {
        mode_h  = MCD_PEL_BICUB_H;
        mode_v  = MCD_PEL_BICUB_V;
        mode_xy = MCD_PEL_BICUB_H;
    } else {
        mode_h  = MCD_PEL_WIENER_H;
        mode_v  = MCD_PEL_WIENER_V;
        mode_xy = MCD_PEL_WIENER_H;
    }

    const uint32_t idx_h  = (pel == 2u) ? 1u : 2u;
    const uint32_t idx_v  = (pel == 2u) ? 2u : 8u;
    const uint32_t idx_xy = (pel == 2u) ? 3u : 10u;

    if (!src->highbd) {
        uint8_t*       ph_h  = (uint8_t*)s->ph[i][idx_h].data;
        uint8_t*       ph_v  = (uint8_t*)s->ph[i][idx_v].data;
        uint8_t*       ph_xy = (uint8_t*)s->ph[i][idx_xy].data;
        const uint8_t* xy_in = (sharp == 0) ? (const uint8_t*)src0 : (const uint8_t*)ph_v;

        svt_mcd_simd_pel_refine_u8(src0, stride, tw, th, ph_h, stride, maxval, mode_h);
        svt_mcd_simd_pel_refine_u8(src0, stride, tw, th, ph_v, stride, maxval, mode_v);
        svt_mcd_simd_pel_refine_u8(xy_in, stride, tw, th, ph_xy, stride, maxval, mode_xy);

        if (pel == 4u) {
            uint8_t* ptrs[16];
            for (uint32_t k = 0; k < 16u; ++k) {
                ptrs[k] = (uint8_t*)s->ph[i][k].data;
            }
            svt_mcd_simd_pel_quarters_u8(ptrs, stride, tw, th);
        }
    } else {
        const uint16_t* s0    = (const uint16_t*)src0;
        uint16_t*       ph_h  = (uint16_t*)s->ph[i][idx_h].data;
        uint16_t*       ph_v  = (uint16_t*)s->ph[i][idx_v].data;
        uint16_t*       ph_xy = (uint16_t*)s->ph[i][idx_xy].data;
        const uint16_t* xy_in = (sharp == 0) ? s0 : (const uint16_t*)ph_v;

        svt_mcd_simd_pel_refine_u16(s0, stride, tw, th, ph_h, stride, maxval, mode_h);
        svt_mcd_simd_pel_refine_u16(s0, stride, tw, th, ph_v, stride, maxval, mode_v);
        svt_mcd_simd_pel_refine_u16(xy_in, stride, tw, th, ph_xy, stride, maxval, mode_xy);

        if (pel == 4u) {
            uint16_t* ptrs[16];
            for (uint32_t k = 0; k < 16u; ++k) {
                ptrs[k] = (uint16_t*)s->ph[i][k].data;
            }
            svt_mcd_simd_pel_quarters_u16(ptrs, stride, tw, th);
        }
    }

    return MCD_SUCCESS;
}

static int mcd_pelset_create_internal(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                                      uint32_t bitdepth, uint32_t hpad, uint32_t vpad, uint32_t pel, int32_t sharp,
                                      const McdPlane* borrow_planes, bool borrow_all, bool mvu_mode, McdPelSet** out) {
    McdPelSet* s;
    uint32_t   maxval;

    if (!out) {
        return MCD_ERR_PARAM;
    }
    *out = NULL;
    if (!src_planes || n_planes < 1 || n_planes > MCD_MAX_PLANES || hpad < 1 || vpad < 1 || x_ss > 1 || y_ss > 1 ||
        (pel != 1u && pel != 2u && pel != 4u) || sharp < 0 || sharp > 2 ||
        (bitdepth != 8u && bitdepth != 10u && bitdepth != 12u)) {
        return MCD_ERR_PARAM;
    }
    for (uint32_t i = 0; i < n_planes; ++i) {
        if (!src_planes[i].data || src_planes[i].w < 1 || src_planes[i].h < 1 ||
            src_planes[i].stride < src_planes[i].w || src_planes[i].highbd != (bitdepth > 8u)) {
            return MCD_ERR_PARAM;
        }
    }
    if (borrow_planes && !borrow_all && !borrow_planes[0].data) {
        return MCD_ERR_PARAM;
    }

    maxval = (1u << bitdepth) - 1u;
    s      = (McdPelSet*)calloc(1, sizeof(*s));
    if (!s) {
        return MCD_ERR_NOMEM;
    }
    s->n_planes = n_planes;
    s->pel      = pel;
    s->log_pel  = (pel == 1u) ? 0u : ((pel == 2u) ? 1u : 2u);
    s->hpad     = hpad;
    s->vpad     = vpad;

    for (uint32_t i = 0; i < n_planes; ++i) {
        uint32_t phpad = hpad;
        uint32_t pvpad = vpad;
        if (mvu_mode && i > 0u) {
            const uint32_t ch = hpad >> x_ss;
            const uint32_t cv = vpad >> y_ss;
            phpad             = ch > 0u ? ch : 1u;
            pvpad             = cv > 0u ? cv : 1u;
        }
        s->hpad_p[i] = phpad;
        s->vpad_p[i] = pvpad;

        const McdPlane* br = NULL;
        if (borrow_planes) {
            if (borrow_all) {
                br = borrow_planes[i].data ? &borrow_planes[i] : NULL;
            } else if (i == 0u) {
                br = borrow_planes;
            }
        }
        const int rc = mcd_pelset_build_plane(s, i, &src_planes[i], phpad, pvpad, pel, sharp, maxval, br);
        if (rc != MCD_SUCCESS) {
            svt_mcd_pelset_destroy(&s);
            return rc;
        }
    }
    *out = s;
    return MCD_SUCCESS;
}

int svt_mcd_pelset_create_ex(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t hpad,
                             uint32_t vpad, uint32_t pel, int32_t sharp, const McdPlane* borrow0, McdPelSet** out) {
    return mcd_pelset_create_internal(
        src_planes, n_planes, 0u, 0u, bitdepth, hpad, vpad, pel, sharp, borrow0, false, false, out);
}

int svt_mcd_pelset_create_mvu(const McdPlane* src_planes, uint32_t n_planes, uint32_t x_ss, uint32_t y_ss,
                              uint32_t bitdepth, uint32_t hpad, uint32_t vpad, uint32_t pel, int32_t sharp,
                              const McdPlane* borrow_planes, McdPelSet** out) {
    return mcd_pelset_create_internal(
        src_planes, n_planes, x_ss, y_ss, bitdepth, hpad, vpad, pel, sharp, borrow_planes, true, true, out);
}

int svt_mcd_pelset_create(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t pad,
                          McdPelSet** out) {
    return svt_mcd_pelset_create_ex(src_planes, n_planes, bitdepth, pad, pad, 2u, 2, NULL, out);
}

int svt_mcd_pelset_create_borrow0(const McdPlane* src_planes, uint32_t n_planes, uint32_t bitdepth, uint32_t pad,
                                  const McdPlane* borrow0, McdPelSet** out) {
    return svt_mcd_pelset_create_ex(src_planes, n_planes, bitdepth, pad, pad, 2u, 2, borrow0, out);
}

void svt_mcd_pelset_destroy(McdPelSet** p) {
    if (!p || !*p) {
        return;
    }
    for (uint32_t i = 0; i < (*p)->n_planes; ++i) {
        free((*p)->bufs[i]);
    }
    free(*p);
    *p = NULL;
}

uint32_t svt_mcd_pelset_pel(const McdPelSet* s) {
    return s ? s->pel : 0u;
}

uint32_t svt_mcd_pelset_hpad(const McdPelSet* s) {
    return s ? s->hpad : 0u;
}

uint32_t svt_mcd_pelset_vpad(const McdPelSet* s) {
    return s ? s->vpad : 0u;
}

uint32_t svt_mcd_pelset_plane_hpad(const McdPelSet* s, uint32_t plane) {
    if (!s || plane >= s->n_planes) {
        return 0u;
    }
    return s->hpad_p[plane];
}

uint32_t svt_mcd_pelset_plane_vpad(const McdPelSet* s, uint32_t plane) {
    if (!s || plane >= s->n_planes) {
        return 0u;
    }
    return s->vpad_p[plane];
}

void svt_mcd_pelset_locate_hv(const McdPelSet* s, uint32_t plane, int32_t x_pel, int32_t y_pel, uint32_t w, uint32_t h,
                              uint32_t eff_hpad, uint32_t eff_vpad, const void** row0, int32_t* stride) {
    if (!row0 || !stride) {
        if (row0) {
            *row0 = NULL;
        }
        if (stride) {
            *stride = 0;
        }
        return;
    }
    if (!s || w == 0 || h == 0 || plane >= s->n_planes) {
        *row0   = NULL;
        *stride = 0;
        return;
    }
    const uint32_t phpad = s->hpad_p[plane];
    const uint32_t pvpad = s->vpad_p[plane];
    if (eff_hpad > phpad) {
        eff_hpad = phpad;
    }
    if (eff_vpad > pvpad) {
        eff_vpad = pvpad;
    }

    const int32_t lo_x = -(int32_t)eff_hpad;
    int32_t       hi_x = (int32_t)s->ph[plane][0].w + (int32_t)eff_hpad - (int32_t)w;
    const int32_t lo_y = -(int32_t)eff_vpad;
    int32_t       hi_y = (int32_t)s->ph[plane][0].h + (int32_t)eff_vpad - (int32_t)h;
    if (hi_x < lo_x) {
        hi_x = lo_x;
    }
    if (hi_y < lo_y) {
        hi_y = lo_y;
    }

    const int32_t  pel   = (int32_t)s->pel;
    const uint32_t lpel  = s->log_pel;
    const uint32_t fmask = s->pel - 1u;

    x_pel = mcd_clampi(x_pel, pel * lo_x, pel * hi_x + (pel - 1));
    y_pel = mcd_clampi(y_pel, pel * lo_y, pel * hi_y + (pel - 1));

    const int32_t   ix    = x_pel >> lpel;
    const int32_t   iy    = y_pel >> lpel;
    const uint32_t  fx    = (uint32_t)x_pel & fmask;
    const uint32_t  fy    = (uint32_t)y_pel & fmask;
    const uint32_t  phase = fx | (fy << lpel);
    const McdPlane* p     = &s->ph[plane][phase];

    *stride = (int32_t)p->stride;
    *row0   = (const uint8_t*)p->data +
        ((size_t)(iy + (int32_t)pvpad) * p->stride + (uint32_t)(ix + (int32_t)phpad)) * (p->highbd ? 2u : 1u);
}

void svt_mcd_pelset_locate(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                           uint32_t h, uint32_t eff_pad, const void** row0, int32_t* stride) {
    svt_mcd_pelset_locate_hv(s, plane, x_halfpel, y_halfpel, w, h, eff_pad, eff_pad, row0, stride);
}

void svt_mcd_pelset_fetch_pad(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                              uint32_t h, uint32_t eff_pad, uint16_t* dst) {
    const void* row0   = NULL;
    int32_t     stride = 0;

    if (!s || !dst || w == 0 || h == 0 || plane >= s->n_planes) {
        return;
    }
    svt_mcd_pelset_locate_hv(s, plane, x_halfpel, y_halfpel, w, h, eff_pad, eff_pad, &row0, &stride);
    if (!row0) {
        return;
    }
    if (!s->ph[plane][0].highbd) {
        const uint8_t* data = (const uint8_t*)row0;
        for (uint32_t r = 0; r < h; ++r) {
            svt_mcd_simd_fetch_u8_row(data + (size_t)r * (uint32_t)stride, dst + (size_t)r * w, w);
        }
    } else {
        const uint16_t* data = (const uint16_t*)row0;
        for (uint32_t r = 0; r < h; ++r) {
            memcpy(dst + (size_t)r * w, data + (size_t)r * (uint32_t)stride, w * sizeof(uint16_t));
        }
    }
}

void svt_mcd_pelset_fetch(const McdPelSet* s, uint32_t plane, int32_t x_halfpel, int32_t y_halfpel, uint32_t w,
                          uint32_t h, uint16_t* dst) {
    if (!s || plane >= s->n_planes) {
        return;
    }
    const uint32_t hp = s->hpad_p[plane];
    const uint32_t vp = s->vpad_p[plane];
    svt_mcd_pelset_fetch_pad(s, plane, x_halfpel, y_halfpel, w, h, hp > vp ? hp : vp, dst);
}

void svt_mcd_simd_fetch_u8_row_c(const uint8_t* row, uint16_t* dst, uint32_t w) {
    for (uint32_t c = 0; c < w; ++c) {
        dst[c] = (uint16_t)row[c];
    }
}
