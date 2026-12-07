/*
 * Copyright (c) 2026, Simulp
 * Copyright (c) 2026, Uranite
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */
// mc-denoise encoder glue; bridges mc_denoise.* into the PA stage
// concurrency: s->mutex guards bookkeeping only; prefilter/ME/degrain/write-back run outside it
// determinism: arrivals ordered on the watermark; heads release only when head + tr <= watermark
// refs: denoise takes refs on center + neighbours under s->mutex; a recycling arrival installs a fresh McdBufs rather than reuse a live reader's
// eager builds: helper pool runs the same build_mutex-serialized builders as the lazy path, so each cache is built once, bit-identical
// search planes padded >=64/side, edge-replicated, data at visible origin; luma-mask merge in place over dfttest output; 10-bit split packed in / unpacked out at the edges
// overlays pass through undenoised; low-delay/all-intra disables the hold queue
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#ifndef _WIN32
#include <pthread.h>
#endif

#include "mc_denoise.h"
#include "mc_denoise_cas.h"
#include "mc_denoise_tbilateral.h"
#include "mc_denoise_glue.h"

#include "aom_dsp_rtcd.h"
#include "definitions.h"
#include "encode_context.h"
#include "pcs.h"
#include "pic_buffer_desc.h"
#include "pic_operators.h"
#include "sequence_control_set.h"
#include "svt_log.h"
#include "svt_malloc.h"
#include "svt_threads.h"
#include "common_dsp_rtcd.h"

// forced-scalar test hook: MCD_NO_SIMD makes common_dsp_rtcd.c select scalar mc-denoise SIMD
int svt_mcd_simd_disabled(void) {
    return getenv("MCD_NO_SIMD") != NULL;
}

#define MCD_STRIDE_ALIGN 16 // plane stride grid alignment, samples
#define MCD_BUILD_THREADS 2
#define MCD_PIX_POOL_MAX 8
#define MCD_FREE_BUFS_MAX 8

typedef struct McdBufs {
    uint64_t picture_number;
    bool     valid;
    bool     denoised; // one denoise turn done; only a neighbour afterwards
    McdFrame frame; // planes[] alias pix_buf
    void*    pix_buf[3]; // copies returned to state pix pool after denoise; never read again
    size_t   pix_bytes[3]; // 0 when pix_buf[p] not owned
    void*    fplane_buf[3]; // padded prefiltered search planes
    void*    dft_buf[3]; // dfttest scratch, freed after merge
    void*    out_buf[3];
    EbHandle build_mutex; // serializes per-buffer cache builds
    int32_t  refs; // guarded by SvtMcdState.mutex
    // intrusive eager-build FIFO link, guarded by SvtMcdState.mutex; a queued/building buffer holds one extra ref
    struct McdBufs* build_next;
    bool            build_queued;
} McdBufs;

typedef struct McdSlot {
    McdBufs* buf; // slot holds one owning reference
} McdSlot;

typedef struct McdHold {
    EbObjectWrapper*                wrapper;
    struct PictureParentControlSet* pcs;
    uint64_t                        picture_number;
} McdHold;

// popped (owned) denoise job: refs on center/neighbours, taken under s->mutex
typedef struct McdPopped {
    EbObjectWrapper*                wrapper;
    struct PictureParentControlSet* pcs;
    uint64_t                        picture_number;
    McdBufs*                        center;
    McdBufs*                        neigh[2 * MCD_MAX_TR];
    int32_t                         neigh_delta[2 * MCD_MAX_TR];
    uint32_t                        n_neigh;
    McdMeScratch*                   me_scratch;
} McdPopped;

#define MCD_ME_POOL_MAX 16 // removes per-frame ME scratch churn; take/put under state mutex, one owner at a time

typedef struct SvtMcdState {
#ifdef _WIN32
    CRITICAL_SECTION   lock_cs;
    CONDITION_VARIABLE wm_cv;
#else
    pthread_mutex_t    lock_mu;
    pthread_cond_t     wm_cv;
#endif
    bool               lock_init;
    McdPipelineConfig  pipe;
    uint32_t           pad_search_h;
    uint32_t           pad_search_v;
    uint32_t           pad_comp_h;
    uint32_t           pad_comp_v;
    bool               share_search_comp_pel;
    bool               full_range;
    uint32_t           chroma_sample_position;
    uint32_t           ring_len;
    McdSlot*           ring;
    McdHold            hold[SVT_MCD_MAX_RELEASED];
    uint32_t           hold_count;
    uint64_t           newest;
    bool               newest_valid;
    // largest N with every picture 0..N through the arrival hook; heads release once head + tr <= it
    uint64_t watermark;
    bool     watermark_valid;
    // window over (watermark, watermark+64]: out-of-order settles record a bit here instead of freezing the watermark
    uint64_t         settled_bits;
    uint32_t         in_flight; // denoises running outside the mutex
    uint32_t         in_copy; // pixel copies outside the mutex; defensive teardown wait
    bool             closing;
    EbHandle         done_semaphore; // posted once per finished denoise
    McdOverlapCache* ov_cache;
    McdDftCtx*       pre_dft_ctx[MCD_MAX_BRANCH_FILTERS];
    McdDftCtx*       search_dft_ctx[MCD_MAX_BRANCH_FILTERS];
    McdDftCtx*       comp_dft_ctx[MCD_MAX_BRANCH_FILTERS];
    McdTbilCtx*      pre_tbil_ctx[MCD_MAX_BRANCH_FILTERS];
    McdTbilCtx*      search_tbil_ctx[MCD_MAX_BRANCH_FILTERS];
    McdTbilCtx*      comp_tbil_ctx[MCD_MAX_BRANCH_FILTERS];
    // scratch pools, guarded by state lock
    McdMeScratch* me_pool[MCD_ME_POOL_MAX];
    uint32_t      me_pool_n;
    void*         pix_pool[3][MCD_PIX_POOL_MAX];
    size_t        pix_pool_bytes[3][MCD_PIX_POOL_MAX];
    uint32_t      pix_pool_n[3];
    McdBufs*      free_bufs;
    uint32_t      free_bufs_n;
    McdBufs*      build_head;
    McdBufs*      build_tail;
    EbHandle      build_semaphore; // one token per queued job
    EbHandle      build_threads[MCD_BUILD_THREADS];
    uint32_t      build_threads_n;
    bool          build_shutdown;
} SvtMcdState;

static inline bool mcd_lock_init(SvtMcdState* s) {
#ifdef _WIN32
    InitializeCriticalSection(&s->lock_cs);
    InitializeConditionVariable(&s->wm_cv);
    s->lock_init = true;
    return true;
#else
    if (pthread_mutex_init(&s->lock_mu, NULL) != 0) {
        return false;
    }
    if (pthread_cond_init(&s->wm_cv, NULL) != 0) {
        pthread_mutex_destroy(&s->lock_mu);
        return false;
    }
    s->lock_init = true;
    return true;
#endif
}

static inline void mcd_lock_destroy(SvtMcdState* s) {
    if (!s->lock_init) {
        return;
    }
#ifdef _WIN32
    DeleteCriticalSection(&s->lock_cs);
#else
    pthread_cond_destroy(&s->wm_cv);
    pthread_mutex_destroy(&s->lock_mu);
#endif
    s->lock_init = false;
}

static inline void mcd_lock(SvtMcdState* s) {
#ifdef _WIN32
    EnterCriticalSection(&s->lock_cs);
#else
    pthread_mutex_lock(&s->lock_mu);
#endif
}

static inline void mcd_unlock(SvtMcdState* s) {
#ifdef _WIN32
    LeaveCriticalSection(&s->lock_cs);
#else
    pthread_mutex_unlock(&s->lock_mu);
#endif
}

static inline void mcd_wait_wm(SvtMcdState* s) {
#ifdef _WIN32
    SleepConditionVariableCS(&s->wm_cv, &s->lock_cs, INFINITE);
#else
    pthread_cond_wait(&s->wm_cv, &s->lock_mu);
#endif
}

static inline void mcd_signal_wm(SvtMcdState* s) {
#ifdef _WIN32
    WakeAllConditionVariable(&s->wm_cv);
#else
    pthread_cond_broadcast(&s->wm_cv);
#endif
}

static void* mcd_alloc_zeroed(size_t bytes) {
    void* p = NULL;
    EB_CALLOC_NO_CHECK(p, 1, bytes);
    return p;
}

static uint32_t mcd_align_stride(uint32_t samples) {
    return (samples + (MCD_STRIDE_ALIGN - 1)) & ~(MCD_STRIDE_ALIGN - 1);
}

static int mcd_alloc_padded_plane(uint32_t w, uint32_t h, bool highbd, McdPlane* pl, void** base, uint32_t hpad,
                                  uint32_t vpad) {
    const uint32_t stride = mcd_align_stride(w + 2u * hpad);
    const size_t   esz    = highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    // uninitialized ok: core filled by copy/prefilter, margins by mcd_replicate_margins; stride slack never read
    uint8_t* buf = NULL;
    EB_MALLOC_NO_CHECK(buf, (size_t)stride * (h + 2u * vpad) * esz);
    if (!buf) {
        return MCD_ERR_NOMEM;
    }
    *base      = buf;
    pl->w      = w;
    pl->h      = h;
    pl->stride = stride;
    pl->highbd = highbd;
    pl->data   = buf + ((size_t)vpad * stride + hpad) * esz;
    return MCD_SUCCESS;
}

static void mcd_free_padded(void** buf) {
    EB_FREE(*buf);
}

static void mcd_extend_and_replicate(const McdPlane* pl, uint32_t w_real, uint32_t h_real, uint32_t hpad,
                                     uint32_t vpad) {
    const uint32_t stride = pl->stride;
    const size_t   esz    = pl->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    uint8_t*       vis    = (uint8_t*)pl->data;

    for (uint32_t y = 0; y < h_real; ++y) {
        uint8_t* row = vis + (size_t)y * stride * esz;
        if (pl->highbd) {
            uint16_t*      r16   = (uint16_t*)row;
            const uint16_t first = r16[0];
            const uint16_t last  = r16[w_real - 1u];
            for (uint32_t x = 1; x <= hpad; ++x) {
                r16[-(int32_t)x] = first;
            }
            for (uint32_t x = w_real; x < pl->w + hpad; ++x) {
                r16[x] = last;
            }
        } else {
            if (hpad) {
                memset(row - hpad, row[0], hpad);
            }
            if (pl->w + hpad > w_real) {
                memset(row + w_real, row[w_real - 1u], pl->w + hpad - w_real);
            }
        }
    }
    const size_t   rowb     = (size_t)(pl->w + 2u * hpad) * esz;
    const uint8_t* firstrow = vis - (size_t)hpad * esz;
    const uint8_t* lastrow  = vis + (size_t)(h_real - 1u) * stride * esz - (size_t)hpad * esz;
    for (uint32_t y = h_real; y < pl->h + vpad; ++y) {
        memcpy(vis + (size_t)y * stride * esz - (size_t)hpad * esz, lastrow, rowb);
    }
    uint8_t* base = vis - ((size_t)vpad * stride + hpad) * esz;
    for (uint32_t y = 0; y < vpad; ++y) {
        memcpy(base + (size_t)y * stride * esz, firstrow, rowb);
    }
}

static void mcd_bufs_free_caches(McdBufs* b) {
    if (b->frame.pyr_valid) {
        svt_mcd_pyramid_destroy((McdPyramid**)&b->frame.pyr);
        b->frame.pyr_valid = false;
        b->frame.pyr       = NULL;
    }
    if (b->frame.pel_valid) {
        if (!b->frame.pel_aliased) {
            svt_mcd_pelset_destroy((McdPelSet**)&b->frame.pel);
        }
        b->frame.pel_valid    = false;
        b->frame.pel_aliased  = false;
        b->frame.comp_applied = false;
        b->frame.pel          = NULL;
    }
    if (b->frame.me_pel_valid) {
        svt_mcd_pelset_destroy((McdPelSet**)&b->frame.me_pel);
        b->frame.me_pel_valid = false;
        b->frame.me_pel       = NULL;
    }
    for (uint32_t p = 0; p < 3; ++p) {
        mcd_free_padded(&b->dft_buf[p]);
        mcd_free_padded(&b->fplane_buf[p]);
        EB_FREE(b->out_buf[p]);
    }
    b->frame.prefiltered = false;
}

// precondition: b->refs == 1 (owning slot only), or unowned freelist reset
static void mcd_bufs_reset(McdBufs* b) {
    // clear denoised under build_mutex first: a stale true would recycle copies a live denoise still reads
    svt_block_on_mutex(b->build_mutex);
    b->denoised = false;
    svt_release_mutex(b->build_mutex);
    mcd_bufs_free_caches(b);
    for (uint32_t p = 0; p < 3; ++p) {
        EB_FREE(b->pix_buf[p]);
        b->pix_bytes[p] = 0;
    }
    b->valid = false;
}

static void mcd_bufs_destroy(McdBufs* b) {
    mcd_bufs_reset(b);
    if (b->build_mutex) {
        EB_DESTROY_MUTEX(b->build_mutex);
    }
    EB_FREE(b);
}

// state lock held; recycles onto freelist or frees on last ref
static void mcd_bufs_unref(SvtMcdState* s, McdBufs* b) {
    if (b && --b->refs == 0) {
        if (!s->closing && s->free_bufs_n < MCD_FREE_BUFS_MAX) {
            mcd_bufs_reset(b);
            b->build_queued = false;
            b->build_next   = s->free_bufs;
            s->free_bufs    = b;
            ++s->free_bufs_n;
        } else {
            mcd_bufs_destroy(b);
        }
    }
}

static McdBufs* mcd_bufs_alloc(SvtMcdState* s) {
    if (s->free_bufs) {
        McdBufs* b     = s->free_bufs;
        s->free_bufs   = b->build_next;
        b->build_next  = NULL;
        --s->free_bufs_n;
        b->refs        = 1;
        b->valid       = false;
        b->denoised    = false;
        b->build_queued = false;
        return b;
    }
    McdBufs* b = (McdBufs*)mcd_alloc_zeroed(sizeof(*b));
    if (!b) {
        return NULL;
    }
    b->refs        = 1;
    b->build_mutex = svt_create_mutex();
    EB_NO_THROW_ADD_MEM(b->build_mutex, 1, EB_MUTEX);
    if (!b->build_mutex) {
        EB_FREE(b);
        return NULL;
    }
    return b;
}

static McdMeScratch* mcd_me_pool_take(SvtMcdState* s) {
    if (s->me_pool_n > 0) {
        return s->me_pool[--s->me_pool_n];
    }
    McdMeScratch* sc = NULL;
    if (svt_mcd_me_scratch_create(&sc) != MCD_SUCCESS) {
        return NULL;
    }
    return sc;
}

static void mcd_me_pool_put(SvtMcdState* s, McdMeScratch* sc) {
    if (!sc) {
        return;
    }
    if (s->me_pool_n < MCD_ME_POOL_MAX) {
        s->me_pool[s->me_pool_n++] = sc;
    } else {
        svt_mcd_me_scratch_destroy(&sc);
    }
}

// NULL => caller mallocs; caller records ownership in pix_bytes
static void* mcd_pix_pool_take(SvtMcdState* s, uint32_t p, size_t bytes) {
    for (uint32_t i = 0; i < s->pix_pool_n[p]; ++i) {
        if (s->pix_pool_bytes[p][i] == bytes) {
            void*    buf = s->pix_pool[p][i];
            uint32_t last = --s->pix_pool_n[p];
            s->pix_pool[p][i]       = s->pix_pool[p][last];
            s->pix_pool_bytes[p][i] = s->pix_pool_bytes[p][last];
            s->pix_pool[p][last]       = NULL;
            s->pix_pool_bytes[p][last] = 0;
            return buf;
        }
    }
    return NULL;
}

// keeps up to MCD_PIX_POOL_MAX recycled buffers per plane
static void mcd_pix_pool_put(SvtMcdState* s, uint32_t p, void* buf, size_t bytes) {
    if (!buf) {
        return;
    }
    if (s->pix_pool_n[p] < MCD_PIX_POOL_MAX) {
        const uint32_t idx        = s->pix_pool_n[p]++;
        s->pix_pool[p][idx]       = buf;
        s->pix_pool_bytes[p][idx] = bytes;
    } else {
        EB_FREE(buf);
    }
}

// recycle copies once provably dead: denoise done (only a neighbour now, read via caches) and all caches built
// locking: s->mutex held; takes build_mutex for validity flags; only nesting is s->mutex -> build_mutex
static void mcd_bufs_maybe_recycle_pix(SvtMcdState* s, McdBufs* b) {
    const McdFrame* fr = &b->frame;
    svt_block_on_mutex(b->build_mutex);
    const int dead = b->denoised && fr->pre_done && fr->prefiltered && fr->pyr_valid && fr->pel_valid && fr->me_pel_valid;
    if (dead) {
        for (uint32_t p = 0; p < 3; ++p) {
            mcd_pix_pool_put(s, p, b->pix_buf[p], b->pix_bytes[p]);
            b->pix_buf[p]   = NULL;
            b->pix_bytes[p] = 0;
        }
        // planes[].data dangle by design; valid flags short-circuit dereferences
    }
    svt_release_mutex(b->build_mutex);
}

typedef struct McdGeom {
    uint32_t w[3], h[3];
    uint32_t x_ss, y_ss;
    uint32_t bitdepth;
    bool     highbd;
    bool     has_chroma;
} McdGeom;

static void mcd_geom_from_pic(McdGeom* g, const EbPictureBufferDesc* pic, const SequenceControlSet* scs) {
    const uint32_t vis_w = (scs && pic->width > scs->pad_right) ? (pic->width - scs->pad_right) : pic->width;
    const uint32_t vis_h = (scs && pic->height > scs->pad_bottom) ? (pic->height - scs->pad_bottom) : pic->height;
    g->bitdepth          = pic->bit_depth;
    g->highbd            = pic->bit_depth > 8;
    g->x_ss              = (pic->color_format == EB_YUV444) ? 0 : 1;
    g->y_ss              = (pic->color_format == EB_YUV444 || pic->color_format == EB_YUV422) ? 0 : 1;
    g->w[0]              = vis_w;
    g->h[0]              = vis_h;
    g->has_chroma        = (pic->u_buffer != NULL && pic->v_buffer != NULL);
    g->w[1]              = (vis_w + g->x_ss) >> g->x_ss;
    g->h[1]              = (vis_h + g->y_ss) >> g->y_ss;
    g->w[2]              = g->w[1];
    g->h[2]              = g->h[1];
}

// runs outside the state mutex; pool buffers pre-taken under it (10-bit pack costly)
static int mcd_bufs_copy_pixels(SvtMcdState* s, McdBufs* b, const EbPictureBufferDesc* pic,
                                const SequenceControlSet* scs) {
    // invalidate first: mid-copy OOM must not leave stale picture_number over dangling planes
    (void)s;
    b->valid = false;
    McdGeom g;
    mcd_geom_from_pic(&g, pic, scs);

    mcd_bufs_free_caches(b);

    b->frame.num_planes   = g.has_chroma ? 3 : 1;
    b->frame.x_ss         = g.x_ss;
    b->frame.y_ss         = g.y_ss;
    b->frame.bitdepth     = g.bitdepth;
    b->frame.pre_done     = false;
    b->frame.prefiltered  = false;
    b->frame.pyr_valid    = false;
    b->frame.pel_valid    = false;
    b->frame.pel_aliased  = false;
    b->frame.comp_applied = false;
    b->frame.me_pel_valid = false;

    for (uint32_t p = 0; p < b->frame.num_planes; ++p) {
        const uint32_t w     = g.w[p];
        const uint32_t h     = g.h[p];
        const size_t   esz   = g.highbd ? sizeof(uint16_t) : sizeof(uint8_t);
        const size_t   bytes = (size_t)w * h * esz;

        if (!b->pix_buf[p] || b->pix_bytes[p] != bytes) {
            EB_FREE(b->pix_buf[p]);
            EB_MALLOC_NO_CHECK(b->pix_buf[p], bytes);
            b->pix_bytes[p] = b->pix_buf[p] ? bytes : 0;
        }
        // uninitialized ok: plane fully overwritten below before any read
        if (!b->pix_buf[p]) {
            return MCD_ERR_NOMEM;
        }

        McdPlane* pl = &b->frame.planes[p];
        pl->w        = w;
        pl->h        = h;
        pl->stride   = w;
        pl->highbd   = g.highbd;
        pl->data     = b->pix_buf[p];

        if (!g.highbd) {
            const uint8_t* src        = pic->buffer[p];
            const uint32_t src_stride = pic->stride[p];
            for (uint32_t y = 0; y < h; ++y) {
                memcpy((uint8_t*)b->pix_buf[p] + (size_t)y * w, src + (size_t)y * src_stride, w);
            }
        } else {
            const uint32_t w_m4       = w & ~3u;
            const uint32_t h_even     = h & ~1u;
            const uint32_t inc_stride = pic->stride_bit_inc[p] >> 2;
            if (w_m4 > 0u && h_even > 0u) {
                // compressed_packmsb_32x2h (AVX2/SSE4.1/NEON) processes 2 rows per step and requires w % 4 == 0
                svt_aom_compressed_pack_sb(pic->buffer[p],
                                           pic->stride[p],
                                           pic->buffer_bit_inc[p],
                                           inc_stride,
                                           (uint16_t*)b->pix_buf[p],
                                           w,
                                           w_m4,
                                           h_even);
            }
            if (w > w_m4 && h_even > 0u) {
                const uint32_t k_idx = w_m4 >> 2;
                for (uint32_t y = 0; y < h_even; ++y) {
                    const uint8_t* row8   = pic->buffer[p] + (size_t)y * pic->stride[p];
                    const uint8_t  four2b = pic->buffer_bit_inc[p][(size_t)y * inc_stride + k_idx];
                    uint16_t*      dst16  = (uint16_t*)b->pix_buf[p] + (size_t)y * w;
                    for (uint32_t r = 0; r < w - w_m4; ++r) {
                        const uint8_t lsb2 = (uint8_t)((four2b >> (6u - 2u * r)) & 3u);
                        dst16[w_m4 + r]    = (uint16_t)(((uint16_t)row8[w_m4 + r] << 2) | lsb2);
                    }
                }
            }
            if (h > h_even) {
                const uint32_t y     = h_even;
                const uint8_t* row8  = pic->buffer[p] + (size_t)y * pic->stride[p];
                const uint8_t* row2b = pic->buffer_bit_inc[p] + (size_t)y * inc_stride;
                uint16_t*      dst16 = (uint16_t*)b->pix_buf[p] + (size_t)y * w;
                for (uint32_t x = 0; x < w; ++x) {
                    const uint8_t four2b = row2b[x >> 2];
                    const uint8_t lsb2   = (uint8_t)((four2b >> (6u - 2u * (x & 3u))) & 3u);
                    dst16[x]             = (uint16_t)(((uint16_t)row8[x] << 2) | lsb2);
                }
            }
        }
    }
    return MCD_SUCCESS;
}

static void mcd_write_back(McdBufs* b, EbPictureBufferDesc* pic) {
    for (uint32_t p = 0; p < b->frame.num_planes; ++p) {
        const McdPlane* pl = &b->frame.planes[p];
        if (!pl->highbd) {
            uint8_t*       dst        = pic->buffer[p];
            const uint32_t dst_stride = pic->stride[p];
            const uint8_t* src        = (const uint8_t*)b->out_buf[p];
            for (uint32_t y = 0; y < pl->h; ++y) {
                memcpy(dst + (size_t)y * dst_stride, src + (size_t)y * pl->w, pl->w);
            }
        } else {
            svt_unpack_and_2bcompress((uint16_t*)b->out_buf[p],
                                      pl->w,
                                      pic->buffer[p],
                                      pic->stride[p],
                                      pic->buffer_bit_inc[p],
                                      pic->stride_bit_inc[p] >> 2,
                                      pl->w,
                                      pl->h);
        }
    }
}

// builders serialize on build_mutex, so a shared ref frame builds each cache once; validity flags are read/written under it

static void mcd_copy_plane_core(const McdPlane* src, McdPlane* dst) {
    const size_t   esz = src->highbd ? sizeof(uint16_t) : sizeof(uint8_t);
    const uint8_t* sp  = (const uint8_t*)src->data;
    uint8_t*       dp  = (uint8_t*)dst->data;
    for (uint32_t y = 0; y < src->h; ++y) {
        memcpy(dp + (size_t)y * dst->stride * esz, sp + (size_t)y * src->stride * esz, (size_t)src->w * esz);
    }
}

// src_planes and dst_planes must not alias
static int mcd_run_spatial_filter(const SvtMcdState* s, const McdSpatialFilterSpec* spec,
                                  const McdDftCtx* cached_dft, const McdTbilCtx* cached_tbil,
                                  const McdPlane* src_planes, McdPlane* dst_planes, uint32_t n_planes, uint32_t x_ss,
                                  uint32_t y_ss, uint32_t bitdepth) {
    if (spec->kind == MCD_FILT_DFTTEST) {
        const McdDftCfg* dcfg     = &spec->u.dft;
        McdDftCtx*       temp_ctx = NULL;
        const McdDftCtx* use_ctx  = cached_dft;
        if (!use_ctx) {
            if (svt_mcd_dfttest_ctx_create_cfg(dcfg, &temp_ctx) != MCD_SUCCESS) {
                return MCD_ERR_NOMEM;
            }
            use_ctx = temp_ctx;
        }
        int rc = MCD_SUCCESS;
        for (uint32_t p = 0; p < n_planes; ++p) {
            if (dcfg->plane_mask & (1u << p)) {
                rc = svt_mcd_dfttest_plane_with_ctx(use_ctx, &src_planes[p], &dst_planes[p], bitdepth);
                if (rc != MCD_SUCCESS) {
                    break;
                }
            } else {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        svt_mcd_dfttest_ctx_destroy(&temp_ctx);
        if (rc == MCD_SUCCESS && dcfg->mask) {
            rc = svt_mcd_prefilter_mask_merge_ex(src_planes,
                                                 dst_planes,
                                                 dst_planes,
                                                 n_planes,
                                                 x_ss,
                                                 y_ss,
                                                 bitdepth,
                                                 s ? s->full_range : false,
                                                 s ? s->chroma_sample_position : 0u);
        }
        return rc;
    }
    if (spec->kind == MCD_FILT_CAS) {
        const McdCasCfg* ccfg = &spec->u.cas;
        for (uint32_t p = 0; p < n_planes; ++p) {
            if (ccfg->plane_mask & (1u << p)) {
                int rc = svt_mcd_cas_plane(&src_planes[p], &dst_planes[p], ccfg->sharpness, bitdepth);
                if (rc != MCD_SUCCESS) {
                    return rc;
                }
            } else {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        return MCD_SUCCESS;
    }
    if (spec->kind == MCD_FILT_TBILATERAL) {
        const McdTbilCfg* tcfg     = &spec->u.tbil;
        McdTbilCtx*       temp_ctx = NULL;
        const McdTbilCtx* use_ctx  = (cached_tbil && cached_tbil->bitdepth == bitdepth) ? cached_tbil : NULL;
        if (!use_ctx) {
            if (svt_mcd_tbil_ctx_create(tcfg, bitdepth, &temp_ctx) != MCD_SUCCESS) {
                return MCD_ERR_NOMEM;
            }
            use_ctx = temp_ctx;
        }
        int rc = MCD_SUCCESS;
        for (uint32_t p = 0; p < n_planes; ++p) {
            if (tcfg->plane_mask & (1u << p)) {
                rc = svt_mcd_tbil_plane_with_ctx(use_ctx, p, &src_planes[p], &dst_planes[p]);
                if (rc != MCD_SUCCESS) {
                    break;
                }
            } else {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        svt_mcd_tbil_ctx_destroy(&temp_ctx);
        return rc;
    }
    if (spec->kind == MCD_FILT_FULLRANGE) {
        return svt_mcd_prefilter_full_range(src_planes,
                                            dst_planes,
                                            n_planes,
                                            bitdepth,
                                            s ? s->full_range : false,
                                            spec->u.fullrange.slope,
                                            spec->u.fullrange.smooth);
    }
    for (uint32_t p = 0; p < n_planes; ++p) {
        mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
    }
    return MCD_SUCCESS;
}

// dst_planes may alias src_planes
static int mcd_run_spatial_branch(const SvtMcdState* s, const McdFilterBranch* branch, McdDftCtx* const* dft_ctxs,
                                  McdTbilCtx* const* tbil_ctxs, const McdPlane* src_planes, McdPlane* dst_planes,
                                  uint32_t n_planes, uint32_t x_ss, uint32_t y_ss, uint32_t bitdepth) {
    if (branch->count == 0) {
        if (src_planes != dst_planes) {
            for (uint32_t p = 0; p < n_planes; ++p) {
                mcd_copy_plane_core(&src_planes[p], &dst_planes[p]);
            }
        }
        return MCD_SUCCESS;
    }

    void*    tmp_base[2][3] = {{0}};
    McdPlane tmp_pl[2][3];
    int      rc = MCD_SUCCESS;

    const bool     in_place  = (src_planes == dst_planes);
    const uint32_t need_tmps = (branch->count > 1 || in_place) ? (branch->count > 1 ? 2u : 1u) : 0u;
    for (uint32_t t = 0; t < need_tmps; ++t) {
        for (uint32_t p = 0; p < n_planes; ++p) {
            const size_t esz   = src_planes[p].highbd ? sizeof(uint16_t) : sizeof(uint8_t);
            const size_t bytes = (size_t)src_planes[p].w * src_planes[p].h * esz;
            EB_MALLOC_NO_CHECK(tmp_base[t][p], bytes);
            if (!tmp_base[t][p]) {
                rc = MCD_ERR_NOMEM;
                goto cleanup;
            }
            tmp_pl[t][p].w      = src_planes[p].w;
            tmp_pl[t][p].h      = src_planes[p].h;
            tmp_pl[t][p].stride = src_planes[p].w;
            tmp_pl[t][p].highbd = src_planes[p].highbd;
            tmp_pl[t][p].data   = tmp_base[t][p];
        }
    }

    const McdPlane* cur_in = src_planes;
    for (uint32_t i = 0; i < branch->count; ++i) {
        const bool is_last = (i + 1 == branch->count);
        McdPlane*  cur_out = (is_last && !in_place) ? dst_planes : tmp_pl[i & 1u];
        rc                 = mcd_run_spatial_filter(s,
                                                    &branch->filters[i],
                                                    dft_ctxs ? dft_ctxs[i] : NULL,
                                                    tbil_ctxs ? tbil_ctxs[i] : NULL,
                                                    cur_in,
                                                    cur_out,
                                                    n_planes,
                                                    x_ss,
                                                    y_ss,
                                                    bitdepth);
        if (rc != MCD_SUCCESS) {
            goto cleanup;
        }
        cur_in = cur_out;
    }
    if (in_place) {
        for (uint32_t p = 0; p < n_planes; ++p) {
            mcd_copy_plane_core(&cur_in[p], &dst_planes[p]);
        }
    }

cleanup:
    for (uint32_t t = 0; t < 2; ++t) {
        for (uint32_t p = 0; p < 3; ++p) {
            EB_FREE(tmp_base[t][p]);
        }
    }
    return rc;
}

// caller MUST hold b->build_mutex
static int mcd_bufs_build_pre_locked(const SvtMcdState* s, McdBufs* b) {
    McdFrame* fr = &b->frame;
    if (fr->pre_done) {
        return MCD_SUCCESS;
    }
    int rc = MCD_SUCCESS;
    if (s->pipe.pre.count > 0) {
        rc = mcd_run_spatial_branch(s,
                                    &s->pipe.pre,
                                    s->pre_dft_ctx,
                                    s->pre_tbil_ctx,
                                    fr->planes,
                                    fr->planes,
                                    fr->num_planes,
                                    fr->x_ss,
                                    fr->y_ss,
                                    fr->bitdepth);
    }
    if (rc == MCD_SUCCESS) {
        fr->pre_done = true;
    }
    return rc;
}

static int mcd_bufs_build_pre(const SvtMcdState* s, McdBufs* b) {
    svt_block_on_mutex(b->build_mutex);
    int rc = mcd_bufs_build_pre_locked(s, b);
    svt_release_mutex(b->build_mutex);
    return rc;
}

static uint32_t mcd_aligned_luma_w(const SvtMcdState* s, uint32_t w0) {
    uint32_t w_aln = mcd_block_aligned_dim(w0,
                                           (uint32_t)s->pipe.analyse.blksize,
                                           (uint32_t)s->pipe.analyse.overlap);
    for (uint32_t r = 0; r < s->pipe.num_recalc; ++r) {
        const uint32_t rw = mcd_block_aligned_dim(
            w0, (uint32_t)s->pipe.recalc[r].blksize, (uint32_t)s->pipe.recalc[r].overlap);
        if (rw > w_aln) {
            w_aln = rw;
        }
    }
    return w_aln;
}

static uint32_t mcd_aligned_luma_h(const SvtMcdState* s, uint32_t h0) {
    const int32_t  abh   = s->pipe.analyse.blksizev > 0 ? s->pipe.analyse.blksizev : s->pipe.analyse.blksize;
    const int32_t  aov   = s->pipe.analyse.overlapv;
    uint32_t       h_aln = mcd_block_aligned_dim(h0, (uint32_t)abh, (uint32_t)aov);
    for (uint32_t r = 0; r < s->pipe.num_recalc; ++r) {
        const int32_t  rbh = s->pipe.recalc[r].blksizev > 0 ? s->pipe.recalc[r].blksizev : s->pipe.recalc[r].blksize;
        const int32_t  rov = s->pipe.recalc[r].overlapv;
        const uint32_t rh  = mcd_block_aligned_dim(h0, (uint32_t)rbh, (uint32_t)rov);
        if (rh > h_aln) {
            h_aln = rh;
        }
    }
    return h_aln;
}

static int mcd_bufs_build_search_locked(SvtMcdState* s, McdBufs* b) {
    McdFrame* fr = &b->frame;
    int       rc = mcd_bufs_build_pre_locked(s, b);
    if (rc != MCD_SUCCESS) {
        return rc;
    }
    if (fr->prefiltered && fr->pyr_valid) {
        return MCD_SUCCESS;
    }

    const uint32_t w0_aln = mcd_aligned_luma_w(s, fr->planes[0].w);
    const uint32_t h0_aln = mcd_aligned_luma_h(s, fr->planes[0].h);
    if (!fr->prefiltered) {
        // prior failed attempt may have left partial buffers
        mcd_bufs_free_caches(b);
        McdPlane fvis[3];
        for (uint32_t p = 0; p < fr->num_planes; ++p) {
            const uint32_t w_aln_p = (p > 0u) ? (w0_aln >> fr->x_ss) : w0_aln;
            const uint32_t h_aln_p = (p > 0u) ? (h0_aln >> fr->y_ss) : h0_aln;
            uint32_t       phpad   = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_h >> fr->x_ss) : s->pad_search_h;
            uint32_t       pvpad   = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_v >> fr->y_ss) : s->pad_search_v;
            if (phpad == 0u) phpad = 1u;
            if (pvpad == 0u) pvpad = 1u;
            rc = mcd_alloc_padded_plane(
                w_aln_p, h_aln_p, fr->planes[p].highbd, &fr->fplanes[p], &b->fplane_buf[p], phpad, pvpad);
            if (rc) {
                return rc;
            }
            fvis[p]        = fr->fplanes[p];
            fvis[p].w      = fr->planes[p].w;
            fvis[p].h      = fr->planes[p].h;
        }
        rc = mcd_run_spatial_branch(s,
                                    &s->pipe.search,
                                    s->search_dft_ctx,
                                    s->search_tbil_ctx,
                                    fr->planes,
                                    fvis,
                                    fr->num_planes,
                                    fr->x_ss,
                                    fr->y_ss,
                                    fr->bitdepth);
        if (rc) {
            return rc;
        }
        for (uint32_t p = 0; p < fr->num_planes; ++p) {
            uint32_t phpad = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_h >> fr->x_ss) : s->pad_search_h;
            uint32_t pvpad = (p > 0u && fr->num_planes > 1u) ? (s->pad_search_v >> fr->y_ss) : s->pad_search_v;
            if (phpad == 0u) phpad = 1u;
            if (pvpad == 0u) pvpad = 1u;
            mcd_extend_and_replicate(&fr->fplanes[p], fr->planes[p].w, fr->planes[p].h, phpad, pvpad);
        }
        fr->prefiltered = true;
    }

    if (!fr->pyr_valid) {
        const uint32_t max_levels   = s->pipe.super_search.onelevel ? 1u : 12u;
        const int32_t  abh          = s->pipe.analyse.blksizev > 0 ? s->pipe.analyse.blksizev : s->pipe.analyse.blksize;
        const uint32_t n_planes_pyr = (s->pipe.super_search.chroma && fr->num_planes == 3u) ? 3u : 1u;
        rc                          = svt_mcd_pyramid_create_mvu(fr->fplanes,
                                                                 n_planes_pyr,
                                                                 fr->x_ss,
                                                                 fr->y_ss,
                                                                 (uint32_t)s->pipe.analyse.blksize,
                                                                 (uint32_t)abh,
                                                                 s->pad_search_h,
                                                                 s->pad_search_v,
                                                                 max_levels,
                                                                 s->pipe.super_search.rfilter,
                                                                 (McdPyramid**)&fr->pyr);
        if (rc) {
            return rc;
        }
        fr->pyr_valid = true;
    }
    return MCD_SUCCESS;
}

static int mcd_bufs_build_search(SvtMcdState* s, McdBufs* b) {
    svt_block_on_mutex(b->build_mutex);
    const int rc = mcd_bufs_build_search_locked(s, b);
    svt_release_mutex(b->build_mutex);
    return rc;
}

static int mcd_bufs_build_me_pel_locked(SvtMcdState* s, McdBufs* b) {
    if (b->frame.me_pel_valid) {
        return MCD_SUCCESS;
    }
    const McdPlane* src         = b->frame.prefiltered ? b->frame.fplanes : b->frame.planes;
    const uint32_t  n_planes_me = (s->pipe.super_search.chroma && b->frame.num_planes == 3u) ? 3u : 1u;
    const McdPlane* borrow      = (b->fplane_buf[0] != NULL) ? b->frame.fplanes : NULL;
    const int       rc          = svt_mcd_pelset_create_mvu(src,
                                                            n_planes_me,
                                                            b->frame.x_ss,
                                                            b->frame.y_ss,
                                                            b->frame.bitdepth,
                                                            s->pad_search_h,
                                                            s->pad_search_v,
                                                            (uint32_t)s->pipe.super_search.pel,
                                                            s->pipe.super_search.sharp,
                                                            borrow,
                                                            (McdPelSet**)&b->frame.me_pel);
    if (rc == MCD_SUCCESS) {
        b->frame.me_pel_valid = true;
    }
    return rc;
}

static int mcd_bufs_build_pel(SvtMcdState* s, McdBufs* b) {
    int rc = MCD_SUCCESS;
    svt_block_on_mutex(b->build_mutex);
    rc = mcd_bufs_build_pre_locked(s, b);
    if (rc != MCD_SUCCESS) {
        svt_release_mutex(b->build_mutex);
        return rc;
    }
    if (!b->frame.pel_valid) {
        const bool can_share =
            s->share_search_comp_pel && (s->pipe.super_search.chroma || b->frame.num_planes == 1u);
        if (can_share) {
            rc = mcd_bufs_build_search_locked(s, b);
            if (rc == MCD_SUCCESS) {
                rc = mcd_bufs_build_me_pel_locked(s, b);
            }
            if (rc == MCD_SUCCESS) {
                b->frame.pel          = b->frame.me_pel;
                b->frame.pel_valid    = true;
                b->frame.pel_aliased  = true;
                b->frame.comp_applied = false;
            }
            svt_release_mutex(b->build_mutex);
            return rc;
        }

        const uint32_t w0_aln    = mcd_aligned_luma_w(s, b->frame.planes[0].w);
        const uint32_t h0_aln    = mcd_aligned_luma_h(s, b->frame.planes[0].h);
        const bool     need_comp = (s->pipe.comp.count > 0);
        const bool     need_aln =
            (w0_aln != b->frame.planes[0].w) || (h0_aln != b->frame.planes[0].h);
        const McdPlane* pel_src     = b->frame.planes;
        void*           comp_buf[3] = {0};
        McdPlane        comp_pl[3];

        if (need_comp || need_aln) {
            McdPlane cvis[3];
            for (uint32_t p = 0; p < b->frame.num_planes; ++p) {
                const uint32_t w_aln_p = (p > 0u) ? (w0_aln >> b->frame.x_ss) : w0_aln;
                const uint32_t h_aln_p = (p > 0u) ? (h0_aln >> b->frame.y_ss) : h0_aln;
                const size_t   esz     = b->frame.planes[p].highbd ? sizeof(uint16_t) : sizeof(uint8_t);
                const size_t   bytes   = (size_t)w_aln_p * h_aln_p * esz;
                EB_MALLOC_NO_CHECK(comp_buf[p], bytes);
                if (!comp_buf[p]) {
                    rc = MCD_ERR_NOMEM;
                    break;
                }
                comp_pl[p]        = b->frame.planes[p];
                comp_pl[p].w      = w_aln_p;
                comp_pl[p].h      = h_aln_p;
                comp_pl[p].stride = w_aln_p;
                comp_pl[p].data   = comp_buf[p];
                cvis[p]           = comp_pl[p];
                cvis[p].w         = b->frame.planes[p].w;
                cvis[p].h         = b->frame.planes[p].h;
            }
            if (rc == MCD_SUCCESS) {
                rc = mcd_run_spatial_branch(s,
                                            &s->pipe.comp,
                                            s->comp_dft_ctx,
                                            s->comp_tbil_ctx,
                                            b->frame.planes,
                                            cvis,
                                            b->frame.num_planes,
                                            b->frame.x_ss,
                                            b->frame.y_ss,
                                            b->frame.bitdepth);
            }
            if (rc == MCD_SUCCESS) {
                for (uint32_t p = 0; p < b->frame.num_planes; ++p) {
                    mcd_extend_and_replicate(&comp_pl[p], b->frame.planes[p].w, b->frame.planes[p].h, 0u, 0u);
                }
                pel_src = comp_pl;
            }
        }
        if (rc == MCD_SUCCESS) {
            rc = svt_mcd_pelset_create_mvu(pel_src,
                                           b->frame.num_planes,
                                           b->frame.x_ss,
                                           b->frame.y_ss,
                                           b->frame.bitdepth,
                                           s->pad_comp_h,
                                           s->pad_comp_v,
                                           (uint32_t)s->pipe.super_comp.pel,
                                           s->pipe.super_comp.sharp,
                                           NULL,
                                           (McdPelSet**)&b->frame.pel);
        }
        for (uint32_t p = 0; p < 3; ++p) {
            EB_FREE(comp_buf[p]);
        }
        if (rc == MCD_SUCCESS) {
            b->frame.pel_valid    = true;
            b->frame.pel_aliased  = false;
            b->frame.comp_applied = need_comp;
        }
    }
    svt_release_mutex(b->build_mutex);
    return rc;
}

// built at the analyze-grid margin; recalculate clamps to its smaller margin, bit-identical to a local build
static int mcd_bufs_build_me_pel(SvtMcdState* s, McdBufs* b) {
    svt_block_on_mutex(b->build_mutex);
    const int rc = mcd_bufs_build_me_pel_locked(s, b);
    svt_release_mutex(b->build_mutex);
    return rc;
}

// posts the buffer to the eager helper FIFO; helpers run the same builders as the lazy path
// locking: queue state under s->mutex, builds without it; one token per job
// lifetime: a queued buffer holds one extra ref until its job completes; at most once per completion
// s->mutex held; takes a ref the completing helper drops
static void mcd_build_post(SvtMcdState* s, McdBufs* b) {
    if (s->build_threads_n == 0) {
        return;
    }
    if (b->build_queued) {
        return; // one job per buffer between completions
    }
    b->build_queued = true;
    b->build_next   = NULL;
    if (s->build_tail) {
        s->build_tail->build_next = b;
    } else {
        s->build_head = b;
    }
    s->build_tail = b;
    ++b->refs; // job ref
    svt_post_semaphore(s->build_semaphore);
}

// one token per queued job; shutdown posts one extra token per live thread so an empty queue means poke
static THREAD_FUNC_RETURN mcd_build_thread(void* arg) {
    SvtMcdState* s = (SvtMcdState*)arg;
    for (;;) {
        svt_block_on_semaphore(s->build_semaphore);
        mcd_lock(s);
        McdBufs* b = s->build_head;
        if (!b) {
            mcd_unlock(s);
            break; // empty queue => shutdown poke
        }
        s->build_head = b->build_next;
        if (!s->build_head) {
            s->build_tail = NULL;
        }
        b->build_next = NULL;
        mcd_unlock(s);

        // heavy part, outside state mutex; failure leaves flags false, lazy retry
        int rc = mcd_bufs_build_pre(s, b);
        if (rc == MCD_SUCCESS) {
            rc = mcd_bufs_build_search(s, b);
        }
        if (rc == MCD_SUCCESS) {
            rc = mcd_bufs_build_pel(s, b);
        }
        if (rc == MCD_SUCCESS) {
            rc = mcd_bufs_build_me_pel(s, b);
        }

        mcd_lock(s);
        b->build_queued = false;
        mcd_bufs_unref(s, b);
        mcd_unlock(s);
    }
    return 0;
}

// mutex NOT held on entry; drains the queue, joins helpers, releases leftovers
static void mcd_build_stop(SvtMcdState* s) {
    mcd_lock(s);
    s->build_shutdown = true;
    mcd_unlock(s);
    // one poke per live thread
    for (uint32_t i = 0; i < s->build_threads_n; ++i) {
        svt_post_semaphore(s->build_semaphore);
    }
    for (uint32_t i = 0; i < s->build_threads_n; ++i) {
        EB_DESTROY_THREAD(s->build_threads[i]);
    }
    s->build_threads_n = 0;
    // defensive: helpers normally drained it; never leak refs
    mcd_lock(s);
    while (s->build_head) {
        McdBufs* b      = s->build_head;
        s->build_head   = b->build_next;
        b->build_next   = NULL;
        b->build_queued = false;
        mcd_bufs_unref(s, b);
    }
    s->build_tail = NULL;
    mcd_unlock(s);
    EB_DESTROY_SEMAPHORE(s->build_semaphore);
    s->build_semaphore = NULL;
}

// runs outside s->mutex (pop refs keep buffers alive); MCD_ERR_PARAM = nothing to denoise, other MCD = picture untouched
static int mcd_denoise_center(SvtMcdState* s, McdPopped* pop) {
    McdBufs*  center = pop->center;
    McdFrame* fr     = &center->frame;
    int       rc     = mcd_bufs_build_pre(s, center);
    if (rc == MCD_SUCCESS) {
        rc = mcd_bufs_build_search(s, center);
    }
    if (rc) {
        return rc;
    }

    const McdFrame*    refs[2 * MCD_MAX_TR];
    const McdMeResult* results[2 * MCD_MAX_TR];
    McdMeResult*       own[2 * MCD_MAX_TR];
    int32_t            ref_deltas[2 * MCD_MAX_TR];
    uint32_t           n_refs = 0;

    // past neighbours first, then future (module-expected order)
    for (uint32_t i = 0; i < pop->n_neigh; ++i) {
        McdBufs* neigh = pop->neigh[i];
        if (neigh->frame.planes[0].w != fr->planes[0].w || neigh->frame.planes[0].h != fr->planes[0].h ||
            neigh->frame.bitdepth != fr->bitdepth || neigh->frame.x_ss != fr->x_ss || neigh->frame.y_ss != fr->y_ss ||
            neigh->frame.num_planes != fr->num_planes) {
            continue; // dynamic format/resolution mismatch: skip this neighbour
        }
        rc = mcd_bufs_build_search(s, neigh);
        if (rc == MCD_SUCCESS) {
            rc = mcd_bufs_build_pel(s, neigh);
        }
        if (rc == MCD_SUCCESS) {
            rc = mcd_bufs_build_me_pel(s, neigh);
        }
        if (rc) {
            goto fail;
        }
        // recycle dead neighbour pixels; revalidated under build_mutex to avoid a C11 race
        mcd_lock(s);
        mcd_bufs_maybe_recycle_pix(s, neigh);
        mcd_unlock(s);
        McdMeResult* res = NULL;
        rc               = svt_mcd_me_analyze_cfg(
            fr, &neigh->frame, pop->neigh_delta[i], &s->pipe.analyse, &s->pipe.degrain, pop->me_scratch, &res);
        for (uint32_t r = 0; rc == MCD_SUCCESS && r < s->pipe.num_recalc; ++r) {
            rc = svt_mcd_me_recalculate_cfg(
                fr, &neigh->frame, &s->pipe.recalc[r], &s->pipe.degrain, pop->me_scratch, res);
        }
        if (rc) {
            SVT_WARN("MC denoiser: motion analysis failed for picture %" PRIu64 " delta=%d (rc=%d), skipping ref\n",
                     pop->picture_number,
                     pop->neigh_delta[i],
                     rc);
            svt_mcd_me_result_free(&res);
            continue;
        }
        refs[n_refs]       = &neigh->frame;
        results[n_refs]    = res;
        own[n_refs]        = res;
        ref_deltas[n_refs] = pop->neigh_delta[i];
        ++n_refs;
    }

    if (n_refs == 0 && s->pipe.pre.count == 0) {
        return MCD_ERR_PARAM; // no neighbours and no pre-filter
    }

    {
        McdPlane dst[3];
        for (uint32_t p = 0; p < fr->num_planes; ++p) {
            const size_t esz = fr->planes[p].highbd ? sizeof(uint16_t) : sizeof(uint8_t);
            if (!center->out_buf[p]) {
                // uninitialized ok: degrain writes every sample before write-back, else never read
                EB_MALLOC_NO_CHECK(center->out_buf[p], (size_t)fr->planes[p].w * fr->planes[p].h * esz);
            }
            if (!center->out_buf[p]) {
                rc = MCD_ERR_NOMEM;
                goto fail;
            }
            dst[p].w      = fr->planes[p].w;
            dst[p].h      = fr->planes[p].h;
            dst[p].stride = fr->planes[p].w;
            dst[p].highbd = fr->planes[p].highbd;
            dst[p].data   = center->out_buf[p];
        }

        rc = svt_mcd_degrain_frame_cfg_cached(fr, refs, results, ref_deltas, n_refs, &s->pipe.degrain, s->ov_cache, dst);
        if (rc == MCD_SUCCESS) {
            mcd_write_back(center, pop->pcs->enhanced_pic);
        }
    }

fail:
    for (uint32_t i = 0; i < n_refs; ++i) {
        svt_mcd_me_result_free(&own[i]);
    }
    return rc;
}

EbErrorType svt_mcd_state_create(void** state_ptr, const EbSvtAv1EncConfiguration* cfg) {
    SvtMcdState* s = NULL;

    *state_ptr = NULL;
    EB_MALLOC(s, sizeof(*s));
    memset(s, 0, sizeof(*s));

    {
        char        errbuf[256] = {0};
        EbErrorType prc         = svt_mcd_pipeline_resolve(cfg, &s->pipe, errbuf, sizeof(errbuf));
        if (prc != EB_ErrorNone) {
            SVT_ERROR("mc-denoise pipeline error: %s\n", errbuf[0] ? errbuf : "invalid configuration");
            EB_FREE(s);
            return prc;
        }
    }

    s->pad_search_h = (uint32_t)s->pipe.super_search.hpad;
    s->pad_search_v = (uint32_t)s->pipe.super_search.vpad;
    s->pad_comp_h   = (uint32_t)s->pipe.super_comp.hpad;
    s->pad_comp_v   = (uint32_t)s->pipe.super_comp.vpad;
    s->share_search_comp_pel =
        (s->pipe.search.count == 0 && s->pipe.comp.count == 0 &&
         s->pipe.super_search.pel == s->pipe.super_comp.pel &&
         s->pipe.super_search.sharp == s->pipe.super_comp.sharp &&
         s->pipe.super_search.hpad == s->pipe.super_comp.hpad &&
         s->pipe.super_search.vpad == s->pipe.super_comp.vpad &&
         s->pipe.super_search.chroma == s->pipe.super_comp.chroma);
    s->full_range             = (cfg->color_range == EB_CR_FULL_RANGE);
    s->chroma_sample_position = (uint32_t)cfg->chroma_sample_position;

    s->ring_len = 2u * (uint32_t)s->pipe.degrain.tr + 1u;
    EB_MALLOC_NO_CHECK(s->ring, sizeof(McdSlot) * s->ring_len);
    if (!s->ring) {
        EB_FREE(s);
        return EB_ErrorInsufficientResources;
    }
    memset(s->ring, 0, sizeof(McdSlot) * s->ring_len);

    s->hold_count   = 0;
    s->newest_valid = false;
    s->in_flight    = 0;

    if (!mcd_lock_init(s)) {
        EB_FREE(s->ring);
        EB_FREE(s);
        return EB_ErrorInsufficientResources;
    }
    s->done_semaphore = svt_create_semaphore(0, 0x7FFFFFFF);
    EB_NO_THROW_ADD_MEM(s->done_semaphore, 1, EB_SEMAPHORE);
    if (!s->done_semaphore) {
        mcd_lock_destroy(s);
        EB_FREE(s->ring);
        EB_FREE(s);
        return EB_ErrorInsufficientResources;
    }

    EbErrorType rc = svt_mcd_overlap_cache_create(&s->ov_cache) == MCD_SUCCESS
        ? EB_ErrorNone
        : EB_ErrorInsufficientResources;
    if (rc == EB_ErrorNone) {
        const uint32_t bd = cfg->encoder_bit_depth >= 8 ? cfg->encoder_bit_depth : 8u;
        for (uint32_t i = 0; rc == EB_ErrorNone && i < s->pipe.pre.count; ++i) {
            if (s->pipe.pre.filters[i].kind == MCD_FILT_DFTTEST &&
                svt_mcd_dfttest_ctx_create_cfg(&s->pipe.pre.filters[i].u.dft, &s->pre_dft_ctx[i]) != MCD_SUCCESS) {
                rc = EB_ErrorInsufficientResources;
            } else if (s->pipe.pre.filters[i].kind == MCD_FILT_TBILATERAL &&
                       svt_mcd_tbil_ctx_create(&s->pipe.pre.filters[i].u.tbil, bd, &s->pre_tbil_ctx[i]) !=
                           MCD_SUCCESS) {
                rc = EB_ErrorInsufficientResources;
            }
        }
        for (uint32_t i = 0; rc == EB_ErrorNone && i < s->pipe.search.count; ++i) {
            if (s->pipe.search.filters[i].kind == MCD_FILT_DFTTEST &&
                svt_mcd_dfttest_ctx_create_cfg(&s->pipe.search.filters[i].u.dft, &s->search_dft_ctx[i]) !=
                    MCD_SUCCESS) {
                rc = EB_ErrorInsufficientResources;
            } else if (s->pipe.search.filters[i].kind == MCD_FILT_TBILATERAL &&
                       svt_mcd_tbil_ctx_create(&s->pipe.search.filters[i].u.tbil, bd, &s->search_tbil_ctx[i]) !=
                           MCD_SUCCESS) {
                rc = EB_ErrorInsufficientResources;
            }
        }
        for (uint32_t i = 0; rc == EB_ErrorNone && i < s->pipe.comp.count; ++i) {
            if (s->pipe.comp.filters[i].kind == MCD_FILT_DFTTEST &&
                svt_mcd_dfttest_ctx_create_cfg(&s->pipe.comp.filters[i].u.dft, &s->comp_dft_ctx[i]) != MCD_SUCCESS) {
                rc = EB_ErrorInsufficientResources;
            } else if (s->pipe.comp.filters[i].kind == MCD_FILT_TBILATERAL &&
                       svt_mcd_tbil_ctx_create(&s->pipe.comp.filters[i].u.tbil, bd, &s->comp_tbil_ctx[i]) !=
                           MCD_SUCCESS) {
                rc = EB_ErrorInsufficientResources;
            }
        }
    }
    if (rc != EB_ErrorNone) {
        for (uint32_t i = 0; i < MCD_MAX_BRANCH_FILTERS; ++i) {
            svt_mcd_dfttest_ctx_destroy(&s->pre_dft_ctx[i]);
            svt_mcd_dfttest_ctx_destroy(&s->search_dft_ctx[i]);
            svt_mcd_dfttest_ctx_destroy(&s->comp_dft_ctx[i]);
            svt_mcd_tbil_ctx_destroy(&s->pre_tbil_ctx[i]);
            svt_mcd_tbil_ctx_destroy(&s->search_tbil_ctx[i]);
            svt_mcd_tbil_ctx_destroy(&s->comp_tbil_ctx[i]);
        }
        svt_mcd_overlap_cache_destroy(&s->ov_cache);
        EB_DESTROY_SEMAPHORE(s->done_semaphore);
        mcd_lock_destroy(s);
        EB_FREE(s->ring);
        EB_FREE(s);
        *state_ptr = NULL;
        return rc;
    }

    // respect --lp 1 (single-thread mode): run cache build inline without helper threads
    if (cfg->level_of_parallelism != 1) {
        // helper spawn failure degrades to the lazy path; mcd_build_stop winds down
        s->build_semaphore = svt_create_semaphore(0, 0x7FFFFFFF);
        EB_NO_THROW_ADD_MEM(s->build_semaphore, 1, EB_SEMAPHORE);
        if (s->build_semaphore) {
            for (uint32_t i = 0; i < MCD_BUILD_THREADS; ++i) {
                char name[16];
                svt_format_thread_name(name, sizeof(name), "mcd_build", i);
                // raw create + EB_NO_THROW_ADD_MEM (not EB_CREATE_THREAD_NAMED, which fails state creation); matches kernel_dispatch.c:60-64
                s->build_threads[i] = svt_create_thread(mcd_build_thread, s, name);
                EB_NO_THROW_ADD_MEM(s->build_threads[i], 1, EB_THREAD);
                if (!s->build_threads[i]) {
                    break;
                }
                ++s->build_threads_n;
            }
        }
        if (s->build_threads_n < MCD_BUILD_THREADS) {
            mcd_build_stop(s);
        }
    }

    *state_ptr = s;
    return EB_ErrorNone;
}

void svt_mcd_state_destroy(void** state_ptr) {
    SvtMcdState* s = (SvtMcdState*)*state_ptr;
    if (!s) {
        return;
    }
    // wait out in-flight denoises (normally already joined); each posts once
    mcd_lock(s);
    s->closing = true;
    while (s->in_flight > 0) {
        mcd_unlock(s);
        // token is the wakeup; do not decrement again (would race live denoises)
        svt_block_on_semaphore(s->done_semaphore);
        mcd_lock(s);
    }
    while (s->in_copy > 0) {
        mcd_wait_wm(s);
    }
    mcd_unlock(s);

    // stop helpers only with no denoise in flight: a denoise may wait on a running build; a helper never waits on a denoise
    mcd_build_stop(s);

    for (uint32_t i = 0; i < s->ring_len; ++i) {
        mcd_bufs_unref(s, s->ring[i].buf);
        s->ring[i].buf = NULL;
    }
    while (s->free_bufs) {
        McdBufs* b   = s->free_bufs;
        s->free_bufs = b->build_next;
        b->build_next = NULL;
        mcd_bufs_destroy(b);
    }
    s->free_bufs_n = 0;
    for (uint32_t i = 0; i < s->me_pool_n; ++i) {
        svt_mcd_me_scratch_destroy(&s->me_pool[i]);
    }
    s->me_pool_n = 0;
    for (uint32_t p = 0; p < 3; ++p) {
        for (uint32_t i = 0; i < s->pix_pool_n[p]; ++i) {
            EB_FREE(s->pix_pool[p][i]);
            s->pix_pool[p][i]       = NULL;
            s->pix_pool_bytes[p][i] = 0;
        }
        s->pix_pool_n[p] = 0;
    }
    svt_mcd_overlap_cache_destroy(&s->ov_cache);
    EB_DESTROY_SEMAPHORE(s->done_semaphore);
    EB_FREE(s->ring);
    mcd_lock_destroy(s);
    for (uint32_t i = 0; i < MCD_MAX_BRANCH_FILTERS; ++i) {
        svt_mcd_dfttest_ctx_destroy(&s->pre_dft_ctx[i]);
        svt_mcd_dfttest_ctx_destroy(&s->search_dft_ctx[i]);
        svt_mcd_dfttest_ctx_destroy(&s->comp_dft_ctx[i]);
        svt_mcd_tbil_ctx_destroy(&s->pre_tbil_ctx[i]);
        svt_mcd_tbil_ctx_destroy(&s->search_tbil_ctx[i]);
        svt_mcd_tbil_ctx_destroy(&s->comp_tbil_ctx[i]);
    }
    EB_FREE(s);
    *state_ptr = NULL;
}

// s->mutex held; refs center + settled neighbours in past-then-future order
static void mcd_pop_resolve(SvtMcdState* s, McdPopped* pop) {
    pop->center  = NULL;
    pop->n_neigh = 0;
    {
        McdBufs* b = s->ring[pop->picture_number % s->ring_len].buf;
        if (b && b->valid && b->picture_number == pop->picture_number) {
            ++b->refs;
            pop->center = b;
        }
    }
    for (int32_t pass = 0; pass < 2; ++pass) {
        for (uint32_t d = 1; d <= s->pipe.degrain.tr; ++d) {
            const int64_t neigh_num = (int64_t)pop->picture_number + (pass == 0 ? -(int64_t)d : (int64_t)d);
            if (neigh_num < 0) {
                continue; // start of stream: fewer refs
            }
            McdBufs* cand = s->ring[(uint64_t)neigh_num % s->ring_len].buf;
            if (cand && cand->valid && cand->picture_number == (uint64_t)neigh_num && cand != pop->center) {
                ++cand->refs;
                pop->neigh[pop->n_neigh]       = cand;
                pop->neigh_delta[pop->n_neigh] = (pass == 0) ? (int32_t)d : -(int32_t)d;
                ++pop->n_neigh;
            }
        }
    }
    pop->me_scratch = mcd_me_pool_take(s);
    ++s->in_flight;
}

static void mcd_hold_push(SvtMcdState* s, EbObjectWrapper* wrapper, struct PictureParentControlSet* pcs,
                          uint64_t picture_number) {
    uint32_t pos = s->hold_count;
    while (pos > 0 && s->hold[pos - 1].picture_number > picture_number) {
        s->hold[pos] = s->hold[pos - 1];
        --pos;
    }
    s->hold[pos].wrapper        = wrapper;
    s->hold[pos].pcs            = pcs;
    s->hold[pos].picture_number = picture_number;
    ++s->hold_count;
}

static void mcd_release_head(SvtMcdState* s, EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs,
                             uint32_t* n_out);

// never emits past the caller's output array
static void mcd_release_ready_heads(SvtMcdState* s, EbObjectWrapper** out_wrappers,
                                    struct PictureParentControlSet** out_pcs, uint32_t* n_out) {
    while (s->hold_count > 0 && *n_out < SVT_MCD_MAX_EMITTED && s->watermark_valid &&
           s->hold[0].picture_number + s->pipe.degrain.tr <= s->watermark) {
        mcd_release_head(s, out_wrappers, out_pcs, n_out);
    }
}

// state mutex held; queue must be non-empty
static void mcd_hold_pop(SvtMcdState* s, McdPopped* pop) {
    McdHold* head       = &s->hold[0];
    pop->wrapper        = head->wrapper;
    pop->pcs            = head->pcs;
    pop->picture_number = head->picture_number;
    --s->hold_count;
    memmove(&s->hold[0], &s->hold[1], sizeof(McdHold) * s->hold_count);
    mcd_pop_resolve(s, pop);
}

// runs the denoise outside the state mutex, then finishes under it
static void mcd_release_popped(SvtMcdState* s, McdPopped* pop, EbObjectWrapper** out_wrappers,
                               struct PictureParentControlSet** out_pcs, uint32_t* n_out) {
    mcd_unlock(s);

    int denoised = 0;
    if (pop->center && pop->pcs && pop->pcs->enhanced_pic) {
        const int rc = mcd_denoise_center(s, pop);
        // ERR_PARAM = undenoised pass-through (never retried), so recyclable too
        denoised = (rc == MCD_SUCCESS || rc == MCD_ERR_PARAM);
        if (rc != MCD_SUCCESS && rc != MCD_ERR_PARAM) {
            SVT_ERROR("MC denoiser: failed to denoise picture %" PRIu64 " (rc=%d), passing it through undenoised\n",
                      pop->picture_number,
                      rc);
        }
    }

    mcd_lock(s);

    mcd_me_pool_put(s, pop->me_scratch);
    if (pop->center) {
        // ERR_PARAM pass-through (never retried) makes pixel copies recyclable;
        // real failures keep ownership
        pop->center->denoised = denoised;
        mcd_bufs_maybe_recycle_pix(s, pop->center);
    }

    out_wrappers[*n_out] = pop->wrapper;
    out_pcs[*n_out]      = pop->pcs;
    ++(*n_out);
    --s->in_flight;
    svt_post_semaphore(s->done_semaphore);
    if (pop->center) {
        mcd_bufs_unref(s, pop->center);
    }
    for (uint32_t i = 0; i < pop->n_neigh; ++i) {
        mcd_bufs_unref(s, pop->neigh[i]);
    }
}

static void mcd_release_head(SvtMcdState* s, EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs,
                             uint32_t* n_out) {
    McdPopped pop;
    mcd_hold_pop(s, &pop);
    mcd_release_popped(s, &pop, out_wrappers, out_pcs, n_out);
}

// drain on the EOS-flagged pcs only; FIFO-ordered after every real picture, so tail neighbours match a serial arrival
static void mcd_eos_flush(SvtMcdState* s, EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs,
                          uint32_t* n_out) {
    uint32_t quota = SVT_MCD_MAX_EMITTED - *n_out;
    while (s->hold_count > 0 && quota > 0) {
        mcd_release_head(s, out_wrappers, out_pcs, n_out);
        --quota;
    }
}

// settle a number that passed the hook without a copy; ordered arrivals advance the watermark, out-of-order record a bit
static void mcd_settle_ordered(SvtMcdState* s, uint64_t picture_number) {
    bool changed = false;
    if (!s->watermark_valid) {
        if (picture_number == 0) {
            s->watermark       = 0;
            s->watermark_valid = true;
            changed            = true;
            // drain settles recorded before picture 0
            while (s->settled_bits & 1) {
                ++s->watermark;
                s->settled_bits >>= 1;
            }
        } else if (picture_number < 64) {
            s->settled_bits |= 1ull << picture_number;
        }
    } else if (picture_number > s->watermark) {
        const uint64_t prev = s->watermark;
        const uint64_t off  = picture_number - (s->watermark + 1);
        if (off < 64) {
            s->settled_bits |= 1ull << off;
        }
        while (s->settled_bits & 1) {
            ++s->watermark;
            s->settled_bits >>= 1;
        }
        changed = (s->watermark != prev);
    }
    if (changed) {
        mcd_signal_wm(s);
    }
}

uint32_t svt_mcd_pa_arrival(void* state, struct PictureParentControlSet* pcs, EbObjectWrapper* pcs_wrapper,
                            EbObjectWrapper** out_wrappers, struct PictureParentControlSet** out_pcs) {
    SvtMcdState*        s   = (SvtMcdState*)state;
    SequenceControlSet* scs = pcs->scs;
    uint32_t            n_out = 0;

    mcd_lock(s);

    // flush on the EOS-flagged pcs only; the terminating-flag fallback raced in-flight pictures (nondeterministic output / deadlocks)
    const bool eos = pcs->end_of_sequence_flag;
    // low-delay and single-frame AVIF disable future-frame holding; video/all-intra hold up to tr future frames so frame 0 is denoised
    const bool no_hold = (scs->static_config.pred_structure == LOW_DELAY) || scs->static_config.avif;

    if (!pcs->is_overlay) {
        // ordered arrival: fill in picture order so releases are PA-timing-independent; predecessor is always en route, so no deadlock
        while (s->watermark_valid ? s->watermark + 1 < pcs->picture_number : pcs->picture_number != 0) {
            mcd_wait_wm(s);
        }
        McdSlot* sl = &s->ring[pcs->picture_number % s->ring_len];
        // reuse the slot buffer iff only the slot holds it; else install fresh (never recycle under a reader)
        McdBufs* b = sl->buf;
        if (b && b->refs == 1) {
            mcd_bufs_reset(b);
        } else {
            if (b) {
                mcd_bufs_unref(s, b);
                sl->buf = NULL; // owning ref dropped; don't leave it dangling if alloc fails
            }
            b = mcd_bufs_alloc(s);
            if (!b) {
                // OOM: pass the picture through undenoised rather than drop it
                while (!no_hold && s->hold_count >= SVT_MCD_MAX_RELEASED && n_out < SVT_MCD_MAX_EMITTED) {
                    mcd_release_head(s, out_wrappers, out_pcs, &n_out);
                }
                if (!no_hold && s->hold_count < SVT_MCD_MAX_RELEASED) {
                    mcd_hold_push(s, pcs_wrapper, pcs, pcs->picture_number);
                } else {
                    out_wrappers[n_out] = pcs_wrapper;
                    out_pcs[n_out]      = pcs;
                    ++n_out;
                }
                mcd_settle_ordered(s, pcs->picture_number);
                mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
                if (eos && s->hold_count > 0) {
                    mcd_eos_flush(s, out_wrappers, out_pcs, &n_out);
                }
                mcd_unlock(s);
                return n_out;
            }
            sl->buf = b;
        }
        // pre-take pool buffers under state lock; copy runs outside it (ordered arrival gives slot exclusivity)
        {
            McdGeom      g;
            const size_t esz = pcs->enhanced_pic->bit_depth > 8 ? sizeof(uint16_t) : sizeof(uint8_t);
            mcd_geom_from_pic(&g, pcs->enhanced_pic, scs);
            const uint32_t np = g.has_chroma ? 3 : 1;
            for (uint32_t p = 0; p < np; ++p) {
                if (b->pix_buf[p] && b->pix_bytes[p] == (size_t)g.w[p] * g.h[p] * esz) {
                    continue; // already owned (reset path)
                }
                EB_FREE(b->pix_buf[p]);
                b->pix_buf[p]   = mcd_pix_pool_take(s, p, (size_t)g.w[p] * g.h[p] * esz);
                b->pix_bytes[p] = b->pix_buf[p] ? (size_t)g.w[p] * g.h[p] * esz : 0;
            }
        }
        // hold mode copies outside state lock; no-hold keeps the copy under it
        int copy_rc;
        if (no_hold) {
            copy_rc = mcd_bufs_copy_pixels(s, b, pcs->enhanced_pic, scs);
        } else {
            ++s->in_copy;
            mcd_unlock(s);
            copy_rc = mcd_bufs_copy_pixels(s, b, pcs->enhanced_pic, scs);
            mcd_lock(s);
            if (--s->in_copy == 0 && s->closing) {
                mcd_signal_wm(s);
            }
        }

        if (copy_rc == MCD_SUCCESS) {
            b->picture_number = pcs->picture_number;
            b->valid          = true;
            if (!s->newest_valid || pcs->picture_number > s->newest) {
                s->newest       = pcs->picture_number;
                s->newest_valid = true;
            }
            // ordered arrivals: watermark steps onto it
            mcd_settle_ordered(s, pcs->picture_number);

            // pixels are final, so overlap the eager build with the current head
            if (!no_hold) {
                mcd_build_post(s, b);
            }

            if (no_hold) {
                McdPopped pop;
                pop.wrapper        = pcs_wrapper;
                pop.pcs            = pcs;
                pop.picture_number = pcs->picture_number;
                mcd_pop_resolve(s, &pop);
                mcd_release_popped(s, &pop, out_wrappers, out_pcs, &n_out);
            } else {
                // capacity guard: ordered arrivals hold <= tr+1
                while (s->hold_count >= SVT_MCD_MAX_RELEASED && n_out < SVT_MCD_MAX_EMITTED) {
                    mcd_release_head(s, out_wrappers, out_pcs, &n_out);
                }
                if (s->hold_count <= SVT_MCD_MAX_RELEASED - 1) {
                    mcd_hold_push(s, pcs_wrapper, pcs, pcs->picture_number);
                    mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
                } else {
                    out_wrappers[n_out] = pcs_wrapper;
                    out_pcs[n_out]      = pcs;
                    ++n_out;
                }
            }
        } else {
            // copy failed (OOM): pass through undenoised
            out_wrappers[n_out] = pcs_wrapper;
            out_pcs[n_out]      = pcs;
            ++n_out;
            mcd_settle_ordered(s, pcs->picture_number);
            mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
        }
    } else {
        // overlays carry no input pixels: forward untouched, no slot, but settle their number
        // wait for the FIFO-ahead twin to settle first, else an EOS overlay can flush while the twin's copy runs
        while (!s->watermark_valid || s->watermark < pcs->picture_number) {
            mcd_wait_wm(s);
        }
        out_wrappers[n_out] = pcs_wrapper;
        out_pcs[n_out]      = pcs;
        ++n_out;
        mcd_settle_ordered(s, pcs->picture_number);
        mcd_release_ready_heads(s, out_wrappers, out_pcs, &n_out);
    }

    if (eos && s->hold_count > 0) {
        mcd_eos_flush(s, out_wrappers, out_pcs, &n_out);
    }

    mcd_unlock(s);
    return n_out;
}
