/*
 * Copyright (c) 2026, Simulp
 *
 * This source code is subject to the terms of the BSD 3-Clause Clear License
 * and the Alliance for Open Media Patent License 1.0. If the BSD 3-Clause Clear
 * License was not distributed with this source code in the LICENSE file, you
 * can obtain it at https://www.aomedia.org/license. If the Alliance for Open
 * Media Patent License 1.0 was not distributed with this source code in the
 * PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */
/*
 * mc_denoise_chain.h — Hybrid configuration and stage-chain parser for
 * --mc-denoise-chain, --mc-denoise-preset, and flat --mc-denoise-* flags.
 *
 * Fixed pipeline topology:
 *   input -> [pre= spatial filters]
 *         -> [search= spatial filters] -> super_search -> analyse -> recalc[0..N-1]
 *         -> [comp= spatial filters]   -> super_comp
 *         -> degrain(tr)
 *
 * Grammar:
 *   Semicolon-separated stages:
 *     pre=filter(k=v,...)[+filter(k=v,...)]
 *     search=filter(k=v,...)[+filter(k=v,...)]
 *     comp=filter(k=v,...)[+filter(k=v,...)]
 *     super(pel=2,hpad=16,vpad=16,sharp=2,rfilter=2,onelevel=0,chroma=1)
 *     super_comp(...)
 *     analyse(blksize=32,overlap=16,search=3,searchparam=3,satd=1,...)
 *     recalc(blksize=16,overlap=8,search=3,searchparam=3,thsad=200,satd=1,...)
 *     degrain(tr=3,thsad=350,thsad2=350,thscd1=400,thscd2=51,limit=0,planes=0|1|2)
 */
#ifndef MC_DENOISE_CHAIN_H_
#define MC_DENOISE_CHAIN_H_

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#include "EbSvtAv1Enc.h"

#ifdef __cplusplus
extern "C" {
#endif

#define MCD_MAX_TR 25 /* matches MVUtensils kMaxDegrainRadius */
#define MCD_MAX_RECALC 4
#define MCD_MAX_BRANCH_FILTERS 3
#define MCD_MAX_SLOC 16

typedef enum McdPreset {
    MCD_PRESET_DEFAULT        = 0,
    MCD_PRESET_FAST           = 1,
    MCD_PRESET_BALANCED       = 2,
    MCD_PRESET_HQ             = 3,
    MCD_PRESET_SHARP          = 4,
    MCD_PRESET_TBILATERAL_CAS = 5,
    MCD_PRESET_COUNT          = 6,
} McdPreset;

typedef enum McdSpatialFilterKind {
    MCD_FILT_NONE       = 0,
    MCD_FILT_DFTTEST    = 1,
    MCD_FILT_TBILATERAL = 2,
    MCD_FILT_CAS        = 3,
} McdSpatialFilterKind;

typedef enum McdSearchType {
    MCD_SEARCH_LOGARITHMIC = 0,
    MCD_SEARCH_EXHAUSTIVE  = 1,
    MCD_SEARCH_HEX2        = 2,
    MCD_SEARCH_UMH         = 3,
    MCD_SEARCH_HORIZONTAL  = 4,
    MCD_SEARCH_VERTICAL    = 5,
} McdSearchType;

typedef struct McdCasCfg {
    float   sharpness; /* [0.0, 1.0], default 0.5 */
    uint8_t plane_mask; /* bit 0=Y, 1=U, 2=V, default 0x7 */
} McdCasCfg;

typedef struct McdTbilCfg {
    int32_t diameter[3]; /* odd >= 3, default 5 */
    float   sdev[3]; /* > 0, default 1.4 */
    float   idev[3]; /* > 0, default 7.0 */
    float   cs[3]; /* >= 0, default 1.0 */
    bool    d2; /* default false */
    int32_t kern_s; /* 0..4, default 2 (Gaussian) */
    int32_t kern_i; /* 0..4, default 2 (Gaussian) */
    int32_t restype; /* 0=mean, 1=median, 2=cw-median, 3=mlr */
    uint8_t plane_mask; /* bit 0=Y, 1=U, 2=V, default 0x7 */
} McdTbilCfg;

typedef struct McdDftCfg {
    int32_t  ftype; /* 0..4, default 0 (Wiener) */
    float    sigma; /* default 8.0 */
    float    sigma2; /* default 8.0 */
    float    pmin; /* default 0.0 */
    float    pmax; /* default 500.0 */
    int32_t  sbsize; /* [2, 64], default 16 */
    int32_t  sosize; /* [0, sbsize-1], default 12 */
    int32_t  swin; /* 0..11, default 0 (Hanning) */
    float    sbeta; /* default 2.5 */
    bool     zmean; /* default true */
    float    f0beta; /* default 1.0 */
    uint32_t sloc_count; /* 0 = use scalar sigma; >0 = piecewise-linear curve */
    float    sloc_freq[MCD_MAX_SLOC];
    float    sloc_val[MCD_MAX_SLOC];
    uint8_t  plane_mask; /* bit 0=Y, 1=U, 2=V, default 0x7 */
    bool     mask; /* vsdenoise luma-mask merge; default false (matches vs-dfttest2) */
    uint32_t legacy_sigma_pct; /* non-zero only for legacy vsdenoise sstring scaling */
} McdDftCfg;

typedef struct McdSpatialFilterSpec {
    McdSpatialFilterKind kind;
    union {
        McdCasCfg  cas;
        McdTbilCfg tbil;
        McdDftCfg  dft;
    } u;
} McdSpatialFilterSpec;

typedef struct McdFilterBranch {
    McdSpatialFilterSpec filters[MCD_MAX_BRANCH_FILTERS];
    uint32_t             count;
} McdFilterBranch;

typedef struct McdSuperCfg {
    int32_t pel; /* 1, 2, 4; default 2 */
    int32_t hpad; /* >= 0; default 16 */
    int32_t vpad; /* >= 0; default 16 */
    bool    onelevel; /* default false */
    int32_t sharp; /* 0=bilinear, 1=bicubic, 2=Wiener; default 2 */
    int32_t rfilter; /* 0..4; default 2 */
    bool    chroma; /* default true */
} McdSuperCfg;

typedef struct McdAnalyseCfg {
    int32_t blksize; /* 4, 8, 16, 32, 64, 128; default 16 */
    int32_t blksizev; /* default = blksize */
    int32_t overlap; /* [0, blksize/2]; default blksize/2 */
    int32_t overlapv; /* [0, blksizev/2]; default blksizev/2 */
    bool    overlap_explicit;
    int32_t levels; /* 0 = auto */
    int32_t search; /* McdSearchType 0..5; default 2 (Hex2) */
    int32_t searchparam; /* >= 1; default 2 */
    int32_t pelsearch; /* 0 = inherit super.pel */
    int32_t mvlambda; /* >= 0; default 1000 */
    bool    chroma; /* default true */
    int32_t lsad; /* default 400 (MVUtensils) */
    int32_t plevel; /* 0..2; default 1 */
    bool    globalmv; /* default true */
    int32_t pnew; /* 0..256; default 25 */
    int32_t pzero; /* 0..256; default = pnew */
    bool    pzero_explicit;
    int32_t pglobal; /* 0..256; default 0 */
    int32_t badsad; /* default 10000 */
    int32_t badrange; /* default 24 */
    bool    meander; /* default true */
    int32_t trymany; /* 0..2; default 0 */
    bool    satd; /* default false (MVUtensils) */
} McdAnalyseCfg;

typedef struct McdRecalcCfg {
    int32_t thsad; /* default 200 */
    bool    smooth; /* default true */
    int32_t blksize; /* default 8 */
    int32_t blksizev; /* default = blksize */
    int32_t overlap; /* default blksize/2 */
    int32_t overlapv; /* default blksizev/2 */
    bool    overlap_explicit;
    int32_t search; /* McdSearchType 0..5; default 2 */
    int32_t searchparam; /* >= 1; default 2 */
    int32_t mvlambda; /* >= 0; default 1000 */
    bool    chroma; /* default true */
    int32_t pnew; /* 0..256; default 25 */
    bool    meander; /* default true */
    bool    satd; /* default false */
} McdRecalcCfg;

typedef struct McdDegrainCfg {
    uint8_t tr; /* 1..MCD_MAX_TR, default 1 */
    int32_t thsad[3]; /* per-plane [Y, U, V], default 400 */
    int32_t thsad2[3]; /* cosine-interpolated far-delta thsad */
    bool    has_thsad2;
    uint8_t plane_mask; /* bit 0=Y, 1=U, 2=V, default 0x7 */
    float   limit[3]; /* 8-bit normalized max delta (0 = unlimited) */
    bool    has_limit[3];
    int32_t thscd1; /* default 400 */
    float   thscd2; /* changed-block percentage [0.0, 100.0], default 51.0 */
} McdDegrainCfg;

typedef struct McdPipelineConfig {
    McdFilterBranch pre;
    McdFilterBranch search;
    McdFilterBranch comp;
    McdSuperCfg     super_search;
    McdSuperCfg     super_comp;
    bool            super_comp_explicit;
    McdAnalyseCfg   analyse;
    McdRecalcCfg    recalc[MCD_MAX_RECALC];
    uint32_t        num_recalc;
    McdDegrainCfg   degrain;
} McdPipelineConfig;

/* Initialize a pipeline config to MVUtensils-aligned defaults. */
void svt_mcd_pipeline_set_defaults(McdPipelineConfig* out);

/* Return the canonical chain string for a named preset (NULL for preset 0). */
const char* svt_mcd_preset_chain(uint32_t preset);

/* Parse preset name or numeric string ("0".."5", "default", "fast",
 * "balanced", "hq", "sharp", "tbilateral-cas"). Returns true on success. */
bool svt_mcd_parse_preset(const char* value, uint32_t* out_preset);

/* Parse a stage-chain string into `pipe`, mutating only stages/keys present
 * in `chain`. Returns EB_ErrorNone on success, EB_ErrorBadParameter on syntax
 * or range error (writing a human-readable diagnostic into errbuf if non-NULL). */
EbErrorType svt_mcd_chain_parse(const char* chain, McdPipelineConfig* pipe, char* errbuf, size_t errbuf_sz);

/* Resolve the complete pipeline from EbSvtAv1EncConfiguration:
 *   1. Preset (or legacy flat defaults when preset == 0 and chain == NULL)
 *   2. Explicit cfg->mc_denoise_chain (if non-NULL and non-empty)
 *   3. Convenience cfg->mc_denoise_comp_sharp (if > 0 and comp branch empty)
 *   4. Validation of all stage invariants.
 * Returns EB_ErrorNone or EB_ErrorBadParameter. */
EbErrorType svt_mcd_pipeline_resolve(const EbSvtAv1EncConfiguration* cfg, McdPipelineConfig* out, char* errbuf,
                                     size_t errbuf_sz);

#ifdef __cplusplus
}
#endif

#endif // MC_DENOISE_CHAIN_H_
