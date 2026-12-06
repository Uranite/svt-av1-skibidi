/*
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0 in LICENSE and PATENTS.
 */
#ifndef SVT_FILM_GRAIN_ANALYSIS_H
#define SVT_FILM_GRAIN_ANALYSIS_H

#include <stdbool.h>
#include "noise_model.h"

#if CONFIG_ENABLE_FILM_GRAIN
#ifdef __cplusplus
extern "C" {
#endif

typedef struct SvtFgaContext SvtFgaContext;

typedef struct SvtFgaConfig {
    int           width;         // padded picture buffer width
    int           height;        // padded picture buffer height
    int           active_width;  // unpadded source width (0 => width)
    int           active_height; // unpadded source height (0 => height)
    int           bit_depth;     // 8 or 10
    EbColorFormat color_format;  // EB_YUV420 or EB_YUV444
    EbColorRange  color_range;   // EB_CR_STUDIO_RANGE or EB_CR_FULL_RANGE
    bool          still_picture; // true for AVIF / still-picture specialization
} SvtFgaConfig;

SvtFgaContext* svt_aom_fga_create_ex(const SvtFgaConfig* cfg);
bool           svt_aom_fga_matches(const SvtFgaContext* ctx, const SvtFgaConfig* cfg);
SvtFgaContext* svt_aom_fga_create(int width, int height, int bit_depth);
void           svt_aom_fga_free(SvtFgaContext* ctx);
void           svt_aom_fga_apply_multiplier(AomFilmGrain* grain, float multiplier);
// Call in display order. The optional next picture must be unfiltered.
int svt_aom_fga_run(SvtFgaContext* ctx, EbPictureBufferDesc* source, const EbPictureBufferDesc* next, bool scene_cut,
                    bool denoise, AomFilmGrain* grain);

#ifdef __cplusplus
}
#endif
#endif
#endif
