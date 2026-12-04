/*
 * MIT License
 *
 * Copyright (c) 2026, Uranite
 */
#include <cstdint>
#include <vector>

#include "common_dsp_rtcd.h"
#include "gtest/gtest.h"
#include "mc_denoise_cas.h"

namespace {

static uint32_t lcg(uint32_t* s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

TEST(McDenoiseCasTest, Avx2MatchesScalarBitExactAcrossDepthsAndWidths) {
    const uint32_t widths[]   = {3, 7, 15, 16, 17, 33, 64, 71};
    const uint32_t bitdepths[] = {8, 10, 12};
    const float    sharps[]   = {0.0f, 0.2f, 0.5f, 1.0f};
    uint32_t       seed       = 0xCAFEBABEu;

    for (uint32_t bd : bitdepths) {
        const uint32_t peak   = (1u << bd) - 1u;
        const bool     highbd = bd > 8;
        for (uint32_t w : widths) {
            const uint32_t h = 11;
            if (!highbd) {
                std::vector<uint8_t> src(w * h);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = (i % 19 == 0) ? 0u : (uint8_t)(lcg(&seed) & 0xFFu);
                }
                std::vector<uint8_t> dst_c(w * h, 0), dst_simd(w * h, 0);
                McdPlane             ps{w, h, w, false, src.data()};
                McdPlane             pdc{w, h, w, false, dst_c.data()};
                McdPlane             pds{w, h, w, false, dst_simd.data()};
                for (float sh : sharps) {
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pdc, sh, bd), MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pds, sh, bd), MCD_SUCCESS);
                    EXPECT_EQ(dst_c, dst_simd) << "bd=" << bd << " w=" << w << " sh=" << sh;
                }
            } else {
                std::vector<uint16_t> src(w * h);
                for (size_t i = 0; i < src.size(); ++i) {
                    src[i] = (i % 19 == 0) ? 0u : (uint16_t)(lcg(&seed) % (peak + 1u));
                }
                std::vector<uint16_t> dst_c(w * h, 0), dst_simd(w * h, 0);
                McdPlane              ps{w, h, w, true, src.data()};
                McdPlane              pdc{w, h, w, true, dst_c.data()};
                McdPlane              pds{w, h, w, true, dst_simd.data()};
                for (float sh : sharps) {
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pdc, sh, bd), MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
                    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pds, sh, bd), MCD_SUCCESS);
                    EXPECT_EQ(dst_c, dst_simd) << "bd=" << bd << " w=" << w << " sh=" << sh;
                }
            }
        }
    }
}

TEST(McDenoiseCasTest, ConstantPlaneIsUnchangedAndZeroStaysZero) {
    const uint32_t w = 24, h = 16;
    for (uint8_t val : {uint8_t(0), uint8_t(128), uint8_t(255)}) {
        std::vector<uint8_t> src(w * h, val), dst(w * h, 42);
        McdPlane             ps{w, h, w, false, src.data()};
        McdPlane             pd{w, h, w, false, dst.data()};
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        ASSERT_EQ(svt_mcd_cas_plane(&ps, &pd, 0.5f, 8), MCD_SUCCESS);
        EXPECT_EQ(src, dst) << "val=" << int(val);
    }
}

TEST(McDenoiseCasTest, IncreasesLocalContrastOnEdge) {
    const uint32_t       w = 16, h = 16;
    std::vector<uint8_t> src(w * h, 64), dst(w * h, 0);
    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 8; x < w; ++x) {
            src[y * w + x] = (x == 8) ? 110 : 180;
        }
    }
    McdPlane ps{w, h, w, false, src.data()};
    McdPlane pd{w, h, w, false, dst.data()};
    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
    ASSERT_EQ(svt_mcd_cas_plane(&ps, &pd, 1.0f, 8), MCD_SUCCESS);
    // The bright-side step at x=8 has dark left (64) and bright right (180),
    // while x=7 (64) is adjacent to 110 -> CAS pushes x=7 slightly down or holds >=0.
    EXPECT_LE(dst[8 * w + 7], src[8 * w + 7]);
    EXPECT_GE(dst[8 * w + 9], src[8 * w + 9]);
}

}  // namespace
