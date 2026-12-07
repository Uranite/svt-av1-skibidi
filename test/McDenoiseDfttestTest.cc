/*
 * Copyright (c) 2026, Uranite
 * GPL-3.0-or-later
 */
#include <cstdint>
#include <cstring>
#include <vector>

#include "common_dsp_rtcd.h"
#include "gtest/gtest.h"
#include "mc_denoise.h"

namespace {

static uint32_t lcg(uint32_t* s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static McdDftCfg default_dft_cfg() {
    McdDftCfg c;
    memset(&c, 0, sizeof(c));
    c.ftype      = 0;
    c.sigma      = 8.0f;
    c.sigma2     = 2.0f;
    c.pmin       = 10.0f;
    c.pmax       = 500.0f;
    c.sbsize     = 16;
    c.sosize     = 12;
    c.swin       = 0;
    c.sbeta      = 2.5f;
    c.zmean      = true;
    c.f0beta     = 1.0f;
    c.plane_mask = 0x7;
    c.mask       = false;
    return c;
}

TEST(McDenoiseDfttestTest, Avx2MatchesScalarBitExactAcrossAllFilterTypesAndSteps) {
    const uint32_t w = 37, h = 23;
    uint32_t       seed = 0x55AA1234u;

    std::vector<uint8_t>  src8(w * h);
    std::vector<uint16_t> src10(w * h);
    for (size_t i = 0; i < w * h; ++i) {
        src8[i]  = (uint8_t)(lcg(&seed) & 0xFFu);
        src10[i] = (uint16_t)(lcg(&seed) & 0x3FFu);
    }

    struct Case {
        int32_t ftype;
        float   f0beta;
        int32_t sosize;
        int32_t swin;
        bool    zmean;
    };
    const Case cases[] = {
        {0, 1.0f, 12, 0, true},
        {0, 0.5f, 12, 4, true},
        {0, 1.5f, 8, 2, false},
        {1, 1.0f, 12, 1, true},
        {2, 1.0f, 8, 7, false},
        {3, 1.0f, 12, 3, true},
        {4, 1.0f, 8, 10, true},
    };

    for (const Case& tc : cases) {
        McdDftCfg cfg = default_dft_cfg();
        cfg.ftype     = tc.ftype;
        cfg.f0beta    = tc.f0beta;
        cfg.sosize    = tc.sosize;
        cfg.swin      = tc.swin;
        cfg.zmean     = tc.zmean;
        if (tc.ftype == 2) {
            cfg.sigma = 0.5f;
        }
        McdDftCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

        std::vector<uint8_t> d8_c(w * h, 0), d8_s(w * h, 0);
        McdPlane             p8s{w, h, w, false, src8.data()};
        McdPlane             p8c{w, h, w, false, d8_c.data()};
        McdPlane             p8v{w, h, w, false, d8_s.data()};
        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8c, 8), MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p8s, &p8v, 8), MCD_SUCCESS);
        EXPECT_EQ(d8_c, d8_s) << "8-bit ftype=" << tc.ftype << " f0beta=" << tc.f0beta << " sosize=" << tc.sosize;

        std::vector<uint16_t> d10_c(w * h, 0), d10_s(w * h, 0);
        McdPlane              p10s{w, h, w, true, src10.data()};
        McdPlane              p10c{w, h, w, true, d10_c.data()};
        McdPlane              p10v{w, h, w, true, d10_s.data()};
        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10c, 10), MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &p10s, &p10v, 10), MCD_SUCCESS);
        EXPECT_EQ(d10_c, d10_s) << "10-bit ftype=" << tc.ftype << " f0beta=" << tc.f0beta;

        svt_mcd_dfttest_ctx_destroy(&ctx);
    }
}

TEST(McDenoiseDfttestTest, UnityGainWhenSigmaZeroAcrossBlockSizesAndWindows) {
    const uint32_t       w = 24, h = 20;
    uint32_t             seed = 0x11223344u;
    std::vector<uint8_t> src(w * h);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
    }
    const int32_t sbsizes[] = {8, 12, 16, 32};
    for (int32_t sb : sbsizes) {
        McdDftCfg cfg = default_dft_cfg();
        cfg.sigma     = 0.0f;
        cfg.sbsize    = sb;
        cfg.sosize    = sb / 2;
        cfg.swin      = (sb == 12) ? 4 : 0;
        McdDftCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);
        std::vector<uint8_t> dst(w * h, 0);
        McdPlane             ps{w, h, w, false, src.data()};
        McdPlane             pd{w, h, w, false, dst.data()};
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &ps, &pd, 8), MCD_SUCCESS);
        EXPECT_EQ(src, dst) << "sbsize=" << sb;
        svt_mcd_dfttest_ctx_destroy(&ctx);
    }
}

TEST(McDenoiseDfttestTest, ConstantSlocationMatchesScalarSigmaBitExact) {
    const uint32_t       w = 32, h = 24;
    uint32_t             seed = 0xCAFEBABEu;
    std::vector<uint8_t> src(w * h);
    for (size_t i = 0; i < src.size(); ++i) {
        src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
    }

    McdDftCfg cfg_scalar = default_dft_cfg();
    cfg_scalar.sigma     = 8.0f;
    cfg_scalar.sloc_count = 0;

    McdDftCfg cfg_sloc   = default_dft_cfg();
    cfg_sloc.sigma       = 0.0f;
    cfg_sloc.sloc_count  = 2;
    cfg_sloc.sloc_freq[0] = 0.0f;
    cfg_sloc.sloc_val[0]  = 8.0f;
    cfg_sloc.sloc_freq[1] = 1.0f;
    cfg_sloc.sloc_val[1]  = 8.0f;

    McdDftCtx* ctx_scalar = nullptr;
    McdDftCtx* ctx_sloc   = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg_scalar, &ctx_scalar), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg_sloc, &ctx_sloc), MCD_SUCCESS);

    std::vector<uint8_t> dst_scalar(w * h, 0), dst_sloc(w * h, 0);
    McdPlane             ps{w, h, w, false, src.data()};
    McdPlane             p_scalar{w, h, w, false, dst_scalar.data()};
    McdPlane             p_sloc{w, h, w, false, dst_sloc.data()};
    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
    ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx_scalar, &ps, &p_scalar, 8), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx_sloc, &ps, &p_sloc, 8), MCD_SUCCESS);
    EXPECT_EQ(dst_scalar, dst_sloc);

    svt_mcd_dfttest_ctx_destroy(&ctx_scalar);
    svt_mcd_dfttest_ctx_destroy(&ctx_sloc);
}

TEST(McDenoiseDfttestTest, CenteredTilePhaseAndWholeSampleReflectionAcrossNonMod16Sizes) {
    // 48x36 mirrors 1080p chroma parity where (pad - size)/2 % 4 == 2; check SIMD == scalar bit-exact
    const uint32_t dims[][2] = {{1, 1}, {2, 3}, {48, 36}, {60, 44}, {35, 29}};
    uint32_t       seed      = 0x2468ACE0u;

    McdDftCfg cfg = default_dft_cfg();
    cfg.sloc_count   = 3;
    cfg.sloc_freq[0] = 0.0f;
    cfg.sloc_val[0]  = 4.0f;
    cfg.sloc_freq[1] = 0.2f;
    cfg.sloc_val[1]  = 9.0f;
    cfg.sloc_freq[2] = 1.0f;
    cfg.sloc_val[2]  = 15.0f;
    McdDftCtx* ctx   = nullptr;
    ASSERT_EQ(svt_mcd_dfttest_ctx_create_cfg(&cfg, &ctx), MCD_SUCCESS);

    for (const auto& d : dims) {
        const uint32_t       w = d[0], h = d[1];
        std::vector<uint8_t> src(w * h), d_c(w * h), d_s(w * h);
        for (size_t i = 0; i < src.size(); ++i) {
            src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
        }
        McdPlane ps{w, h, w, false, src.data()};
        McdPlane pc{w, h, w, false, d_c.data()};
        McdPlane pv{w, h, w, false, d_s.data()};
        svt_aom_setup_common_rtcd_internal(0);
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &ps, &pc, 8), MCD_SUCCESS);
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        ASSERT_EQ(svt_mcd_dfttest_plane_with_ctx(ctx, &ps, &pv, 8), MCD_SUCCESS);
        EXPECT_EQ(d_c, d_s) << "dim=" << w << "x" << h;
    }

    svt_mcd_dfttest_ctx_destroy(&ctx);
}

}  // namespace
