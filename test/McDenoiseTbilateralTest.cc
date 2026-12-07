/*
 * Copyright (c) 2026, Uranite
 * GPL-2.0-or-later
 */
#include <cstdint>
#include <cstring>
#include <vector>

#include "common_dsp_rtcd.h"
#include "gtest/gtest.h"
#include "mc_denoise_tbilateral.h"

namespace {

static uint32_t lcg(uint32_t* s) {
    *s = (*s) * 1664525u + 1013904223u;
    return *s;
}

static McdTbilCfg make_cfg(int32_t diam, double sdev, double idev, double cs, int32_t restype, bool d2 = false) {
    McdTbilCfg c;
    memset(&c, 0, sizeof(c));
    for (int i = 0; i < 3; ++i) {
        c.diameter[i] = diam;
        c.sdev[i]     = sdev;
        c.idev[i]     = idev;
        c.cs[i]       = cs;
    }
    c.d2         = d2;
    c.kern_s     = 2;
    c.kern_i     = 2;
    c.restype    = restype;
    c.plane_mask = 0x7;
    return c;
}

TEST(McDenoiseTbilateralTest, Avx2MatchesScalarBitExactAcrossModesAndDepths) {
    const uint32_t widths[]    = {5, 9, 13, 16, 23, 35};
    const uint32_t bitdepths[] = {8, 10, 12};
    uint32_t       seed        = 0x13579BDFu;

    const McdTbilCfg configs[] = {
        make_cfg(3, 1.0, 50.0, 3.0, 2, false), /* user's exact target config */
        make_cfg(3, 1.0, 50.0, 3.0, 1, false),
        make_cfg(3, 1.0, 50.0, 3.0, 2, true),
        make_cfg(3, 1.4, 12.0, 1.0, 0, false),
        make_cfg(5, 1.4, 12.0, 1.0, 0, false),
        make_cfg(5, 1.4, 12.0, 1.0, 0, true),
    };

    for (uint32_t bd : bitdepths) {
        const uint32_t peak   = (1u << bd) - 1u;
        const bool     highbd = bd > 8;
        for (const McdTbilCfg& cfg : configs) {
            McdTbilCtx* ctx = nullptr;
            ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, bd, &ctx), MCD_SUCCESS);
            for (uint32_t w : widths) {
                const uint32_t h = 9;
                if (!highbd) {
                    std::vector<uint8_t> src(w * h);
                    for (size_t i = 0; i < src.size(); ++i) {
                        src[i] = (uint8_t)(lcg(&seed) & 0xFFu);
                    }
                    std::vector<uint8_t> dc(w * h, 0), ds(w * h, 0);
                    McdPlane             ps{w, h, w, false, src.data()};
                    McdPlane             pdc{w, h, w, false, dc.data()};
                    McdPlane             pds{w, h, w, false, ds.data()};
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pdc), MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pds), MCD_SUCCESS);
                    EXPECT_EQ(dc, ds) << "bd=" << bd << " w=" << w << " rt=" << cfg.restype << " d2=" << cfg.d2;
                } else {
                    std::vector<uint16_t> src(w * h);
                    for (size_t i = 0; i < src.size(); ++i) {
                        src[i] = (uint16_t)(lcg(&seed) % (peak + 1u));
                    }
                    std::vector<uint16_t> dc(w * h, 0), ds(w * h, 0);
                    McdPlane              ps{w, h, w, true, src.data()};
                    McdPlane              pdc{w, h, w, true, dc.data()};
                    McdPlane              pds{w, h, w, true, ds.data()};
                    svt_aom_setup_common_rtcd_internal(0);
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pdc), MCD_SUCCESS);
                    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
                    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pds), MCD_SUCCESS);
                    EXPECT_EQ(dc, ds) << "bd=" << bd << " w=" << w << " rt=" << cfg.restype << " d2=" << cfg.d2;
                }
            }
            svt_mcd_tbil_ctx_destroy(&ctx);
        }
    }
}

TEST(McDenoiseTbilateralTest, AllResTypesPreserveConstantPlaneAndSuppressImpulse) {
    const uint32_t w = 16, h = 16;
    for (int32_t rt = 0; rt <= 3; ++rt) {
        McdTbilCfg  cfg = make_cfg(3, 1.0, 50.0, 1.0, rt, false);
        McdTbilCtx* ctx = nullptr;
        ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg, 8, &ctx), MCD_SUCCESS);

        std::vector<uint8_t> flat(w * h, 120), out(w * h, 0);
        McdPlane             ps{w, h, w, false, flat.data()};
        McdPlane             pd{w, h, w, false, out.data()};
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pd), MCD_SUCCESS);
        EXPECT_EQ(flat, out) << "restype=" << rt;

        /* +10 impulse at (8,8) attenuated toward 120 */
        flat[8 * w + 8] = 130;
        ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx, 0, &ps, &pd), MCD_SUCCESS);
        EXPECT_LT(out[8 * w + 8], 130) << "restype=" << rt;
        EXPECT_GE(out[8 * w + 8], 120) << "restype=" << rt;

        svt_mcd_tbil_ctx_destroy(&ctx);
    }
}

TEST(McDenoiseTbilateralTest, CwMedianUsesZeroDiffWeightAndValidatesParams) {
    // 5x5 constant 100 with center impulse 120: high cs in restype=2 should preserve 120 while restype=1 outputs 100
    const uint32_t       w = 9, h = 9;
    std::vector<uint8_t> src(w * h, 100), out_med(w * h, 0), out_cw(w * h, 0);
    src[4 * w + 4] = 120;
    McdPlane ps{w, h, w, false, src.data()};
    McdPlane p_med{w, h, w, false, out_med.data()};
    McdPlane p_cw{w, h, w, false, out_cw.data()};

    McdTbilCfg  cfg_med = make_cfg(3, 1.4, 25.0, 2.0, 1, false);
    McdTbilCfg  cfg_cw  = make_cfg(3, 1.4, 25.0, 2.0, 2, false);
    McdTbilCtx* ctx_med = nullptr;
    McdTbilCtx* ctx_cw  = nullptr;
    ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg_med, 8, &ctx_med), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_tbil_ctx_create(&cfg_cw, 8, &ctx_cw), MCD_SUCCESS);
    svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx_med, 0, &ps, &p_med), MCD_SUCCESS);
    ASSERT_EQ(svt_mcd_tbil_plane_with_ctx(ctx_cw, 0, &ps, &p_cw), MCD_SUCCESS);
    EXPECT_EQ(out_med[4 * w + 4], 100);
    EXPECT_EQ(out_cw[4 * w + 4], 120);
    svt_mcd_tbil_ctx_destroy(&ctx_med);
    svt_mcd_tbil_ctx_destroy(&ctx_cw);

    // Direct API validation
    McdTbilCtx* bad = nullptr;
    McdTbilCfg  c   = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.sdev[0]       = 0.0;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.idev[1] = -1.0;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.cs[2] = -0.5;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.kern_s = 10;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
    c = make_cfg(3, 1.0, 7.0, 1.0, 0, false);
    c.restype = 4;
    EXPECT_EQ(svt_mcd_tbil_ctx_create(&c, 8, &bad), MCD_ERR_PARAM);
}

}  // namespace
