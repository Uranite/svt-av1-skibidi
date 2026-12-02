/*
 * Copyright (c) 2026, Simulp / SVT-AV1-Tritium contributors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later
 */

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "gtest/gtest.h"

extern "C" {
#include "mc_denoise.h"
#include "common_dsp_rtcd.h"
}

namespace {

static uint32_t lcg_next(uint32_t& s) {
    s = s * 1664525u + 1013904223u;
    return s;
}

struct PaddedFrame {
    uint32_t              w, h, bitdepth, hpad, vpad;
    bool                  highbd;
    std::vector<uint8_t>  buf[3];
    McdFrame              fr;
    McdPyramid*           pyr = nullptr;
    McdPelSet*            pel = nullptr;

    PaddedFrame(uint32_t w_, uint32_t h_, uint32_t bd_, uint32_t hpad_, uint32_t vpad_)
        : w(w_), h(h_), bitdepth(bd_), hpad(hpad_), vpad(vpad_), highbd(bd_ > 8u) {
        std::memset(&fr, 0, sizeof(fr));
        fr.num_planes  = 3;
        fr.x_ss        = 1;
        fr.y_ss        = 1;
        fr.bitdepth    = bitdepth;
        fr.prefiltered = true;

        const size_t esz = highbd ? 2u : 1u;
        for (uint32_t p = 0; p < 3; ++p) {
            const uint32_t pw     = p ? (w >> 1) : w;
            const uint32_t ph     = p ? (h >> 1) : h;
            const uint32_t stride = ((pw + 2u * hpad) + 15u) & ~15u;
            buf[p].assign((size_t)stride * (ph + 2u * vpad) * esz, 0);
            McdPlane pl;
            pl.w             = pw;
            pl.h             = ph;
            pl.stride        = stride;
            pl.highbd        = highbd;
            pl.data          = buf[p].data() + ((size_t)vpad * stride + hpad) * esz;
            fr.planes[p]     = pl;
            fr.fplanes[p]    = pl;
        }
    }

    ~PaddedFrame() {
        svt_mcd_pyramid_destroy(&pyr);
        svt_mcd_pelset_destroy(&pel);
    }

    void replicate_margins() {
        const size_t esz = highbd ? 2u : 1u;
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& pl = fr.fplanes[p];
            uint8_t*        vis = static_cast<uint8_t*>(pl.data);
            for (uint32_t y = 0; y < pl.h; ++y) {
                uint8_t* row = vis + (size_t)y * pl.stride * esz;
                if (highbd) {
                    uint16_t* r16 = reinterpret_cast<uint16_t*>(row);
                    uint16_t  f   = r16[0];
                    uint16_t  l   = r16[pl.w - 1];
                    for (uint32_t x = 1; x <= hpad; ++x) {
                        r16[-(int32_t)x]   = f;
                        r16[pl.w - 1 + x]  = l;
                    }
                } else {
                    std::memset(row - hpad, row[0], hpad);
                    std::memset(row + pl.w, row[pl.w - 1], hpad);
                }
            }
            uint8_t*     base  = vis - ((size_t)vpad * pl.stride + hpad) * esz;
            const size_t rowb  = (size_t)(pl.w + 2u * hpad) * esz;
            const uint8_t* f0  = vis - (size_t)hpad * esz;
            const uint8_t* fl  = vis + (size_t)(pl.h - 1) * pl.stride * esz - (size_t)hpad * esz;
            for (uint32_t y = 0; y < vpad; ++y) {
                std::memcpy(base + (size_t)y * pl.stride * esz, f0, rowb);
                std::memcpy(const_cast<uint8_t*>(fl) + (size_t)(y + 1) * pl.stride * esz, fl, rowb);
            }
        }
    }

    void fill_shifted_texture(double shift_x, double shift_y) {
        const double maxv = static_cast<double>((1u << bitdepth) - 1u);
        for (uint32_t p = 0; p < 3; ++p) {
            const McdPlane& pl = fr.fplanes[p];
            const double    sx = p ? shift_x * 0.5 : shift_x;
            const double    sy = p ? shift_y * 0.5 : shift_y;
            for (uint32_t y = 0; y < pl.h; ++y) {
                for (uint32_t x = 0; x < pl.w; ++x) {
                    const double fx = (double)x + sx;
                    const double fy = (double)y + sy;
                    double       v  = 0.5 + 0.22 * std::sin(fx * 0.21 + 0.3) * std::cos(fy * 0.17 - 0.5) +
                        0.15 * std::sin((fx * 0.37 + fy * 0.29)) +
                        0.10 * std::cos((fx * 0.53 - fy * 0.41));
                    if (v < 0.0) v = 0.0;
                    if (v > 1.0) v = 1.0;
                    uint32_t iv = static_cast<uint32_t>(v * maxv + 0.5);
                    if (highbd) {
                        static_cast<uint16_t*>(pl.data)[(size_t)y * pl.stride + x] = static_cast<uint16_t>(iv);
                    } else {
                        static_cast<uint8_t*>(pl.data)[(size_t)y * pl.stride + x] = static_cast<uint8_t>(iv);
                    }
                }
            }
        }
        replicate_margins();
    }

    void build_caches(uint32_t pel_val = 2, int32_t sharp = 2, int32_t rfilter = 2) {
        svt_mcd_pyramid_destroy(&pyr);
        svt_mcd_pelset_destroy(&pel);
        ASSERT_EQ(svt_mcd_pyramid_create_ex(fr.fplanes, 3, hpad, vpad, 12, rfilter, &pyr), MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_pelset_create_ex(fr.fplanes, 3, bitdepth, hpad, vpad, pel_val, sharp, &fr.fplanes[0], &pel),
                  MCD_SUCCESS);
        fr.pyr          = pyr;
        fr.pyr_valid    = true;
        fr.me_pel       = pel;
        fr.me_pel_valid = true;
    }
};

struct RtcdGuard {
    RtcdGuard() { svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags()); }
    ~RtcdGuard() { svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags()); }
};

TEST(McDenoiseMeTest, SadAndSatdAvx2MatchesScalarExact) {
    RtcdGuard guard;

    const uint32_t dims[][2] = {
        {4, 4},   {8, 4},   {8, 8},   {16, 2},  {16, 8},  {16, 16},
        {32, 16}, {32, 32}, {64, 32}, {64, 64}, {128, 128},
    };

    uint32_t seed = 0x13579BDFu;
    std::vector<uint8_t>  a8(256 * 130), b8(256 * 130);
    std::vector<uint16_t> a16(256 * 130), b16(256 * 130);

    for (size_t i = 0; i < a8.size(); ++i) {
        a8[i]  = static_cast<uint8_t>(lcg_next(seed) >> 24);
        b8[i]  = static_cast<uint8_t>(lcg_next(seed) >> 24);
        a16[i] = static_cast<uint16_t>(lcg_next(seed) >> 16);
        b16[i] = static_cast<uint16_t>(lcg_next(seed) >> 16);
    }

    for (const auto& d : dims) {
        const uint32_t w   = d[0];
        const uint32_t h   = d[1];
        const int32_t  cs  = (int32_t)w + 17;
        const int32_t  rs  = (int32_t)w + 23;

        /* SAD u8 & u16 (full 16-bit range!) */
        svt_aom_setup_common_rtcd_internal(0);
        const uint64_t sad8_c  = svt_mcd_simd_sad_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
        const uint64_t sad16_c = svt_mcd_simd_sad_u16u16(a16.data(), cs, b16.data(), rs, w, h, 0);

        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        const uint64_t sad8_a  = svt_mcd_simd_sad_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
        const uint64_t sad16_a = svt_mcd_simd_sad_u16u16(a16.data(), cs, b16.data(), rs, w, h, 0);
        EXPECT_EQ(sad8_a, sad8_c) << "sad_u8u8 " << w << "x" << h;
        EXPECT_EQ(sad16_a, sad16_c) << "sad_u16u16 " << w << "x" << h;

        /* Early-abort bound test: below and above */
        if (sad8_c > 10) {
            EXPECT_GE(svt_mcd_simd_sad_u8u8(a8.data(), cs, b8.data(), rs, w, h, sad8_c / 2), sad8_c / 2);
            EXPECT_EQ(svt_mcd_simd_sad_u8u8(a8.data(), cs, b8.data(), rs, w, h, sad8_c + 1), sad8_c);
        }
        if (sad16_c > 10) {
            EXPECT_GE(svt_mcd_simd_sad_u16u16(a16.data(), cs, b16.data(), rs, w, h, sad16_c / 2), sad16_c / 2);
            EXPECT_EQ(svt_mcd_simd_sad_u16u16(a16.data(), cs, b16.data(), rs, w, h, sad16_c + 1), sad16_c);
        }

        /* SATD u8 & u16 (multiples of 4x4) */
        if ((w % 4u) == 0 && (h % 4u) == 0) {
            std::vector<uint16_t> a12(a16.size()), b12(b16.size());
            for (size_t i = 0; i < a12.size(); ++i) {
                a12[i] = a16[i] & 0x0FFFu;
                b12[i] = b16[i] & 0x0FFFu;
            }
            svt_aom_setup_common_rtcd_internal(0);
            const uint64_t satd8_c  = svt_mcd_simd_satd_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
            const uint64_t satd12_c = svt_mcd_simd_satd_u16u16(a12.data(), cs, b12.data(), rs, w, h, 0);

            svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
            const uint64_t satd8_a  = svt_mcd_simd_satd_u8u8(a8.data(), cs, b8.data(), rs, w, h, 0);
            const uint64_t satd12_a = svt_mcd_simd_satd_u16u16(a12.data(), cs, b12.data(), rs, w, h, 0);
            EXPECT_EQ(satd8_a, satd8_c) << "satd_u8u8 " << w << "x" << h;
            EXPECT_EQ(satd12_a, satd12_c) << "satd_u16u16 " << w << "x" << h;
        }
    }
}

TEST(McDenoiseMeTest, SyntheticTranslationAllSearchModesAndPel) {
    RtcdGuard guard;
    const uint32_t W = 128, H = 96;

    /* Test all 6 SearchType modes (0..5) on 8-bit pel=2 */
    for (int st = 0; st <= 5; ++st) {
        const double sx = (st == MCD_SEARCH_VERTICAL) ? 0.0 : 3.5;
        const double sy = (st == MCD_SEARCH_HORIZONTAL) ? 0.0 : -2.5;

        PaddedFrame cur(W, H, 8, 64, 64);
        PaddedFrame ref(W, H, 8, 64, 64);
        cur.fill_shifted_texture(0.0, 0.0);
        ref.fill_shifted_texture(-sx, -sy); /* ref(x + sx, y + sy) == cur(x, y) */
        cur.build_caches(2, 2, 2);
        ref.build_caches(2, 2, 2);

        McdPipelineConfig pipe;
        svt_mcd_pipeline_set_defaults(&pipe);
        pipe.analyse.blksize          = 16;
        pipe.analyse.blksizev         = 16;
        pipe.analyse.overlap          = 8;
        pipe.analyse.overlapv         = 8;
        pipe.analyse.overlap_explicit = true;
        pipe.analyse.search           = st;
        pipe.analyse.searchparam      = 4;
        pipe.analyse.pelsearch        = 4;
        pipe.analyse.satd             = (st & 1) != 0;
        pipe.analyse.trymany          = st % 3;
        pipe.analyse.meander          = (st % 2) == 0;

        McdMeResult* res = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr, &ref.fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res),
                  MCD_SUCCESS);
        ASSERT_NE(res, nullptr);
        EXPECT_FALSE(res->scene_change);

        /* Check interior block median MV matches (sx*2, sy*2) within 1 half-pel */
        const int32_t exp_x = static_cast<int32_t>(std::lround(sx * 2.0));
        const int32_t exp_y = static_cast<int32_t>(std::lround(sy * 2.0));
        uint32_t      ok    = 0, tot = 0;
        for (uint32_t by = 2; by + 2 < res->n_blks_y; ++by) {
            for (uint32_t bx = 2; bx + 2 < res->n_blks_x; ++bx) {
                const McdVector& v = res->vecs[by * res->n_blks_x + bx];
                if (std::abs(v.x - exp_x) <= 1 && std::abs(v.y - exp_y) <= 1) {
                    ok++;
                }
                tot++;
            }
        }
        EXPECT_GT(ok * 10u, tot * 8u) << "search=" << st << " ok=" << ok << "/" << tot;
        svt_mcd_me_result_free(&res);
    }

    /* Test quarter-pel (pel=4) on 10-bit with non-multiple size + multi-pass recalc */
    {
        const uint32_t W2 = 100, H2 = 76;
        const double   sx = 2.25, sy = -1.75;
        PaddedFrame    cur(W2, H2, 10, 80, 80);
        PaddedFrame    ref(W2, H2, 10, 80, 80);
        cur.fill_shifted_texture(0.0, 0.0);
        ref.fill_shifted_texture(-sx, -sy);
        cur.build_caches(4, 2, 2);
        ref.build_caches(4, 2, 2);

        McdPipelineConfig pipe;
        svt_mcd_pipeline_set_defaults(&pipe);
        pipe.analyse.blksize          = 32;
        pipe.analyse.blksizev         = 32;
        pipe.analyse.overlap          = 16;
        pipe.analyse.overlapv         = 16;
        pipe.analyse.overlap_explicit = true;
        pipe.analyse.search           = MCD_SEARCH_EXHAUSTIVE;
        pipe.analyse.searchparam      = 3;

        McdMeResult* res = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr, &ref.fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res),
                  MCD_SUCCESS);
        EXPECT_EQ(res->pel, 4u);

        McdRecalcCfg rc1 = {};
        rc1.thsad            = 0; /* force refine every block */
        rc1.smooth           = true;
        rc1.blksize          = 16;
        rc1.blksizev         = 16;
        rc1.overlap          = 8;
        rc1.overlapv         = 8;
        rc1.overlap_explicit = true;
        rc1.search           = MCD_SEARCH_EXHAUSTIVE;
        rc1.searchparam      = 3;
        rc1.mvlambda         = 1000;
        rc1.chroma           = true;
        rc1.pnew             = 25;
        rc1.meander          = true;
        rc1.satd             = true;
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(&cur.fr, &ref.fr, &rc1, &pipe.degrain, nullptr, res), MCD_SUCCESS);
        EXPECT_EQ(res->blk_w, 16u);
        EXPECT_EQ(res->blk_h, 16u);
        EXPECT_EQ(res->pel, 4u);

        McdRecalcCfg rc2 = rc1;
        rc2.smooth       = false;
        rc2.blksize      = 8;
        rc2.blksizev     = 8;
        rc2.overlap      = 4;
        rc2.overlapv     = 4;
        rc2.satd         = false;
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(&cur.fr, &ref.fr, &rc2, &pipe.degrain, nullptr, res), MCD_SUCCESS);
        EXPECT_EQ(res->blk_w, 8u);

        const int32_t exp_x = static_cast<int32_t>(std::lround(sx * 4.0));
        const int32_t exp_y = static_cast<int32_t>(std::lround(sy * 4.0));
        uint32_t      ok    = 0, tot = 0;
        for (uint32_t by = 3; by + 3 < res->n_blks_y; ++by) {
            for (uint32_t bx = 3; bx + 3 < res->n_blks_x; ++bx) {
                const McdVector& v = res->vecs[by * res->n_blks_x + bx];
                if (std::abs(v.x - exp_x) <= 1 && std::abs(v.y - exp_y) <= 1) {
                    ok++;
                }
                tot++;
            }
        }
        EXPECT_GT(ok * 10u, tot * 8u) << "qpel recalc ok=" << ok << "/" << tot;
        svt_mcd_me_result_free(&res);
    }
}

TEST(McDenoiseMeTest, AnalyseAndRecalcAvx2MatchesScalarBitExact) {
    RtcdGuard guard;

    for (uint32_t bd : {8u, 10u}) {
        PaddedFrame cur(112, 84, bd, 80, 80);
        PaddedFrame ref(112, 84, bd, 80, 80);
        cur.fill_shifted_texture(0.0, 0.0);
        ref.fill_shifted_texture(-2.5, 1.5);
        cur.build_caches(2, 2, 2);
        ref.build_caches(2, 2, 2);

        McdPipelineConfig pipe;
        svt_mcd_pipeline_set_defaults(&pipe);
        pipe.analyse.blksize          = 32;
        pipe.analyse.blksizev         = 32;
        pipe.analyse.overlap          = 16;
        pipe.analyse.overlapv         = 16;
        pipe.analyse.overlap_explicit = true;
        pipe.analyse.search           = MCD_SEARCH_EXHAUSTIVE;
        pipe.analyse.searchparam      = 3;

        McdRecalcCfg rc = {};
        rc.thsad            = 200;
        rc.smooth           = true;
        rc.blksize          = 16;
        rc.blksizev         = 16;
        rc.overlap          = 8;
        rc.overlapv         = 8;
        rc.overlap_explicit = true;
        rc.search           = MCD_SEARCH_EXHAUSTIVE;
        rc.searchparam      = 3;
        rc.mvlambda         = 1000;
        rc.chroma           = true;
        rc.pnew             = 25;
        rc.meander          = true;
        rc.satd             = true;

        /* Scalar */
        svt_aom_setup_common_rtcd_internal(0);
        McdMeResult* res_c = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr, &ref.fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res_c),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(&cur.fr, &ref.fr, &rc, &pipe.degrain, nullptr, res_c), MCD_SUCCESS);

        /* AVX2 */
        svt_aom_setup_common_rtcd_internal(svt_aom_get_cpu_flags());
        McdMeResult* res_a = nullptr;
        ASSERT_EQ(svt_mcd_me_analyze_cfg(&cur.fr, &ref.fr, 1, &pipe.analyse, &pipe.degrain, nullptr, &res_a),
                  MCD_SUCCESS);
        ASSERT_EQ(svt_mcd_me_recalculate_cfg(&cur.fr, &ref.fr, &rc, &pipe.degrain, nullptr, res_a), MCD_SUCCESS);

        ASSERT_EQ(res_a->n_blks_x, res_c->n_blks_x);
        ASSERT_EQ(res_a->n_blks_y, res_c->n_blks_y);
        EXPECT_EQ(res_a->scene_change, res_c->scene_change);
        const uint32_t n = res_a->n_blks_x * res_a->n_blks_y;
        for (uint32_t i = 0; i < n; ++i) {
            ASSERT_EQ(res_a->vecs[i].x, res_c->vecs[i].x) << "bd=" << bd << " blk=" << i;
            ASSERT_EQ(res_a->vecs[i].y, res_c->vecs[i].y) << "bd=" << bd << " blk=" << i;
            ASSERT_EQ(res_a->vecs[i].sad, res_c->vecs[i].sad) << "bd=" << bd << " blk=" << i;
            ASSERT_EQ(res_a->vecs[i].sad_norm, res_c->vecs[i].sad_norm) << "bd=" << bd << " blk=" << i;
        }
        svt_mcd_me_result_free(&res_c);
        svt_mcd_me_result_free(&res_a);
    }
}

} // namespace
