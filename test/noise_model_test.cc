/*
 * Copyright(c) 2022 Intel Corporation
 *
 * This source code is subject to the terms of the BSD 2 Clause License and
 * the Alliance for Open Media Patent License 1.0. If the BSD 2 Clause License
 * was not distributed with this source code in the LICENSE file, you can
 * obtain it at https://www.aomedia.org/license/software-license. If the
 * Alliance for Open Media Patent License 1.0 was not distributed with this
 * source code in the PATENTS file, you can obtain it at
 * https://www.aomedia.org/license/patent-license.
 */
#include "gtest/gtest.h"
#include "random.h"
#include "definitions.h"
#include "aom_dsp_rtcd.h"
#include "noise_util.h"
#include "noise_model.h"
#include "film_grain_analysis.h"
#include <cmath>
#include <random>
#include <vector>

namespace {
using svt_av1_test_tool::SVTRandom;
extern "C" void setup_test_env();
#if CONFIG_ENABLE_FILM_GRAIN
const int32_t MAX_SIZE = 300;
const int32_t test_time = 20;

void rand_double_array(double *buf, int32_t size, SVTRandom *rnd_float) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = (double)rnd_float->random_float();
    }
}

void rand_float_array(float *buf, int32_t size, SVTRandom *rnd_float) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = rnd_float->random_float();
    }
}

void rand_u8_array(uint8_t *buf, int32_t size, SVTRandom *rnd) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = rnd->random();
    }
}

void rand_u16_array(uint16_t *buf, int32_t size, SVTRandom *rnd) {
    for (int32_t i = 0; i < size; i++) {
        buf[i] = rnd->random();
    }
}

TEST(fg_add_block_observations_internal, AVX2) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // only input
    double *buffer = new double[MAX_SIZE];
    // only output
    double *buffer_norm_ref = new double[MAX_SIZE];
    double *buffer_norm_mod = new double[MAX_SIZE];
    // input and output
    double *b_buff_ref = new double[MAX_SIZE];
    double *b_buff_mod = new double[MAX_SIZE];
    double *a_buff_ref = new double[MAX_SIZE * MAX_SIZE];
    double *a_buff_mod = new double[MAX_SIZE * MAX_SIZE];

    memset(buffer_norm_ref, 0, sizeof(double) * MAX_SIZE);
    memset(buffer_norm_mod, 0, sizeof(double) * MAX_SIZE);
    // only input
    rand_double_array(buffer, MAX_SIZE, &rnd_float);

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;
        double val = (double)rnd_float.random_float();
        double recp_sqr = (double)rnd_float.random_float();

        // input and output
        rand_double_array(b_buff_ref, MAX_SIZE, &rnd_float);
        memcpy(b_buff_mod, b_buff_ref, sizeof(double) * MAX_SIZE);
        rand_double_array(a_buff_ref, MAX_SIZE * MAX_SIZE, &rnd_float);
        memcpy(a_buff_mod, a_buff_ref, sizeof(double) * MAX_SIZE * MAX_SIZE);

        svt_av1_add_block_observations_internal_c(
            n, val, recp_sqr, buffer, buffer_norm_ref, b_buff_ref, a_buff_ref);
        svt_av1_add_block_observations_internal_avx2(
            n, val, recp_sqr, buffer, buffer_norm_mod, b_buff_mod, a_buff_mod);

        // compare results
        ASSERT_EQ(0, memcmp(b_buff_ref, b_buff_mod, sizeof(double) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "add_block_observations b_buff_ mismatch!\n";
        ASSERT_EQ(
            0,
            memcmp(
                a_buff_ref, a_buff_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "add_block_observations a_buff_ mismatch!\n";
        ASSERT_EQ(
            0,
            memcmp(buffer_norm_ref, buffer_norm_mod, sizeof(double) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "add_block_observations buffer_norm_ mismatch!\n";
    }

    delete[] buffer;
    delete[] buffer_norm_ref;
    delete[] buffer_norm_mod;
    delete[] b_buff_ref;
    delete[] b_buff_mod;
    delete[] a_buff_ref;
    delete[] a_buff_mod;
}

TEST(fg_pointwise_multiply, AVX2) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // only input
    float *a_buff = new float[MAX_SIZE];
    double *b_d_buff = new double[MAX_SIZE];
    double *c_d_buff = new double[MAX_SIZE];
    // only output
    float *b_buff_ref = new float[MAX_SIZE];
    float *b_buff_mod = new float[MAX_SIZE];
    float *c_buff_ref = new float[MAX_SIZE];
    float *c_buff_mod = new float[MAX_SIZE];

    memset(b_buff_ref, 0, sizeof(float) * MAX_SIZE);
    memset(b_buff_mod, 0, sizeof(float) * MAX_SIZE);
    memset(c_buff_ref, 0, sizeof(float) * MAX_SIZE);
    memset(c_buff_mod, 0, sizeof(float) * MAX_SIZE);

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;

        // input
        rand_float_array(a_buff, MAX_SIZE, &rnd_float);
        rand_double_array(b_d_buff, MAX_SIZE, &rnd_float);
        rand_double_array(c_d_buff, MAX_SIZE, &rnd_float);

        svt_av1_pointwise_multiply_c(
            a_buff, b_buff_ref, c_buff_ref, b_d_buff, c_d_buff, n);
        svt_av1_pointwise_multiply_avx2(
            a_buff, b_buff_mod, c_buff_mod, b_d_buff, c_d_buff, n);

        // compare results
        ASSERT_EQ(0, memcmp(b_buff_ref, b_buff_mod, sizeof(float) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "pointwise_multiply b_buff_ mismatch!\n";
        ASSERT_EQ(0, memcmp(c_buff_ref, c_buff_mod, sizeof(float) * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "pointwise_multiply c_buff_ mismatch!\n";
    }

    delete[] a_buff;
    delete[] b_d_buff;
    delete[] c_d_buff;
    delete[] b_buff_ref;
    delete[] b_buff_mod;
    delete[] c_buff_ref;
    delete[] c_buff_mod;
}

TEST(fg_apply_window_to_plane, AVX2) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // only input
    float *block = new float[MAX_SIZE * MAX_SIZE];
    float *plane = new float[MAX_SIZE * MAX_SIZE];
    float *window = new float[MAX_SIZE * MAX_SIZE];
    // input and output
    float *out_ref = new float[MAX_SIZE * MAX_SIZE];
    float *out_mod = new float[MAX_SIZE * MAX_SIZE];

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;

        // input
        rand_float_array(block, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_float_array(plane, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_float_array(window, MAX_SIZE * MAX_SIZE, &rnd_float);
        // input and output
        rand_float_array(out_ref, MAX_SIZE * MAX_SIZE, &rnd_float);
        memcpy(out_mod, out_ref, sizeof(float) * MAX_SIZE * MAX_SIZE);

        svt_av1_apply_window_function_to_plane_c(
            MAX_SIZE, n, out_ref, MAX_SIZE, block, plane, window);
        svt_av1_apply_window_function_to_plane_avx2(
            MAX_SIZE, n, out_mod, MAX_SIZE, block, plane, window);

        // compare results
        ASSERT_EQ(0,
                  memcmp(out_ref, out_mod, sizeof(float) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "apply_window_to_plane mismatch!\n";
    }

    delete[] block;
    delete[] plane;
    delete[] window;
    delete[] out_ref;
    delete[] out_mod;
}

TEST(fg_noise_tx_filter, AVX2) {
    SVTRandom rnd_float(-10.0f, 10.0f);

    // input and output
    float *out_ref = new float[2 * MAX_SIZE * MAX_SIZE];
    float *out_mod = new float[2 * MAX_SIZE * MAX_SIZE];

    for (int i = 0; i < test_time; i++) {
        int32_t n = (200 + test_time) % MAX_SIZE;
        float psd = rnd_float.random_float();

        // input and output
        rand_float_array(out_ref, 2 * MAX_SIZE * MAX_SIZE, &rnd_float);
        memcpy(out_mod, out_ref, sizeof(float) * 2 * MAX_SIZE * MAX_SIZE);

        svt_aom_noise_tx_filter_c(n, out_ref, psd);
        svt_aom_noise_tx_filter_avx2(n, out_mod, psd);

        // compare results
        ASSERT_EQ(0,
                  memcmp(out_ref, out_mod, sizeof(float) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "apply_window_to_plane mismatch!\n";
    }

    delete[] out_ref;
    delete[] out_mod;
}

TEST(fg_flat_block_finder_extract_block, lbd_AVX2) {
    SVTRandom rnd_float(-10.0f, 10.0f);
    SVTRandom rnd_uint8(0, 255);

    // input
    uint8_t *data = new uint8_t[MAX_SIZE * MAX_SIZE];
    AomFlatBlockFinder *block_finder = new AomFlatBlockFinder;
    block_finder->at_a_inv = new double[MAX_SIZE * MAX_SIZE];
    block_finder->A = new double[MAX_SIZE * MAX_SIZE];
    block_finder->num_params = 10; /*unused*/
    block_finder->normalization = 255;
    block_finder->use_highbd = 0;

    // output
    double *block_ref = new double[MAX_SIZE * MAX_SIZE];
    double *block_mod = new double[MAX_SIZE * MAX_SIZE];
    double *plane_ref = new double[MAX_SIZE * MAX_SIZE];
    double *plane_mod = new double[MAX_SIZE * MAX_SIZE];
    for (int i = 0; i < MAX_SIZE * MAX_SIZE; i++) {
        block_ref[i] = 0.0;
        block_mod[i] = 0.0;
        plane_ref[i] = 0.0;
        plane_mod[i] = 0.0;
    }

    for (int i = 0; i < test_time; i++) {
        block_finder->block_size = (50 + test_time) % MAX_SIZE;
        int32_t offsx = i == 0   ? -1
                        : i == 1 ? (MAX_SIZE + 100)
                                 : rnd_uint8.random() % 10;
        int32_t offsy = rnd_uint8.random() % 10;

        // input
        rand_u8_array(data, MAX_SIZE * MAX_SIZE, &rnd_uint8);
        rand_double_array(
            block_finder->at_a_inv, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_double_array(block_finder->A, MAX_SIZE * MAX_SIZE, &rnd_float);

        // input and output
        svt_aom_flat_block_finder_extract_block_c(block_finder,
                                                  data,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  offsx,
                                                  offsy,
                                                  plane_ref,
                                                  block_ref);
        svt_aom_flat_block_finder_extract_block_avx2(block_finder,
                                                     data,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     offsx,
                                                     offsy,
                                                     plane_mod,
                                                     block_mod);

        // compare results
        ASSERT_EQ(
            0,
            memcmp(block_ref, block_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block block_ mismatch !\n ";
        ASSERT_EQ(
            0,
            memcmp(plane_ref, plane_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block plane_ mismatch !\n ";
    }

    delete[] data;
    delete[] block_ref;
    delete[] block_mod;
    delete[] plane_ref;
    delete[] plane_mod;
    delete[] block_finder->at_a_inv;
    delete[] block_finder->A;
    delete block_finder;
}

TEST(fg_flat_block_finder_extract_block, hbd_AVX2) {
    SVTRandom rnd_float(-10.0f, 10.0f);
    SVTRandom rnd_uint16(0, 1023);

    // input
    uint16_t *data = new uint16_t[MAX_SIZE * MAX_SIZE];
    AomFlatBlockFinder *block_finder = new AomFlatBlockFinder;
    block_finder->at_a_inv = new double[MAX_SIZE * MAX_SIZE];
    block_finder->A = new double[MAX_SIZE * MAX_SIZE];
    block_finder->num_params = 10; /*unused*/
    block_finder->normalization = 1023;
    block_finder->use_highbd = 1;

    // output
    double *block_ref = new double[MAX_SIZE * MAX_SIZE];
    double *block_mod = new double[MAX_SIZE * MAX_SIZE];
    double *plane_ref = new double[MAX_SIZE * MAX_SIZE];
    double *plane_mod = new double[MAX_SIZE * MAX_SIZE];
    for (int i = 0; i < MAX_SIZE * MAX_SIZE; i++) {
        block_ref[i] = 0.0;
        block_mod[i] = 0.0;
        plane_ref[i] = 0.0;
        plane_mod[i] = 0.0;
    }

    for (int i = 0; i < test_time; i++) {
        block_finder->block_size = (50 + test_time) % MAX_SIZE;
        int32_t offsx = i == 0   ? -1
                        : i == 1 ? (MAX_SIZE + 100)
                                 : rnd_uint16.random() % 10;
        int32_t offsy = rnd_uint16.random() % 10;

        // input
        rand_u16_array(data, MAX_SIZE * MAX_SIZE, &rnd_uint16);
        rand_double_array(
            block_finder->at_a_inv, MAX_SIZE * MAX_SIZE, &rnd_float);
        rand_double_array(block_finder->A, MAX_SIZE * MAX_SIZE, &rnd_float);

        // input and output
        svt_aom_flat_block_finder_extract_block_c(block_finder,
                                                  (uint8_t *)data,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  MAX_SIZE,
                                                  offsx,
                                                  offsy,
                                                  plane_ref,
                                                  block_ref);
        svt_aom_flat_block_finder_extract_block_avx2(block_finder,
                                                     (uint8_t *)data,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     MAX_SIZE,
                                                     offsx,
                                                     offsy,
                                                     plane_mod,
                                                     block_mod);

        // compare results
        ASSERT_EQ(
            0,
            memcmp(block_ref, block_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block block_ mismatch !\n ";
        ASSERT_EQ(
            0,
            memcmp(plane_ref, plane_mod, sizeof(double) * MAX_SIZE * MAX_SIZE))
            << "test"
            << "[" << i << "] "
            << "flat_block_finder_extract_block plane_ mismatch !\n ";
    }

    delete[] data;
    delete[] block_ref;
    delete[] block_mod;
    delete[] plane_ref;
    delete[] plane_mod;
    delete[] block_finder->at_a_inv;
    delete[] block_finder->A;
    delete block_finder;
}
class AutoGrainPicture {
  public:
    AutoGrainPicture(int depth, int seed, bool noisy) {
        pic_.width = 256;
        pic_.height = 128;
        pic_.bit_depth = depth == 10 ? EB_TEN_BIT : EB_EIGHT_BIT;
        pic_.color_format = EB_YUV420;
        std::mt19937 random(seed);
        std::normal_distribution<double> noise(0, 4);
        for (int c = 0; c < 3; ++c) {
            const int w = pic_.width >> (c == 0 ? 0 : 1);
            const int h = pic_.height >> (c == 0 ? 0 : 1);
            const int stride = w + 16;
            high_[c].resize(stride * h, 0);
            low_[c].resize(stride * h / 4, 0);
            pic_.buffer[c] = high_[c].data();
            pic_.buffer_bit_inc[c] = low_[c].data();
            pic_.stride[c] = pic_.stride_bit_inc[c] = stride;
            for (int y = 0; y < h; ++y) {
                for (int x = 0; x < w; ++x) {
                    const double value =
                        100 + x * 0.25 + (noisy ? noise(random) : 0);
                    const int sample =
                        (int)std::round(value * (depth == 10 ? 4 : 1));
                    high_[c][y * stride + x] =
                        (uint8_t)(sample >> (depth == 10 ? 2 : 0));
                    low_[c][y * stride / 4 + x / 4] |= (sample & 3)
                                                       << (6 - 2 * (x & 3));
                }
            }
        }
    }
    EbPictureBufferDesc pic_ = {};
    std::vector<uint8_t> high_[3], low_[3];
};

class StillGrainPicture {
  public:
    enum Pattern { kLinear, kQuadratic, kBrightWhiteWithNoisyPatch, kCleanChecker, kCorrelatedEdge };

    StillGrainPicture(int buf_w, int buf_h, int act_w, int act_h, int depth,
                      EbColorFormat fmt, Pattern pat, int seed, double sigma8,
                      EbColorRange range = EB_CR_FULL_RANGE) {
        pic_.width = buf_w;
        pic_.height = buf_h;
        pic_.bit_depth = depth == 10 ? EB_TEN_BIT : EB_EIGHT_BIT;
        pic_.color_format = fmt;
        const int ss_x = (fmt == EB_YUV444) ? 0 : 1;
        const int ss_y = (fmt == EB_YUV444) ? 0 : 1;
        const int scale = (depth == 10) ? 4 : 1;
        const int max_v = (1 << depth) - 1;
        const int white_v = (range == EB_CR_FULL_RANGE ? 255 : 235) * scale;
        std::mt19937 rng(seed);
        std::normal_distribution<double> noise(0.0, sigma8);

        // Precompute correlated noise for kCorrelatedEdge using a 3x3 smoothing kernel.
        std::vector<double> raw_noise(act_w * act_h, 0.0);
        if (sigma8 > 0.0 && pat == kCorrelatedEdge) {
            std::vector<double> white(act_w * act_h);
            for (double &v : white) v = noise(rng);
            for (int y = 0; y < act_h; ++y) {
                for (int x = 0; x < act_w; ++x) {
                    double acc = 0.0;
                    int cnt = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int yy = std::max(0, std::min(act_h - 1, y + dy));
                        for (int dx = -1; dx <= 1; ++dx) {
                            const int xx = std::max(0, std::min(act_w - 1, x + dx));
                            acc += white[yy * act_w + xx];
                            ++cnt;
                        }
                    }
                    // Scale so std remains roughly sigma8 after box smoothing.
                    raw_noise[y * act_w + x] = (acc / cnt) * 2.2;
                }
            }
        }

        for (int c = 0; c < 3; ++c) {
            const int sx = c ? ss_x : 0;
            const int sy = c ? ss_y : 0;
            const int pw = (buf_w + sx) >> sx;
            const int ph = (buf_h + sy) >> sy;
            const int aw = (act_w + sx) >> sx;
            const int ah = (act_h + sy) >> sy;
            const int stride = ((pw + 15) / 16) * 16 + 16;
            high_[c].resize((size_t)stride * ph, 0);
            low_[c].resize((size_t)(stride / 4) * ph, 0);
            pic_.buffer[c] = high_[c].data();
            pic_.buffer_bit_inc[c] = low_[c].data();
            pic_.stride[c] = pic_.stride_bit_inc[c] = stride;
            for (int y = 0; y < ph; ++y) {
                for (int x = 0; x < pw; ++x) {
                    const int ax = std::min(x, aw - 1);
                    const int ay = std::min(y, ah - 1);
                    double base = 128.0;
                    double n = 0.0;
                    if (pat == kLinear) {
                        base = 96.0 + ax * 0.25;
                        n = (sigma8 > 0.0 && x < aw && y < ah) ? noise(rng) : 0.0;
                    } else if (pat == kQuadratic) {
                        const double nx = (double)ax / std::max(1, aw) - 0.5;
                        const double ny = (double)ay / std::max(1, ah) - 0.5;
                        base = 128.0 + 90.0 * (nx * nx - ny * ny) + 40.0 * nx;
                        n = (sigma8 > 0.0 && x < aw && y < ah) ? noise(rng) : 0.0;
                    } else if (pat == kBrightWhiteWithNoisyPatch) {
                        if (ay < (ah * 7) / 10) {
                            base = (double)white_v / scale;
                            n = 0.0;
                        } else {
                            base = 110.0;
                            n = (sigma8 > 0.0 && x < aw && y < ah) ? noise(rng) : 0.0;
                        }
                    } else if (pat == kCleanChecker) {
                        base = (((ax / 4) + (ay / 4)) & 1) ? 180.0 : 80.0;
                        n = 0.0;
                    } else if (pat == kCorrelatedEdge) {
                        base = (ax < aw / 2) ? 70.0 : 190.0;
                        if (sigma8 > 0.0 && x < aw && y < ah) {
                            n = (c == 0) ? raw_noise[ay * aw + ax] : noise(rng) * 0.4;
                        }
                    }
                    // Poison padded strip outside active area with flat edge value to ensure
                    // active-bound clipping ignores padding.
                    const int sample = (x >= aw || y >= ah)
                        ? 16 * scale
                        : std::max(0, std::min(max_v, (int)std::round((base + n) * scale)));
                    high_[c][y * stride + x] = (uint8_t)(sample >> (depth == 10 ? 2 : 0));
                    low_[c][y * (stride / 4) + (x >> 2)] |= (sample & 3) << (6 - 2 * (x & 3));
                }
            }
        }
    }

    int read_sample(int c, int x, int y) const {
        const int stride = pic_.stride[c];
        int v = high_[c][y * stride + x];
        if (pic_.bit_depth == EB_TEN_BIT) {
            v = (v << 2) | ((low_[c][y * (stride / 4) + (x >> 2)] >> (6 - 2 * (x & 3))) & 3);
        }
        return v;
    }

    EbPictureBufferDesc pic_ = {};
    std::vector<uint8_t> high_[3], low_[3];
};

static double grain_strength(const AomFilmGrain &grain) {
    const int value = grain.num_y_points ? grain.scaling_points_y[0][1] : 0;
    return std::ldexp((double)value, 5 - grain.scaling_shift);
}

TEST(AutomaticFilmGrain, IndependentAndRepeatedFrames) {
    setup_test_env();
    for (int depth : {8, 10}) {
        for (bool repeated : {false, true}) {
            AutoGrainPicture source(depth, 13, true);
            AutoGrainPicture next(depth, 37, true);
            const std::vector<uint8_t> before = source.high_[0];
            SvtFgaContext *ctx = svt_aom_fga_create(256, 128, depth);
            ASSERT_NE(nullptr, ctx);
            AomFilmGrain grain = {};
            grain.random_seed = 123;
            ASSERT_TRUE(svt_aom_fga_run(ctx,
                                        &source.pic_,
                                        repeated ? &source.pic_ : &next.pic_,
                                        false,
                                        false,
                                        &grain));
            EXPECT_TRUE(grain.apply_grain);
            EXPECT_GE(grain_strength(grain), 3.0);
            EXPECT_LE(grain_strength(grain), 5.0);
            EXPECT_EQ(123, grain.random_seed);
            EXPECT_EQ(before, source.high_[0]);
            AutoGrainPicture clean(depth, 0, false);
            ASSERT_TRUE(svt_aom_fga_run(
                ctx, &clean.pic_, &clean.pic_, true, false, &grain));
            EXPECT_FALSE(grain.apply_grain);
            svt_aom_fga_free(ctx);
        }
    }
}

TEST(AutomaticFilmGrain, DenoisingPreservesReference) {
    setup_test_env();
    for (int depth : {8, 10}) {
        AutoGrainPicture source(depth, 13, true);
        AutoGrainPicture next(depth, 37, true);
        const std::vector<uint8_t> before = source.high_[0];
        const std::vector<uint8_t> reference = next.high_[0];
        SvtFgaContext *ctx = svt_aom_fga_create(256, 128, depth);
        ASSERT_NE(nullptr, ctx);
        AomFilmGrain grain = {};
        ASSERT_TRUE(svt_aom_fga_run(
            ctx, &source.pic_, &next.pic_, false, true, &grain));
        EXPECT_TRUE(grain.apply_grain);
        EXPECT_NE(before, source.high_[0]);
        EXPECT_EQ(reference, next.high_[0]);
        svt_aom_fga_free(ctx);
    }
}

TEST(AutomaticFilmGrainStillImage, FormatsBitDepthsAndRange) {
    setup_test_env();
    for (EbColorFormat fmt : {EB_YUV420, EB_YUV444}) {
        for (int depth : {8, 10}) {
            for (bool denoise : {false, true}) {
                for (EbColorRange range : {EB_CR_FULL_RANGE, EB_CR_STUDIO_RANGE}) {
                    StillGrainPicture pic(256, 192, 256, 192, depth, fmt,
                                          StillGrainPicture::kLinear, 42, 4.5, range);
                    const SvtFgaConfig cfg = {
                        256, 192, 256, 192, depth, fmt, range, true};
                    SvtFgaContext *ctx = svt_aom_fga_create_ex(&cfg);
                    ASSERT_NE(nullptr, ctx);
                    AomFilmGrain grain = {};
                    grain.random_seed = 777;
                    ASSERT_TRUE(svt_aom_fga_run(ctx, &pic.pic_, nullptr, false, denoise, &grain));
                    EXPECT_TRUE(grain.apply_grain);
                    EXPECT_EQ(777, grain.random_seed);
                    EXPECT_EQ(depth, grain.bit_depth);
                    EXPECT_EQ(range == EB_CR_STUDIO_RANGE ? 1 : 0, grain.clip_to_restricted_range);
                    EXPECT_TRUE(svt_aom_film_grain_params_valid(&grain, fmt == EB_YUV420));
                    EXPECT_GE(grain_strength(grain), 2.5);
                    EXPECT_LE(grain_strength(grain), 6.5);
                    svt_aom_fga_free(ctx);
                }
            }
        }
    }
}

TEST(AutomaticFilmGrainStillImage, QuadraticGradientAndSmallFallback) {
    setup_test_env();
    StillGrainPicture quad(256, 192, 256, 192, 10, EB_YUV444,
                           StillGrainPicture::kQuadratic, 19, 5.0);
    const SvtFgaConfig cfg_q = {256, 192, 256, 192, 10, EB_YUV444, EB_CR_FULL_RANGE, true};
    SvtFgaContext *ctx_q = svt_aom_fga_create_ex(&cfg_q);
    ASSERT_NE(nullptr, ctx_q);
    AomFilmGrain grain = {};
    ASSERT_TRUE(svt_aom_fga_run(ctx_q, &quad.pic_, nullptr, false, false, &grain));
    EXPECT_TRUE(grain.apply_grain);
    EXPECT_GE(grain_strength(grain), 3.0);
    EXPECT_LE(grain_strength(grain), 7.5);
    svt_aom_fga_free(ctx_q);

    // 24x24 forces the 16x16 fallback pass cleanly.
    StillGrainPicture tiny(32, 32, 24, 24, 8, EB_YUV420,
                           StillGrainPicture::kLinear, 23, 4.0);
    const SvtFgaConfig cfg_s = {32, 32, 24, 24, 8, EB_YUV420, EB_CR_FULL_RANGE, true};
    SvtFgaContext *ctx_s = svt_aom_fga_create_ex(&cfg_s);
    ASSERT_NE(nullptr, ctx_s);
    grain = {};
    ASSERT_TRUE(svt_aom_fga_run(ctx_s, &tiny.pic_, nullptr, false, true, &grain));
    EXPECT_TRUE(grain.apply_grain);
    EXPECT_TRUE(svt_aom_film_grain_params_valid(&grain, true));
    svt_aom_fga_free(ctx_s);
}

TEST(AutomaticFilmGrainStillImage, BrightWhiteFullRangeOddAndCleanRejection) {
    setup_test_env();
    // >65% pure white background with noisy subject must not reject the frame.
    StillGrainPicture bright(256, 256, 256, 256, 8, EB_YUV420,
                             StillGrainPicture::kBrightWhiteWithNoisyPatch, 31, 4.5,
                             EB_CR_FULL_RANGE);
    const SvtFgaConfig cfg_b = {256, 256, 256, 256, 8, EB_YUV420, EB_CR_FULL_RANGE, true};
    SvtFgaContext *ctx_b = svt_aom_fga_create_ex(&cfg_b);
    ASSERT_NE(nullptr, ctx_b);
    AomFilmGrain grain = {};
    ASSERT_TRUE(svt_aom_fga_run(ctx_b, &bright.pic_, nullptr, false, false, &grain));
    EXPECT_TRUE(grain.apply_grain);
    EXPECT_GE(grain_strength(grain), 2.5);
    svt_aom_fga_free(ctx_b);

    // Odd active dimensions inside padded buffer with flat poison outside active area.
    StillGrainPicture odd(136, 104, 127, 95, 10, EB_YUV420,
                          StillGrainPicture::kLinear, 55, 4.0);
    const SvtFgaConfig cfg_o = {136, 104, 127, 95, 10, EB_YUV420, EB_CR_FULL_RANGE, true};
    SvtFgaContext *ctx_o = svt_aom_fga_create_ex(&cfg_o);
    ASSERT_NE(nullptr, ctx_o);
    grain = {};
    ASSERT_TRUE(svt_aom_fga_run(ctx_o, &odd.pic_, nullptr, false, true, &grain));
    EXPECT_TRUE(grain.apply_grain);
    EXPECT_TRUE(svt_aom_film_grain_params_valid(&grain, true));
    svt_aom_fga_free(ctx_o);

    // Clean checkerboard must not trigger spurious grain, and noisy -> clean still calls must be independent.
    StillGrainPicture checker(128, 128, 128, 128, 8, EB_YUV444,
                              StillGrainPicture::kCleanChecker, 0, 0.0);
    StillGrainPicture noisy(128, 128, 128, 128, 8, EB_YUV444,
                            StillGrainPicture::kLinear, 71, 4.5);
    StillGrainPicture clean(128, 128, 128, 128, 8, EB_YUV444,
                            StillGrainPicture::kLinear, 0, 0.0);
    const SvtFgaConfig cfg_c = {128, 128, 128, 128, 8, EB_YUV444, EB_CR_FULL_RANGE, true};
    SvtFgaContext *ctx_c = svt_aom_fga_create_ex(&cfg_c);
    ASSERT_NE(nullptr, ctx_c);
    ASSERT_TRUE(svt_aom_fga_run(ctx_c, &checker.pic_, nullptr, false, false, &grain));
    EXPECT_FALSE(grain.apply_grain);
    ASSERT_TRUE(svt_aom_fga_run(ctx_c, &noisy.pic_, nullptr, false, false, &grain));
    EXPECT_TRUE(grain.apply_grain);
    ASSERT_TRUE(svt_aom_fga_run(ctx_c, &clean.pic_, nullptr, false, false, &grain));
    EXPECT_FALSE(grain.apply_grain);
    svt_aom_fga_free(ctx_c);
}

TEST(AutomaticFilmGrainStillImage, Empirical2dPsdDenoisingPreservesEdges) {
    setup_test_env();
    StillGrainPicture pic(256, 128, 256, 128, 8, EB_YUV420,
                          StillGrainPicture::kCorrelatedEdge, 89, 5.0);
    auto flat_var = [&](int x0, int x1) {
        double sum = 0.0, sq = 0.0;
        int n = 0;
        for (int y = 16; y < 112; ++y) {
            for (int x = x0; x < x1; ++x) {
                const double v = pic.read_sample(0, x, y);
                sum += v;
                sq += v * v;
                ++n;
            }
        }
        return sq / n - (sum / n) * (sum / n);
    };
    const double var_before = flat_var(16, 100);
    const SvtFgaConfig cfg = {256, 128, 256, 128, 8, EB_YUV420, EB_CR_FULL_RANGE, true};
    SvtFgaContext *ctx = svt_aom_fga_create_ex(&cfg);
    ASSERT_NE(nullptr, ctx);
    AomFilmGrain grain = {};
    ASSERT_TRUE(svt_aom_fga_run(ctx, &pic.pic_, nullptr, false, true, &grain));
    EXPECT_TRUE(grain.apply_grain);
    const double var_after = flat_var(16, 100);
    EXPECT_LT(var_after, var_before * 0.4);
    // Sharp vertical step at x = 128 (70 -> 190) must stay steep across x = 127..128.
    double left_avg = 0.0, right_avg = 0.0;
    for (int y = 16; y < 112; ++y) {
        left_avg += pic.read_sample(0, 127, y);
        right_avg += pic.read_sample(0, 128, y);
    }
    EXPECT_GT((right_avg - left_avg) / 96.0, 85.0);
    svt_aom_fga_free(ctx);
}

#endif  // CONFIG_ENABLE_FILM_GRAIN
}  // namespace
