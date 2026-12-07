#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "common.hpp"
#include "image_io.hpp"
#include "qi21_host.hpp"
#include "random.hpp"
#include "tokenizer.hpp"

using namespace axd;
using namespace axd::qi21;

#define CHECK(cond)                                                                                   \
    do {                                                                                              \
        if (!(cond)) {                                                                                \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);                      \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

#define CHECK_THROWS(expr)                                                                            \
    do {                                                                                              \
        bool threw = false;                                                                           \
        try {                                                                                         \
            (void)(expr);                                                                             \
        } catch (const std::exception &) {                                                            \
            threw = true;                                                                             \
        }                                                                                             \
        if (!threw) {                                                                                 \
            std::fprintf(stderr, "FAIL %s:%d: expected exception from %s\n", __FILE__, __LINE__, #expr); \
            std::exit(1);                                                                             \
        }                                                                                             \
    } while (0)

static void test_dimensions_and_ref_crop_guard() {
    auto d1 = calculate_dimensions(1024LL * 1024LL, 1.0);
    CHECK(d1[0] == 1024 && d1[1] == 1024);

    // 1448x1086 (odd latent size if unaligned) -> 1184x896 (lat 74x56), exact multiples of 32.
    auto d_odd = calculate_dimensions(1024LL * 1024LL, 1448.0 / 1086.0);
    CHECK(d_odd[0] == 1184 && d_odd[1] == 896);
    CHECK(d_odd[0] % 32 == 0 && d_odd[1] % 32 == 0);

    Image odd_img;
    odd_img.width = 1448;
    odd_img.height = 1086;
    odd_img.rgb.assign(size_t(1448) * 1086 * 3, 128);
    Image prep = prepare_ref_image(odd_img, 1024LL * 1024LL);
    CHECK(prep.width == 1184 && prep.height == 896);
    CHECK(prep.rgb.size() == size_t(1184) * 896 * 3);

    // Non-multiple-of-32 image must be rejected by packing entry guards (no heap OOB).
    Image bad_img;
    bad_img.width = 1000;
    bad_img.height = 1000;
    bad_img.rgb.assign(size_t(1000) * 1000 * 3, 64);
    std::array<int, 3> g{};
    CHECK_THROWS(vit_pixel_values_bf16(bad_img, g));
    CHECK_THROWS(image_to_vae_rgba(bad_img));

    // Crop guard trims cleanly.
    Image cropped = crop_to_multiple(bad_img, 32);
    CHECK(cropped.width == 992 && cropped.height == 992);
    auto px = vit_pixel_values_bf16(cropped, g);
    CHECK(g[0] == 1 && g[1] == 62 && g[2] == 62);
    CHECK(px.size() == size_t(62) * 62 * kVitPatchWidth);

    // Output alignment check.
    auto a1 = align_output_size(768, 1344);
    CHECK(a1[0] == 768 && a1[1] == 1344);
    auto a2 = align_output_size(1448, 1086);
    CHECK(a2[0] == 1440 && a2[1] == 1056);
    CHECK_THROWS(align_output_size(256, 256));
}

static void test_sigmas_and_rope_and_meta() {
    auto s40 = compute_sigmas(40, 4096);
    CHECK(s40.size() == 41);
    CHECK(std::abs(s40.front() - 1.0f) < 1e-5f);
    CHECK(s40.back() == 0.0f);
    for (size_t i = 1; i < s40.size(); ++i) CHECK(s40[i] < s40[i - 1]);

    auto s8 = compute_sigmas(8, 4096);
    CHECK(s8.size() == 9);
    CHECK(std::abs(s8.front() - 1.0f) < 1e-5f);
    CHECK(s8.back() == 0.0f);

    // T2I meta: 43 kept text tokens (all non-pad), target 64x64 (4096 tokens).
    std::vector<uint8_t> pad_t2i(43, 0);
    auto meta_t2i = compute_dit_rope_and_meta({{1, 64, 64}}, pad_t2i);
    CHECK(meta_t2i.prefix_len == 43);
    CHECK(meta_t2i.target_len == 4096);
    CHECK(meta_t2i.used_len == 43 + 4096);
    CHECK(meta_t2i.row_kv_end.size() == size_t(meta_t2i.used_len));
    CHECK(meta_t2i.row_kv_end[0] == 1);
    CHECK(meta_t2i.row_kv_end[42] == 43);
    CHECK(meta_t2i.row_kv_end[43] == meta_t2i.used_len);
    CHECK(meta_t2i.rope_bf16.size() == size_t(meta_t2i.used_len) * 128);

    // 1-Ref Edit meta: 1083 kept tokens with 1024 image pads -> 4096 ref tokens + 59 text tokens = 4155 prefix.
    std::vector<uint8_t> pad_edit(1083, 0);
    for (int i = 5; i < 5 + 1024; ++i) pad_edit[i] = 1;
    auto meta_edit = compute_dit_rope_and_meta({{1, 64, 64}, {1, 64, 64}}, pad_edit);
    CHECK(meta_edit.prefix_len == 4155);
    CHECK(meta_edit.target_len == 4096);
    CHECK(meta_edit.used_len == 8251);
    CHECK(meta_edit.row_kv_end[0] == 1);
    CHECK(meta_edit.row_kv_end[5] == 5 + 4096);
    CHECK(meta_edit.row_kv_end[4155] == 8251);
}

static void test_vae_tiling_and_stitching() {
    auto ys = vae_tile_starts(64, 24, 6);
    CHECK(ys.size() == 4 && ys.front() == 0 && ys.back() == 40);
    auto ys2 = vae_tile_starts(64, 16, 2);
    CHECK(ys2.front() == 0 && ys2.back() == 48);

    // Identity test: stitch tiles cropped from a smooth coordinate ramp.
    const int C = 3, H = 64, W = 64, th = 24, tw = 24;
    std::vector<float> full(size_t(C) * H * W);
    for (int c = 0; c < C; ++c)
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) full[(size_t(c) * H + y) * W + x] = float(c * 10000 + y * 100 + x);

    auto xs = ys;
    std::vector<std::vector<float>> tiles;
    for (int y : ys) {
        for (int x : xs) {
            std::vector<float> t(size_t(C) * th * tw);
            for (int c = 0; c < C; ++c)
                for (int dy = 0; dy < th; ++dy)
                    for (int dx = 0; dx < tw; ++dx)
                        t[(size_t(c) * th + dy) * tw + dx] = full[(size_t(c) * H + y + dy) * W + x + dx];
            tiles.push_back(std::move(t));
        }
    }
    auto stitched = vae_assemble_center_crop(tiles, int(ys.size()), int(xs.size()), ys, xs, C, H, W, th, tw);
    CHECK(stitched == full);
}

static void test_pack_unpack_and_lora_math() {
    // Pack/unpack round-trip.
    TorchGenerator rng(42);
    auto z = rng.randn(size_t(kLatentChannels) * 64 * 64);
    auto packed = pack_latents_nchw_to_bf16(z, 64, 64);
    CHECK(packed.size() == size_t(4096) * 64);
    auto unpacked = unpack_latents_bf16_to_nchw(packed, 64, 64);
    CHECK(unpacked.size() == z.size());
    for (size_t i = 0; i < 100; ++i) {
        CHECK(std::abs(unpacked[i] - bf16_to_f32(f32_to_bf16(z[i]))) < 1e-6f);
    }

    // Neox head permutation check: row [0,1,2,3] for 1 head dim 4 -> [0,2,1,3].
    std::vector<float> src = {0, 10, 1, 11, 2, 12, 3, 13};  // [4, 2]
    std::vector<float> dst(8);
    permute_rows_interleaved_to_neox(src.data(), dst.data(), 1, 4, 2);
    CHECK(dst[0] == 0 && dst[1] == 10 && dst[2] == 2 && dst[3] == 12);
    CHECK(dst[4] == 1 && dst[5] == 11 && dst[6] == 3 && dst[7] == 13);

    // SVD rank truncation preserves exact rank-2 matrix when truncating 4 -> 2.
    const int out = 8, in = 6, n = 4, k = 2;
    std::vector<float> B(out * n, 0.0f), A(n * in, 0.0f);
    for (int i = 0; i < out; ++i) {
        B[i * n + 0] = float(i + 1) * 0.25f;
        B[i * n + 1] = float((i % 3) - 1) * 0.5f;
        B[i * n + 2] = 0.5f * B[i * n + 0];
        B[i * n + 3] = -0.25f * B[i * n + 1];
    }
    for (int j = 0; j < in; ++j) {
        A[0 * in + j] = float(j + 1) * 0.3f;
        A[1 * in + j] = float((j % 2) ? 1 : -1) * 0.4f;
        A[2 * in + j] = float(j + 1) * 0.1f;
        A[3 * in + j] = float(j - 2) * 0.2f;
    }
    std::vector<float> BA_ref(out * in, 0.0f);
    for (int i = 0; i < out; ++i)
        for (int j = 0; j < in; ++j)
            for (int r = 0; r < n; ++r) BA_ref[i * in + j] += B[i * n + r] * A[r * in + j];

    double kept_energy = truncate_rank_svd(B, A, out, in, n, k);
    CHECK(kept_energy > 0.9999);
    CHECK(int(B.size()) == out * k && int(A.size()) == k * in);
    for (int i = 0; i < out; ++i) {
        for (int j = 0; j < in; ++j) {
            float got = 0.0f;
            for (int r = 0; r < k; ++r) got += B[i * k + r] * A[r * in + j];
            CHECK(std::abs(got - BA_ref[i * in + j]) < 1e-3f);
        }
    }

    // Tier pickers & 8-step LoRA name detection.
    CHECK(pick_tier_1d({1536, 2560, 4608, 9728, 16896}, 4144, "vit") == 4608);
    auto pair = pick_dit_target_tier({{4096, 256}, {4096, 4352}, {4096, 8448}}, 4096, 4155);
    CHECK(pair[0] == 4096 && pair[1] == 4352);
    CHECK(is_8step_lora_name("p_q_image_2.1_8_steps_v0.1_comfyui_bf16"));
    CHECK(!is_8step_lora_name("anime_style_v1"));
}

int main() {
    test_dimensions_and_ref_crop_guard();
    test_sigmas_and_rope_and_meta();
    test_vae_tiling_and_stitching();
    test_pack_unpack_and_lora_math();
    std::printf("qi21_host_tests: ALL PASSED\n");
    return 0;
}
