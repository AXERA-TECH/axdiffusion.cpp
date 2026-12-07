// Host math regression: every expected value comes from an independent Python
// implementation of the upstream formulas.  No AXCL SDK or board is needed.
#include <map>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include "common.hpp"
#include "edit_host.hpp"
#include "image_io.hpp"
#include "json.hpp"
#include "model_dir.hpp"
#include "random.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"
#include "video_host.hpp"

namespace {
int g_failures = 0;
#define CHECK(cond)                                                                 \
    do {                                                                            \
        if (!(cond)) {                                                              \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            ++g_failures;                                                           \
        }                                                                           \
    } while (0)

template <typename T>
void eq(const T &a, const T &b) {
    if (!(a == b)) {
        std::fprintf(stderr, "mismatch: got %lld expected %lld\n", (long long)a, (long long)b);
        ++g_failures;
    }
}
void near(double a, double b, double tol = 1e-12) {
    if (!(std::abs(a - b) <= tol)) {
        std::fprintf(stderr, "mismatch: got %.17g expected %.17g (tol %.3g)\n", a, b, tol);
        ++g_failures;
    }
}
std::vector<uint16_t> u16(const nlohmann::json &j) {
    std::vector<uint16_t> v;
    for (auto &x : j) v.push_back(uint16_t(x.get<int>()));
    return v;
}

std::vector<int64_t> read_i64(const axd::TensorView &t) {
    std::vector<int64_t> v(size_t(t.numel()));
    if (t.dtype != "I64") std::abort();
    std::memcpy(v.data(), t.data, v.size() * 8);
    return v;
}
std::vector<int32_t> read_i32(const axd::TensorView &t) {
    std::vector<int32_t> v(size_t(t.numel()));
    if (t.dtype != "I32") std::abort();
    std::memcpy(v.data(), t.data, v.size() * 4);
    return v;
}
std::vector<double> read_f64(const axd::TensorView &t) {
    std::vector<double> v(size_t(t.numel()));
    if (t.dtype != "F64") std::abort();
    std::memcpy(v.data(), t.data, v.size() * 8);
    return v;
}
}  // namespace

int main() {
    std::ifstream f(AXD_TEST_DATA);
    if (!f) {
        std::fprintf(stderr, "cannot open %s\n", AXD_TEST_DATA);
        return 2;
    }
    auto ref = nlohmann::json::parse(f);
    using namespace axd::vhost;

    for (auto &item : ref["geometry"].items()) {
        const std::string &name = item.key();
        int w = 864, h = 480;
        double d = 3;
        if (name == "480p5") d = 5;
        if (name == "768p5") { d = 5; w = 1344; h = 768; }
        if (name == "480p3_portrait") { w = 480; h = 864; }
        auto g = video_geometry(d, w, h);
        auto &e = item.value();
        eq(g.frame_count, e.at("frame_count").get<int>());
        eq(g.latent_t, e.at("latent_t").get<int>());
        eq(g.audio_t, e.at("audio_t").get<int>());
        eq(g.latent_h, e.at("latent_h").get<int>());
        eq(g.latent_w, e.at("latent_w").get<int>());
        eq(g.frame_rows, e.at("frame_rows").get<int>());
        eq(g.video_rows, e.at("video_rows").get<int>());
        eq(g.audio_rows, e.at("audio_rows").get<int>());
    }
    {  // H3-Image edit: a 1448x1086 reference keeps its size -> odd latent 67x90, cropped to whole patches
        auto s = axd::edit::vae_size(1448, 1086);
        CHECK(s[0] == 1448 && s[1] == 1086);
        int h = 1086 / 16, w = 1448 / 16;
        CHECK(h == 67 && w == 90);
        std::vector<float> lat(size_t(24) * h * w);
        for (size_t i = 0; i < lat.size(); ++i) lat[i] = float(i);
        auto c = axd::edit::crop_to_patches(lat, 24, h, w);
        CHECK(h == 66 && w == 90 && c.size() == size_t(24) * 66 * 90);
        CHECK(c[(size_t(5) * 66 + 65) * 90 + 89] == lat[(size_t(5) * 67 + 65) * 90 + 89]);
        int h2 = 64, w2 = 64;
        CHECK(axd::edit::crop_to_patches(lat, 24, h2, w2).size() == lat.size() && h2 == 64);
    }
    CHECK(valid_preset(864, 480, 3));
    CHECK(!valid_preset(480, 864, 3));
    CHECK(valid_preset(640, 352, 5));
    CHECK(valid_preset(416, 256, 3));
    CHECK(!valid_preset(352, 640, 3));
    {
        // First/last keyframes (upstream packed_sequence.py): last-frame block at text_len + span - 5/3.
        CHECK(valid_keyframe_indices({0}) && valid_keyframe_indices({-1}) && valid_keyframe_indices({0, -1}));
        CHECK(!valid_keyframe_indices({-1, 0}) && !valid_keyframe_indices({0, 0}) && !valid_keyframe_indices({}));
        auto g = video_geometry(3, 416, 256);  // latent_t 22
        auto both = packed_layout(g, 10, 2, nullptr);
        auto pos = packed_positions(both);
        eq(both.cond_rows, 2 * g.frame_rows);
        CHECK(pos[10][0] == 10.0);
        CHECK(std::fabs(pos[10 + g.frame_rows][0] - 130.0) < 1e-9);
        CHECK(pos[10 + g.frame_rows][1] == pos[10][1] && pos[10 + g.frame_rows][2] == pos[10][2]);
        const std::vector<int> last{-1};
        auto only_last = packed_layout(g, 10, 1, nullptr, &last);
        CHECK(std::fabs(packed_positions(only_last)[10][0] - 130.0) < 1e-9);
    }
    CHECK(valid_preset(768, 1344, 5));
    CHECK(valid_preset(768, 1344, 3));
    CHECK(valid_preset(1536, 672, 5));
    CHECK(!valid_preset(1024, 576, 3));
    CHECK(!valid_preset(1344, 768, 4));
    // Canvases from upstream adapt_shape_v1 (minimax_h3_resolve_spatial_shape) for the finite ratio list.
    {
        const std::map<std::string, std::array<int, 2>> want = {
            {"21:9", {1536, 672}}, {"16:9", {1344, 768}}, {"4:3", {1024, 768}},
            {"1:1", {768, 768}},   {"3:4", {768, 1024}},  {"9:16", {768, 1344}}};
        eq(video_aspect_ratios().size(), want.size());
        for (const auto &a : video_aspect_ratios()) {
            int w = 0, h = 0;
            CHECK(parse_aspect_ratio(a, w, h));
            const auto c = video_canvas(768, w, h);
            eq(c[0], want.at(a)[0]);
            eq(c[1], want.at(a)[1]);
        }
        const auto c480 = video_canvas(480, 16, 9);
        eq(c480[0], 864);
        eq(c480[1], 480);
        const auto c360 = video_canvas(360, 16, 9);
        eq(c360[0], 640);
        eq(c360[1], 352);
        const auto c240 = video_canvas(240, 16, 9);
        eq(c240[0], 416);
        eq(c240[1], 256);
        int w = 0, h = 0;
        CHECK(!parse_aspect_ratio("16x9", w, h));
        CHECK(!parse_aspect_ratio("0:9", w, h));
        CHECK(!parse_aspect_ratio("16:", w, h));
        CHECK(nearest_video_aspect(1920, 1080) == "16:9");
        CHECK(nearest_video_aspect(1000, 1300) == "3:4");
        CHECK(nearest_video_aspect(500, 500) == "1:1");
        CHECK(nearest_video_aspect(2560, 1080) == "21:9");
    }
    eq(decoded_frame_count(22), 73);
    eq(decoded_frame_count(37), 124);

    auto check_sigmas = [](const nlohmann::json &j, int steps, float shift) {
        auto got = time_shift_sigmas(steps, shift);
        eq(got.size(), j.size());
        for (size_t i = 0; i < got.size() && i < j.size(); ++i) near(got[i], j[i].get<float>(), 0.0);
    };
    check_sigmas(ref["sigmas4_v"], 4, 12.0f);
    check_sigmas(ref["sigmas4_a"], 4, 3.0f);
    check_sigmas(ref["sigmas8_v"], 8, 12.0f);
    check_sigmas(ref["sigmas8_a"], 8, 3.0f);

    auto &lr = ref["layout"];
    Layout layout = packed_layout(video_geometry(3, 864, 480), lr["text_len"].get<int>(), lr["cond_frames"].get<int>());
    eq(layout.used, lr["used"].get<int>());
    eq(layout.cond_rows, lr["cond_rows"].get<int>());
    eq(layout.g.audio_rows, lr["audio_rows"].get<int>());
    eq(layout.g.video_rows, lr["video_rows"].get<int>());

    auto si = step_indices(layout, 11520, ref["sigmas4_v"][1].get<float>(), ref["sigmas4_a"][1].get<float>());
    for (int i = 0; i < 3; ++i) near(si.timesteps[i], ref["step"]["timesteps"][i].get<float>(), 1e-7);
    eq(si.combined.size(), size_t(11520));
    for (int r : {0, 1934, 1935, 2339, 2340, 11493, 11494, 11519}) {
        eq(si.combined[r], ref["step"]["combined"][r].get<uint32_t>());
        eq(si.inverse[r], ref["step"]["inverse"][r].get<int32_t>());
    }

    // Four real FL2VA sampling steps from the GPU golden case (480p/3 s,
    // 500 text rows, 405 keyframe rows, used 10059).  The padding indices are
    // zero even when the video timestep is not slot 0.
    {
        Layout gl = packed_layout(video_geometry(3, 864, 480), 500, 1);
        eq(gl.used, 10059);
        const auto sv4 = time_shift_sigmas(4, 12.0f);
        const auto sa4 = time_shift_sigmas(4, 3.0f);
        const float want_t[4][3] = {{0.0f, 0.9990000128746033f, 0.9990000128746033f},
                                    {0.027027010917663574f, 0.10000002384185791f, 0.9990000128746033f},
                                    {0.07692307233810425f, 0.25f, 0.9990000128746033f},
                                    {0.19999998807907104f, 0.5f, 0.9990000128746033f}};
        const uint32_t want_c[4][8] = {{1, 1, 3, 3, 2, 2, 0, 0},
                                       {1, 1, 6, 6, 5, 5, 0, 0},
                                       {1, 1, 6, 6, 5, 5, 0, 0},
                                       {1, 1, 6, 6, 5, 5, 0, 0}};
        const int32_t want_i[4][8] = {{0, 0, 1, 1, 0, 0, 0, 0},
                                      {0, 0, 2, 2, 1, 1, 0, 0},
                                      {0, 0, 2, 2, 1, 1, 0, 0},
                                      {0, 0, 2, 2, 1, 1, 0, 0}};
        const int rows[8] = {0, 499, 500, 904, 905, 1148, 1149, 1150};
        for (int s = 0; s < 4; ++s) {
            auto gs = step_indices(gl, 11776, sv4[s], sa4[s]);
            for (int i = 0; i < 3; ++i) near(gs.timesteps[i], want_t[s][i], 1e-7);
            for (int j = 0; j < 8; ++j) {
                eq(gs.combined[rows[j]], want_c[s][j]);
                eq(gs.inverse[rows[j]], want_i[s][j]);
            }
            eq(gs.combined[11775], 0u);
            eq(gs.inverse[11775], 0);
        }
    }

    // Vision rows carry text tag 0 but still use the video timestep slot.  The
    // upstream packed-index formula is token_tag + 3 * timestep_slot.
    {
        std::vector<int32_t> tags = {1, 0, 1};
        auto vl = packed_layout(video_geometry(3, 864, 480), 3, 1, &tags);
        auto vs = step_indices(vl, 11520, ref["sigmas4_v"][1].get<float>(), ref["sigmas4_a"][1].get<float>());
        eq(vs.combined[0], 1u + 3u * uint32_t(vs.inverse[0]));
        eq(vs.combined[1], 0u + 3u * uint32_t(vs.inverse[1]));
        eq(vs.combined[2], 1u + 3u * uint32_t(vs.inverse[2]));
        eq(vs.inverse[0], vs.inverse[1]);
        eq(vs.inverse[0], vs.inverse[2]);
    }

    {
        auto tp = text_presentation({10, 11}, {20, 21, 22}, 3, 90, 91, 92);
        std::vector<int32_t> ids = {10, 11, 90, 91, 91, 91, 92, 20, 21, 22};
        std::vector<int32_t> tags = {1, 1, 0, 0, 0, 0, 0, 1, 1, 1};
        std::vector<int32_t> mm = {0, 0, 0, 1, 1, 1, 0, 0, 0, 0};
        CHECK(tp.ids == ids);
        CHECK(tp.tags == tags);
        CHECK(tp.mm_types == mm);
        eq(tp.image_tokens, 3);
        eq(tp.prompt_tokens, 3);
        auto text_only = text_presentation({}, {7, 8}, 0, 90, 91, 92);
        CHECK(text_only.ids == std::vector<int32_t>({7, 8}));
        eq(text_only.image_tokens, 0);
    }

    {
        std::vector<VideoTier> tiers = {{9728, 1024}, {11520, 256}, {11776, 2048},
                                        {15872, 512},  {17920, 2048}, {38912, 2048},
                                        {40704, 2048}, {40960, 2048}};
        eq(select_video_tier(11494, tiers), 11520);
        eq(select_video_tier(11089, tiers), 11776);
        eq(select_video_tier(17334, tiers), 17920);
        eq(select_video_tier(40653, tiers), 40704);
        eq(select_video_tier(42000, tiers), 0);
    }

    auto pos = packed_positions(layout);
    eq(pos.size(), ref["positions"].size());
    for (size_t i = 0; i < pos.size(); ++i)
        for (int a = 0; a < 3; ++a) near(pos[i][a], ref["positions"][i][a].get<double>(), 1e-12);

    std::vector<float> inv(16);
    for (int i = 0; i < 16; ++i) inv[i] = float(1.0 / std::pow(10000.0, i / 16.0));
    auto rope = rope_cache(pos, 11520, inv);
    eq(rope.size(), size_t(11520 * 96));
    for (int r = 0; r < 8; ++r) {
        auto expected = u16(ref["rope_first"][r]);
        for (int c = 0; c < 96; ++c) eq(rope[size_t(r) * 96 + c], expected[c]);
    }
    auto ids = duplicated_position_ids(11520);
    eq(ids.size(), size_t(11520 * 8));
    for (int r : {0, 1, 4096, 9727, 9728, 11519})
        for (int j = 0; j < 8; ++j) eq(ids[size_t(r) * 8 + j], r);

    std::vector<float> latent(size_t(24) * 2 * 4 * 6);
    for (size_t i = 0; i < latent.size(); ++i) latent[i] = float(i) * 0.25f - 3.0f;
    auto rows = patchify_video(latent, 24, 2, 4, 6);
    eq(rows.size(), size_t(2 * 2 * 3 * 96));
    auto back = unpatchify_video(rows, 24, 2, 4, 6);
    for (size_t i = 0; i < latent.size(); ++i) near(back[i], latent[i], 0.0);
    std::vector<float> ar(size_t(2 * 5 * 32));
    for (size_t i = 0; i < ar.size(); ++i) ar[i] = float(i);
    auto rr = audio_rows(ar, 5);
    auto ab = audio_latent_from_rows(rr, 5);
    for (size_t i = 0; i < ar.size(); ++i) near(ab[i], ar[i], 0.0);

    std::vector<float> st = {1, 2, 3, 4};
    std::vector<float> vel = {0.5f, -1, 2, 0.25f};
    auto up = euler_update(st, vel, 0.8f, 0.5f);
    for (size_t i = 0; i < st.size(); ++i) {
        const float den = st[i] + 0.8f * vel[i];
        near(up[i], 0.625f * st[i] + 0.375f * den, 1e-6);
    }
    {
        std::vector<float> clean = {1, -2, 3.5f, 0};
        std::vector<float> noise = {-1, 4, 0.5f, 2};
        auto aug = condition_noise_aug(clean, noise, 0.999);
        for (size_t i = 0; i < clean.size(); ++i)
            near(aug[i], float(0.999) * clean[i] + float(1.0 - 0.999) * noise[i], 1e-7);
    }

    // Final AdaLN parameter rows are [shift(H), scale(H)]; kernel inputs are
    // shift [3,H] followed by scale [3,H].
    {
        // Block AdaLN: output is [slot, tag*6+param, H] and each slot shares the
        // same parameter row (only the 8-wide timestep embedding changes).
        const size_t brows = size_t(18) * kHidden;
        std::vector<uint16_t> bw(brows * 8, axd::f32_to_bf16(0.0f));
        std::vector<uint16_t> bb(brows);
        std::vector<float> bte(24, 0.0f);
        for (size_t r = 0; r < brows; ++r) bb[r] = axd::f32_to_bf16(float(r % 97) * 0.125f - 5.0f);
        auto ba = block_adaln(bw, bb, bte, 1, 3);
        eq(ba.size(), 3 * brows);
        for (int q = 0; q < 3; ++q)
            for (size_t r : {size_t(0), size_t(5), size_t(6), size_t(17), brows - 1})
                eq(ba[size_t(q) * brows + r], bb[r]);

        const size_t rows = size_t(2) * kHidden;
        std::vector<uint16_t> fw(rows * 8, axd::f32_to_bf16(0.0f));
        std::vector<uint16_t> fb(rows);
        std::vector<float> te(24, 0.0f);
        for (size_t r = 0; r < rows; ++r) fb[r] = axd::f32_to_bf16(float(r % 251) * 0.25f - 20.0f);
        auto fa = final_adaln(fw, fb, te);
        eq(fa.size(), 3 * rows);
        for (int q = 0; q < 3; ++q)
            for (int param = 0; param < 2; ++param)
                for (int i : {0, 1, 2, kHidden - 2, kHidden - 1}) {
                    const size_t r = size_t(param) * kHidden + size_t(i);
                    eq(fa[(size_t(param) * 3 + q) * kHidden + i], fb[r]);
                }
    }

    auto &sr = ref["sol"];
    auto sol = build_sol_geometry(22, 30, 54);
    eq(sol.nb, sr["nb"].get<int>());
    eq(sol.slot_pad, sr["slot_pad"].get<int>());
    eq(sol.pad_rows, sr["pad_rows"].get<int>());
    eq(sol.ring_rows, sr["ring_rows"].get<int>());
    eq(sol.frames, sr["frames"].get<int>());
    eq(sol.token_rows.size(), size_t(sr["token_rows_len"].get<int>()));
    for (size_t i = 0; i < sol.starts.size(); ++i) eq(sol.starts[i], sr["starts"][i].get<int>());
    for (size_t i = 0; i < sol.real_rows.size(); ++i) eq(sol.real_rows[i], sr["real_rows"][i].get<int>());
    for (size_t i = 0; i < sol.extent.size(); ++i) eq(sol.extent[i], sr["extent"][i].get<int>());
    for (size_t i = 0; i < 20; ++i) eq(sol.token_src[i], sr["token_src_first"][i].get<int>());
    {
        size_t k = 0;
        for (size_t b = 0; b < size_t(sol.nb); ++b)
            for (size_t i = 0; i < 5; ++i) eq(sol.gslot[k++], sr["gslot"][b][i].get<int>());
    }
    for (int s = 0; s < 2; ++s) {
        auto &e = sr["shifts"][s];
        auto &got = sol.shifts[s];
        int windows = 0;
        for (auto &v : got.windows_at) windows += int(v.size());
        eq(windows, e["windows"].get<int>());
        for (size_t b = 0; b < got.blocks_at.size(); ++b) {
            eq(got.blocks_at[b].size(), e["blocks_at"][b].size());
            for (size_t i = 0; i < got.blocks_at[b].size(); ++i) eq(got.blocks_at[b][i], e["blocks_at"][b][i].get<int>());
            eq(got.global_off[b], e["global_off"][b].get<int>());
        }
        __int128 checksum = 0;
        for (auto &perm : got.perm)
            for (size_t i = 0; i < perm.size(); ++i) checksum += __int128(perm[i]) * (i + 1);
        eq((long long)(checksum % (__int128(1) << 61)), e["perm_checksum"].get<long long>());
        auto expected = u16(e["cos_tail_first"]);
        for (int i = 0; i < 8; ++i) eq(got.cos_f16[i], expected[i]);
        int seq = 0;
        for (auto &step : got.windows_at) {
            int in_step = 0;
            for (auto &batch : step) {
                if (in_step++ >= 3 || seq >= int(e["first_batches"].size())) break;
                auto &x = e["first_batches"][seq];
                eq(batch.n_w, x[0].get<int>());
                eq(batch.width, x[1].get<int>());
                eq(batch.kv_width, x[2].get<int>());
                eq(batch.out_off, x[3].get<int>());
                eq(batch.block, x[4].get<int>());
                eq(batch.q_idx.front(), x[5].get<int>());
                eq(batch.kv_idx.back(), x[6].get<int>());
                ++seq;
            }
        }
    }

    eq(audio_padded_steps(122), 200);
    eq(audio_padded_steps(207), 400);
    auto plan = audio_chunk_plan(207);
    eq(plan.size(), size_t(2));
    eq(plan[0].c0, 0); eq(plan[0].c1, 200); eq(plan[0].a, 0); eq(plan[0].b, 242);
    eq(plan[1].c0, 200); eq(plan[1].c1, 400); eq(plan[1].a, 158); eq(plan[1].b, 400);

    // Denormalisation uses full-FP32 VAE metadata constants, not BF16-rounded
    // copies.  Samples are two real positions from golden/fl2va_480p3.
    {
        auto &dr = ref["denorm"];
        std::vector<float> vl, vx, al, ax;
        for (auto &v : dr["video_latent"]) vl.push_back(v.get<float>());
        for (auto &v : dr["video_expected"]) vx.push_back(v.get<float>());
        for (auto &v : dr["audio_latent"]) al.push_back(v.get<float>());
        for (auto &v : dr["audio_expected"]) ax.push_back(v.get<float>());
        eq(vl.size(), size_t(2 * kLatentChannels));
        eq(al.size(), size_t(2 * kAudioChannels));
        auto vg = denormalize_video_latent(vl, 2, 1, 1);
        auto ag = denormalize_audio_latent(al, 1);
        eq(vg.size(), vx.size());
        eq(ag.size(), ax.size());
        for (size_t i = 0; i < vg.size(); ++i) near(vg[i], vx[i], 2e-5);
        for (size_t i = 0; i < ag.size(); ++i) near(ag[i], ax[i], 1e-6);
    }

    // Ref2VA host checks.  These fixtures are extracted from the NVFP4 C/D/E
    // goldens; large tensors are sampled and the exact extraction recipe is in
    // tests/tools/extract_ref2va_fixtures.py.
    {
        struct RefCase {
            const char *name;
            const char *source_names[2];
            const char *prepared_names[2];
            int image_count;
            double duration;
        };
        const RefCase cases[] = {
            {"d", {"d_source.png", nullptr}, {"d_prepared.png", nullptr}, 1, 5.0},
        };
        const std::string data_dir = AXD_REF2VA_TEST_DATA;
        for (const auto &tc : cases) {
            const std::string stem = "ref2va_" + std::string(tc.name);
            axd::SafeTensors fx(data_dir + "/" + stem + ".safetensors");
            auto sizes = read_i32(fx.get("reference_image_sizes_hw"));
            auto rows = read_i32(fx.get("reference_image_rows"));
            auto blocks = read_i32(fx.get("reference_blocks"));
            auto ids = read_i64(fx.get("input_ids"));
            auto tags64 = read_i64(fx.get("token_tags"));
            eq(int(sizes.size()), tc.image_count * 2);
            eq(int(rows.size()), tc.image_count);
            eq(int(blocks.size()), tc.image_count * 3);
            std::vector<int32_t> tags(tags64.begin(), tags64.end());

            std::vector<std::array<int, 2>> ref_hw;
            std::vector<int64_t> got_grids;
            std::vector<axd::Image> sources, prepared;
            for (int i = 0; i < tc.image_count; ++i) {
                const int expected_w = sizes[size_t(i) * 2 + 1];
                const int expected_h = sizes[size_t(i) * 2];
                auto src = axd::load_image(data_dir + "/" + tc.source_names[i]);
                auto got_size = reference_image_size(src.width, src.height, 768);
                eq(got_size[0], expected_w);
                eq(got_size[1], expected_h);
                auto got = axd::edit::resize_lanczos(src, got_size[0], got_size[1]);
                auto want = axd::load_image(data_dir + "/" + tc.prepared_names[i]);
                eq(got.width, want.width);
                eq(got.height, want.height);
                eq(got.rgb.size(), want.rgb.size());
                size_t diff_bytes = 0;
                int max_diff = 0;
                for (size_t k = 0; k < got.rgb.size(); ++k) {
                    const int d = std::abs(int(got.rgb[k]) - int(want.rgb[k]));
                    max_diff = std::max(max_diff, d);
                    diff_bytes += d != 0;
                }
                std::printf("ref2va %s image %d prepared: %dx%d, byte diffs %zu, max %d\n", tc.name, i,
                            got.width, got.height, diff_bytes, max_diff);
                CHECK(diff_bytes == 0);

                std::array<int, 3> grid{};
                auto px = axd::edit::vit_pixel_values(got, grid);
                got_grids.insert(got_grids.end(), grid.begin(), grid.end());
                const std::string prefix = "reference_" + std::to_string(i) + "_vit";
                auto sample_rows = read_i32(fx.get(prefix + "_sample_rows"));
                auto sample = axd::to_f32(fx.get(prefix + "_sample_values"));
                eq(sample.size(), sample_rows.size() * 1536);
                // The golden stores the processor output as BF16 (the ViT input
                // dtype); compare the same rounding of our float32 values.
                double max_vit = 0;
                for (size_t s = 0; s < sample_rows.size(); ++s)
                    for (int j = 0; j < 1536; ++j) {
                        const double d = std::abs(double(axd::bf16_to_f32(
                                                        axd::f32_to_bf16(px[size_t(sample_rows[s]) * 1536 + j])) -
                                                    sample[s * 1536 + j]));
                        max_vit = std::max(max_vit, d);
                    }
                std::printf("ref2va %s image %d Vit patches: max abs diff %.6g\n", tc.name, i, max_vit);
                // One BF16 ulp covers a processor/host last-bit rounding split.
                CHECK(max_vit <= 0.0045);
                ref_hw.push_back({expected_h / 16, expected_w / 16});
                sources.push_back(std::move(src));
                prepared.push_back(std::move(got));
            }

            auto want_grids = read_i64(fx.get("image_grid_thw"));
            eq(got_grids.size(), want_grids.size());
            for (size_t i = 0; i < got_grids.size() && i < want_grids.size(); ++i) eq(got_grids[i], want_grids[i]);

            // Rebuild the full Ref2VA text presentation from the tokenizer
            // output for the prompt and each "<Picture i>: " label.  This
            // checks input_ids/token_tags without shipping a 7 MB tokenizer.
            {
                std::vector<std::vector<int32_t>> labels;
                std::vector<int> image_tokens;
                for (int i = 0; i < tc.image_count; ++i) {
                    auto label = read_i64(fx.get("reference_" + std::to_string(i) + "_label_ids"));
                    labels.emplace_back(label.begin(), label.end());
                    image_tokens.push_back(want_grids[size_t(i) * 3 + 1] * want_grids[size_t(i) * 3 + 2] /
                                           (axd::edit::kVitMerge * axd::edit::kVitMerge));
                }
                auto prompt64 = read_i64(fx.get("prompt_ids"));
                std::vector<int32_t> prompt_ids(prompt64.begin(), prompt64.end());
                auto pres = text_presentation_multi(labels, prompt_ids, image_tokens, axd::edit::kVisionStartId,
                                                    axd::edit::kImageTokenId, axd::edit::kVisionEndId);
                eq(pres.ids.size(), ids.size());
                for (size_t i = 0; i < pres.ids.size() && i < ids.size(); ++i) eq(int64_t(pres.ids[i]), ids[i]);
                eq(pres.tags.size(), tags.size());
                for (size_t i = 0; i < pres.tags.size() && i < tags.size(); ++i) eq(pres.tags[i], tags[i]);
            }

            auto g = video_geometry(tc.duration, 864, 480);
            auto layout = packed_layout(g, int(ids.size()), ref_hw, &tags);
            auto want_layout = read_i32(fx.get("layout"));
            eq(want_layout.size(), size_t(6));
            eq(layout.text_len, want_layout[0]);
            eq(layout.cond_rows, want_layout[1]);
            eq(layout.g.audio_rows, want_layout[2]);
            eq(layout.g.video_rows, want_layout[3]);
            eq(layout.used, want_layout[4]);
            eq(fx.get("padded").shape.size(), size_t(0));
            const int padded = int(*reinterpret_cast<const int64_t *>(fx.get("padded").data));
            eq(int(fx.get("padded").numel()), 1);
            eq(padded, want_layout[5]);
            eq(int(layout.cond_blocks.size()), tc.image_count);
            for (int i = 0; i < tc.image_count; ++i) {
                eq(layout.cond_blocks[i].latent_h, blocks[size_t(i) * 3]);
                eq(layout.cond_blocks[i].latent_w, blocks[size_t(i) * 3 + 1]);
                eq(layout.cond_blocks[i].rows, blocks[size_t(i) * 3 + 2]);
                eq(layout.cond_blocks[i].rows, rows[i]);
            }

            auto pos = packed_positions(layout);
            auto want_pos = read_f64(fx.get("positions_used"));
            eq(pos.size() * 3, want_pos.size());
            for (size_t i = 0; i < pos.size(); ++i)
                for (int a = 0; a < 3; ++a) near(pos[i][a], want_pos[i * 3 + a], 0.0);

            // Given the golden VAE latents, patchification and the per-image
            // seed-42 condition noise must reproduce the concatenated rows.
            std::vector<float> cond_rows;
            for (int i = 0; i < tc.image_count; ++i) {
                auto latent = axd::to_f32(fx.get("reference_" + std::to_string(i) + "_latent"));
                auto clean = patchify_video(latent, kLatentChannels, 1, ref_hw[i][0], ref_hw[i][1]);
                axd::TorchGenerator gen(42);
                const int frames = g.latent_t + tc.image_count;
                auto noise_raw = gen.randn(size_t(kLatentChannels) * frames * ref_hw[i][0] * ref_hw[i][1]);
                auto first = first_frame_of_noise(noise_raw, kLatentChannels, frames, ref_hw[i][0], ref_hw[i][1]);
                auto noise = patchify_video(first, kLatentChannels, 1, ref_hw[i][0], ref_hw[i][1]);
                auto noisy = condition_noise_aug(clean, noise, 0.999);
                cond_rows.insert(cond_rows.end(), noisy.begin(), noisy.end());
            }
            auto want_cond = axd::to_f32(fx.get("reference_condition_rows_noisy"));
            eq(cond_rows.size(), want_cond.size());
            double max_cond = 0;
            for (size_t i = 0; i < cond_rows.size(); ++i) max_cond = std::max(max_cond, std::abs(double(cond_rows[i] - want_cond[i])));
            std::printf("ref2va %s condition rows: %zu x 96, max abs diff %.6g\n", tc.name, cond_rows.size() / 96,
                        max_cond);
            CHECK(max_cond < 1e-6);

            // Initial target noise: compare selected raw and patchified rows.
            {
                axd::TorchGenerator vg(42);
                const size_t raw_count = size_t(kLatentChannels) * g.latent_t * g.latent_h * g.latent_w;
                auto raw = vg.randn(raw_count);
                auto raw_idx = read_i64(fx.get("video_noise_raw_sample_indices"));
                auto raw_val = axd::to_f32(fx.get("video_noise_raw_sample_values"));
                eq(raw_idx.size(), raw_val.size());
                for (size_t i = 0; i < raw_idx.size(); ++i) near(raw[size_t(raw_idx[i])], raw_val[i], 1e-5);
                auto prows = patchify_video(raw, kLatentChannels, g.latent_t, g.latent_h, g.latent_w);
                auto row_idx = read_i32(fx.get("video_noise_row_sample_indices"));
                auto row_val = axd::to_f32(fx.get("video_noise_row_sample_values"));
                eq(row_val.size(), row_idx.size() * 96);
                for (size_t r = 0; r < row_idx.size(); ++r)
                    for (int j = 0; j < 96; ++j)
                        near(prows[size_t(row_idx[r]) * 96 + j], row_val[r * 96 + j], 1e-5);

                axd::TorchGenerator ag(42);
                auto got_audio = ag.randn(size_t(g.audio_rows) * kAudioPatchDim);
                auto want_audio = axd::to_f32(fx.get("initial_audio_noise_rows"));
                eq(got_audio.size(), want_audio.size());
                for (size_t i = 0; i < got_audio.size(); ++i) near(got_audio[i], want_audio[i], 1e-5);
            }

            auto sv = time_shift_sigmas(4, 12.0f);
            auto sa = time_shift_sigmas(4, 3.0f);
            auto want_sv = axd::to_f32(fx.get("video_sigmas"));
            auto want_sa = axd::to_f32(fx.get("audio_sigmas"));
            eq(sv.size(), want_sv.size());
            eq(sa.size(), want_sa.size());
            for (size_t i = 0; i < sv.size(); ++i) near(sv[i], want_sv[i], 0.0);
            for (size_t i = 0; i < sa.size(); ++i) near(sa[i], want_sa[i], 0.0);
            auto si = step_indices(layout, padded, sv[0], sa[0]);
            auto want_combined = read_i32(fx.get("step00_combined_indices"));
            auto want_inverse = read_i32(fx.get("step00_inverse_indices"));
            eq(si.combined.size(), want_combined.size());
            eq(si.inverse.size(), want_inverse.size());
            for (size_t i = 0; i < si.combined.size(); ++i) eq(int32_t(si.combined[i]), want_combined[i]);
            for (size_t i = 0; i < si.inverse.size(); ++i) eq(si.inverse[i], want_inverse[i]);
            auto want_t = axd::to_f32(fx.get("step00_unique_timesteps"));
            eq(want_t.size(), size_t(3));
            for (int i = 0; i < 3; ++i) near(si.timesteps[i], want_t[i], 0.0);
            auto table = axd::to_f32(fx.get("adaln_t_table"));
            auto adaln = lerp_timestep_table(table, si.timesteps, 3);
            auto want_adaln = axd::to_f32(fx.get("step00_adaln_input"));
            eq(adaln.size(), want_adaln.size());
            // The dumped AdaLN input is BF16 (the DiT input dtype).
            double max_adaln = 0;
            for (size_t i = 0; i < adaln.size(); ++i) {
                const float got = axd::bf16_to_f32(axd::f32_to_bf16(adaln[i]));
                max_adaln = std::max(max_adaln, std::abs(double(got - want_adaln[i])));
            }
            std::printf("ref2va %s step0 AdaLN: max abs diff %.6g\n", tc.name, max_adaln);
            CHECK(max_adaln == 0);

            auto final_starts = read_i32(fx.get("final_row_starts"));
            eq(final_starts.size(), size_t(2));
            const int audio_start = layout.text_len + layout.cond_rows;
            const int video_start = audio_start + layout.g.audio_rows;
            eq(audio_start, final_starts[0]);
            eq(video_start, final_starts[1]);
            eq(video_start + layout.g.video_rows, layout.used);
            (void)prepared;
            (void)sources;
        }
    }

    // Optional checks against the GPU golden and the exported weights.  These
    // stay opt-in so the default x86 test has no model-directory dependency.
    //   AXD_GOLDEN_DIR=.../golden/fl2va_480p3
    //   AXD_MODEL_DIR=.../MiniMax-H3-AX8860   (keyframe projection check)
    //   AXD_TOKENIZER_JSON=.../tokenizer.json (presentation check)
    if (const char *gdir = std::getenv("AXD_GOLDEN_DIR")) {
        using axd::SafeTensors;
        using axd::TensorView;
        auto read_i64 = [](const TensorView &t) {
            std::vector<int64_t> v(size_t(t.numel()));
            if (t.dtype == "I64") std::memcpy(v.data(), t.data, v.size() * 8);
            return v;
        };
        auto read_u8 = [](const TensorView &t) {
            return std::string(reinterpret_cast<const char *>(t.data), t.nbytes);
        };
        auto read_i32 = [](const TensorView &t) {
            std::vector<int32_t> v(size_t(t.numel()));
            if (t.dtype == "I32") std::memcpy(v.data(), t.data, v.size() * 4);
            return v;
        };
        auto read_f64 = [](const TensorView &t) {
            std::vector<double> v(size_t(t.numel()));
            if (t.dtype == "F64") std::memcpy(v.data(), t.data, v.size() * 8);
            return v;
        };
        SafeTensors gf(std::string(gdir) + "/inputs.safetensors");
        const bool is_fl2va = gf.has("pixel_values");
        const int seed = 42;
        // Initial video/audio noise and patchification.
        {
            auto want = axd::to_f32(gf.get("initial_video_noise_raw"));
            auto want_rows = axd::to_f32(gf.get("initial_video_noise_rows"));
            axd::TorchGenerator vg(seed);
            auto got = vg.randn(want.size());
            eq(got.size(), want.size());
            for (size_t i = 0; i < got.size(); ++i) near(got[i], want[i], 1e-5);
            auto got_rows = patchify_video(got, kLatentChannels, 22, 30, 54);
            eq(got_rows.size(), want_rows.size());
            for (size_t i = 0; i < got_rows.size(); ++i) near(got_rows[i], want_rows[i], 1e-5);
        }
        {
            auto want = axd::to_f32(gf.get("initial_audio_noise_rows"));
            axd::TorchGenerator ag(seed);
            auto got = ag.randn(want.size());
            eq(got.size(), want.size());
            for (size_t i = 0; i < got.size(); ++i) near(got[i], want[i], 1e-5);
        }
        // Keyframe patchify and the fixed 0.999 condition-noise anchor.
        if (is_fl2va && gf.has("keyframe_latent_normalized")) {
            auto klat = axd::to_f32(gf.get("keyframe_latent_normalized"));
            auto clean = patchify_video(klat, kLatentChannels, 1, 30, 54);
            auto want_clean = axd::to_f32(gf.get("keyframe_latent_rows"));
            eq(clean.size(), want_clean.size());
            for (size_t i = 0; i < clean.size(); ++i) near(clean[i], want_clean[i], 1e-6);
            axd::TorchGenerator ng(seed);
            auto raw = ng.randn(size_t(kLatentChannels) * (22 + 1) * 30 * 54);
            auto first = first_frame_of_noise(raw, kLatentChannels, 22 + 1, 30, 54);
            auto noise = patchify_video(first, kLatentChannels, 1, 30, 54);
            auto cond = condition_noise_aug(clean, noise, 0.999);
            auto want_cond = axd::to_f32(gf.get("keyframe_noisy_latent_rows"));
            eq(cond.size(), want_cond.size());
            for (size_t i = 0; i < cond.size(); ++i) near(cond[i], want_cond[i], 1e-5);
        }
        // Text presentation ids/tags (needs the tokenizer JSON).
        if (const char *tok_json = std::getenv("AXD_TOKENIZER_JSON")) {
            axd::Tokenizer tok(tok_json);
            const std::string prompt = read_u8(gf.get("prompt_utf8"));
            auto want_ids = read_i64(gf.get("input_ids"));
            auto want_tags = read_i64(gf.get("token_tags"));
            int image_tokens = 0;
            if (is_fl2va) {
                auto grid = read_i64(gf.get("image_grid_thw"));
                if (grid.size() == 3) image_tokens = int(grid[1] * grid[2] / 4);
            }
            auto label = tok.encode("<Picture 1>: ");
            auto prompt_ids = tok.encode(prompt);
            auto pres = text_presentation(label, prompt_ids, image_tokens, 151652, 151655, 151653);
            eq(pres.ids.size(), want_ids.size());
            for (size_t i = 0; i < pres.ids.size() && i < want_ids.size(); ++i)
                eq(int64_t(pres.ids[i]), want_ids[i]);
            eq(pres.tags.size(), want_tags.size());
            for (size_t i = 0; i < pres.tags.size() && i < want_tags.size(); ++i)
                eq(int64_t(pres.tags[i]), want_tags[i]);
        }
        // Four sampling steps: timesteps, slots, combined and inverse indices,
        // including the zeroed padding rows.  The two golden cases differ only
        // in the text length, the condition rows and therefore the padded tier.
        {
            auto tags64 = read_i64(gf.get("token_tags"));
            std::vector<int32_t> text_tags(tags64.begin(), tags64.end());
            const int text_len = int(text_tags.size());
            const int cond_frames = is_fl2va ? 1 : 0;
            Layout gl = packed_layout(video_geometry(3, 864, 480), text_len, cond_frames, &text_tags);
            eq(gl.used, is_fl2va ? 10059 : 9232);
            const int padded = is_fl2va ? 11776 : 9728;
            const auto sv = time_shift_sigmas(4, 12.0f);
            const auto sa = time_shift_sigmas(4, 3.0f);
            for (int step = 0; step < 4; ++step) {
                char name[32];
                std::snprintf(name, sizeof(name), "/step_%02d.safetensors", step);
                SafeTensors st(std::string(gdir) + name);
                auto si = step_indices(gl, padded, sv[step], sa[step]);
                auto want_t = axd::to_f32(st.get("unique_timesteps"));
                for (int q = 0; q < 3; ++q) near(si.timesteps[q], want_t[q], 1e-7);
                auto want_slots = read_i32(st.get("slots"));
                const int vs = si.inverse[size_t(gl.text_len + gl.cond_rows + gl.g.audio_rows)];
                const int as = si.inverse[size_t(gl.text_len + gl.cond_rows)];
                eq(int32_t(vs), want_slots[0]);
                eq(int32_t(as), want_slots[2]);
                if (is_fl2va) eq(int32_t(si.inverse[size_t(gl.text_len)]), want_slots[1]);
                const auto *wc = reinterpret_cast<const uint32_t *>(st.get("combined_indices").data);
                const auto *wi = reinterpret_cast<const int32_t *>(st.get("inverse_indices").data);
                for (size_t i = 0; i < size_t(padded); ++i) {
                    eq(si.combined[i], wc[i]);
                    eq(si.inverse[i], wi[i]);
                }
            }
        }
        // Keyframe patch projection (needs the exported DiT shared weights).
        if (const char *mdir = std::getenv("AXD_MODEL_DIR")) {
            SafeTensors sh(std::string(mdir) + "/dit/shared.safetensors");
            auto w = axd::to_f32(sh.get("video_patch_proj.weight"));
            auto b = axd::to_f32(sh.get("video_patch_proj.bias"));
            if (is_fl2va) {
                const char *row_names[2] = {"keyframe_latent_rows", "keyframe_noisy_latent_rows"};
                const char *hidden_names[2] = {"keyframe_clean_hidden_rows", "keyframe_hidden_rows"};
                const char *pair_names[2] = {"clean", "noisy"};
                for (int p = 0; p < 2; ++p) {
                    auto rows = axd::to_f32(gf.get(row_names[p]));
                    auto want = axd::to_f32(gf.get(hidden_names[p]));
                    auto got = linear_bf16(rows, kPatchDim, w, b, kHidden);
                    eq(got.size(), want.size());
                    double maxd = 0;
                    for (size_t i = 0; i < got.size() && i < want.size(); ++i)
                        maxd = std::max(maxd, std::abs(double(axd::bf16_to_f32(got[i])) - want[i]));
                    std::printf("keyframe %s projection: max abs diff %.6g\n", pair_names[p], maxd);
                    CHECK(maxd <= 0.04);
                }
            }
            // Spatial/temporal positions and RoPE cache for the real case.
            {
                auto tags64 = read_i64(gf.get("token_tags"));
                std::vector<int32_t> text_tags(tags64.begin(), tags64.end());
                const int text_len = int(text_tags.size());
                const int cond_frames = is_fl2va ? 1 : 0;
                const int padded = is_fl2va ? 11776 : 9728;
                Layout gl = packed_layout(video_geometry(3, 864, 480), text_len, cond_frames, &text_tags);
                auto pos = packed_positions(gl);
                SafeTensors sch(std::string(gdir) + "/schedule.safetensors");
                auto want_pos = read_f64(sch.get("position_grid_fp64"));
                eq(pos.size(), size_t(gl.used));
                eq(want_pos.size(), size_t(padded) * 3);
                double maxp = 0;
                for (size_t i = 0; i < pos.size(); ++i)
                    for (int j = 0; j < 3; ++j)
                        maxp = std::max(maxp, std::abs(pos[i][j] - want_pos[i * 3 + j]));
                std::printf("positions: max abs diff %.6g\n", maxp);
                CHECK(maxp <= 1e-9);
                auto inv = axd::to_f32(sh.get("rope.inv_freq"));
                auto rope = rope_cache(pos, padded, inv);
                auto want_rope = axd::to_f32(sch.get("rope_cache"));
                eq(rope.size(), want_rope.size());
                double maxr = 0;
                for (size_t i = 0; i < rope.size(); ++i)
                    maxr = std::max(maxr, std::abs(double(axd::bf16_to_f32(rope[i])) - want_rope[i]));
                std::printf("rope cache: max abs diff %.6g\n", maxr);
                CHECK(maxr <= 0.02);
                auto ids = duplicated_position_ids(padded);
                auto want_ids = read_i32(sch.get("position_ids"));
                eq(ids.size(), want_ids.size());
                for (size_t i = 0; i < ids.size(); ++i) eq(ids[i], want_ids[i]);
            }
            // Full packed hidden for step 0: text verbatim, then keyframe,
            // audio and video rows through their host projections.
            {
                auto aw = axd::to_f32(sh.get("audio_patch_proj.weight"));
                auto ab = axd::to_f32(sh.get("audio_patch_proj.bias"));
                auto refined = axd::to_bf16(gf.get("refined_text_rows"));
                const int text_len = int(refined.size() / kHidden);
                const int cond_rows = is_fl2va ? 405 : 0;
                const int audio_rows = 244, video_rows = 8910;
                const int padded = is_fl2va ? 11776 : 9728;
                std::vector<uint16_t> packed(size_t(padded) * kHidden, 0);
                std::copy(refined.begin(), refined.end(), packed.begin());
                int cursor = text_len;
                if (cond_rows) {
                    auto cond_p =
                        linear_bf16(axd::to_f32(gf.get("keyframe_noisy_latent_rows")), kPatchDim, w, b, kHidden);
                    std::copy(cond_p.begin(), cond_p.end(), packed.begin() + size_t(cursor) * kHidden);
                }
                cursor += cond_rows;
                auto audio_p = linear_bf16(axd::to_f32(gf.get("initial_audio_noise_rows")), kAudioPatchDim, aw, ab, kHidden);
                std::copy(audio_p.begin(), audio_p.end(), packed.begin() + size_t(cursor) * kHidden);
                cursor += audio_rows;
                auto video_p = linear_bf16(axd::to_f32(gf.get("initial_video_noise_rows")), kPatchDim, w, b, kHidden);
                std::copy(video_p.begin(), video_p.end(), packed.begin() + size_t(cursor) * kHidden);
                SafeTensors step0(std::string(gdir) + "/step_00.safetensors");
                auto want_x = axd::to_f32(step0.get("x"));
                eq(packed.size(), want_x.size());
                const int used = text_len + cond_rows + audio_rows + video_rows;
                struct Region { const char *name; int a, b; } regions[] = {
                    {"text", 0, text_len}, {"cond", text_len, text_len + cond_rows},
                    {"audio", text_len + cond_rows, text_len + cond_rows + audio_rows},
                    {"video", text_len + cond_rows + audio_rows, used}, {"pad", used, padded}};
                for (auto &r : regions) {
                    if (r.a == r.b) continue;
                    double maxd = 0;
                    for (int row = r.a; row < r.b; ++row)
                        for (int col = 0; col < kHidden; ++col) {
                            const size_t i = size_t(row) * kHidden + col;
                            maxd = std::max(maxd, std::abs(double(axd::bf16_to_f32(packed[i])) - want_x[i]));
                        }
                    std::printf("packed hidden step0 %-5s: max abs diff %.6g\n", r.name, maxd);
                    CHECK(maxd <= 0.08);
                }
            }
        }
        std::printf("optional golden checks: enabled (%s)\n", is_fl2va ? "fl2va" : "t2va");
    }

    // Component paths and external manifest files must resolve without symlinks.
    {
        const auto root = std::filesystem::temp_directory_path() / "axd_model_dir_test";
        std::filesystem::remove_all(root);
        std::filesystem::create_directories(root / "axmodels");
        {
            std::ofstream f(root / "axdiffusion.json");
            f << R"({"arch":"test","components":{"text_encoder":"../Image/text_encoder","vae":"vae/"}})";
        }
        {
            std::ofstream f(root / "axmodels/manifest.json");
            f << R"({"models":[)"
                 R"({"purpose":"image-vae-encode","shape":"tile","file":"../../Image/axmodels/vae/encode.axmodel"},)"
                 R"({"purpose":"sol-embed","shape":"geometry x","file":"sol/a.axmodel"}]})";
        }
        axd::ModelDir md(root.string());
        CHECK(md.arch() == "test");
        CHECK(md.file("text_encoder/tokenizer/t.json") ==
              (root / "../Image/text_encoder/tokenizer/t.json").string());
        CHECK(md.file("vae/audio.safetensors") == (root / "vae/audio.safetensors").string());
        CHECK(md.axmodel("image-vae-encode") ==
              (root / "axmodels/../../Image/axmodels/vae/encode.axmodel").string());
        CHECK(md.axmodel("sol-embed") == (root / "axmodels/sol/a.axmodel").string());
        CHECK(md.has_axmodel("image-vae-encode"));
        std::filesystem::remove_all(root);
    }

    if (g_failures) {
        std::fprintf(stderr, "%d host math checks failed\n", g_failures);
        return 1;
    }
    std::printf("host math: all checks passed\n");
    return 0;
}
