#include "ltx_video_decoder.hpp"

#include <algorithm>
#include <cstring>

#include "common.hpp"

namespace axd {

namespace {
constexpr int kLatentChannels = 128, kTile = 9, kOverlap = 2, kTimeScale = 8, kSpaceScale = 32, kPatch = 4;
}

std::unique_ptr<LtxVaeWeights> load_ltx_vae_weights(const ModelDir &dir, bool deferred) {
    auto w = std::make_unique<LtxVaeWeights>();
    w->file = std::make_unique<SafeTensors>(dir.file("refine/ltx_vae.safetensors"));
    w->bank = std::make_unique<TensorBank>("ltx-vae");
    for (auto &name : w->file->names()) {
        auto &t = w->file->get(name);
        if (name == "vae.mean" || name == "vae.std") {
            auto &dst = name == "vae.mean" ? w->mean : w->std;
            if (t.dtype != "BF16" || t.nbytes != size_t(kLatentChannels) * 2) fail("ltx vae: bad latent statistics");
            dst.resize(kLatentChannels);
            for (int c = 0; c < kLatentChannels; ++c) {
                uint16_t v;
                std::memcpy(&v, t.data + size_t(c) * 2, 2);
                dst[size_t(c)] = bf16_to_f32(v);
            }
            continue;
        }
        w->bank->add_file(name, w->file->fd(), w->file->file_offset(t), t.nbytes);
    }
    if (w->mean.empty() || w->std.empty()) fail("ltx vae: the weights carry no latent statistics");
    for (int i = 0;; ++i) {
        const std::string p = "vae.u." + std::to_string(i) + ".";
        int layers = 0;
        while (w->file->has(p + "r." + std::to_string(layers) + ".c1.w")) ++layers;
        if (layers) {
            w->blocks.push_back("res");
            w->layers.push_back(layers);
            continue;
        }
        const char *kind = nullptr;
        for (auto k : {"all", "time", "space"})
            if (w->file->has(p + k + ".w")) kind = k;
        if (!kind) break;
        w->blocks.push_back(kind);
        w->layers.push_back(0);
    }
    if (w->blocks.empty()) fail("ltx vae: no decoder blocks in the weights");
    AXD_LOG("ltx vae weights: %.2f GiB, %zu blocks", w->bank->bytes() / 1073741824.0, w->blocks.size());
    if (!deferred) w->bank->materialize();
    return w;
}

std::vector<LtxVaeTile> ltx_vae_tile_plan(int total, int tile, int overlap) {
    if (total < 1 || tile <= overlap || overlap < 1) fail("ltx vae: bad tile plan arguments");
    std::vector<LtxVaeTile> out;
    const int keep = (overlap - 1) * kTimeScale + 1, step = tile - overlap;
    for (int start = 0;; start += step) {
        LtxVaeTile t;
        t.start = start;
        t.frames = std::min(total, start + tile) - start;
        t.pixels = (t.frames - 1) * kTimeScale + 1;
        t.blend = out.empty() ? 0 : keep;
        const bool last = start + tile >= total;
        t.emit_end = last ? t.pixels : t.pixels - keep;
        if (t.emit_end < t.blend) fail("ltx vae: the last tile is shorter than the overlap");
        out.push_back(t);
        if (last) break;
    }
    return out;
}

LtxVideoDecoder::LtxVideoDecoder(const ModelDir &dir, const LtxVaeWeights &w)
    : w_(w),
      k_(dir, {"ltxvae-conv3d", "ltxvae-pixelnorm", "ltxvae-depth-to-space", "ltxvae-unpatchify", "ltxvae-rgb", "ltxvae-blend"},
         "the LTX video VAE decoder") {}

SolVideo LtxVideoDecoder::decode(const std::vector<float> &latent, int T, int H, int W, Timing &timing,
                                 Progress *progress, const char *stage) {
    auto &bank = *w_.bank;
    const int64_t px = int64_t(H) * W;
    if (latent.size() != size_t(kLatentChannels) * T * px) fail("ltx vae: latent has the wrong size");
    const auto plan = ltx_vae_tile_plan(T, kTile, kOverlap);
    const int out_h = H * kSpaceScale, out_w = W * kSpaceScale, keep = (kOverlap - 1) * kTimeScale + 1;
    const int64_t tile_px = int64_t(kTile - 1) * kTimeScale + 1;
    const size_t frame = size_t(out_h) * out_w * 3;  // one RGB frame, elements

    // the largest activation: [tile_px, 4H, 4W, 512] before the last depth-to-space
    const size_t big = size_t(tile_px) * (4 * H) * (4 * W) * 512 * 2;
    DeviceBuffer a(big, "ltxvae-a"), b(big, "ltxvae-b"), s1(big, "ltxvae-s1"), s2(big, "ltxvae-s2");
    DeviceBuffer none(64, "ltxvae-none"), acc(size_t(4) * 216 * 42 * 128 * 4, "ltxvae-acc");
    none.buf().fill_zero();
    DeviceBuffer tail(size_t(keep) * frame * 2, "ltxvae-tail"), u8(size_t(tile_px) * frame, "ltxvae-u8"),
        fade(size_t(keep) * 4, "ltxvae-fade"), z_dev(size_t(kTile) * px * kLatentChannels * 2, "ltxvae-z");
    {
        std::vector<float> ramp(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) ramp[size_t(i)] = keep > 1 ? float(i) / float(keep - 1) : 1.0f;
        fade.buf().upload(ramp.data(), ramp.size() * 4);
    }

    SolVideo video;
    video.width = out_w;
    video.height = out_h;
    video.frames = (T - 1) * kTimeScale + 1;
    video.rgb.resize(size_t(video.frames) * frame);
    size_t emitted = 0;  // frames written
    auto emit = [&](const Buf &rgb, int count) {
        if (emitted + size_t(count) > size_t(video.frames)) fail("ltx vae: the tile plan emits too many frames");
        rgb.download(video.rgb.data() + emitted * frame, size_t(count) * frame);
        emitted += size_t(count);
    };

    std::vector<uint16_t> z(size_t(kTile) * px * kLatentChannels);
    int done = 0;
    for (auto &tile : plan) {
        double t0 = now_s();
        // de-normalised latent tile, channels last; a short last tile repeats its last frame
        for (int t = 0; t < kTile; ++t) {
            const int src_t = tile.start + std::min(t, tile.frames - 1);
            for (int c = 0; c < kLatentChannels; ++c) {
                const float *src = &latent[(size_t(c) * T + src_t) * px];
                const float mean = w_.mean[size_t(c)], std = w_.std[size_t(c)];
                uint16_t *dst = &z[size_t(t) * px * kLatentChannels + c];
                for (int64_t i = 0; i < px; ++i) dst[size_t(i) * kLatentChannels] = f32_to_bf16(src[i] * std + mean);
            }
        }
        z_dev.buf().upload(z.data(), z.size() * 2);

        int64_t t = kTile, h = H, w = W, c = kLatentChannels;
        auto bytes = [&](int64_t ch) { return size_t(t) * h * w * ch * 2; };
        auto conv = [&](const Buf &x, const std::string &name, int64_t oc, const Buf *residual, const Buf &out) {
            const std::vector<int64_t> full = {1, t, h, w, oc};
            k_.call("ltxvae-conv3d",
                    {{"x", x, {1, t, h, w, c}},
                     {"weight_prepacked", bank.get(name + ".w"), {3, 3, 3, oc, c}},
                     {"bias", bank.get(name + ".b"), {oc}},
                     {"residual", residual ? *residual : none.buf(), residual ? full : std::vector<int64_t>{1, 1, 1, 1, 1}},
                     {"acc_workspace", acc, {4, 216, 42, 128}, true}},
                    out);
        };
        auto norm = [&](const Buf &x, const Buf &out) { k_.call("ltxvae-pixelnorm", {{"x", x, {t * h * w, c}}}, out); };

        Buf src = a.buf(), dst = b.buf();
        {
            const int64_t oc = int64_t(bank.get("vae.conv_in.b").size / 2);
            conv(z_dev, "vae.conv_in", oc, nullptr, src.view(0, bytes(oc)));
            c = oc;
        }
        for (size_t bi = 0; bi < w_.blocks.size(); ++bi) {
            const std::string p = "vae.u." + std::to_string(bi) + ".", &kind = w_.blocks[bi];
            if (kind == "res") {
                const size_t n = bytes(c);
                for (int l = 0; l < w_.layers[bi]; ++l) {
                    const std::string q = p + "r." + std::to_string(l) + ".";
                    const Buf x = src.view(0, n);
                    norm(x, s1.buf().view(0, n));
                    conv(s1.buf().view(0, n), q + "c1", c, nullptr, s2.buf().view(0, n));
                    norm(s2.buf().view(0, n), s1.buf().view(0, n));
                    conv(s1.buf().view(0, n), q + "c2", c, &x, dst.view(0, n));
                    std::swap(src, dst);
                }
                continue;
            }
            const int st = kind == "space" ? 1 : 2, ss = kind == "time" ? 1 : 2;
            const int64_t oc = int64_t(bank.get(p + kind + ".b").size / 2), nc = oc / (st * ss * ss);
            conv(src.view(0, bytes(c)), p + kind, oc, nullptr, s1.buf().view(0, bytes(oc)));
            const int64_t nt = st == 2 ? 2 * t - 1 : t, nh = h * ss, nw = w * ss;
            k_.call("ltxvae-depth-to-space", {{"x", s1.buf().view(0, bytes(oc)), {1, t, h, w, oc}}},
                    dst.view(0, size_t(nt) * nh * nw * nc * 2));
            t = nt, h = nh, w = nw, c = nc;
            std::swap(src, dst);
        }
        if (t != tile_px || h * kPatch != out_h || w * kPatch != out_w) fail("ltx vae: decoder blocks do not reach the output size");
        const int64_t oc = int64_t(bank.get("vae.conv_out.b").size / 2);
        norm(src.view(0, bytes(c)), s1.buf().view(0, bytes(c)));
        conv(s1.buf().view(0, bytes(c)), "vae.conv_out", oc, nullptr, s2.buf().view(0, bytes(oc)));
        const Buf y = dst.view(0, size_t(t) * frame * 2);  // [t, out_h, out_w, 3]
        k_.call("ltxvae-unpatchify", {{"x", s2.buf().view(0, bytes(oc)), {1, t, h, w, oc}}}, y);
        timing.decode += now_s() - t0;

        t0 = now_s();
        const int64_t row = int64_t(out_w) * 3;
        auto rgb = [&](int from, int to) {
            const int n = to - from;
            if (n <= 0) return;
            k_.call("ltxvae-rgb", {{"x_bf16", y.view(size_t(from) * frame * 2, size_t(n) * frame * 2), {int64_t(n) * out_h, row}}},
                    u8.buf().view(0, size_t(n) * frame), "out_u8");
            emit(u8.buf(), n);
        };
        if (tile.blend) {
            k_.call("ltxvae-blend",
                    {{"prev_tail", tail, {tile.blend, out_h, row}},
                     {"cur_head", y.view(0, size_t(tile.blend) * frame * 2), {tile.blend, out_h, row}},
                     {"weights_f32", fade, {tile.blend}}},
                    u8.buf().view(0, size_t(tile.blend) * frame), "out_u8");
            emit(u8.buf(), tile.blend);
        }
        rgb(tile.blend, tile.emit_end);
        if (tile.emit_end < tile.pixels)
            tail.buf().copy_from(y, size_t(tile.pixels - tile.emit_end) * frame * 2, 0, size_t(tile.emit_end) * frame * 2);
        timing.rgb += now_s() - t0;
        ++timing.tiles;
        if (progress) (*progress)(stage, ++done, int(plan.size()));
    }
    if (emitted != size_t(video.frames)) fail("ltx vae: the tile plan does not cover the clip");
    return video;
}

}  // namespace axd
