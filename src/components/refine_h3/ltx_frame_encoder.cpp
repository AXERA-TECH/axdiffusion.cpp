#include "ltx_frame_encoder.hpp"

#include <cstring>

#include "common.hpp"

namespace axd {

namespace {
constexpr int kLatentChannels = 128, kPatch = 4, kInChannels = 64;

std::vector<float> bf16_vector(const TensorView &t, size_t count, const char *what) {
    if (t.dtype != "BF16" || t.nbytes != count * 2) fail(std::string("ltx frame encoder: bad ") + what);
    std::vector<float> v(count);
    for (size_t i = 0; i < count; ++i) {
        uint16_t u;
        std::memcpy(&u, t.data + i * 2, 2);
        v[i] = bf16_to_f32(u);
    }
    return v;
}
}  // namespace

std::unique_ptr<LtxFrameEncoderWeights> load_ltx_frame_encoder_weights(const ModelDir &dir, bool deferred) {
    auto w = std::make_unique<LtxFrameEncoderWeights>();
    w->file = std::make_unique<SafeTensors>(dir.file("refine/ltx_vae_encoder.safetensors"));
    w->bank = std::make_unique<TensorBank>("ltx-frame-encoder");
    for (auto &name : w->file->names()) {
        auto &t = w->file->get(name);
        if (name == "enc.mean") w->mean = bf16_vector(t, kLatentChannels, "latent mean");
        else if (name == "enc.std") w->std = bf16_vector(t, kLatentChannels, "latent std");
        else w->bank->add_file(name, w->file->fd(), w->file->file_offset(t), t.nbytes);
    }
    if (w->mean.empty() || w->std.empty()) fail("ltx frame encoder: the weights carry no latent statistics");
    // A downsampling block's stride follows from the channels around it: its conv makes OC channels, the next
    // residual block works on C' = OC * st*sh*sw, and the shortcut averages groups of IC*st*sh*sw / C'.
    for (int i = 0;; ++i) {
        const std::string p = "enc.d." + std::to_string(i) + ".";
        LtxFrameEncoderWeights::Block b;
        while (w->file->has(p + "r." + std::to_string(b.layers) + ".c1.w")) ++b.layers;
        if (!b.layers && !w->file->has(p + "down.w")) break;
        w->blocks.push_back(b);
    }
    for (size_t i = 0; i < w->blocks.size(); ++i) {
        auto &b = w->blocks[i];
        if (b.layers) continue;
        const auto &shape = w->file->get("enc.d." + std::to_string(i) + ".down.w").shape;  // [1,3,3,OC,IC]
        if (i + 1 >= w->blocks.size() || !w->blocks[i + 1].layers) fail("ltx frame encoder: a downsampling block must be followed by residual layers");
        const auto &next = w->file->get("enc.d." + std::to_string(i + 1) + ".r.0.c1.w").shape;
        const int64_t oc = shape[3], ic = shape[4], c_next = next[3], prod = c_next / oc;
        if (prod == 4) b.st = 1, b.sh = 2, b.sw = 2;
        else if (prod == 2) b.st = 2, b.sh = 1, b.sw = 1;
        else if (prod == 8) b.st = 2, b.sh = 2, b.sw = 2;
        else fail("ltx frame encoder: unexpected downsampling factor");
        b.group = int(ic * prod / c_next);
    }
    if (w->blocks.empty()) fail("ltx frame encoder: no encoder blocks in the weights");
    AXD_LOG("ltx frame encoder weights: %.0f MiB, %zu blocks", w->bank->bytes() / 1048576.0, w->blocks.size());
    if (!deferred) w->bank->materialize();
    return w;
}

LtxFrameEncoder::LtxFrameEncoder(const ModelDir &dir, const LtxFrameEncoderWeights &w)
    : w_(w), k_(dir, {"ltxvae-conv3d", "ltxvae-pixelnorm"}, "the LTX frame encoder") {}

std::vector<float> LtxFrameEncoder::encode(const Image &image) {
    if (image.width % 32 || image.height % 32) fail("ltx frame encoder: the frame size must be a multiple of 32");
    auto &bank = *w_.bank;
    int64_t h = image.height / kPatch, w = image.width / kPatch, c = kInChannels;
    // the largest activation: the first resolution at 128 channels or anything later (same or fewer bytes)
    const size_t cap = size_t(h) * w * 128 * 2;
    DeviceBuffer a(cap, "ltxenc-a"), b(cap, "ltxenc-b"), s1(cap, "ltxenc-s1"), s2(cap, "ltxenc-s2"), none(64, "ltxenc-none");
    none.buf().fill_zero();

    // patchify: channel (c*4 + dw)*4 + dh of patch (y, x) holds pixel (4y+dh, 4x+dw) of colour c, in [-1, 1]
    {
        std::vector<uint16_t> px(size_t(h) * w * c, f32_to_bf16(0.0f));
        for (int64_t y = 0; y < h; ++y)
            for (int64_t x = 0; x < w; ++x)
                for (int col = 0; col < 3; ++col)
                    for (int dw = 0; dw < kPatch; ++dw)
                        for (int dh = 0; dh < kPatch; ++dh) {
                            const uint8_t v = image.rgb[(size_t(y * kPatch + dh) * image.width + size_t(x * kPatch + dw)) * 3 + col];
                            px[(size_t(y) * w + x) * c + (col * kPatch + dw) * kPatch + dh] = f32_to_bf16(float(v) / 127.5f - 1.0f);
                        }
        a.buf().upload(px.data(), px.size() * 2);
    }
    auto bytes = [&](int64_t ch) { return size_t(h) * w * ch * 2; };
    auto conv = [&](const Buf &x, const std::string &name, int64_t oc, const Buf *residual, const Buf &out) {
        k_.call("ltxvae-conv3d",
                {{"x", x, {1, 1, h, w, c}},
                 {"weight_prepacked", bank.get(name + ".w"), {1, 3, 3, oc, c}},
                 {"bias", bank.get(name + ".b"), {oc}},
                 {"residual", residual ? *residual : none.buf(),
                  residual ? std::vector<int64_t>{1, 1, h, w, oc} : std::vector<int64_t>{1, 1, 1, 1, 1}}},
                out);
    };
    auto norm = [&](const Buf &x, const Buf &out) { k_.call("ltxvae-pixelnorm", {{"x", x, {h * w, c}}}, out); };
    auto out_channels = [&](const std::string &name) { return int64_t(bank.get(name + ".b").size / 2); };

    Buf src = a.buf(), dst = b.buf();
    {
        const int64_t oc = out_channels("enc.conv_in");
        conv(src.view(0, bytes(c)), "enc.conv_in", oc, nullptr, dst.view(0, bytes(oc)));
        c = oc;
        std::swap(src, dst);
    }
    for (size_t bi = 0; bi < w_.blocks.size(); ++bi) {
        const auto &blk = w_.blocks[bi];
        const std::string p = "enc.d." + std::to_string(bi) + ".";
        if (blk.layers) {
            const size_t n = bytes(c);
            for (int l = 0; l < blk.layers; ++l) {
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
        // downsampling: space-to-depth of the conv output, plus the space-to-depth of the input averaged over
        // channel groups; a single frame is repeated st times in time, so both temporal phases are equal
        const int64_t oc = out_channels(p + "down");
        conv(src.view(0, bytes(c)), p + "down", oc, nullptr, s1.buf().view(0, bytes(oc)));
        std::vector<uint16_t> hx(size_t(h) * w * oc), xx(size_t(h) * w * c);
        s1.buf().view(0, bytes(oc)).download(hx.data(), hx.size() * 2);
        src.view(0, bytes(c)).download(xx.data(), xx.size() * 2);
        const int st = blk.st, sh = blk.sh, sw = blk.sw, group = blk.group;
        const int64_t nh = h / sh, nw = w / sw, phases = int64_t(st) * sh * sw, nc = oc * phases;
        if (c * phases / group != nc) fail("ltx frame encoder: downsampling channels do not add up");
        std::vector<uint16_t> y(size_t(nh) * nw * nc);
        for (int64_t yy = 0; yy < nh; ++yy)
            for (int64_t xx0 = 0; xx0 < nw; ++xx0) {
                uint16_t *o = &y[(size_t(yy) * nw + xx0) * nc];
                auto s2d = [&](const std::vector<uint16_t> &t, int64_t ch, int64_t k) {  // channel k of space-to-depth
                    const int64_t iw = k % sw, ih = (k / sw) % sh, cc = k / phases;   // (k / (sw*sh)) % st is the time phase
                    return bf16_to_f32(t[(size_t(yy * sh + ih) * w + size_t(xx0 * sw + iw)) * ch + cc]);
                };
                for (int64_t k = 0; k < nc; ++k) {
                    float r = 0;
                    for (int j = 0; j < group; ++j) r += s2d(xx, c, k * group + j);
                    o[k] = f32_to_bf16(s2d(hx, oc, k) + r / float(group));
                }
            }
        h = nh, w = nw, c = nc;
        dst.view(0, bytes(c)).upload(y.data(), y.size() * 2);
        std::swap(src, dst);
    }
    norm(src.view(0, bytes(c)), s1.buf().view(0, bytes(c)));
    const int64_t oc = out_channels("enc.conv_out");
    if (oc != kLatentChannels) fail("ltx frame encoder: conv_out must make the 128 latent channels");
    conv(s1.buf().view(0, bytes(c)), "enc.conv_out", oc, nullptr, s2.buf().view(0, bytes(oc)));
    std::vector<uint16_t> lat(size_t(h) * w * oc);
    s2.buf().view(0, bytes(oc)).download(lat.data(), lat.size() * 2);
    std::vector<float> out(lat.size());
    for (int64_t i = 0; i < h * w; ++i)
        for (int ch = 0; ch < kLatentChannels; ++ch)
            out[size_t(ch) * h * w + i] = (bf16_to_f32(lat[size_t(i) * oc + ch]) - w_.mean[size_t(ch)]) / w_.std[size_t(ch)];
    return out;
}

}  // namespace axd
