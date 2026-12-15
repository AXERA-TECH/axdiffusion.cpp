#include "vae_sol.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <deque>
#include <map>

#include "common.hpp"
#include "debug_io.hpp"
#include "safetensors.hpp"

namespace axd {

namespace {
std::string shape_key(const std::vector<std::pair<std::string, std::vector<int64_t>>> &in) {
    std::string k;
    for (auto &[name, shape] : in) {
        k += name;
        for (auto d : shape) k += "," + std::to_string(d);
        k += ";";
    }
    return k;
}

std::vector<uint8_t> f32_bytes(const TensorView &t) {
    auto f = to_f32(t);
    std::vector<uint8_t> b(f.size() * 4);
    std::memcpy(b.data(), f.data(), b.size());
    return b;
}

void add_file(TensorBank &bank, const std::string &name, SafeTensors &st, const std::string &src) {
    auto &t = st.get(src);
    bank.add_file(name, st.fd(), st.file_offset(t), t.nbytes);
}
}  // namespace

struct SolVae::Kernel {
    ModelEntry entry;
    std::unique_ptr<Model> model;
};

struct SolVae::Workspace {
    vhost::SolGeometry geo;
    DeviceBuffer tokens, hidden, hidden2, q, k, v, scratch;
    DeviceBuffer cos, sin, qidx, kvidx, patch, out;
    std::vector<std::vector<DeviceBuffer>> perm;  // [shift][block]
    std::vector<DeviceBuffer> gslot;
    int max_q = 0, max_kv = 0, max_patch_rows = 0;
};

std::unique_ptr<SolVaeWeights> load_sol_vae_weights(const ModelDir &dir, bool deferred) {
    auto w = std::make_unique<SolVaeWeights>();
    w->file = std::make_unique<SafeTensors>(dir.file("vae/sol_vae_mxfp8.safetensors"));
    SafeTensors &st = *w->file;
    w->bank = std::make_unique<TensorBank>("sol-vae");
    auto &keep = w->host;
    auto direct = [&](const std::string &dst, const std::string &src) { add_file(*w->bank, dst, st, src); };
    auto f32 = [&](const std::string &dst, const std::string &src) {
        keep.push_back(f32_bytes(st.get(src)));
        auto &b = keep.back();
        w->bank->add(dst, b.data(), b.size());
    };
    direct("post_quant_weight", "post_quant_conv.weight");
    direct("post_quant_bias", "post_quant_conv.bias");
    direct("embed_weight", "decoder.x_embedder.weight");
    direct("embed_bias", "decoder.x_embedder.bias");
    direct("register_tokens", "decoder.register_tokens");
    f32("norm_weight", "decoder.norm_out.weight");
    f32("norm_bias", "decoder.norm_out.bias");
    direct("proj_weight", "decoder.proj_out.weight");
    direct("proj_bias", "decoder.proj_out.bias");
    for (int i = 0; i < 24; ++i) {
        const std::string p = "decoder.blocks." + std::to_string(i), b = "b" + std::to_string(i) + ".";
        f32(b + "norm1_weight", p + ".norm1.weight");
        f32(b + "norm2_weight", p + ".norm2.weight");
        f32(b + "scale1", p + ".scale1");
        f32(b + "scale2", p + ".scale2");
        direct(b + "qkv_weight", p + ".attn.to_qkv.weight");
        direct(b + "qkv_scale", p + ".attn.to_qkv.weight_scale");
        direct(b + "qkv_bias", p + ".attn.to_qkv.bias");
        direct(b + "out_weight", p + ".attn.to_out.weight");
        direct(b + "out_scale", p + ".attn.to_out.weight_scale");
        direct(b + "out_bias", p + ".attn.to_out.bias");
        direct(b + "w1_weight", p + ".ff.w1.weight");
        direct(b + "w1_scale", p + ".ff.w1.weight_scale");
        direct(b + "w1_bias", p + ".ff.w1.bias");
        direct(b + "w2_weight", p + ".ff.w2.weight");
        direct(b + "w2_scale", p + ".ff.w2.weight_scale");
        direct(b + "w2_bias", p + ".ff.w2.bias");
    }
    AXD_LOG("Sol VAE weights: %.2f GiB", w->bank->bytes() / 1073741824.0);
    if (deferred) return w;
    w->bank->materialize();
    w->host.clear();
    w->file.reset();
    return w;
}

SolVae::SolVae(const ModelDir &dir, const SolVaeWeights &w) : dir_(dir), w_(w) {
    const char *purposes[] = {"sol-embed", "sol-embed-globals", "sol-attn-proj", "sol-window",
                              "sol-global", "sol-post", "sol-ffn", "sol-final"};
    for (auto purpose : purposes)
        for (auto &e : dir_.entries(purpose)) kernels_.push_back({e, nullptr});
}

SolVae::~SolVae() = default;

Model &SolVae::model(const char *purpose,
                     const std::vector<std::pair<std::string, std::vector<int64_t>>> &in) {
    const std::string key = std::string(purpose) + "/" + shape_key(in);
    auto found = models_.find(key);
    if (found != models_.end()) return *found->second;
    const ModelEntry *hit = nullptr;
    for (auto &k : kernels_) {
        if (k.entry.purpose != purpose) continue;
        bool ok = true;
        for (auto &[name, shape] : in) {
            auto *s = k.entry.input(name);
            if (!s || *s != shape) { ok = false; break; }
        }
        if (ok) { hit = &k.entry; break; }
    }
    if (!hit) fail("no " + std::string(purpose) + " kernel for " + shape_key(in));
    auto m = std::make_unique<Model>(dir_.file("axmodels/" + hit->file));
    auto &ref = *m;
    models_[key] = std::move(m);
    return ref;
}

SolVae::Workspace &SolVae::workspace(int T, int H, int W) {
    const std::string key = std::to_string(T) + "x" + std::to_string(H) + "x" + std::to_string(W);
    auto it = workspaces_.find(key);
    if (it != workspaces_.end()) return *it->second;
    auto ws = std::make_unique<Workspace>();
    ws->geo = vhost::build_sol_geometry(T, H, W);
    auto &g = ws->geo;
    ws->tokens = DeviceBuffer(size_t(g.pad_rows) * 24 * 2, "sol-tokens");
    ws->hidden = DeviceBuffer(size_t(g.pad_rows) * vhost::kSolHidden * 2, "sol-hidden");
    ws->hidden2 = DeviceBuffer(size_t(g.slot_pad) * vhost::kSolHidden * 2, "sol-hidden2");
    const size_t ring_bytes = size_t(g.ring_rows) * vhost::kSolHeads * vhost::kSolHeadDim * 2;
    ws->q = DeviceBuffer(ring_bytes, "sol-q");
    ws->k = DeviceBuffer(ring_bytes, "sol-k");
    ws->v = DeviceBuffer(ring_bytes, "sol-v");
    ws->scratch = DeviceBuffer(size_t(vhost::kSolRing) * g.slot_pad * vhost::kSolHidden * 2, "sol-scratch");
    ws->cos = DeviceBuffer(size_t(g.band_rows) * 24 * 2, "sol-cos");
    ws->sin = DeviceBuffer(size_t(g.band_rows) * 24 * 2, "sol-sin");
    ws->perm.resize(g.shifts.size());
    for (size_t shift = 0; shift < g.shifts.size(); ++shift) {
        for (int b = 0; b < g.nb; ++b) {
            DeviceBuffer p(size_t(g.extent[b]) * 4, "sol-perm");
            p.buf().upload(g.shifts[shift].perm[b].data(), size_t(g.extent[b]) * 4);
            ws->perm[shift].push_back(std::move(p));
        }
    }
    for (int b = 0; b < g.nb; ++b) {
        DeviceBuffer gs(5 * 4, "sol-gslot");
        gs.buf().upload(&g.gslot[size_t(b) * 5], 5 * 4);
        ws->gslot.push_back(std::move(gs));
        ws->max_patch_rows = std::max(ws->max_patch_rows, g.real_rows[b] - vhost::kSolGlobal);
    }
    for (auto &sh : g.shifts)
        for (auto &step : sh.windows_at)
            for (auto &batch : step) {
                ws->max_q = std::max(ws->max_q, int(batch.q_idx.size()));
                ws->max_kv = std::max(ws->max_kv, int(batch.kv_idx.size()));
            }
    ws->qidx = DeviceBuffer(std::max(1, ws->max_q) * 4, "sol-qidx");
    ws->kvidx = DeviceBuffer(std::max(1, ws->max_kv) * 4, "sol-kvidx");
    ws->patch = DeviceBuffer(size_t(ws->max_patch_rows) * vhost::kSolPatchDim * 2, "sol-patch");
    workspaces_[key] = std::move(ws);
    return *workspaces_[key];
}

SolVideo SolVae::decode(const std::vector<float> &latent, int T, int H, int W, Timing &timing,
                        Progress *progress, const char *stage) {
    if (int(latent.size()) != 24 * T * H * W) fail("Sol VAE latent shape mismatch");
    const double t_all = now_s();
    auto &ws = workspace(T, H, W);
    auto &g = ws.geo;
    auto &b = *w_.bank;

    // Reverse normalisation and block-major token packing, FP16 on the wire.
    const int HW = H * W;
    std::vector<uint16_t> tok(size_t(g.pad_rows) * 24, 0);
    for (size_t i = 0; i < g.token_rows.size(); ++i) {
        const int row = g.token_rows[i], src = g.token_src[i];
        for (int c = 0; c < 24; ++c)
            tok[size_t(row) * 24 + c] =
                f32_to_f16(latent[(size_t(c) * T * HW + src)] * vhost::kSolStd[c] + vhost::kSolMean[c]);
    }
    ws.tokens.buf().upload(tok.data(), tok.size() * 2);

    std::vector<std::pair<std::string, std::vector<int64_t>>> in;
    auto run = [&](const char *purpose, Bindings ins, Bindings outs) {
        return model(purpose, in).run(ins, outs);
    };

    double t0 = now_s();
    for (int start = 0; start < g.pad_rows; start += vhost::kSolBandRows) {
        in = {{"latent_tokens", {1, vhost::kSolBandRows, 24}}};
        run("sol-embed",
            {{"latent_tokens", ws.tokens.buf().view(size_t(start) * 24 * 2, size_t(vhost::kSolBandRows) * 24 * 2)},
             {"post_quant_weight", b.get("post_quant_weight")},
             {"post_quant_bias", b.get("post_quant_bias")},
             {"embed_weight", b.get("embed_weight")},
             {"embed_bias", b.get("embed_bias")}},
            {{"hidden_out", ws.hidden.buf().view(size_t(start) * vhost::kSolHidden * 2,
                                                size_t(vhost::kSolBandRows) * vhost::kSolHidden * 2)}});
    }
    for (int block = 0; block < g.nb; ++block) {
        in = {{"register_tokens", {4, vhost::kSolHidden}}};
        run("sol-embed-globals", {{"register_tokens", b.get("register_tokens")}},
            {{"hidden_out", ws.hidden.buf().view(size_t(g.starts[block + 1] - 5) * vhost::kSolHidden * 2,
                                                size_t(5) * vhost::kSolHidden * 2)}});
    }
    timing.embed = now_s() - t0;

    t0 = now_s();
    for (int layer = 0; layer < 24; ++layer) {
        if (progress && progress->cancel) throw Cancelled();
        const auto &sh = g.shifts[layer % 2];
        const std::string lb = "b" + std::to_string(layer) + ".";
        for (int block = 0; block < g.nb; ++block) {
            const int r0 = g.starts[block], real = g.real_rows[block];
            const int origin = (block % vhost::kSolRing) * g.slot_pad;
            for (int start = 0; start < real; start += vhost::kSolBandRows) {
                const int rows = std::min(vhost::kSolBandRows, real - start);
                ws.cos.buf().upload(&sh.cos_f16[size_t(r0 + start) * 24], size_t(rows) * 24 * 2);
                ws.sin.buf().upload(&sh.sin_f16[size_t(r0 + start) * 24], size_t(rows) * 24 * 2);
                in = {{"hidden", {1, rows, vhost::kSolHidden}},
                      {"q_slot", {rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                      {"k_slot", {rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                      {"cos", {rows, 24}}, {"sin", {rows, 24}}};
                const size_t qoff = size_t(origin + start) * vhost::kSolHeads * vhost::kSolHeadDim * 2;
                const size_t qn = size_t(rows) * vhost::kSolHeads * vhost::kSolHeadDim * 2;
                run("sol-attn-proj",
                    {{"hidden", ws.hidden.buf().view(size_t(r0 + start) * vhost::kSolHidden * 2,
                                                     size_t(rows) * vhost::kSolHidden * 2)},
                     {"q_slot", ws.q.buf().view(qoff, qn)}, {"k_slot", ws.k.buf().view(qoff, qn)},
                     {"cos", ws.cos.buf().view(0, size_t(rows) * 24 * 2)},
                     {"sin", ws.sin.buf().view(0, size_t(rows) * 24 * 2)},
                     {"norm1_weight", b.get(lb + "norm1_weight")},
                     {"qkv_weight", b.get(lb + "qkv_weight")}, {"qkv_scale", b.get(lb + "qkv_scale")},
                     {"qkv_bias", b.get(lb + "qkv_bias")}},
                    {{"v_slot", ws.v.buf().view(qoff, qn)}});
            }
            for (auto &batch : sh.windows_at[block]) {
                ws.qidx.buf().upload(batch.q_idx.data(), batch.q_idx.size() * 4);
                ws.kvidx.buf().upload(batch.kv_idx.data(), batch.kv_idx.size() * 4);
                in = {{"q_all", {g.ring_rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                      {"q_idx", {int(batch.q_idx.size())}}, {"kv_idx", {int(batch.kv_idx.size())}}};
                const size_t out_rows = size_t(batch.n_w) * batch.width;
                run("sol-window",
                    {{"q_all", ws.q}, {"k_all", ws.k}, {"v_all", ws.v},
                     {"q_idx", ws.qidx.buf().view(0, batch.q_idx.size() * 4)},
                     {"kv_idx", ws.kvidx.buf().view(0, batch.kv_idx.size() * 4)}},
                    {{"attn_out", ws.scratch.buf().view(
                                      (size_t(batch.block % vhost::kSolRing) * g.slot_pad + batch.out_off) *
                                          vhost::kSolHidden * 2,
                                      out_rows * vhost::kSolHidden * 2)}});
            }
            {
                in = {{"q_all", {g.ring_rows, vhost::kSolHeads, vhost::kSolHeadDim}},
                      {"k_slot", {real, vhost::kSolHeads, vhost::kSolHeadDim}}, {"q_idx", {5}}};
                run("sol-global",
                    {{"q_all", ws.q},
                     {"k_slot", ws.k.buf().view(size_t(origin) * vhost::kSolHeads * vhost::kSolHeadDim * 2,
                                                size_t(real) * vhost::kSolHeads * vhost::kSolHeadDim * 2)},
                     {"v_slot", ws.v.buf().view(size_t(origin) * vhost::kSolHeads * vhost::kSolHeadDim * 2,
                                                size_t(real) * vhost::kSolHeads * vhost::kSolHeadDim * 2)},
                     {"q_idx", ws.gslot[block]}},
                    {{"attn_out", ws.scratch.buf().view(
                                      (size_t(block % vhost::kSolRing) * g.slot_pad + sh.global_off[block]) *
                                          vhost::kSolHidden * 2,
                                      size_t(5) * vhost::kSolHidden * 2)}});
            }
            for (int c : sh.blocks_at[block]) {
                const int c0 = g.starts[c];
                for (int start = 0; start < g.real_rows[c]; start += vhost::kSolBandRows) {
                    const int rows = std::min(vhost::kSolBandRows, g.real_rows[c] - start);
                    in = {{"hidden", {1, rows, vhost::kSolHidden}}, {"perm", {rows}}};
                    DeviceBuffer &scratch = ws.scratch;
                    const size_t soff = size_t(c % vhost::kSolRing) * g.slot_pad * vhost::kSolHidden * 2;
                    run("sol-post",
                        {{"attn_scratch", scratch.buf().view(soff, size_t(g.slot_pad) * vhost::kSolHidden * 2)},
                         {"perm", ws.perm[layer % 2][c].buf().view(size_t(start) * 4, size_t(rows) * 4)},
                         {"hidden", ws.hidden.buf().view(size_t(c0 + start) * vhost::kSolHidden * 2,
                                                         size_t(rows) * vhost::kSolHidden * 2)},
                         {"out_weight", b.get(lb + "out_weight")}, {"out_scale", b.get(lb + "out_scale")},
                         {"out_bias", b.get(lb + "out_bias")}, {"scale1", b.get(lb + "scale1")}},
                        {{"hidden_out", ws.hidden2.buf().view(0, size_t(rows) * vhost::kSolHidden * 2)}});
                    in = {{"hidden", {1, rows, vhost::kSolHidden}}};
                    run("sol-ffn",
                        {{"hidden", ws.hidden2.buf().view(0, size_t(rows) * vhost::kSolHidden * 2)},
                         {"norm2_weight", b.get(lb + "norm2_weight")},
                         {"w1_weight", b.get(lb + "w1_weight")}, {"w1_scale", b.get(lb + "w1_scale")},
                         {"w1_bias", b.get(lb + "w1_bias")}, {"w2_weight", b.get(lb + "w2_weight")},
                         {"w2_scale", b.get(lb + "w2_scale")}, {"w2_bias", b.get(lb + "w2_bias")},
                         {"scale2", b.get(lb + "scale2")}},
                        {{"hidden_out", ws.hidden.buf().view(size_t(c0 + start) * vhost::kSolHidden * 2,
                                                             size_t(rows) * vhost::kSolHidden * 2)}});
                }
            }
        }
        AXD_LOG("Sol VAE layer %d/24", layer + 1);
    }
    timing.layers = now_s() - t0;

    t0 = now_s();
    SolVideo v;
    v.frames = g.frames;
    v.width = W * 16;
    v.height = H * 16;
    v.rgb.resize(size_t(v.frames) * v.height * v.width * 3);
    int frame0 = 0;
    for (int block = 0; block < g.nb; ++block) {
        const int n_lat = (g.starts[block + 1] - g.starts[block] - 5) / HW;
        const int rows = n_lat * HW;
        std::vector<uint16_t> patch(size_t(rows) * vhost::kSolPatchDim);
        in = {{"hidden", {1, rows, vhost::kSolHidden}}};
        run("sol-final",
            {{"hidden", ws.hidden.buf().view(size_t(g.starts[block]) * vhost::kSolHidden * 2,
                                             size_t(rows) * vhost::kSolHidden * 2)},
             {"norm_weight", b.get("norm_weight")}, {"norm_bias", b.get("norm_bias")},
             {"proj_weight", b.get("proj_weight")}, {"proj_bias", b.get("proj_bias")}},
            {{"patch_tokens", ws.patch.buf().view(0, size_t(rows) * vhost::kSolPatchDim * 2)}});
        ws.patch.buf().download(patch.data(), patch.size() * 2);
        for (int r = 0; r < rows; ++r) {
            const int tl = r / HW, y = (r % HW) / W, x = (r % HW) % W;
            for (int lane = 0; lane < vhost::kSolPatchDim; ++lane) {
                const int c = lane / 1024, rem = lane % 1024;
                const int pt = rem / 256, ph = (rem / 16) % 16, pw = rem % 16;
                const int local = tl * 4 + pt - 3;
                if (local < 0) continue;
                const int fi = frame0 + local;
                const int px = x * 16 + pw, py = y * 16 + ph;
                if (fi < 0 || fi >= v.frames || px >= v.width || py >= v.height) fail("Sol frame index out of range");
                float value = f16_to_f32(patch[size_t(r) * vhost::kSolPatchDim + lane]) *
                                  (c == 0 ? 0.229f : c == 1 ? 0.224f : 0.225f) +
                              (c == 0 ? 0.485f : c == 1 ? 0.456f : 0.406f);
                value = std::clamp(value, 0.0f, 1.0f);
                v.rgb[((size_t(fi) * v.height + py) * v.width + px) * 3 + c] = uint8_t(std::lround(value * 255.0f));
            }
        }
        frame0 += g.frames_per_block[block];
    }
    timing.final = now_s() - t0;
    timing.total = now_s() - t_all;
    if (!debug_dump_dir().empty()) {
        write_safetensors(debug_dump_dir() + "/sol_frames.safetensors",
                          {{"frames", "U8", {v.frames, v.height, v.width, 3}, v.rgb.data(), v.rgb.size()}});
    }
    return v;
}

}  // namespace axd
