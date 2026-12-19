#include "ltx_refiner.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <thread>

#include "common.hpp"
#include "debug_io.hpp"
#include "random.hpp"

namespace axd {

namespace {
constexpr int kD = 4096, kHeads = 32, kHeadDim = 128, kC = 128, kCtx = 1024, kBlocks = 48, kFf = 16384;
constexpr int kSolBlock = 64, kSolChunk = 8;
const char *kTaus[] = {"tau1.0", "tau1.25", "tau1.5"};
// rows of a block's [9,D] modulation table
enum { kShiftSa, kScaleSa, kGateSa, kShiftFf, kScaleFf, kGateFf, kShiftCa, kScaleCa, kGateCa };

float bf16r(float v) { return bf16_to_f32(f32_to_bf16(v)); }

template <class F>
void parallel_rows(size_t rows, F &&body, unsigned threads = 4) {
    std::vector<std::thread> pool;
    const size_t per = (rows + threads - 1) / threads;
    for (unsigned i = 0; i < threads; ++i) {
        const size_t a = std::min(rows, i * per), b = std::min(rows, a + per);
        if (a < b) pool.emplace_back([&body, a, b] { body(a, b); });
    }
    for (auto &t : pool) t.join();
}

const uint16_t *bf16_data(const TensorView &t, size_t count, const std::string &name) {
    if (t.dtype != "BF16" || t.nbytes != count * 2) fail("ltx refiner: unexpected tensor " + name);
    return reinterpret_cast<const uint16_t *>(t.data);
}

// y = W x + b from BF16 weights in the file mapping, float32 accumulation, BF16-rounded result
std::vector<float> linear(const SafeTensors &f, const std::string &name, const std::vector<float> &x) {
    auto &wt = f.get(name + ".weight");
    const size_t rows = size_t(wt.shape[0]), cols = size_t(wt.shape[1]);
    if (cols != x.size()) fail("ltx refiner: " + name + " input size");
    const uint16_t *w = bf16_data(wt, rows * cols, name), *b = bf16_data(f.get(name + ".bias"), rows, name);
    std::vector<float> y(rows);
    parallel_rows(rows, [&](size_t a, size_t e) {
        for (size_t r = a; r < e; ++r) {
            const uint16_t *row = w + r * cols;
            float acc = 0;
            for (size_t c = 0; c < cols; ++c) acc += bf16_to_f32(row[c]) * x[c];
            y[r] = bf16r(acc + bf16_to_f32(b[r]));
        }
    });
    return y;
}

void silu(std::vector<float> &v) {
    for (auto &x : v) x = bf16r(x / (1.0f + std::exp(-x)));
}

struct TimeEmbedding {
    std::vector<float> values, embedded;  // the modulation vector and the timestep embedding it was made from
};
TimeEmbedding time_embedding(const SafeTensors &f, const std::string &prefix, float t) {
    std::vector<float> e(256);
    for (int i = 0; i < 128; ++i) {
        const float freq = std::exp(-std::log(10000.0f) * float(i) / 128.0f), a = t * freq;
        e[size_t(i)] = bf16r(std::cos(a));
        e[size_t(128 + i)] = bf16r(std::sin(a));
    }
    auto h = linear(f, prefix + ".emb.timestep_embedder.linear_1", e);
    silu(h);
    TimeEmbedding out;
    out.embedded = linear(f, prefix + ".emb.timestep_embedder.linear_2", h);
    h = out.embedded;
    silu(h);
    out.values = linear(f, prefix + ".linear", h);
    return out;
}

std::vector<std::string> block_tensor_names() {
    std::vector<std::string> n;
    for (auto a : {"attn1", "attn2"}) {
        for (auto p : {"to_q", "to_k", "to_v", "to_out.0"})
            for (auto s : {".weight", ".weight_scale", ".bias"}) n.push_back(std::string(a) + "." + p + s);
        for (auto s : {".q_norm.weight", ".k_norm.weight", ".to_gate_logits.weight", ".to_gate_logits.bias"})
            n.push_back(std::string(a) + s);
    }
    for (auto s : {"ff.net.0.proj.weight", "ff.net.0.proj.weight_scale", "ff.net.2.weight", "ff.net.2.weight_scale"})
        n.push_back(s);
    return n;
}

std::vector<float> f32_table(const SafeTensors &f, const std::string &name, size_t rows) {
    auto &t = f.get(name);
    if (t.dtype != "F32" || t.nbytes != rows * kD * 4) fail("ltx refiner: unexpected table " + name);
    std::vector<float> v(rows * kD);
    std::memcpy(v.data(), t.data, t.nbytes);
    return v;
}
}  // namespace

size_t LtxRefinerWeights::stream_bytes() const {
    size_t slot = 0;
    for (auto &layer : layers)
        for (auto &r : layer) slot = std::max(slot, r.slot_offset + r.size);
    return 2 * ((slot + 4095) / 4096 * 4096);
}

void LtxRefinerWeights::begin_stream(Arena &arena, unsigned io_threads) {
    stream = std::make_unique<LayerStreamer>(arena, layers, io_threads);
}

void LtxRefinerWeights::end_stream() { stream.reset(); }

std::unique_ptr<LtxRefinerWeights> load_ltx_refiner_weights(const ModelDir &dir, bool deferred) {
    auto w = std::make_unique<LtxRefinerWeights>();
    w->shared_file = std::make_unique<SafeTensors>(dir.file("refine/ltx_dit/shared.safetensors"));
    w->prompt_file = std::make_unique<SafeTensors>(dir.file("refine/ltx_prompt.safetensors"));
    w->shared = std::make_unique<TensorBank>("ltx-refiner");
    for (auto name : {"patchify_proj.weight", "patchify_proj.bias", "proj_out.weight", "proj_out.bias"}) {
        auto &t = w->shared_file->get(name);
        w->shared->add_file(name, w->shared_file->fd(), w->shared_file->file_offset(t), t.nbytes);
    }
    {
        auto &t = w->prompt_file->get("video");
        if (t.dtype != "BF16" || t.nbytes != size_t(kCtx) * kD * 2) fail("ltx refiner: prompt context must be [1024,4096] BF16");
        w->shared->add_file("context", w->prompt_file->fd(), w->prompt_file->file_offset(t), t.nbytes);
    }
    w->final_table = f32_table(*w->shared_file, "scale_shift_table", 2);
    const auto names = block_tensor_names();
    w->layers.resize(kBlocks);
    w->index.resize(kBlocks);
    size_t total = 0;
    for (int i = 0; i < kBlocks; ++i) {
        char file[64];
        std::snprintf(file, sizeof file, "refine/ltx_dit/block%02d.safetensors", i);
        w->block_files.push_back(std::make_unique<SafeTensors>(dir.file(file)));
        auto &st = *w->block_files.back();
        size_t at = 0;
        for (auto &name : names) {
            auto &t = st.get(name);
            at = (at + 255) / 256 * 256;
            w->layers[size_t(i)].push_back({st.fd(), st.file_offset(t), t.nbytes, at});
            w->index[size_t(i)][name] = {at, t.nbytes};
            at += t.nbytes;
        }
        total += at;
        w->table.push_back(f32_table(st, "scale_shift_table", 9));
        w->prompt_table.push_back(f32_table(st, "prompt_scale_shift_table", 2));
    }
    AXD_LOG("ltx refiner weights: %d blocks, %.2f GiB streamed through two %.0f MiB slots", kBlocks, total / 1073741824.0,
            w->stream_bytes() / 2 / 1048576.0);
    if (!deferred) w->shared->materialize();
    return w;
}

std::vector<int32_t> ltx_cube_order(int T, int H, int W) {
    std::vector<int32_t> order;
    order.reserve(size_t(T) * H * W);
    auto cubes = [&](int t_from, int t_to, int bt) {
        for (int t0 = t_from; t0 < t_to; t0 += bt)
            for (int h0 = 0; h0 < H; h0 += 4)
                for (int w0 = 0; w0 < W; w0 += 8)
                    for (int t = t0; t < std::min(t_to, t0 + bt); ++t)
                        for (int h = h0; h < std::min(H, h0 + 4); ++h)
                            for (int w = w0; w < std::min(W, w0 + 8); ++w) order.push_back((t * H + h) * W + w);
    };
    cubes(0, 1, 1);
    cubes(1, T, 4);
    return order;
}

void ltx_rope_tables(const std::vector<int32_t> &order, int T, int H, int W, double fps, std::vector<uint16_t> &cos,
                     std::vector<uint16_t> &sin) {
    (void)T;
    const int half = kD / 2, per_axis = kD / 6, pad = half - 3 * per_axis;
    std::vector<float> freq(static_cast<size_t>(per_axis));
    for (int i = 0; i < per_axis; ++i)
        freq[size_t(i)] = float(std::pow(10000.0, double(i) / double(per_axis - 1)) * M_PI / 2.0);
    const size_t n = order.size();
    cos.resize(n * half);
    sin.resize(n * half);
    const uint16_t one = f32_to_bf16(1.0f), zero = f32_to_bf16(0.0f);
    parallel_rows(n, [&](size_t a, size_t b) {
        for (size_t p = a; p < b; ++p) {
            const int idx = order[p], w = idx % W, h = (idx / W) % H, t = idx / (W * H);
            // middle of the patch in pixel units (seconds for time), over the model's position ranges
            const float t0 = float(std::max(8 * t - 7, 0)) / float(fps), t1 = float(8 * t + 1) / float(fps);
            const float grid[3] = {(t0 + t1) / 2.0f / 20.0f, (32.0f * h + 16.0f) / 2048.0f, (32.0f * w + 16.0f) / 2048.0f};
            uint16_t *c = &cos[p * half], *s = &sin[p * half];
            for (int i = 0; i < pad; ++i) c[i] = one, s[i] = zero;
            for (int i = 0; i < per_axis; ++i)
                for (int axis = 0; axis < 3; ++axis) {
                    const float angle = (grid[axis] * 2.0f - 1.0f) * freq[size_t(i)];
                    c[pad + i * 3 + axis] = f32_to_bf16(std::cos(angle));
                    s[pad + i * 3 + axis] = f32_to_bf16(std::sin(angle));
                }
        }
    }, 8);
}

// The nine modulation vectors of one block for one timestep, on the device
struct LtxRefiner::Ada {
    DeviceBuffer dev;
    Ada() : dev(size_t(9) * kD * 2, "ltx-ada") {}
    void set(const std::vector<float> &table, const std::vector<float> &temb) {
        std::vector<uint16_t> v(size_t(9) * kD);
        for (size_t i = 0; i < v.size(); ++i) v[i] = f32_to_bf16(bf16r(table[i]) + temb[i]);
        dev.buf().upload(v.data(), v.size() * 2);
    }
    Buf row(int i) const { return dev.buf().view(size_t(i) * kD * 2, size_t(kD) * 2); }
};

struct LtxRefiner::State {
    int64_t n = 0, prefix = 0, cap = 0;  // tokens, clean prefix tokens, block capacity of the sparse attention
    // qb/kb/vb/ob belong to the block-sparse attention alone: its kernels leave the padding of the last block and
    // of the unused capacity untouched, so that padding must stay as it was first set (zero)
    DeviceBuffer xa, xb, q, k, v, attn, qb, kb, vb, ob, mod, glog, sq, tk, tv, qbar, kc, vc, thr, lens, nblk, ntok, cos, sin,
        prompt_mod, zin, vout, dummy;
    State(int64_t tokens, int64_t prefix_tokens)
        : n(tokens), prefix(prefix_tokens), cap(((tokens + kSolBlock - 1) / kSolBlock + kSolChunk - 1) / kSolChunk * kSolChunk),
          xa(size_t(n) * kD * 2, "ltx-x-a"), xb(size_t(n) * kD * 2, "ltx-x-b"),
          q(size_t(n) * kD * 2, "ltx-q"), k(size_t(n) * kD * 2, "ltx-k"), v(size_t(n) * kD * 2, "ltx-v"),
          attn(size_t(n) * kD * 2, "ltx-attn"), qb(size_t(cap) * kSolBlock * kD * 2, "ltx-q-blocks"),
          kb(size_t(cap) * kSolBlock * kD * 2, "ltx-k-blocks"), vb(size_t(cap) * kSolBlock * kD * 2, "ltx-v-blocks"),
          ob(size_t(cap) * kSolBlock * kD * 2, "ltx-sparse-out"), mod(size_t(n) * kD * 2, "ltx-mod"),
          glog(size_t(n) * kHeads * 2, "ltx-gate-logits"), sq(size_t(4) * n * 4, "ltx-sq"),
          tk(size_t(kCtx) * kHeads * kHeadDim * 2, "ltx-text-k"), tv(size_t(kCtx) * kHeads * kHeadDim * 2, "ltx-text-v"),
          qbar(size_t(cap) * kHeads * kHeadDim * 4, "ltx-qbar"), kc(size_t(cap) * kHeads * kHeadDim * 2, "ltx-kc"),
          vc(size_t(cap) * kHeads * kHeadDim * 2, "ltx-vc"), thr(size_t(cap) * kHeads * 4, "ltx-threshold"),
          lens(size_t(cap) * 4, "ltx-block-lengths"), nblk(64, "ltx-valid-blocks"), ntok(64, "ltx-valid-tokens"),
          cos(size_t(n) * kD, "ltx-cos"), sin(size_t(n) * kD, "ltx-sin"), prompt_mod(size_t(2) * kD * 2, "ltx-prompt-mod"),
          zin(size_t(n) * kC * 2, "ltx-z"), vout(size_t(n) * kC * 2, "ltx-v-out"), dummy(4096, "ltx-dummy") {
        for (DeviceBuffer *b : {&xa, &xb, &q, &k, &v, &attn, &qb, &kb, &vb, &ob, &mod, &glog, &sq, &tk, &tv, &qbar, &kc, &vc, &thr,
                                &dummy})
            b->buf().fill_zero();
        const int64_t blocks = (n + kSolBlock - 1) / kSolBlock;
        std::vector<float> l(static_cast<size_t>(cap), 1.0f);
        for (int64_t b = 0; b < blocks; ++b) l[size_t(b)] = float(std::min<int64_t>(kSolBlock, n - b * kSolBlock));
        lens.buf().upload(l.data(), l.size() * 4);
        const int32_t nb = int32_t(blocks), nt = int32_t(n);
        nblk.buf().upload(&nb, 4);
        ntok.buf().upload(&nt, 4);
    }
};

LtxRefiner::LtxRefiner(const ModelDir &dir, LtxRefinerWeights &w)
    : w_(w),
      k_(dir,
         {"ltx-patchify", "ltx-q-mod", "ltx-kv", "ltx-dense-attn", "ltx-attn-out", "ltx-attn-out-pregate", "ltx-qkv-sol",
          "ltx-sol-thresh", "ltx-sol-forward", "ltx-q-gate", "ltx-ffn", "ltx-final"},
         "the LTX refiner") {}

LtxRefiner::~LtxRefiner() = default;

void LtxRefiner::block(int index, const Buf &slot, const Ada &ada, const Ada &clean, const Buf &prompt_mod, const char *tau,
                       Buf &x, Buf &y) {
    State &s = *s_;
    const int64_t N = s.n, P = s.prefix, cap = s.cap;
    const char *mode = P ? "clean" : "plain";  // which of the two kernel sets: with or without a clean prefix
    auto &idx = w_.index[size_t(index)];
    auto wt = [&](const std::string &name) {
        auto &r = idx.at(name);
        return slot.view(r.offset, r.size);
    };
    const std::vector<int64_t> vec = {1, kD}, sq4 = {kD, kD}, sc = {kHeads, kHeads}, dv = {kD}, one2 = {1, 1}, one3 = {1, 1, 1};
    const Buf none = s.dummy.buf();
    auto rows = [&](const Buf &b, int64_t count, int64_t width) { return b.view(0, size_t(count) * width * 2); };
    const std::vector<int64_t> blks = {4, kHeads / 4, cap, kSolBlock, kHeadDim}, sums = {4, kHeads / 4, cap, kHeadDim};
    // debugging: the first 2 MiB of an intermediate result of the traced blocks
    auto trace = [&](const char *what, const Buf &b) {
        if (trace_.empty()) return;
        const size_t bytes = std::min<size_t>(b.size, size_t(2) << 20);
        std::vector<uint8_t> host(bytes);
        b.view(0, bytes).download(host.data(), bytes);
        const std::string name = trace_ + "_" + what;
        write_safetensors(debug_dump_dir() + "/" + name + ".safetensors", {{name, "U8", {int64_t(bytes)}, host.data(), bytes}});
    };
    trace("in", x);

    // --- self-attention
    const std::string a1 = "attn1.";
    if (index == 0) {
        auto q_mod = [&](int64_t count, const Ada &m) {
            k_.call("ltx-q-mod",
                    {{"x", rows(x, count, kD), {count, kD}}, {"scale", m.row(kScaleSa), vec}, {"shift", m.row(kShiftSa), vec},
                     {"q_weight", wt(a1 + "to_q.weight"), sq4}, {"q_bias", wt(a1 + "to_q.bias"), dv},
                     {"q_norm_weight", wt(a1 + "q_norm.weight"), dv},
                     {"cos_pe", rows(s.cos, count, kD / 2), {count, kHeads, kHeadDim / 2}},
                     {"sin_pe", rows(s.sin, count, kD / 2), {count, kHeads, kHeadDim / 2}},
                     {"sq_workspace", s.sq, {4, count, 1}}, {"q_scale", wt(a1 + "to_q.weight_scale"), sc}},
                    std::vector<ShapeKernels::Out>{{"q_out", rows(s.q, count, kD)}, {"mod_out", rows(s.mod, count, kD)}});
        };
        q_mod(N, ada);
        trace("q_full", s.q);
        trace("mod_full", s.mod);
        if (P) q_mod(P, clean);  // the clean prefix is modulated for timestep 0
        trace("q", s.q);
        trace("mod", s.mod);
        k_.call("ltx-kv",
                {{"context", rows(s.mod, N, kD), {N, kD}}, {"scale", none, one2}, {"shift", none, one2},
                 {"k_weight", wt(a1 + "to_k.weight"), sq4}, {"k_bias", wt(a1 + "to_k.bias"), dv},
                 {"k_norm_weight", wt(a1 + "k_norm.weight"), dv}, {"v_weight", wt(a1 + "to_v.weight"), sq4},
                 {"v_bias", wt(a1 + "to_v.bias"), dv},
                 {"cos_pe", s.cos, {N, kHeads, kHeadDim / 2}}, {"sin_pe", s.sin, {N, kHeads, kHeadDim / 2}},
                 {"sq_workspace", s.sq, {4, N, 1}}, {"k_scale", wt(a1 + "to_k.weight_scale"), sc},
                 {"v_scale", wt(a1 + "to_v.weight_scale"), sc}},
                std::vector<ShapeKernels::Out>{{"k_out", rows(s.k, N, kD)}, {"v_out", rows(s.v, N, kD)}});
        trace("k", s.k);
        trace("v", s.v);
        k_.call("ltx-dense-attn",
                {{"q", rows(s.q, N, kD), {N, kHeads, kHeadDim}}, {"k", rows(s.k, N, kD), {kHeads, N, kHeadDim}},
                 {"v", rows(s.v, N, kD), {kHeads, N, kHeadDim}}, {"attn_mask", none, one2}, {"valid_row", none, one2}},
                rows(s.attn, N, kD));
        trace("attn", s.attn);
        auto out = [&](int64_t count, const Ada &m) {
            k_.call("ltx-attn-out",
                    {{"attn_out", rows(s.attn, count, kD), {count, kHeads, kHeadDim}}, {"residual_x", rows(x, count, kD), {count, kD}},
                     {"out_weight", wt(a1 + "to_out.0.weight"), sq4}, {"out_bias", wt(a1 + "to_out.0.bias"), dv},
                     {"gate", m.row(kGateSa), vec}, {"gate_logits_weight", wt(a1 + "to_gate_logits.weight"), {kHeads, kD}},
                     {"gate_logits_bias", wt(a1 + "to_gate_logits.bias"), {kHeads}},
                     {"gate_source_x", rows(s.mod, count, kD), {count, kD}}, {"out_scale", wt(a1 + "to_out.0.weight_scale"), sc}},
                    rows(y, count, kD), "x_out");
        };
        out(N, ada);
        trace("sa_full", y);
        if (P) out(P, clean);
    } else {
        k_.call("ltx-qkv-sol",
                {{"x", rows(x, N, kD), {N, kD}}, {"scale", ada.row(kScaleSa), vec}, {"shift", ada.row(kShiftSa), vec},
                 {"q_weight", wt(a1 + "to_q.weight"), sq4}, {"q_bias", wt(a1 + "to_q.bias"), dv},
                 {"q_norm_weight", wt(a1 + "q_norm.weight"), dv}, {"k_weight", wt(a1 + "to_k.weight"), sq4},
                 {"k_bias", wt(a1 + "to_k.bias"), dv}, {"k_norm_weight", wt(a1 + "k_norm.weight"), dv},
                 {"v_weight", wt(a1 + "to_v.weight"), sq4}, {"v_bias", wt(a1 + "to_v.bias"), dv},
                 {"gate_logits_weight", wt(a1 + "to_gate_logits.weight"), {kHeads, kD}},
                 {"gate_logits_bias", wt(a1 + "to_gate_logits.bias"), {kHeads}},
                 {"cos_pe", s.cos, {N, kHeads, kHeadDim / 2}}, {"sin_pe", s.sin, {N, kHeads, kHeadDim / 2}},
                 {"block_lengths", s.lens, {cap}}, {"q_scale", wt(a1 + "to_q.weight_scale"), sc},
                 {"k_scale", wt(a1 + "to_k.weight_scale"), sc}, {"v_scale", wt(a1 + "to_v.weight_scale"), sc},
                 {"clean_scale", clean.row(kScaleSa), vec, true}, {"clean_shift", clean.row(kShiftSa), vec, true}},
                std::vector<ShapeKernels::Out>{{"q_blks", s.qb}, {"k_blks", s.kb}, {"v_blks", s.vb}, {"qbar", s.qbar},
                                               {"kc", s.kc}, {"vc", s.vc}, {"gate_logits_out", s.glog}},
                mode);
        k_.call("ltx-sol-thresh", {{"qbar", s.qbar, sums}, {"kc", s.kc, sums}, {"valid_blocks_t", s.nblk, {1}}},
                std::vector<ShapeKernels::Out>{{"threshold_out", s.thr}}, tau);
        trace("qb", s.qb);
        trace("kb", s.kb);
        trace("vb", s.vb);
        trace("qbar", s.qbar);
        trace("kc", s.kc);
        trace("glog", s.glog);
        trace("thr", s.thr);
        k_.call("ltx-sol-forward",
                {{"q_blks", s.qb, blks}, {"k_blks", s.kb, blks}, {"v_blks", s.vb, blks}, {"kc", s.kc, sums}, {"vc", s.vc, sums},
                 {"threshold", s.thr, {4, kHeads / 4, cap}}, {"block_lengths", s.lens, {cap}},
                 {"valid_blocks_t", s.nblk, {1}}, {"valid_tokens_t", s.ntok, {1}}},
                s.ob, "out_buf");
        trace("ob", s.ob);
        k_.call("ltx-attn-out-pregate",
                {{"attn_out", rows(s.ob, N, kD), {N, kHeads, kHeadDim}}, {"residual_x", rows(x, N, kD), {N, kD}},
                 {"out_weight", wt(a1 + "to_out.0.weight"), sq4}, {"out_bias", wt(a1 + "to_out.0.bias"), dv},
                 {"gate", ada.row(kGateSa), vec}, {"gate_logits", s.glog, {N, kHeads}},
                 {"out_scale", wt(a1 + "to_out.0.weight_scale"), sc}, {"clean_gate", clean.row(kGateSa), vec, true}},
                rows(y, N, kD), "x_out", mode);
    }
    std::swap(x, y);
    trace("sa", x);

    // --- cross-attention to the prompt context
    const std::string a2 = "attn2.";
    k_.call("ltx-q-gate",
            {{"x", rows(x, N, kD), {N, kD}}, {"scale", ada.row(kScaleCa), vec}, {"shift", ada.row(kShiftCa), vec},
             {"q_weight", wt(a2 + "to_q.weight"), sq4}, {"q_bias", wt(a2 + "to_q.bias"), dv},
             {"q_norm_weight", wt(a2 + "q_norm.weight"), dv},
             {"gate_logits_weight", wt(a2 + "to_gate_logits.weight"), {kHeads, kD}},
             {"gate_logits_bias", wt(a2 + "to_gate_logits.bias"), {kHeads}}, {"cos_pe", none, one3}, {"sin_pe", none, one3},
             {"sq_workspace", s.sq, {4, N, 1}}, {"q_scale", wt(a2 + "to_q.weight_scale"), sc},
             {"clean_scale", clean.row(kScaleCa), vec, true}, {"clean_shift", clean.row(kShiftCa), vec, true}},
            std::vector<ShapeKernels::Out>{{"q_out", rows(s.q, N, kD)}, {"gate_logits_out", s.glog}}, mode);
    trace("ca_q", s.q);
    trace("ca_glog", s.glog);
    k_.call("ltx-kv",
            {{"context", w_.shared->get("context"), {kCtx, kD}},
             {"scale", prompt_mod.view(size_t(kD) * 2, size_t(kD) * 2), vec}, {"shift", prompt_mod.view(0, size_t(kD) * 2), vec},
             {"k_weight", wt(a2 + "to_k.weight"), sq4}, {"k_bias", wt(a2 + "to_k.bias"), dv},
             {"k_norm_weight", wt(a2 + "k_norm.weight"), dv}, {"v_weight", wt(a2 + "to_v.weight"), sq4},
             {"v_bias", wt(a2 + "to_v.bias"), dv}, {"cos_pe", none, one3}, {"sin_pe", none, one3},
             {"sq_workspace", s.sq, {4, kCtx, 1}}, {"k_scale", wt(a2 + "to_k.weight_scale"), sc},
             {"v_scale", wt(a2 + "to_v.weight_scale"), sc}},
            std::vector<ShapeKernels::Out>{{"k_out", s.tk}, {"v_out", s.tv}});
    trace("ca_k", s.tk);
    trace("ca_v", s.tv);
    k_.call("ltx-dense-attn",
            {{"q", rows(s.q, N, kD), {N, kHeads, kHeadDim}}, {"k", s.tk, {kCtx, kHeads, kHeadDim}},
             {"v", s.tv, {kCtx, kHeads, kHeadDim}}, {"attn_mask", none, one2}, {"valid_row", none, one2}},
            rows(s.attn, N, kD));
    trace("ca_attn", s.attn);
    k_.call("ltx-attn-out-pregate",
            {{"attn_out", rows(s.attn, N, kD), {N, kHeads, kHeadDim}}, {"residual_x", rows(x, N, kD), {N, kD}},
             {"out_weight", wt(a2 + "to_out.0.weight"), sq4}, {"out_bias", wt(a2 + "to_out.0.bias"), dv},
             {"gate", ada.row(kGateCa), vec}, {"gate_logits", s.glog, {N, kHeads}},
             {"out_scale", wt(a2 + "to_out.0.weight_scale"), sc}, {"clean_gate", clean.row(kGateCa), vec, true}},
            rows(y, N, kD), "x_out", mode);
    std::swap(x, y);
    trace("ca", x);

    // --- feed-forward
    k_.call("ltx-ffn",
            {{"x", rows(x, N, kD), {N, kD}}, {"scale_mlp", ada.row(kScaleFf), vec}, {"shift_mlp", ada.row(kShiftFf), vec},
             {"gate_mlp", ada.row(kGateFf), vec}, {"fc1_weight", wt("ff.net.0.proj.weight"), {kFf, kD}}, {"fc1_bias", none, {1}},
             {"fc2_weight", wt("ff.net.2.weight"), {kD, kFf}}, {"fc2_bias", none, {1}},
             {"fc1_scale", wt("ff.net.0.proj.weight_scale"), {kFf / 128, kD / 128}},
             {"fc2_scale", wt("ff.net.2.weight_scale"), {kD / 128, kFf / 128}},
             {"clean_scale", clean.row(kScaleFf), vec, true}, {"clean_shift", clean.row(kShiftFf), vec, true},
             {"clean_gate", clean.row(kGateFf), vec, true}},
            rows(y, N, kD), "output", mode);
    std::swap(x, y);
}

std::vector<float> LtxRefiner::run(const std::vector<float> &latent, int T, int H, int W, uint64_t seed, bool keep_first_frame,
                                   const std::vector<float> &sigmas,
                                   Timing &timing, Progress *progress, const char *stage) {
    const int64_t N = int64_t(T) * H * W, P = keep_first_frame ? int64_t(H) * W : 0;
    if (latent.size() != size_t(kC) * N) fail("ltx refiner: latent has the wrong size");
    if (!w_.stream) fail("ltx refiner: the block stream was not started");
    double t0 = now_s();
    s_ = std::make_unique<State>(N, P);
    State &s = *s_;
    const auto order = ltx_cube_order(T, H, W);
    {
        std::vector<uint16_t> cos, sin;
        ltx_rope_tables(order, T, H, W, 24.0, cos, sin);
        s.cos.buf().upload(cos.data(), cos.size() * 2);
        s.sin.buf().upload(sin.data(), sin.size() * 2);
    }
    // noisy start in refiner token order; the frame-0 prefix stays clean
    const auto eps = torch_randn(seed, size_t(N) * kC);
    std::vector<float> z(size_t(N) * kC), clean0(size_t(P) * kC);
    const int steps = int(sigmas.size()) - 1;
    if (steps < 1 || steps > int(std::size(kTaus)) || sigmas.back() != 0.0f)
        fail("ltx refiner: the sigma schedule needs 2 to 4 values ending at 0");
    for (int i = 0; i < steps; ++i)
        if (!(sigmas[size_t(i)] > sigmas[size_t(i) + 1]) || sigmas[size_t(i)] > 1.0f)
            fail("ltx refiner: the sigma schedule must descend from at most 1 to 0");
    const float s0 = sigmas[0];
    for (int64_t p = 0; p < N; ++p) {
        const size_t src = size_t(order[size_t(p)]);
        for (int c = 0; c < kC; ++c) {
            const float clean = latent[size_t(c) * N + src];
            z[size_t(p) * kC + c] = bf16r((1.0f - s0) * clean + s0 * eps[src * kC + c]);
            if (p < P) clean0[size_t(p) * kC + c] = bf16r(clean);
        }
    }
    std::copy(clean0.begin(), clean0.end(), z.begin());

    const auto t_clean = time_embedding(*w_.shared_file, "adaln_single", 0.0f);
    Ada ada, clean;
    std::vector<uint16_t> host(size_t(N) * kC), mod2(size_t(2) * kD);
    DeviceBuffer final_mod(size_t(4) * kD * 2, "ltx-final-mod");
    const std::vector<int64_t> vec = {1, kD};
    timing.prepare = now_s() - t0;

    w_.stream->start(steps);
    const double t_steps = now_s();
    for (int step = 0; step < steps; ++step) {
        const float sigma = sigmas[size_t(step)], next = sigmas[size_t(step) + 1];
        const auto t_now = time_embedding(*w_.shared_file, "adaln_single", sigma * 1000.0f);
        const auto t_prompt = time_embedding(*w_.shared_file, "prompt_adaln_single", sigma * 1000.0f);
        for (size_t i = 0; i < host.size(); ++i) host[i] = f32_to_bf16(z[i]);
        s.zin.buf().upload(host.data(), host.size() * 2);
        Buf x = s.xa.buf(), y = s.xb.buf();
        k_.call("ltx-patchify", {{"x", s.zin, {N, kC}}, {"weight", w_.shared->get("patchify_proj.weight"), {kD, kC}},
                                 {"bias", w_.shared->get("patchify_proj.bias"), {kD}}}, x);
        const double tb = now_s();
        for (int b = 0; b < kBlocks; ++b) {
            ada.set(w_.table[size_t(b)], t_now.values);
            clean.set(w_.table[size_t(b)], t_clean.values);
            for (size_t i = 0; i < mod2.size(); ++i)
                mod2[i] = f32_to_bf16(bf16r(w_.prompt_table[size_t(b)][i]) + t_prompt.values[i]);
            s.prompt_mod.buf().upload(mod2.data(), mod2.size() * 2);
            const Buf slot = w_.stream->acquire(b);
            trace_ = !debug_dump_dir().empty() && step == 0 && b < 2 ? "trace_b" + std::to_string(b) : "";
            block(b, slot, ada, clean, s.prompt_mod, kTaus[step], x, y);
            w_.stream->release(b);
            if (!debug_dump_dir().empty() && (b < 3 || b == kBlocks - 1)) {
                // every 97th token row of the block output, for comparison with a reference
                std::vector<uint16_t> all(size_t(N) * kD), some;
                x.download(all.data(), all.size() * 2);
                for (int64_t r = 0; r < N; r += 97) some.insert(some.end(), &all[size_t(r) * kD], &all[size_t(r + 1) * kD]);
                char name[64];
                std::snprintf(name, sizeof name, "refine_s%d_b%02d", step, b);
                write_safetensors(debug_dump_dir() + "/" + name + ".safetensors",
                                  {{name, "BF16", {int64_t(some.size() / kD), kD}, some.data(), some.size() * 2}});
            }
        }
        timing.blocks += now_s() - tb;
        // output layer: rows are (shift, scale); the clean prefix uses the timestep-0 embedding
        std::vector<uint16_t> fm(size_t(4) * kD);
        for (int i = 0; i < 2 * kD; ++i) {
            fm[size_t(i)] = f32_to_bf16(bf16r(w_.final_table[size_t(i)]) + t_now.embedded[size_t(i % kD)]);
            fm[size_t(2 * kD + i)] = f32_to_bf16(bf16r(w_.final_table[size_t(i)]) + t_clean.embedded[size_t(i % kD)]);
        }
        final_mod.buf().upload(fm.data(), fm.size() * 2);
        auto fr = [&](int row) { return final_mod.buf().view(size_t(row) * kD * 2, size_t(kD) * 2); };
        k_.call("ltx-final",
                {{"x", x.view(0, size_t(N) * kD * 2), {N, kD}}, {"scale", fr(1), vec}, {"shift", fr(0), vec},
                 {"clean_scale", fr(3), vec}, {"clean_shift", fr(2), vec},
                 {"weight", w_.shared->get("proj_out.weight"), {kC, kD}}, {"bias", w_.shared->get("proj_out.bias"), {kC}}},
                s.vout, "output", P ? "clean" : "plain");
        s.vout.buf().download(host.data(), host.size() * 2);
        if (!debug_dump_dir().empty()) {
            char name[64];
            std::snprintf(name, sizeof name, "refine_s%d_v", step);
            write_safetensors(debug_dump_dir() + "/" + name + ".safetensors", {{name, "BF16", {N, kC}, host.data(), host.size() * 2}});
        }
        for (size_t i = 0; i < z.size(); ++i) z[i] += bf16_to_f32(host[i]) * (next - sigma);
        std::copy(clean0.begin(), clean0.end(), z.begin());
        AXD_LOG("ltx refiner step %d/%d (sigma %.4f -> %.4f): %.2f s", step + 1, steps, sigma, next, now_s() - tb);
        if (progress) (*progress)(stage, step + 1, steps);
    }
    timing.steps = now_s() - t_steps;
    timing.step_count = steps;
    timing.wait = w_.stream->wait_seconds();
    timing.io = w_.stream->io_seconds();
    w_.stream->finish();
    s_.reset();

    std::vector<float> out(latent.size());
    for (int64_t p = 0; p < N; ++p)
        for (int c = 0; c < kC; ++c) out[size_t(c) * N + size_t(order[size_t(p)])] = z[size_t(p) * kC + c];
    return out;
}

}  // namespace axd
