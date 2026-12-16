#include "h3_video_dit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common.hpp"
#include "debug_io.hpp"
#include "safetensors.hpp"

namespace axd {
namespace {

constexpr int kAdalnSlots = 9;  // 3 timesteps x 3 token tags

void host_linear(const float *x, int rows, int k, const std::vector<float> &w, const std::vector<float> &b, int n,
                 uint16_t *out) {
    if (int(w.size()) != n * k || int(b.size()) != n) fail("video DiT host projection weight shape mismatch");
    parallel_for(size_t(n), [&](size_t n0, size_t n1) {
        for (size_t j = n0; j < n1; ++j) {
            const float *wj = w.data() + j * size_t(k);
            for (int r = 0; r < rows; ++r) {
                const float *xr = x + size_t(r) * k;
                float acc = 0.f;
#pragma omp simd reduction(+ : acc)
                for (int i = 0; i < k; ++i) acc += xr[i] * wj[i];
                out[size_t(r) * n + j] = f32_to_bf16(acc + b[j]);
            }
        }
    }, size_t(n) > 256 ? 0u : 1u);
}

std::vector<uint16_t> adaln_bf16(const std::vector<float> &t_emb, const std::vector<uint16_t> &w,
                                 const std::vector<uint16_t> &b, int rows, int slots) {
    if (int(w.size()) != rows * 8 || int(b.size()) != rows || t_emb.size() != 24)
        fail("video block AdaLN parameter shape mismatch");
    std::vector<uint16_t> out(size_t(kAdalnSlots) * rows);
    const int tag_rows = slots * 6;  // W row layout: tag, parameter, hidden
    for (int q = 0; q < 3; ++q)
        for (int tag = 0; tag < slots; ++tag)
            for (int p = 0; p < 6; ++p) {
                const size_t src_base = (size_t(tag) * 6 + p) * kDitHidden;
                const size_t dst_base = size_t(q * slots + tag) * kDitHidden;
                for (int i = 0; i < kDitHidden; ++i) {
                    const size_t r = src_base + i;
                    float acc = bf16_to_f32(b[r]);
                    for (int e = 0; e < 8; ++e) acc += t_emb[size_t(q) * 8 + e] * bf16_to_f32(w[r * 8 + e]);
                    out[dst_base + i] = f32_to_bf16(acc);
                }
            }
    (void)tag_rows;
    return out;
}

}  // namespace

struct VideoDit::Shape {
    int padded = 0;
    DeviceBuffer x[2], attention_output, residual, ffn, mlp_ws, k_ws, v_ws, attn_ws, q_ws;
    DeviceBuffer video, audio, video_velocity, audio_velocity;
    DeviceBuffer combined, inverse, rope, positions, bounds;
    DeviceBuffer adaln_input, adaln_params, final_shift, final_scale, final_ws;
};

// Buffers of the FP8 stream blocks. One K/V workspace and one set of 512-row scratch buffers serve every chunk;
// only the per-chunk Q buffers scale with the sequence.
struct VideoDit::StreamWs {
    std::unique_ptr<DeviceBuffer> unit;  // FP32 1.0 for the exact-length MLP's LoRA scale inputs
    int kv = 0, chunks = 0;
    DeviceBuffer k_ws, v_ws, q_chunks, attn_ws, residual, ffn, attn_out;
    DeviceBuffer positions, ctrl_i32, ctrl_u32, offsets;
};

namespace {
constexpr int kStreamTile = 512;                                        // rows per stream launch
constexpr size_t kStreamQ = size_t(4) * kStreamTile * 14 * kHeadDim * 2;  // one chunk's Q (and attention scratch)
}  // namespace

struct VideoDit::Refiner {
    int rows = 0;
    DeviceBuffer x[2], attention_output, residual, ffn, mlp, k_ws, v_ws, attn_ws, q_ws, normalized, bounds;
};

Model &VideoDit::Kernel::get() {
    if (!model) {
        model = std::make_unique<Model>(path);
        if (!what.empty()) AXD_LOG("%s", what.c_str());
    }
    return *model;
}

VideoDit::VideoDit(const ModelDir &dir, const VideoDitWeights &w) : dir_(dir), w_(w) {
    auto add_entries = [&](const std::string &purpose, std::vector<Kernel> &out, bool with_granule) {
        for (auto &e : dir.entries(purpose)) {
            Kernel k;
            k.path = dir.file("axmodels/" + e.file);
            k.what = purpose + ": " + e.shape;
            k.padded = ModelDir::shape_int(e.shape, "padded ", 0);
            k.rows = ModelDir::shape_int(e.shape, "", 0);
            if (with_granule) {
                k.granule = ModelDir::shape_int(e.shape, "granule ", 0);
                if (k.granule <= 0) fail(purpose + " manifest entry has no granule: " + e.shape);
            }
            out.push_back(std::move(k));
        }
    };
    add_entries("dit-block", blocks_, true);
    add_entries("dit-block-lora", lora_blocks_, true);
    add_entries("dit-final", finals_, false);
    add_entries("dit-refiner", refiners_, false);
    add_entries("dit-refiner-norm", refiner_norms_, false);
    auto add_stream = [&](const std::string &purpose, std::vector<Kernel> &out) {
        for (auto &e : dir.entries(purpose)) {
            Kernel k;
            k.path = dir.file("axmodels/" + e.file);
            k.what = purpose + ": " + e.shape;
            k.kv = ModelDir::shape_int(e.shape, "kv ", 0);
            k.lora = e.shape.find("lora") != std::string::npos;
            k.used = ModelDir::shape_int(e.shape, "used ", 0);
            out.push_back(std::move(k));
        }
    };
    add_stream("dit-stream-qkv", stream_qkv_);
    add_stream("dit-stream-attention", stream_attn_);
    add_stream("dit-stream-mlp", stream_mlp_);
    add_stream("dit-stream-final", stream_final_);
    add_stream("dit-stream-attention-exact", stream_attn_exact_);
    add_stream("dit-stream-mlp-exact", stream_mlp_exact_);
    if (w_.fp8) {
        if (stream_qkv_.empty() || stream_attn_.empty() || stream_mlp_.empty() || stream_final_.empty())
            fail("video model directory has FP8 stream weights but no dit-stream-* kernels");
    } else {
        if (blocks_.empty()) fail("video model directory has no dit-block kernels");
        if (finals_.empty()) fail("video model directory has no dit-final kernels");
    }
    if (refiners_.empty() || refiner_norms_.empty()) fail("video model directory has no token refiner kernels");
    auto by_padded = [](const Kernel &a, const Kernel &b) {
        return a.padded != b.padded ? a.padded < b.padded
                                    : (a.granule != b.granule ? a.granule > b.granule : a.path < b.path);
    };
    std::sort(blocks_.begin(), blocks_.end(), by_padded);
    std::sort(lora_blocks_.begin(), lora_blocks_.end(), by_padded);
    std::sort(finals_.begin(), finals_.end(), [](const Kernel &a, const Kernel &b) { return a.padded < b.padded; });
    std::sort(refiners_.begin(), refiners_.end(), [](const Kernel &a, const Kernel &b) { return a.rows < b.rows; });
    std::sort(refiner_norms_.begin(), refiner_norms_.end(),
              [](const Kernel &a, const Kernel &b) { return a.rows < b.rows; });
}

VideoDit::~VideoDit() = default;

int VideoDit::stream_kv(bool lora, int need) const {
    int best = 0;
    for (auto &q : stream_qkv_) {
        if (q.lora != lora) continue;
        bool attn = false;
        for (auto &a : stream_attn_) attn = attn || (a.lora == lora && a.kv == q.kv);
        if (!attn) continue;
        if (!need) best = std::max(best, q.kv);
        else if (q.kv >= need && (!best || q.kv < best)) best = q.kv;
    }
    return best;
}

VideoDit::Kernel &VideoDit::stream_kernel(std::vector<Kernel> &set, const char *what, bool lora, int kv) {
    for (auto &k : set)
        if (k.lora == lora && (kv == 0 || k.kv == kv)) return k;
    fail(std::string("no ") + (lora ? "LoRA " : "") + "video DiT stream " + what + " kernel" +
         (kv ? " with " + std::to_string(kv) + " K/V rows" : std::string()));
}

VideoDit::StreamWs &VideoDit::stream_workspace(int kv, int chunks) {
    if (stream_ws_ && stream_ws_->kv == kv && stream_ws_->chunks >= chunks) return *stream_ws_;
    stream_ws_.reset();
    auto ws = std::make_unique<StreamWs>();
    ws->kv = kv;
    ws->chunks = chunks;
    const size_t row = size_t(kDitHidden) * 2;
    const size_t kvb = size_t(4) * 14 * kv * kHeadDim * 2;
    ws->k_ws = DeviceBuffer(kvb, "video-stream-k");
    ws->v_ws = DeviceBuffer(kvb, "video-stream-v");
    ws->q_chunks = DeviceBuffer(size_t(chunks) * kStreamQ, "video-stream-q");
    ws->attn_ws = DeviceBuffer(kStreamQ, "video-stream-attn-ws");
    ws->residual = DeviceBuffer(size_t(kStreamTile) * row, "video-stream-residual");
    ws->ffn = DeviceBuffer(size_t(kStreamTile) * kDitFfn * 2, "video-stream-ffn");
    ws->attn_out = DeviceBuffer(size_t(kStreamTile) * row, "video-stream-attn-out");
    ws->positions = DeviceBuffer(size_t(kStreamTile) * 8 * 4, "video-stream-positions");
    ws->ctrl_i32 = DeviceBuffer(3 * 4, "video-stream-ctrl-i32");
    ws->ctrl_u32 = DeviceBuffer(2 * 4, "video-stream-ctrl-u32");
    ws->offsets = DeviceBuffer(size_t(chunks) * 4, "video-stream-offsets");
    // every chunk uses the same local positions 0..511 on all lanes
    std::vector<int32_t> ids(size_t(kStreamTile) * 8);
    for (int i = 0; i < kStreamTile; ++i)
        for (int j = 0; j < 8; ++j) ids[size_t(i) * 8 + j] = i;
    ws->positions.buf().upload(ids.data(), ids.size() * 4);
    std::vector<uint32_t> off(static_cast<size_t>(chunks));
    for (int c = 0; c < chunks; ++c) off[size_t(c)] = uint32_t(c) * kStreamTile;
    ws->offsets.buf().upload(off.data(), off.size() * 4);
    stream_ws_ = std::move(ws);
    return *stream_ws_;
}

int VideoDit::pick_padded(int used, bool lora) const {
    if (w_.fp8) {  // the stream kernels take any length: the buffers are just rounded up to whole chunks
        const int padded = (used + kStreamTile - 1) / kStreamTile * kStreamTile;
        return padded <= stream_kv(lora) ? padded : 0;
    }
    const auto &kernels = lora ? lora_blocks_ : blocks_;
    std::vector<vhost::VideoTier> tiers;
    tiers.reserve(kernels.size());
    for (auto &k : kernels) tiers.push_back({k.padded, k.granule});
    return vhost::select_video_tier(used, tiers);
}

int VideoDit::max_text_rows(const vhost::Geometry &g, int cond_frames, bool lora) const {
    const int target = cond_frames * g.frame_rows + g.audio_rows + g.video_rows;
    if (w_.fp8) return std::max(0, stream_kv(lora) - target);
    int best = 0;
    for (auto &k : (lora ? lora_blocks_ : blocks_)) best = std::max(best, k.padded - target);
    return best;
}

int VideoDit::max_text_rows(const vhost::Geometry &g, const std::vector<std::array<int, 2>> &reference_latent_hw,
                            bool lora) const {
    int reference_rows = 0;
    for (auto hw : reference_latent_hw) reference_rows += (hw[0] / 2) * (hw[1] / 2);
    const int target = reference_rows + g.audio_rows + g.video_rows;
    if (w_.fp8) return std::max(0, stream_kv(lora) - target);
    int best = 0;
    for (auto &k : (lora ? lora_blocks_ : blocks_)) best = std::max(best, k.padded - target);
    return best;
}

VideoDit::Kernel &VideoDit::block_kernel(int padded, int used, bool lora) {
    // a runtime-sequence kernel is only valid for padded - granule < used <= padded
    for (auto &k : (lora ? lora_blocks_ : blocks_))
        if (k.padded == padded && k.padded - k.granule < used && used <= k.padded) return k;
    fail("no " + std::string(lora ? "LoRA " : "") + "video DiT block kernel for " + std::to_string(used) +
         " rows padded to " + std::to_string(padded));
}

VideoDit::Kernel &VideoDit::final_kernel(int padded) {
    for (auto &k : finals_)
        if (k.padded == padded) return k;
    fail("no video DiT final kernel for padded " + std::to_string(padded));
}

VideoDit::Kernel &VideoDit::refiner_kernel(int rows, bool norm) {
    for (auto &k : (norm ? refiner_norms_ : refiners_))
        if (k.rows == rows) return k;
    fail(std::string("no token refiner ") + (norm ? "RMSNorm" : "kernel") + " with " + std::to_string(rows) + " rows");
}

VideoDit::Shape &VideoDit::shape(int padded) {
    for (auto it = shapes_.begin(); it != shapes_.end();) it = it->first == padded ? std::next(it) : shapes_.erase(it);
    auto &slot = shapes_[padded];
    if (slot) return *slot;
    auto s = std::make_unique<Shape>();
    s->padded = padded;
    const size_t row = size_t(kDitHidden) * 2;
    const size_t kv = size_t(4) * 14 * padded * kHeadDim * 2;
    s->x[0] = DeviceBuffer(size_t(padded) * row, "video-x0");
    s->x[1] = DeviceBuffer(size_t(padded) * row, "video-x1");
    if (!w_.fp8) {  // the FP8 stream blocks have their own, sequence-independent workspaces
        s->attention_output = DeviceBuffer(size_t(padded) * row, "video-attn-out");
        s->residual = DeviceBuffer(size_t(padded) * row, "video-residual");
        s->ffn = DeviceBuffer(size_t(padded) * kDitFfn * 2, "video-ffn");
        s->mlp_ws = DeviceBuffer(size_t(padded) * row, "video-mlp");
        s->k_ws = DeviceBuffer(kv, "video-k");
        s->v_ws = DeviceBuffer(kv, "video-v");
        s->attn_ws = DeviceBuffer(kv, "video-attn-ws");
        s->q_ws = DeviceBuffer(kv, "video-q");
    }
    s->video = DeviceBuffer(size_t(padded) * kPatchDim * 2, "video-v-out");
    s->audio = DeviceBuffer(size_t(padded) * vhost::kAudioPatchDim * 2, "video-a-out");
    s->video_velocity = DeviceBuffer(size_t(padded) * kPatchDim * 2, "video-v-vel");
    s->audio_velocity = DeviceBuffer(size_t(padded) * vhost::kAudioPatchDim * 2, "video-a-vel");
    s->combined = DeviceBuffer(size_t(padded) * 4, "video-combined");
    s->inverse = DeviceBuffer(size_t(padded) * 4, "video-inverse");
    s->rope = DeviceBuffer(size_t(padded) * 96 * 2, "video-rope");
    s->positions = DeviceBuffer(size_t(padded) * 8 * 4, "video-positions");
    s->bounds = DeviceBuffer(3 * 4, "video-bounds");
    s->adaln_input = DeviceBuffer(size_t(3) * 8 * 2, "video-adaln-in");
    s->adaln_params = DeviceBuffer(size_t(6) * kAdalnSlots * kDitHidden * 2, "video-adaln-params");
    s->final_shift = DeviceBuffer(size_t(3) * kDitHidden * 2, "video-final-shift");
    s->final_scale = DeviceBuffer(size_t(3) * kDitHidden * 2, "video-final-scale");
    s->final_ws = DeviceBuffer(size_t(3) * 2 * kDitHidden * 2, "video-final-ws");
    std::vector<int32_t> ids(size_t(padded) * 8);
    for (int i = 0; i < padded; ++i)
        for (int j = 0; j < 8; ++j) ids[size_t(i) * 8 + j] = i;
    s->positions.buf().upload(ids.data(), ids.size() * 4);
    slot = std::move(s);
    return *slot;
}

VideoDit::Refiner &VideoDit::refiner_workspace(int rows) {
    for (auto it = refiners_ws_.begin(); it != refiners_ws_.end();)
        it = it->first == rows ? std::next(it) : refiners_ws_.erase(it);
    auto &slot = refiners_ws_[rows];
    if (slot) return *slot;
    auto r = std::make_unique<Refiner>();
    r->rows = rows;
    const size_t row = size_t(kDitHidden) * 2;
    const size_t kv = size_t(4) * 14 * rows * kHeadDim * 2;
    r->x[0] = DeviceBuffer(size_t(rows) * row, "video-ref-x0");
    r->x[1] = DeviceBuffer(size_t(rows) * row, "video-ref-x1");
    r->attention_output = DeviceBuffer(size_t(rows) * row, "video-ref-attn");
    r->residual = DeviceBuffer(size_t(rows) * row, "video-ref-residual");
    r->ffn = DeviceBuffer(size_t(rows) * kDitFfn * 2, "video-ref-ffn");
    r->mlp = DeviceBuffer(size_t(rows) * row, "video-ref-mlp");
    r->k_ws = DeviceBuffer(kv, "video-ref-k");
    r->v_ws = DeviceBuffer(kv, "video-ref-v");
    r->attn_ws = DeviceBuffer(kv, "video-ref-attn-ws");
    r->q_ws = DeviceBuffer(kv, "video-ref-q");
    r->normalized = DeviceBuffer(size_t(rows) * row, "video-ref-normalized");
    r->bounds = DeviceBuffer(12, "video-ref-bounds");
    slot = std::move(r);
    return *slot;
}

void VideoDit::refine_text(const std::vector<uint16_t> &text_hidden, int text_rows, std::vector<uint16_t> &out) {
    if (text_rows <= 0 || int(text_hidden.size()) != text_rows * kDitTextDim) fail("video text hidden shape mismatch");
    int rows = 0;
    for (auto &k : refiners_)
        if (k.rows >= text_rows) { rows = k.rows; break; }
    if (!rows) fail("no token refiner tier accepts " + std::to_string(text_rows) + " text rows");
    bool have_norm = false;
    for (auto &k : refiner_norms_) have_norm = have_norm || k.rows == rows;
    if (!have_norm) fail("no token refiner RMSNorm kernel for " + std::to_string(rows) + " rows");

    std::vector<uint16_t> proj(size_t(text_rows) * kDitHidden);
    // 5120 -> 5376 is small enough to do on the host and removes a dependency
    // on the image bundle's optional context-projection AXModel.
    std::vector<float> x(text_hidden.size());
    for (size_t i = 0; i < x.size(); ++i) x[i] = bf16_to_f32(text_hidden[i]);
    host_linear(x.data(), text_rows, kDitTextDim, w_.condition_w, w_.condition_b, kDitHidden, proj.data());

    auto &r = refiner_workspace(rows);
    r.x[0].buf().fill_zero();
    r.x[0].buf().upload(proj.data(), proj.size() * 2);
    int32_t bounds[3] = {0, text_rows, rows};
    r.bounds.buf().upload(bounds, sizeof(bounds));
    Buf cur = r.x[0], tgt = r.x[1];
    for (int layer = 0; layer < 2; ++layer) {
        const std::string p = "tr." + std::to_string(layer) + ".";
        Bindings in = {{"x", cur},
                       {"norm1_weight", w_.shared->get(p + "norm1.weight")},
                       {"norm2_weight", w_.shared->get(p + "norm2.weight")},
                       {"qkv_weight", w_.shared->get(p + "attn.qkv_proj")},
                       {"q_norm_weight", w_.shared->get(p + "attn.q_norm.weight")},
                       {"k_norm_weight", w_.shared->get(p + "attn.k_norm.weight")},
                       {"out_weight", w_.shared->get(p + "attn.out_proj")},
                       {"fc1_weight", w_.shared->get(p + "mlp.fc1")},
                       {"fc2_weight", w_.shared->get(p + "mlp.fc2")},
                       {"k_workspace", r.k_ws},
                       {"v_workspace", r.v_ws},
                       {"attention_workspace", r.attn_ws},
                       {"mlp_workspace", r.mlp},
                       {"q_workspace", r.q_ws},
                       {"sequence_bounds", r.bounds}};
        refiner_kernel(rows, false).get().run(in, {{"output", tgt},
                                                   {"attention_output", r.attention_output},
                                                   {"ffn_workspace", r.ffn},
                                                   {"residual_workspace", r.residual}});
        std::swap(cur, tgt);
    }
    refiner_kernel(rows, true).get().run(
        {{"x", cur}, {"weight", w_.shared->get("tr.final_norm")}}, {{"output", r.normalized}});
    out.resize(size_t(text_rows) * kDitHidden);
    r.normalized.buf().download(out.data(), out.size() * 2);
}

namespace {

void write_step_dump(int step, const vhost::Layout &layout, int padded, const VideoDitStepDebug &d,
                     const std::vector<float> &video_state, const std::vector<float> &audio_state,
                     float sigma_video, float sigma_audio) {
    if (debug_dump_dir().empty() || d.x.empty()) return;
    const auto si = vhost::step_indices(layout, padded, sigma_video, sigma_audio);
    const int slot_video = si.inverse[size_t(layout.text_len + layout.cond_rows + layout.g.audio_rows)];
    const int slot_cond = layout.cond_rows ? si.inverse[size_t(layout.text_len)] : slot_video;
    const int slot_audio = si.inverse[size_t(layout.text_len + layout.cond_rows)];
    int32_t slots[3] = {slot_video, slot_cond, slot_audio};
    float timesteps[3] = {1.0f - sigma_video, std::max(1.0f - sigma_video, 0.999f), 1.0f - sigma_audio};
    int32_t cu_seqlens[3] = {0, layout.used, padded};
    const size_t h = size_t(kDitHidden) * 2, p9 = size_t(kAdalnSlots) * kDitHidden * 2;
    std::vector<DumpTensor> batch = {
        {"adaln_input", "BF16", {3, 8}, d.adaln.data(), d.adaln.size() * 2},
        {"x", "BF16", {padded, kDitHidden}, d.x.data(), d.x.size() * 2},
        {"token_tags", "I8", {padded}, d.token_tags.data(), d.token_tags.size()},
        {"combined_indices", "U32", {padded}, d.combined.data(), d.combined.size() * 4},
        {"inverse_indices", "I32", {padded}, d.inverse.data(), d.inverse.size() * 4},
        {"sequence_bounds", "I32", {3}, cu_seqlens, sizeof(cu_seqlens)},
        {"slots", "I32", {3}, slots, sizeof(slots)},
        {"step_slots_video_cond_audio", "I32", {3}, slots, sizeof(slots)},
        {"timesteps_video_cond_audio", "F32", {3}, timesteps, sizeof(timesteps)},
        {"unique_timesteps", "F32", {3}, si.timesteps, sizeof(si.timesteps)},
        {"final_video_output", "BF16", {padded, kPatchDim}, d.final_video.data(), d.final_video.size() * 2},
        {"final_audio_output", "BF16", {padded, vhost::kAudioPatchDim}, d.final_audio.data(),
         d.final_audio.size() * 2},
        {"video_state_after_euler", "F32", {layout.g.video_rows, kPatchDim}, video_state.data(),
         video_state.size() * 4},
        {"audio_state_after_euler", "F32", {layout.g.audio_rows, vhost::kAudioPatchDim}, audio_state.data(),
         audio_state.size() * 4},
    };
    if (!d.block0.empty())
        batch.push_back({"block0_output", "BF16", {padded, kDitHidden}, d.block0.data(), d.block0.size() * 2});
    if (!d.block49.empty())
        batch.push_back({"block49_output", "BF16", {padded, kDitHidden}, d.block49.data(), d.block49.size() * 2});
    static const char *param_names[6] = {"shift_msa", "scale_msa", "gate_msa", "shift_mlp", "scale_mlp", "gate_mlp"};
    if (d.block0_params.size() == 6 * p9 / 2) {
        for (int p = 0; p < 6; ++p) {
            std::string name = std::string(param_names[p]) + "_input";
            batch.push_back({name, "BF16", {kAdalnSlots, kDitHidden},
                             reinterpret_cast<const uint8_t *>(d.block0_params.data()) + size_t(p) * p9, p9});
        }
    }
    if (d.final_adaln.size() == size_t(6) * kDitHidden) {
        const size_t fsz = size_t(3) * kDitHidden * 2;
        batch.push_back({"shift_input", "BF16", {3, kDitHidden}, d.final_adaln.data(), fsz});
        batch.push_back({"scale_input", "BF16", {3, kDitHidden},
                         reinterpret_cast<const uint8_t *>(d.final_adaln.data()) + fsz, fsz});
    }
    char step_name[32];
    std::snprintf(step_name, sizeof(step_name), "step_%02d.safetensors", step);
    write_safetensors(debug_dump_dir() + "/" + step_name, batch);
    (void)h;
}

}  // namespace

VideoDitResult VideoDit::run(const std::vector<uint16_t> &text_hidden, int text_rows, const vhost::Geometry &g,
                             int cond_frames, const std::vector<std::array<int, 2>> &reference_latent_hw,
                             const std::vector<int32_t> &text_tags,
                             const std::vector<float> &cond_rows, std::vector<float> &video_rows,
                             std::vector<float> &audio_rows, int steps, bool lora, Timing &timing,
                             Progress *progress, const char *stage,
                             const std::vector<uint16_t> *refined_override,
                             const std::vector<int> *keyframe_indices) {
    if (steps != 4 && steps != 8) fail("video DiT accepts 4 or 8 steps");
    auto layout = reference_latent_hw.empty()
                      ? vhost::packed_layout(g, text_rows, cond_frames, text_tags.empty() ? nullptr : &text_tags,
                                             keyframe_indices)
                      : vhost::packed_layout(g, text_rows, reference_latent_hw,
                                             text_tags.empty() ? nullptr : &text_tags);
    const int padded = pick_padded(layout.used, lora);
    AXD_LOG("video sequence: %d rows (text %d, video %d, audio %d), buffers %d", layout.used, layout.text_len,
            layout.g.video_rows, layout.g.audio_rows, padded);
    if (!padded) fail("no video DiT runtime tier accepts used=" + std::to_string(layout.used));
    if (int(video_rows.size()) != g.video_rows * kPatchDim) fail("video noise row count mismatch");
    if (int(audio_rows.size()) != g.audio_rows * vhost::kAudioPatchDim) fail("audio noise row count mismatch");
    if (layout.cond_rows && int(cond_rows.size()) != layout.cond_rows * kPatchDim) fail("condition row count mismatch");
    const auto sv = vhost::time_shift_sigmas(steps, 12.0f);
    const auto sa = vhost::time_shift_sigmas(steps, 3.0f);
    if (int(sv.size()) != steps + 1 || int(sa.size()) != steps + 1) fail("sigma schedule mismatch");

    double t0 = now_s();
    std::vector<uint16_t> refined;
    if (refined_override) {
        refined = *refined_override;
        if (int(refined.size()) != text_rows * kDitHidden) fail("precomputed refined text row count mismatch");
    } else {
        refine_text(text_hidden, text_rows, refined);
    }
    auto &s = shape(padded);
    auto pos = vhost::packed_positions(layout);
    auto rope = vhost::rope_cache(pos, padded, w_.rope_inv_freq);
    s.rope.buf().upload(rope.data(), rope.size() * 2);
    int32_t bounds[3] = {0, layout.used, padded};
    s.bounds.buf().upload(bounds, sizeof(bounds));
    timing.prepare = now_s() - t0;

    if (!debug_dump_dir().empty()) {
        write_safetensors(debug_dump_dir() + "/refined_text_rows.safetensors",
                          {{"refined_text_rows", "BF16", {text_rows, kDitHidden}, refined.data(),
                            refined.size() * 2}});
        int32_t packed_layout[6] = {layout.text_len, layout.cond_rows, layout.g.audio_rows,
                                    layout.g.video_rows, layout.used, padded};
        int64_t padded64 = padded, used64 = layout.used;
        auto pos3 = vhost::packed_positions(layout);
        std::vector<double> pos_padded(size_t(padded) * 3, 0.0);
        std::memcpy(pos_padded.data(), pos3.data(), pos3.size() * sizeof(*pos3.data()));
        auto position_ids = vhost::duplicated_position_ids(padded);
        std::vector<DumpTensor> schedule = {
            {"layout", "I32", {6}, packed_layout, sizeof(packed_layout)},
            {"padded", "I64", {}, &padded64, sizeof(padded64)},
            {"used", "I64", {}, &used64, sizeof(used64)},
            {"position_ids", "I32", {padded, 8}, position_ids.data(), position_ids.size() * 4},
            {"position_grid_fp64", "F64", {padded, 3}, pos_padded.data(), pos_padded.size() * 8},
            {"rope_cache", "BF16", {padded, 96}, rope.data(), rope.size() * 2},
        };
        std::vector<int32_t> reference_blocks;
        if (!layout.cond_blocks.empty()) {
            for (auto &b : layout.cond_blocks) {
                reference_blocks.push_back(b.latent_h);
                reference_blocks.push_back(b.latent_w);
                reference_blocks.push_back(b.rows);
            }
            schedule.push_back({"reference_blocks", "I32", {int64_t(layout.cond_blocks.size()), 3},
                                reference_blocks.data(), reference_blocks.size() * sizeof(int32_t)});
        }
        write_safetensors(debug_dump_dir() + "/schedule.safetensors", schedule);
    }

    VideoDitResult result;
    result.used = layout.used;
    result.padded = padded;
    // low memory: read ahead through all the steps, so block 0 of the next step loads during the host work
    // between two steps
    struct StreamPass {
        LayerStreamer *s;
        ~StreamPass() {
            if (s) s->finish();
        }
    } stream_pass{w_.stream.get()};
    if (w_.stream) w_.stream->start(steps);
    for (int i = 0; i < steps; ++i) {
        if (progress && progress->cancel) throw Cancelled();
        double begin = now_s();
        std::vector<float> vv, av;
        VideoDitStepDebug dbg;
        run_step(i, layout, padded, refined, video_rows, audio_rows, cond_rows, sv[i], sa[i], lora, timing, vv, av,
                 debug_dump_dir().empty() ? nullptr : &dbg);
        auto next_v = vhost::euler_update(video_rows, vv, sv[i], sv[i + 1]);
        auto next_a = vhost::euler_update(audio_rows, av, sa[i], sa[i + 1]);
        video_rows.swap(next_v);
        audio_rows.swap(next_a);
        if (!debug_dump_dir().empty())
            write_step_dump(i, layout, padded, dbg, video_rows, audio_rows, sv[i], sa[i]);
        timing.step_seconds.push_back(now_s() - begin);
        AXD_LOG("video step %d/%d: %.2f s", i + 1, steps, timing.step_seconds.back());
        if (progress) (*progress)(stage, i + 1, steps);
    }
    timing.steps = now_s() - t0 - timing.prepare;
    result.video_rows = std::move(video_rows);
    result.audio_rows = std::move(audio_rows);
    return result;
}

std::vector<uint16_t> VideoDit::refine_text_rows(const std::vector<uint16_t> &text_hidden, int text_rows) {
    std::vector<uint16_t> out;
    refine_text(text_hidden, text_rows, out);
    return out;
}

void VideoDit::run_step(int step, const vhost::Layout &layout, int padded, const std::vector<uint16_t> &refined,
                        const std::vector<float> &video_rows, const std::vector<float> &audio_rows,
                        const std::vector<float> &cond_rows, float sigma_video, float sigma_audio, bool lora,
                        Timing &timing,
                        std::vector<float> &video_velocity, std::vector<float> &audio_velocity,
                        VideoDitStepDebug *debug) {
    const double t_step = now_s();
    auto &s = shape(padded);
    const auto si = vhost::step_indices(layout, padded, sigma_video, sigma_audio);
    s.combined.buf().upload(si.combined.data(), si.combined.size() * 4);
    s.inverse.buf().upload(si.inverse.data(), si.inverse.size() * 4);

    const auto t_emb = vhost::lerp_timestep_table(w_.t_table, si.timesteps, 3);
    const auto adaln_in = to_bf16(t_emb);
    s.adaln_input.buf().upload(adaln_in.data(), adaln_in.size() * 2);

    // Build the packed BF16 row tensor on the host.  Text rows are copied
    // verbatim from the token refiner; media and condition rows use the same
    // host projections documented in DESIGN.md section 7.1.
    const size_t row = size_t(kDitHidden) * 2;
    std::vector<uint16_t> packed(size_t(padded) * kDitHidden, 0);
    if (int(refined.size()) != layout.text_len * kDitHidden) fail("refined text row count mismatch");
    std::copy(refined.begin(), refined.end(), packed.begin());
    int cursor = layout.text_len;
    if (layout.cond_rows) {
        if (int(cond_rows.size()) != layout.cond_rows * kPatchDim) fail("keyframe projection row count mismatch");
        auto p = vhost::linear_bf16(cond_rows, kPatchDim, w_.video_w, w_.video_b, kDitHidden);
        std::copy(p.begin(), p.end(), packed.begin() + size_t(cursor) * kDitHidden);
    }
    cursor += layout.cond_rows;
    {
        if (int(audio_rows.size()) != layout.g.audio_rows * vhost::kAudioPatchDim)
            fail("audio projection row count mismatch");
        auto p = vhost::linear_bf16(audio_rows, vhost::kAudioPatchDim, w_.audio_w, w_.audio_b, kDitHidden);
        std::copy(p.begin(), p.end(), packed.begin() + size_t(cursor) * kDitHidden);
    }
    cursor += layout.g.audio_rows;
    {
        if (int(video_rows.size()) != layout.g.video_rows * kPatchDim) fail("video projection row count mismatch");
        auto p = vhost::linear_bf16(video_rows, kPatchDim, w_.video_w, w_.video_b, kDitHidden);
        std::copy(p.begin(), p.end(), packed.begin() + size_t(cursor) * kDitHidden);
    }
    const std::string load = debug_load_path("packed_hidden");
    if (!load.empty()) {
        SafeTensors st(load);
        auto names = st.names();
        if (names.empty()) fail("packed-hidden injection file is empty");
        auto it = std::find(names.begin(), names.end(), "x");
        if (it == names.end()) it = std::find(names.begin(), names.end(), "x_before_block0");
        auto &t = st.get(it == names.end() ? names.front() : *it);
        if (t.nbytes != packed.size() * 2 || t.dtype != "BF16")
            fail("AXD_LOAD_packed_hidden must contain BF16 [padded,5376]");
        if (debug) {
            debug->x.resize(size_t(t.nbytes) / 2);
            std::memcpy(debug->x.data(), t.data, t.nbytes);
        }
        int32_t bounds[3] = {0, layout.used, padded};
        s.bounds.buf().upload(bounds, sizeof(bounds));
        s.x[0].buf().upload(t.data, t.nbytes);
    } else {
        int32_t bounds[3] = {0, layout.used, padded};
        s.bounds.buf().upload(bounds, sizeof(bounds));
        s.x[0].buf().upload(packed.data(), packed.size() * 2);
    }
    if (debug) {
        debug->adaln = adaln_in;
        if (debug->x.empty()) debug->x = packed;
        debug->combined = si.combined;
        debug->inverse = si.inverse;
        debug->token_tags.assign(padded, 0);
        for (int i = 0; i < layout.text_len; ++i)
            debug->token_tags[i] = uint8_t(layout.text_tags.empty() ? 1 : layout.text_tags[i]);
        for (int i = layout.text_len; i < layout.text_len + layout.cond_rows; ++i) debug->token_tags[i] = 0;
        for (int i = layout.text_len + layout.cond_rows;
             i < layout.text_len + layout.cond_rows + layout.g.audio_rows; ++i)
            debug->token_tags[i] = 2;
        for (int i = layout.text_len + layout.cond_rows + layout.g.audio_rows; i < layout.used; ++i)
            debug->token_tags[i] = 0;
        for (int i = layout.used; i < padded; ++i) debug->token_tags[i] = uint8_t(-1);
    }

    const double t_blocks = now_s();
    AXD_LOG("video step %d host prepare: %.2f s", step + 1, t_blocks - t_step);
    Buf cur = s.x[0], next = s.x[1];
    if (w_.fp8) cur = run_blocks_stream(s, layout, padded, t_emb, lora, debug);
    for (int layer = 0; layer < (w_.fp8 ? 0 : kDitLayers); ++layer) {
        const std::string p = "b" + std::to_string(layer) + ".";
        // resident: the block's tensors live in the bank; low memory: in the slot the streamer hands out
        const Buf slot = w_.stream ? w_.stream->acquire(layer) : Buf();
        struct BlockTensors {
            const VideoDitWeights &w;
            const Buf &slot;
            const std::string &prefix;
            int layer;
            Buf get(const std::string &name) const {
                if (!w.stream) return w.blocks->get(name);
                const auto &index = w.block_index[size_t(layer)];
                auto it = index.find(name.substr(prefix.size()));
                if (it == index.end()) fail("tensor '" + name + "' not found in the streamed block");
                return slot.view(it->second.offset, it->second.size);
            }
        } bank{w_, slot, p, layer};
        std::vector<uint16_t> ad = vhost::block_adaln(w_.adaln_w[layer], w_.adaln_b[layer], t_emb, 1, 3);
        // vhost::block_adaln is [3 timesteps, 18*H], row order tag*6+param.
        std::vector<uint16_t> params(size_t(6) * kAdalnSlots * kDitHidden, 0);
        for (int q = 0; q < 3; ++q)
            for (int tag = 0; tag < 3; ++tag)
                for (int pp = 0; pp < 6; ++pp)
                    std::memcpy(&params[((size_t(pp) * kAdalnSlots + q * 3 + tag) * kDitHidden)],
                                &ad[(size_t(q) * 18 + tag * 6 + pp) * kDitHidden], size_t(kDitHidden) * 2);
        s.adaln_params.buf().upload(params.data(), params.size() * 2);
        if (debug && layer == 0) debug->block0_params = params;

        Bindings in = {{"x", cur},
                       {"adaln_input", s.adaln_input},
                       {"combined_indices", s.combined},
                       {"norm1_weight", bank.get(p + "norm1")},
                       {"norm2_weight", bank.get(p + "norm2")},
                       {"shift_msa_input", s.adaln_params.buf().view(0 * kAdalnSlots * kDitHidden * 2,
                                                                     kAdalnSlots * kDitHidden * 2)},
                       {"scale_msa_input", s.adaln_params.buf().view(1 * kAdalnSlots * kDitHidden * 2,
                                                                     kAdalnSlots * kDitHidden * 2)},
                       {"gate_msa_input", s.adaln_params.buf().view(2 * kAdalnSlots * kDitHidden * 2,
                                                                    kAdalnSlots * kDitHidden * 2)},
                       {"shift_mlp_input", s.adaln_params.buf().view(3 * kAdalnSlots * kDitHidden * 2,
                                                                     kAdalnSlots * kDitHidden * 2)},
                       {"scale_mlp_input", s.adaln_params.buf().view(4 * kAdalnSlots * kDitHidden * 2,
                                                                     kAdalnSlots * kDitHidden * 2)},
                       {"gate_mlp_input", s.adaln_params.buf().view(5 * kAdalnSlots * kDitHidden * 2,
                                                                    kAdalnSlots * kDitHidden * 2)},
                       {"qkv_weight", bank.get(p + "qkv.payload")},
                       {"qkv_scale", bank.get(p + "qkv.scale")},
                       {"qkv_scale2", bank.get(p + "qkv.scale2")},
                       {"q_norm_weight", bank.get(p + "q_norm")},
                       {"k_norm_weight", bank.get(p + "k_norm")},
                       {"rope_cache", s.rope},
                       {"position_ids", s.positions},
                       {"out_weight", bank.get(p + "out.payload")},
                       {"out_scale", bank.get(p + "out.scale")},
                       {"out_scale2", bank.get(p + "out.scale2")},
                       {"fc1_weight", bank.get(p + "fc1.payload")},
                       {"fc2_weight", bank.get(p + "fc2.payload")},
                       {"fc1_scale", bank.get(p + "fc1.scale")},
                       {"fc1_scale2", bank.get(p + "fc1.scale2")},
                       {"fc2_scale", bank.get(p + "fc2.scale")},
                       {"fc2_scale2", bank.get(p + "fc2.scale2")},
                       {"adaln_workspace", s.adaln_params},
                       {"mlp_workspace", s.mlp_ws},
                       {"k_workspace", s.k_ws},
                       {"v_workspace", s.v_ws},
                       {"attention_workspace", s.attn_ws},
                       {"q_workspace", s.q_ws},
                       {"sequence_bounds", s.bounds}};
        if (lora) {
            in["lora_a_qkv"] = bank.get(p + "qkv.lora_A");
            in["lora_b_qkv"] = bank.get(p + "qkv.lora_B");
            in["lora_a_out"] = bank.get(p + "out.lora_A");
            in["lora_b_out"] = bank.get(p + "out.lora_B");
            in["lora_a_fc1"] = bank.get(p + "fc1.lora_A");
            in["lora_b_fc1"] = bank.get(p + "fc1.lora_B");
            in["lora_a_fc2"] = bank.get(p + "fc2.lora_A");
            in["lora_b_fc2"] = bank.get(p + "fc2.lora_B");
        }
        block_kernel(padded, layout.used, lora)
            .get()
            .run(in, {{"output", next},
                      {"attention_output", s.attention_output},
                      {"residual_workspace", s.residual},
                      {"ffn_workspace", s.ffn}});
        if (w_.stream) w_.stream->release(layer);  // run() is synchronous: the slot is no longer read
        std::swap(cur, next);
        if (debug && (layer == 0 || layer == kDitLayers - 1)) {
            auto &dst = layer == 0 ? debug->block0 : debug->block49;
            dst.resize(packed.size());
            cur.download(dst.data(), dst.size() * 2);
        }
        timing.decode_head += 0;  // keep the field populated in the per-step timing object
    }

    AXD_LOG("video step %d blocks: %.2f s (%.3f s/block)", step + 1, now_s() - t_blocks, (now_s() - t_blocks) / kDitLayers);
    if (w_.stream)
        AXD_LOG("video step %d block stream: %zu layers read so far, waited %.2f s for weights, read time %.2f s",
                step + 1, w_.stream->layers_read(), w_.stream->wait_seconds(), w_.stream->io_seconds());
    const auto fad = vhost::final_adaln(w_.final_adaln_w, w_.final_adaln_b, t_emb);
    if (debug) debug->final_adaln = fad;
    s.final_shift.buf().upload(fad.data(), size_t(3) * kDitHidden * 2);
    s.final_scale.buf().upload(fad.data() + size_t(3) * kDitHidden,
                               size_t(3) * kDitHidden * 2);
    auto &fb = *w_.shared;
    if (w_.fp8) run_final_stream(s, cur, padded);
    else final_kernel(padded).get().run(
        {{"x", cur},
         {"inverse_indices", s.inverse},
         {"adaln_input", s.adaln_input},
         {"norm_weight", fb.get("final.norm")},
         {"shift_input", s.final_shift},
         {"scale_input", s.final_scale},
         {"final_adaln_workspace", s.final_ws},
         {"video_weight", fb.get("final.video_out.w")},
         {"video_bias", fb.get("final.video_out.b")},
         {"audio_weight", fb.get("final.audio_out.w")},
         {"audio_bias", fb.get("final.audio_out.b")}},
        {{"video_output", s.video}, {"audio_output", s.audio}});

    const int audio_start = layout.text_len + layout.cond_rows;
    const int video_start = audio_start + layout.g.audio_rows;
    const size_t vn = size_t(layout.g.video_rows) * kPatchDim;
    const size_t an = size_t(layout.g.audio_rows) * vhost::kAudioPatchDim;
    std::vector<uint16_t> vb, ab;
    if (debug) {
        vb.resize(size_t(padded) * kPatchDim);
        ab.resize(size_t(padded) * vhost::kAudioPatchDim);
        s.video.buf().download(vb.data(), vb.size() * 2);
        s.audio.buf().download(ab.data(), ab.size() * 2);
        debug->final_video = std::move(vb);
        debug->final_audio = std::move(ab);
    } else {
        vb.resize(vn);
        ab.resize(an);
        s.video.buf().download(vb.data(), vn * 2, size_t(video_start) * kPatchDim * 2);
        s.audio.buf().download(ab.data(), an * 2, size_t(audio_start) * vhost::kAudioPatchDim * 2);
    }
    const uint16_t *vb_data =
        (debug ? debug->final_video.data() : vb.data()) + (debug ? size_t(video_start) * kPatchDim : 0);
    const uint16_t *ab_data =
        (debug ? debug->final_audio.data() : ab.data()) + (debug ? size_t(audio_start) * vhost::kAudioPatchDim : 0);
    video_velocity.resize(vn);
    audio_velocity.resize(an);
    for (size_t i = 0; i < vn; ++i) video_velocity[i] = bf16_to_f32(vb_data[i]);
    for (size_t i = 0; i < an; ++i) audio_velocity[i] = bf16_to_f32(ab_data[i]);
    (void)row;
}

// The 50 FP8 stream blocks of one step. Launch plan as in the reference host code: per block, QKV for every
// 512-row chunk (fills the chunk's Q buffer and its slice of the K/V workspace), then attention + MLP per chunk.
// The sequence is one segment; rows past `used` in the last chunk are filler (x = 1, index 0, zero RoPE) that the
// attention kernel masks by valid_len and whose outputs are never read.
Buf VideoDit::run_blocks_stream(Shape &s, const vhost::Layout &layout, int padded, const std::vector<float> &t_emb,
                                bool lora, VideoDitStepDebug *debug) {
    const int used = layout.used;
    const int chunks = (used + kStreamTile - 1) / kStreamTile;
    if (chunks * kStreamTile != padded) fail("video stream DiT: buffers are not whole chunks");
    const int kv = stream_kv(lora, chunks * kStreamTile);
    if (!kv) fail("video stream DiT: " + std::to_string(used) + " rows exceed the K/V capacity");
    auto &ws = stream_workspace(kv, chunks);
    Model &qkv = stream_kernel(stream_qkv_, "QKV", lora, kv).get();
    // kernels built for exactly this sequence length replace the generic attention and MLP when present
    Kernel *exact_attn = nullptr, *exact_mlp = nullptr;
    for (auto &k : stream_attn_exact_)
        if (k.lora == lora && k.kv == kv && k.used == used) exact_attn = &k;
    for (auto &k : stream_mlp_exact_)
        if (k.lora == lora && k.used == used) exact_mlp = &k;
    const bool exact = exact_attn && exact_mlp;
    Model &attn = exact ? exact_attn->get() : stream_kernel(stream_attn_, "attention", lora, kv).get();
    Model &mlp = exact ? exact_mlp->get() : stream_kernel(stream_mlp_, "MLP", lora, 0).get();
    if (exact && !ws.unit) {
        ws.unit = std::make_unique<DeviceBuffer>(4, "video-stream-unit");
        const float one = 1.0f;
        ws.unit->buf().upload(&one, 4);
    }
    if (!stream_) stream_ = std::make_unique<Stream>();

    const size_t row = size_t(kDitHidden) * 2;
    const size_t tile = size_t(kStreamTile) * row;
    const int32_t range_stop = (chunks - 1) * kStreamTile;
    const int32_t ci[3] = {range_stop, kStreamTile, used};
    const uint32_t cu[2] = {0, uint32_t(range_stop)};
    ws.ctrl_i32.buf().upload(ci, sizeof(ci));
    ws.ctrl_u32.buf().upload(cu, sizeof(cu));
    const Buf I = ws.ctrl_i32.buf(), U = ws.ctrl_u32.buf();

    // filler rows of the last chunk
    const std::vector<uint16_t> ones(size_t(padded - used) * kDitHidden, f32_to_bf16(1.0f));
    auto fill_tail = [&](const Buf &x) {
        if (!ones.empty()) x.upload(ones.data(), ones.size() * 2, size_t(used) * row);
    };

    Buf cur = s.x[0], next = s.x[1];
    fill_tail(cur);
    const size_t slot_bytes = size_t(kAdalnSlots) * kDitHidden * 2;
    auto P = [&](int p) { return s.adaln_params.buf().view(size_t(p) * slot_bytes, slot_bytes); };
    for (int layer = 0; layer < kDitLayers; ++layer) {
        const Buf slot = w_.stream ? w_.stream->acquire(layer) : Buf();
        auto T = [&](const std::string &name) {
            if (!w_.stream) return w_.blocks->get("b" + std::to_string(layer) + "." + name);
            const auto &index = w_.block_index[size_t(layer)];
            auto it = index.find(name);
            if (it == index.end()) fail("tensor '" + name + "' not found in the streamed block");
            return slot.view(it->second.offset, it->second.size);
        };
        std::vector<uint16_t> ad = vhost::block_adaln(w_.adaln_w[layer], w_.adaln_b[layer], t_emb, 1, 3);
        // vhost::block_adaln is [3 timesteps, 18*H], row order tag*6+param.
        std::vector<uint16_t> params(size_t(6) * kAdalnSlots * kDitHidden, 0);
        for (int q = 0; q < 3; ++q)
            for (int tag = 0; tag < 3; ++tag)
                for (int pp = 0; pp < 6; ++pp)
                    std::memcpy(&params[((size_t(pp) * kAdalnSlots + q * 3 + tag) * kDitHidden)],
                                &ad[(size_t(q) * 18 + tag * 6 + pp) * kDitHidden], size_t(kDitHidden) * 2);
        s.adaln_params.buf().upload(params.data(), params.size() * 2);
        if (debug && layer == 0) debug->block0_params = params;

        auto x_chunk = [&](const Buf &x, int c) { return x.view(size_t(c) * tile, tile); };
        auto idx_chunk = [&](int c) { return s.combined.buf().view(size_t(c) * kStreamTile * 4, size_t(kStreamTile) * 4); };
        auto q_chunk = [&](int c) { return ws.q_chunks.buf().view(size_t(c) * kStreamQ, kStreamQ); };

        Bindings q = {{"norm1_weight", T("norm1")},   {"shift_msa", P(0)},
                      {"scale_msa", P(1)},            {"qkv_weight", T("qkv.codes")},
                      {"q_norm_weight", T("q_norm")}, {"k_norm_weight", T("k_norm")},
                      {"position_ids", ws.positions}, {"qkv_scale", T("qkv.scales")}};
        if (lora) {
            q["qkv_lora_a"] = T("qkv.lora_A");
            q["qkv_lora_b"] = T("qkv.lora_B");
        }
        for (int c = 0; c < chunks; ++c) {
            q["x"] = x_chunk(cur, c);
            q["combined_indices"] = idx_chunk(c);
            q["rope_cache"] = s.rope.buf().view(size_t(c) * kStreamTile * 96 * 2, size_t(kStreamTile) * 96 * 2);
            q["chunk_offset"] = ws.offsets.buf().view(size_t(c) * 4, 4);
            qkv.submit(*stream_, q, {{"q_workspace", q_chunk(c)}, {"k_workspace", ws.k_ws}, {"v_workspace", ws.v_ws}});
        }

        Bindings a = {{"k_workspace", ws.k_ws},      {"v_workspace", ws.v_ws},     {"range_stop", I.view(0, 4)},
                      {"range_step", I.view(4, 4)},  {"valid_len", I.view(8, 4)},  {"segment_offset", U.view(0, 4)},
                      {"tail_offset", U.view(4, 4)}, {"gate_msa", P(2)},           {"out_weight", T("out.codes")},
                      {"out_scale", T("out.scales")}};
        Bindings m = {{"residual_workspace", ws.residual}, {"norm2_weight", T("norm2")},
                      {"shift_mlp", P(3)},                 {"scale_mlp", P(4)},
                      {"gate_mlp", P(5)},                  {"fc1_weight", T("fc1.codes")},
                      {"fc2_weight", T("fc2.codes")},      {"fc1_scale", T("fc1.scales")},
                      {"fc2_scale", T("fc2.scales")}};
        if (lora) {
            a["out_lora_a"] = T("out.lora_A");
            a["out_lora_b"] = T("out.lora_B");
            m["fc1_lora_a"] = T("fc1.lora_A");
            m["fc1_lora_b"] = T("fc1.lora_B");
            m["fc2_lora_a"] = T("fc2.lora_A");
            m["fc2_lora_b"] = T("fc2.lora_B");
        }
        if (exact) {  // the packed B matrices already carry the LoRA scale; the FFN buffer is scratch only
            m["fc1_lora_scale"] = *ws.unit;
            m["fc2_lora_scale"] = *ws.unit;
            m["ffn_workspace"] = ws.ffn;
        }
        for (int c = 0; c < chunks; ++c) {
            a["q_chunk"] = q_chunk(c);
            a["x"] = x_chunk(cur, c);
            a["combined_indices"] = idx_chunk(c);
            attn.submit(*stream_, a, {{"attention_workspace", ws.attn_ws},
                                      {"residual_workspace", ws.residual},
                                      {"attention_output", ws.attn_out}});
            m["combined_indices"] = idx_chunk(c);
            if (exact) mlp.submit(*stream_, m, {{"output", x_chunk(next, c)}});
            else mlp.submit(*stream_, m, {{"ffn_workspace", ws.ffn}, {"output", x_chunk(next, c)}});
        }
        stream_->sync();  // the queued launches read this block's weights and the adaln upload buffer
        if (w_.stream) w_.stream->release(layer);
        std::swap(cur, next);
        fill_tail(cur);
        if (debug && (layer == 0 || layer == kDitLayers - 1)) {
            auto &dst = layer == 0 ? debug->block0 : debug->block49;
            dst.resize(size_t(padded) * kDitHidden);
            cur.download(dst.data(), dst.size() * 2);
        }
    }
    return cur;
}

void VideoDit::run_final_stream(Shape &s, const Buf &x, int padded) {
    Model &fin = stream_kernel(stream_final_, "final", false, 0).get();
    auto &fb = *w_.shared;
    const size_t tile = size_t(kStreamTile) * kDitHidden * 2;
    Bindings in = {{"norm_weight", fb.get("final.norm")},        {"shift", s.final_shift},
                   {"scale", s.final_scale},                     {"video_weight", fb.get("final.video_out.w")},
                   {"video_bias", fb.get("final.video_out.b")},  {"audio_weight", fb.get("final.audio_out.w")},
                   {"audio_bias", fb.get("final.audio_out.b")}};
    for (int c = 0; c < padded / kStreamTile; ++c) {
        in["x"] = x.view(size_t(c) * tile, tile);
        in["inverse_indices"] = s.inverse.buf().view(size_t(c) * kStreamTile * 4, size_t(kStreamTile) * 4);
        fin.submit(*stream_, in,
                   {{"video_output", s.video.buf().view(size_t(c) * kStreamTile * kPatchDim * 2,
                                                        size_t(kStreamTile) * kPatchDim * 2)},
                    {"audio_output", s.audio.buf().view(size_t(c) * kStreamTile * vhost::kAudioPatchDim * 2,
                                                        size_t(kStreamTile) * vhost::kAudioPatchDim * 2)}});
    }
    stream_->sync();
}

size_t VideoDitWeights::stream_bytes() const {
    size_t slot = 0;
    for (auto &layer : block_layers)
        for (auto &r : layer) slot = std::max(slot, r.slot_offset + r.size);
    return 2 * ((slot + 4095) / 4096 * 4096);
}

void VideoDitWeights::begin_stream(Arena &arena, unsigned io_threads) {
    if (block_layers.empty()) fail("video DiT weights were not loaded for streaming");
    stream = std::make_unique<LayerStreamer>(arena, block_layers, io_threads);
}

void VideoDitWeights::end_stream() { stream.reset(); }

std::unique_ptr<VideoDitWeights> load_video_dit_weights(const ModelDir &dir, bool deferred) {
    auto w = std::make_unique<VideoDitWeights>();
    auto &files = w->files;
    std::vector<TensorBank *> banks;
    auto add_all = [&](TensorBank &bank, SafeTensors &st) {
        for (auto &name : st.names()) {
            auto &t = st.get(name);
            bank.add_file(name, st.fd(), st.file_offset(t), t.nbytes);
        }
        banks.push_back(&bank);
    };

    // dit_fp8/ is the reference FP8 pack as it is (safetensors files named .pt, block files not zero-padded).  It
    // serves low memory mode (blocks streamed from disk); resident mode keeps the NVFP4 tiers in dit/.
    w->fp8 = deferred && dir.exists("dit_fp8/shared.pt");
    files.push_back(std::make_unique<SafeTensors>(dir.file(w->fp8 ? "dit_fp8/shared.pt" : "dit/shared.safetensors")));
    auto &shared = *files.back();
    shared.read_all({"condition_proj.", "video_patch_proj.", "audio_patch_proj.", "adaln_t_table", "rope.inv_freq"});
    w->shared = std::make_unique<TensorBank>("video-dit-shared");
    add_all(*w->shared, shared);
    w->condition_w = to_f32(shared.get("condition_proj.weight"));
    w->condition_b = to_f32(shared.get("condition_proj.bias"));
    w->video_w = to_f32(shared.get("video_patch_proj.weight"));
    w->video_b = to_f32(shared.get("video_patch_proj.bias"));
    w->audio_w = to_f32(shared.get("audio_patch_proj.weight"));
    w->audio_b = to_f32(shared.get("audio_patch_proj.bias"));
    w->t_table = to_f32(shared.get("adaln_t_table"));
    w->rope_inv_freq = to_f32(shared.get("rope.inv_freq"));
    w->adaln_w.resize(kDitLayers);
    w->adaln_b.resize(kDitLayers);
    const auto &fw = shared.get("final.adaln_w");
    const auto &fb = shared.get("final.adaln_b");
    if (fw.dtype != "BF16" || fb.dtype != "BF16") fail("video final AdaLN weights must be BF16");
    w->final_adaln_w.resize(size_t(fw.numel()));
    w->final_adaln_b.resize(size_t(fb.numel()));
    std::memcpy(w->final_adaln_w.data(), fw.data, fw.nbytes);
    std::memcpy(w->final_adaln_b.data(), fb.data, fb.nbytes);

    if (deferred) {
        w->block_layers.resize(kDitLayers);
        w->block_index.resize(kDitLayers);
    } else {
        w->blocks = std::make_unique<TensorBank>("video-dit-blocks");
    }
    for (int i = 0; i < kDitLayers; ++i) {
        char rel[64];
        if (w->fp8) std::snprintf(rel, sizeof(rel), "dit_fp8/blocks/block%d.pt", i);
        else std::snprintf(rel, sizeof(rel), "dit/blocks/block%02d.safetensors", i);
        files.push_back(std::make_unique<SafeTensors>(dir.file(rel)));
        auto &st = *files.back();
        size_t slot_end = 0;
        for (auto &name : st.names()) {
            auto &t = st.get(name);
            if (deferred) {
                // the host reads the AdaLN tables below; everything else goes through the slot
                if (name == "adaln_w" || name == "adaln_b") continue;
                const size_t at = (slot_end + 255) / 256 * 256;
                w->block_layers[size_t(i)].push_back({st.fd(), st.file_offset(t), t.nbytes, at});
                w->block_index[size_t(i)][name] = {at, t.nbytes};
                slot_end = at + t.nbytes;
            } else {
                w->blocks->add_file("b" + std::to_string(i) + "." + name, st.fd(), st.file_offset(t), t.nbytes);
            }
        }
        const auto &aw = st.get("adaln_w");
        const auto &ab = st.get("adaln_b");
        if (aw.dtype != "BF16" || ab.dtype != "BF16") fail("video block adaln weights must be BF16");
        w->adaln_w[i].resize(size_t(aw.numel()));
        w->adaln_b[i].resize(size_t(ab.numel()));
        std::memcpy(w->adaln_w[i].data(), aw.data, aw.nbytes);
        std::memcpy(w->adaln_b[i].data(), ab.data, ab.nbytes);
    }
    if (deferred) return w;
    banks.push_back(w->blocks.get());
    materialize_parallel(banks);
    files.clear();
    return w;
}

}  // namespace axd
