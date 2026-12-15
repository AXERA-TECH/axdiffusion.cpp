#include "h3_latent_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.hpp"

namespace axd {

namespace {
constexpr int kH3Channels = 24, kUpWidth = 512, kAdIn = 384, kAdWidth = 752, kAdHidden = 1504, kLtxChannels = 128;
constexpr int kH3Clip = 17, kH3Stride = 4, kH3Drop = 3, kLtxStride = 8;
const char *kPurposes[] = {"refine-norm-denorm",   "refine-conv3d-prepacked", "refine-conv3d",    "refine-groupnorm",
                           "refine-groupnorm-mod", "refine-temporal-conv",    "refine-pointwise", "refine-upsample2x",
                           "refine-align",         "refine-gated-mlp"};

std::string shape_key(const std::vector<std::pair<std::string, std::vector<int64_t>>> &in) {
    std::string k;
    for (auto &[name, shape] : in) {
        k += name;
        for (auto d : shape) k += "," + std::to_string(d);
        k += ";";
    }
    return k;
}
}  // namespace

int bridge_ltx_pixel_frames(int h3_frames) {
    if (h3_frames < 1) fail("bridge: frame count must be positive");
    return (h3_frames - 1) / kLtxStride * kLtxStride + 1;
}

BridgeAlignPlan bridge_align_plan(int pixel_frames, int slots) {
    std::vector<float> source, target;
    const int per_chunk = (kH3Clip + kH3Stride - 1) / kH3Stride, chunks = (pixel_frames + kH3Clip - 1) / kH3Clip;
    for (int c = 0; c < chunks; ++c)
        for (int t = 0; t < per_chunk; ++t)
            source.push_back(float(std::min(c * kH3Clip + t * kH3Stride, pixel_frames - 1)));
    if (int(source.size()) <= kH3Drop) fail("bridge: clip is too short");
    source.resize(source.size() - kH3Drop);
    const int padded = (pixel_frames - 1 + kLtxStride - 1) / kLtxStride * kLtxStride + 1;
    for (int i = 0; i < (padded - 1) / kLtxStride + 1; ++i) target.push_back(float(std::min(i * kLtxStride, padded - 1)));

    BridgeAlignPlan p;
    p.source_frames = int(source.size());
    p.target_frames = int(target.size());
    p.slots = slots;
    const int n = p.source_frames, m = p.target_frames;
    p.left.resize(m);
    p.right.resize(m);
    p.lerp.resize(m);
    for (int i = 0; i < m; ++i) {
        int r = int(std::lower_bound(source.begin(), source.end(), target[i]) - source.begin());
        r = std::min(r, n - 1);
        const int l = std::max(r - 1, 0);
        const float denom = source[r] - source[l];
        p.right[i] = r;
        p.left[i] = l;
        p.lerp[i] = denom > 0 ? std::clamp((target[i] - source[l]) / denom, 0.0f, 1.0f) : 0.0f;
    }
    p.slot_index.assign(size_t(m) * slots, 0);
    p.slot_mask.assign(size_t(m) * slots, 0.0f);
    std::vector<int> count(m, 0);
    for (int s = 0; s < n; ++s) {
        int best = 0;
        for (int i = 1; i < m; ++i)
            if (std::fabs(source[s] - target[i]) < std::fabs(source[s] - target[best])) best = i;
        if (count[best] >= slots) fail("bridge: temporal packing needs more than " + std::to_string(slots) + " slots");
        p.slot_index[size_t(best) * slots + count[best]] = s;
        p.slot_mask[size_t(best) * slots + count[best]] = 1.0f;
        ++count[best];
    }
    return p;
}

std::vector<UpscaleSegment> upscale_segment_plan(int frames, int chunk, int overlap) {
    std::vector<UpscaleSegment> out;
    if (frames <= chunk) {
        UpscaleSegment s;
        s.hi = s.s1 = s.out_end = frames;
        s.weights.assign(size_t(frames), 1.0f);
        out.push_back(std::move(s));
        return out;
    }
    for (int start = 0; start < frames; start += chunk) {
        const int seg_end = std::min(frames, start + chunk);
        UpscaleSegment s;
        s.out_start = std::max(0, start - overlap);
        s.out_end = std::min(frames, seg_end + overlap);
        s.lo = std::max(0, s.out_start - overlap);
        s.hi = std::min(frames + 2 * overlap, s.out_end + overlap);
        s.s0 = s.out_start + overlap - s.lo;
        const int valid = s.out_end - s.out_start;
        s.s1 = s.s0 + valid;
        s.weights.assign(size_t(valid), 1.0f);
        if (start > s.out_start) {
            const int n = start - s.out_start;
            for (int i = 0; i < n; ++i) s.weights[size_t(i)] = float(i + 1) / float(n + 1);
        }
        if (s.out_end > seg_end) {
            const int n = s.out_end - seg_end;
            for (int i = 0; i < n; ++i) s.weights[size_t(valid - n + i)] = float(n - i) / float(n + 1);
        }
        out.push_back(std::move(s));
    }
    return out;
}

std::unique_ptr<LatentBridgeWeights> load_latent_bridge_weights(const ModelDir &dir, bool deferred) {
    auto w = std::make_unique<LatentBridgeWeights>();
    w->file = std::make_unique<SafeTensors>(dir.file("refine/stage15.safetensors"));
    w->bank = std::make_unique<TensorBank>("latent-bridge");
    for (auto &name : w->file->names()) {
        auto &t = w->file->get(name);
        w->bank->add_file(name, w->file->fd(), w->file->file_offset(t), t.nbytes);
    }
    AXD_LOG("latent bridge weights: %.2f GiB", w->bank->bytes() / 1073741824.0);
    if (!deferred) w->bank->materialize();
    return w;
}

LatentBridge::LatentBridge(const ModelDir &dir, const LatentBridgeWeights &w) : dir_(dir), w_(w) {
    for (auto purpose : kPurposes)
        for (auto &e : dir_.entries(purpose)) entries_.push_back(e);
    if (entries_.empty()) fail("video model directory has no refine-* kernels (upscaler and adapter)");
}

LatentBridge::~LatentBridge() = default;

Model &LatentBridge::model(const char *purpose, const Shapes &in) {
    const std::string key = std::string(purpose) + "/" + shape_key(in);
    auto found = models_.find(key);
    if (found != models_.end()) return *found->second;
    const ModelEntry *hit = nullptr;
    for (auto &e : entries_) {
        if (e.purpose != purpose) continue;
        bool ok = true;
        for (auto &[name, shape] : in) {
            auto *s = e.input(name);
            if (!s || *s != shape) { ok = false; break; }
        }
        if (ok) { hit = &e; break; }
    }
    if (!hit) fail("no " + std::string(purpose) + " kernel for " + shape_key(in));
    auto m = std::make_unique<Model>(dir_.file("axmodels/" + hit->file));
    auto &ref = *m;
    models_[key] = std::move(m);
    return ref;
}

void LatentBridge::call(const char *purpose, const std::vector<In> &in, const Buf &out) {
    Shapes shapes;
    Bindings b;
    for (auto &i : in) {
        size_t n = 1;
        for (auto d : i.shape) n *= size_t(d);
        if (i.buf.size < n) fail(std::string(purpose) + ": input " + i.name + " is smaller than its shape");
        shapes.push_back({i.name, i.shape});
        b[i.name] = i.buf;
    }
    model(purpose, shapes).run(b, {{"output", out}});
}

// The upscaler: conv_in, residual and temporal blocks at the input size, 2x bilinear upsampling in space, the same
// kinds of blocks at the output size, norm_out + conv_out. Long clips run as overlapping temporal segments that
// are blended on the host, exactly as the reference does.
DeviceBuffer LatentBridge::upscale(const std::vector<float> &latent, int T, int H, int W) {
    auto &bank = *w_.bank;
    const int64_t lo_px = int64_t(H) * W, hi_px = lo_px * 4;
    const size_t in_frame = size_t(lo_px) * kH3Channels, out_frame = size_t(hi_px) * kH3Channels;
    if (latent.size() != size_t(T) * in_frame) fail("bridge: H3 latent has the wrong size");
    if (!none_.size()) {
        none_ = DeviceBuffer(64, "bridge-none");
        none_.buf().fill_zero();
    }

    // N(x) = (x - mean) / std on the whole clip, channels last
    std::vector<uint16_t> host(size_t(T) * in_frame);
    for (int c = 0; c < kH3Channels; ++c)
        for (int t = 0; t < T; ++t)
            for (int64_t i = 0; i < lo_px; ++i)
                host[(size_t(t) * lo_px + i) * kH3Channels + c] = f32_to_bf16(latent[(size_t(c) * T + t) * lo_px + i]);
    DeviceBuffer clip(host.size() * 2, "bridge-clip"), net_in(host.size() * 2, "bridge-net-in");
    clip.buf().upload(host.data(), host.size() * 2);
    call("refine-norm-denorm", {{"x", clip, {int64_t(T) * lo_px, kH3Channels}},
                                {"mean", bank.get("up.mean"), {kH3Channels}},
                                {"std", bank.get("up.std"), {kH3Channels}}}, net_in);
    net_in.buf().download(host.data(), host.size() * 2);

    const int overlap = 5;
    const auto plan = upscale_segment_plan(T, 32, overlap);
    const bool chunked = plan.size() > 1;
    // segment input: the clip padded with `overlap` copies of its first and last frame
    auto frame_of = [&](int padded_index) {
        return chunked ? std::clamp(padded_index - overlap, 0, T - 1) : padded_index;
    };
    int max_t = 0;
    for (auto &s : plan) max_t = std::max(max_t, s.hi - s.lo);
    const size_t lo_bytes = size_t(max_t) * lo_px * kUpWidth * 2, hi_bytes = lo_bytes * 4;
    DeviceBuffer seg_in(size_t(max_t) * in_frame * 2, "bridge-seg-in"), seg_out(size_t(max_t) * out_frame * 2, "bridge-seg-out");
    DeviceBuffer la(lo_bytes, "bridge-lo-a"), lb(lo_bytes, "bridge-lo-b"), ls1(lo_bytes, "bridge-lo-s1"),
        ls2(lo_bytes, "bridge-lo-s2");
    DeviceBuffer ha(hi_bytes, "bridge-hi-a"), hb(hi_bytes, "bridge-hi-b"), hs1(hi_bytes, "bridge-hi-s1"),
        hs2(hi_bytes, "bridge-hi-s2");

    std::vector<float> accum(size_t(T) * out_frame, 0.0f), wsum(size_t(T), 0.0f);
    std::vector<uint16_t> seg_host, out_host;
    for (auto &s : plan) {
        const int64_t ts = s.hi - s.lo;
        seg_host.resize(size_t(ts) * in_frame);
        for (int64_t t = 0; t < ts; ++t)
            std::memcpy(&seg_host[size_t(t) * in_frame], &host[size_t(frame_of(s.lo + int(t))) * in_frame], in_frame * 2);
        seg_in.buf().upload(seg_host.data(), seg_host.size() * 2);

        auto conv = [&](const Buf &x, int64_t h, int64_t w, int64_t ic, const std::string &name, int64_t oc,
                        const Buf *residual, const Buf &out) {
            std::vector<int64_t> full = {1, ts, h, w, oc};
            call("refine-conv3d-prepacked",
                 {{"x", x, {1, ts, h, w, ic}},
                  {"weight_prepacked", bank.get(name + ".w"), {3, 3, 3, oc, ic}},
                  {"bias", bank.get(name + ".b"), {oc}},
                  {"residual", residual ? *residual : none_.buf(), residual ? full : std::vector<int64_t>{1, 1, 1, 1, 1}}},
                 out);
        };
        auto blocks = [&](const char *side, int64_t h, int64_t w, Buf src, Buf dst, const Buf &s1, const Buf &s2) {
            const int64_t rows = ts * h * w;
            const std::vector<int64_t> flat = {rows, kUpWidth}, vec = {kUpWidth}, full = {1, ts, h, w, kUpWidth};
            for (int i = 0;; ++i) {
                const std::string p = std::string("up.") + side + "." + std::to_string(i) + ".";
                if (bank.has(p + "in_conv.w")) {
                    call("refine-groupnorm", {{"x", src, flat}, {"weight", bank.get(p + "in_norm.w"), vec},
                                              {"bias", bank.get(p + "in_norm.b"), vec}}, s1);
                    conv(s1, h, w, kUpWidth, p + "in_conv", kUpWidth, nullptr, s2);
                    call("refine-groupnorm-mod",
                         {{"x", s2, flat}, {"weight", bank.get(p + "out_norm.w"), vec},
                          {"bias", bank.get(p + "out_norm.b"), vec}, {"mod_scale", bank.get(p + "mod_scale"), vec},
                          {"mod_shift", bank.get(p + "mod_shift"), vec}}, s1);
                    conv(s1, h, w, kUpWidth, p + "out_conv", kUpWidth, &src, dst);
                } else if (bank.has(p + "dw.w")) {
                    call("refine-groupnorm", {{"x", src, flat}, {"weight", bank.get(p + "norm.w"), vec},
                                              {"bias", bank.get(p + "norm.b"), vec}}, s1);
                    call("refine-temporal-conv", {{"x", s1, full}, {"weight", bank.get(p + "dw.w"), {kUpWidth, 1, 5, 1, 1}},
                                                  {"bias", bank.get(p + "dw.b"), vec}}, s2);
                    call("refine-pointwise", {{"x", s2, flat}, {"weight", bank.get(p + "pw.w"), {kUpWidth, kUpWidth}},
                                              {"bias", bank.get(p + "pw.b"), vec}, {"residual", src, flat}}, dst);
                } else {
                    if (i == 0) fail(std::string("bridge: no upscaler ") + side + " blocks in the weights");
                    break;
                }
                std::swap(src, dst);
            }
            return src;
        };
        const size_t lo_n = size_t(ts) * lo_px * kUpWidth * 2, hi_n = lo_n * 4;
        conv(seg_in, H, W, kH3Channels, "up.conv_in", kUpWidth, nullptr, la.buf().view(0, lo_n));
        Buf x = blocks("in", H, W, la.buf().view(0, lo_n), lb.buf().view(0, lo_n), ls1.buf().view(0, lo_n),
                       ls2.buf().view(0, lo_n));
        call("refine-upsample2x", {{"x", x, {1, ts, H, W, kUpWidth}}}, ha.buf().view(0, hi_n));
        x = blocks("out", 2 * H, 2 * W, ha.buf().view(0, hi_n), hb.buf().view(0, hi_n), hs1.buf().view(0, hi_n),
                   hs2.buf().view(0, hi_n));
        call("refine-groupnorm", {{"x", x, {ts * hi_px, kUpWidth}}, {"weight", bank.get("up.norm_out.w"), {kUpWidth}},
                                  {"bias", bank.get("up.norm_out.b"), {kUpWidth}}}, hs1.buf().view(0, hi_n));
        const size_t out_n = size_t(ts) * out_frame;
        conv(hs1.buf().view(0, hi_n), 2 * H, 2 * W, kUpWidth, "up.conv_out", kH3Channels, nullptr,
             seg_out.buf().view(0, out_n * 2));
        out_host.resize(out_n);
        seg_out.buf().download(out_host.data(), out_n * 2);
        for (int t = s.s0; t < s.s1; ++t) {
            const int o = s.out_start + (t - s.s0);
            const float wt = s.weights[size_t(t - s.s0)];
            const uint16_t *src = &out_host[size_t(t) * out_frame];
            float *dst = &accum[size_t(o) * out_frame];
            for (size_t i = 0; i < out_frame; ++i) dst[i] += bf16_to_f32(src[i]) * wt;
            wsum[size_t(o)] += wt;
        }
    }
    std::vector<uint16_t> raw(accum.size());
    for (int t = 0; t < T; ++t) {
        const float d = std::max(wsum[size_t(t)], 1e-8f);
        for (size_t i = 0; i < out_frame; ++i) raw[size_t(t) * out_frame + i] = f32_to_bf16(accum[size_t(t) * out_frame + i] / d);
    }
    DeviceBuffer raw_dev(raw.size() * 2, "bridge-raw"), out(raw.size() * 2, "bridge-upscaled");
    raw_dev.buf().upload(raw.data(), raw.size() * 2);
    // D(y) = y * std + mean: the kernel built for the output row count is the denormalising one
    call("refine-norm-denorm", {{"x", raw_dev, {int64_t(T) * hi_px, kH3Channels}},
                                {"mean", bank.get("up.mean"), {kH3Channels}},
                                {"std", bank.get("up.std"), {kH3Channels}}}, out);
    return out;
}

// The adapter: temporal alignment + 2x2 pixel-unshuffle (one kernel), a 1x1x1 skip branch, a 3x3x3 stem, the
// factorised residual blocks, and the head added onto the skip branch.
std::vector<float> LatentBridge::adapt(const Buf &upscaled, int T, int H, int W, int frame_count, int &out_t) {
    auto &bank = *w_.bank;
    const auto plan = bridge_align_plan(bridge_ltx_pixel_frames(frame_count));
    if (plan.source_frames != T) fail("bridge: the alignment plan does not match the H3 latent length");
    const int64_t to = plan.target_frames, oh = H, ow = W, rows = to * oh * ow;  // input is [T,2H,2W,24]
    out_t = int(to);
    std::vector<uint16_t> lerp(plan.lerp.size()), mask(plan.slot_mask.size());
    for (size_t i = 0; i < lerp.size(); ++i) lerp[i] = f32_to_bf16(plan.lerp[i]);
    for (size_t i = 0; i < mask.size(); ++i) mask[i] = f32_to_bf16(plan.slot_mask[i]);
    DeviceBuffer d_left(to * 4, "bridge-left"), d_right(to * 4, "bridge-right"), d_lerp(to * 2, "bridge-lerp"),
        d_slot(to * plan.slots * 4, "bridge-slot"), d_mask(to * plan.slots * 2, "bridge-mask");
    d_left.buf().upload(plan.left.data(), plan.left.size() * 4);
    d_right.buf().upload(plan.right.data(), plan.right.size() * 4);
    d_lerp.buf().upload(lerp.data(), lerp.size() * 2);
    d_slot.buf().upload(plan.slot_index.data(), plan.slot_index.size() * 4);
    d_mask.buf().upload(mask.data(), mask.size() * 2);

    const size_t feat = size_t(rows) * kAdWidth * 2;
    DeviceBuffer aligned(size_t(rows) * kAdIn * 2, "bridge-aligned"), skip(size_t(rows) * kLtxChannels * 2, "bridge-skip");
    DeviceBuffer fa(feat, "bridge-feat-a"), fb(feat, "bridge-feat-b"), sa(feat, "bridge-scratch-a"),
        sb(feat, "bridge-scratch-b"), gated(size_t(rows) * kAdHidden * 2, "bridge-gated"),
        out(size_t(rows) * kLtxChannels * 2, "bridge-ltx");
    const std::vector<int64_t> flat = {rows, kAdWidth}, vec = {kAdWidth}, full = {1, to, oh, ow, kAdWidth};
    call("refine-align", {{"x_frames", upscaled, {T, int64_t(2 * H) * (2 * W) * kH3Channels}},
                          {"left_indices", d_left, {to}}, {"right_indices", d_right, {to}},
                          {"lerp_weights", d_lerp, {to}}, {"slot_indices", d_slot, {to, plan.slots}},
                          {"slot_masks", d_mask, {to, plan.slots}}}, aligned);
    call("refine-pointwise", {{"x", aligned, {rows, kAdIn}}, {"weight", bank.get("ad.skip.w"), {kLtxChannels, kAdIn}},
                              {"bias", bank.get("ad.skip.b"), {kLtxChannels}}, {"residual", none_, {1, 1}}}, skip);
    call("refine-conv3d", {{"x", aligned, {1, to, oh, ow, kAdIn}}, {"weight", bank.get("ad.stem.w"), {kAdWidth, kAdIn, 3, 3, 3}},
                           {"bias", bank.get("ad.stem.b"), vec}}, fa);
    Buf src = fa, dst = fb;
    for (int i = 0;; ++i) {
        const std::string p = "ad.b." + std::to_string(i) + ".";
        if (!bank.has(p + "norm.w")) {
            if (i == 0) fail("bridge: no adapter blocks in the weights");
            break;
        }
        call("refine-groupnorm", {{"x", src, flat}, {"weight", bank.get(p + "norm.w"), vec}, {"bias", bank.get(p + "norm.b"), vec}}, sa);
        call("refine-conv3d", {{"x", sa, full}, {"weight", bank.get(p + "spatial.w"), {kAdWidth, kAdWidth, 1, 3, 3}},
                               {"bias", bank.get(p + "spatial.b"), vec}}, sb);
        call("refine-temporal-conv", {{"x", sb, full}, {"weight", bank.get(p + "temporal.w"), {kAdWidth, 1, 3, 1, 1}},
                                      {"bias", bank.get(p + "temporal.b"), vec}}, sa);
        call("refine-gated-mlp",
             {{"x_in", sa, flat}, {"residual", src, flat},
              {"in_proj_weight", bank.get(p + "in_proj.w"), {2 * kAdHidden, kAdWidth}},
              {"in_proj_bias", bank.get(p + "in_proj.b"), {2 * kAdHidden}},
              {"out_proj_weight", bank.get(p + "out_proj.w"), {kAdWidth, kAdHidden}},
              {"out_proj_bias", bank.get(p + "out_proj.b"), vec},
              {"gated_workspace", gated, {rows, kAdHidden}}}, dst);
        std::swap(src, dst);
    }
    call("refine-groupnorm", {{"x", src, flat}, {"weight", bank.get("ad.final_norm.w"), vec},
                              {"bias", bank.get("ad.final_norm.b"), vec}}, sa);
    call("refine-pointwise", {{"x", sa, flat}, {"weight", bank.get("ad.head.w"), {kLtxChannels, kAdWidth}},
                              {"bias", bank.get("ad.head.b"), {kLtxChannels}}, {"residual", skip, {rows, kLtxChannels}}}, out);
    std::vector<uint16_t> host(size_t(rows) * kLtxChannels);
    out.buf().download(host.data(), host.size() * 2);
    const int64_t px = oh * ow;
    std::vector<float> ltx(host.size());
    for (int64_t t = 0; t < to; ++t)
        for (int64_t i = 0; i < px; ++i)
            for (int c = 0; c < kLtxChannels; ++c)
                ltx[(size_t(c) * to + t) * px + i] = bf16_to_f32(host[(size_t(t) * px + i) * kLtxChannels + c]);
    return ltx;
}

std::vector<float> LatentBridge::run(const std::vector<float> &latent, int T, int H, int W, int frame_count, int &out_t,
                                     Timing &timing, std::vector<float> *upscaled) {
    double t0 = now_s();
    DeviceBuffer up = upscale(latent, T, H, W);
    timing.upscale = now_s() - t0;
    if (upscaled) {
        const int64_t px = int64_t(4) * H * W;
        std::vector<uint16_t> host(size_t(T) * px * kH3Channels);
        up.buf().download(host.data(), host.size() * 2);
        upscaled->resize(host.size());
        for (int t = 0; t < T; ++t)
            for (int64_t i = 0; i < px; ++i)
                for (int c = 0; c < kH3Channels; ++c)
                    (*upscaled)[(size_t(c) * T + t) * px + i] = bf16_to_f32(host[(size_t(t) * px + i) * kH3Channels + c]);
    }
    t0 = now_s();
    auto ltx = adapt(up, T, H, W, frame_count, out_t);
    timing.adapt = now_s() - t0;
    return ltx;
}

}  // namespace axd
