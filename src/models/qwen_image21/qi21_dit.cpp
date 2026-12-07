#include "qi21_dit.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>

#include "common.hpp"
#include "json.hpp"

namespace axd {
namespace qi21 {

namespace {

bool ends_with(const std::string &s, const char *sfx) {
    const size_t n = std::strlen(sfx);
    return s.size() >= n && s.compare(s.size() - n, n, sfx) == 0;
}

const uint16_t *bf16_ptr(const SafeTensors &st, const std::string &name) {
    const auto &t = st.get(name);
    if (t.dtype != "BF16") fail("dit/aux_weights.safetensors: " + name + " must be BF16");
    return reinterpret_cast<const uint16_t *>(t.data);
}

}  // namespace

Qi21Dit::Qi21Dit(const ModelDir &dir) : dir_(dir) {
    // 1. Discover manifest entries for base (rank=0) and LoRA (r64, r128).
    for (int rank : {0, 64, 128}) {
        std::string pre_p = (rank == 0) ? "dit-prefill" : ("dit-prefill-lora-r" + std::to_string(rank));
        auto pm = dir_.tiers(pre_p, "padded ");
        if (!pm.empty()) prefill_paths_[rank] = std::move(pm);

        std::string tgt_p = (rank == 0) ? "dit-target" : ("dit-target-lora-r" + std::to_string(rank));
        for (const auto &e : dir_.entries(tgt_p)) {
            int st = ModelDir::shape_int(e.shape, "target ", 0);
            int sp = ModelDir::shape_int(e.shape, "prefix ", 0);
            if (st > 0 && sp > 0) target_paths_[rank][{st, sp}] = dir_.file("axmodels/" + e.file);
        }
    }
    if (prefill_paths_.count(0) == 0 || target_paths_.count(0) == 0) {
        fail("Qi21Dit: missing base dit-prefill or dit-target kernels in manifest");
    }
    img_in_paths_ = dir_.tiers("dit-img-in", "padded ");
    norm_proj_paths_ = dir_.tiers("dit-norm-proj-out", "padded ");

    // 2. Load 32-layer NVFP4 block weights using blocks_layout.json via parallel TensorBanks.
    std::ifstream lf(dir_.file("dit/blocks_layout.json"));
    if (!lf) fail("Qi21Dit: cannot open dit/blocks_layout.json");
    auto layout = nlohmann::json::parse(lf);
    const auto &tensors_j = layout.at("tensors");
    struct TensorSpec {
        std::string name;
        uint64_t offset;
        size_t nbytes;
    };
    std::vector<TensorSpec> specs;
    for (auto it = tensors_j.begin(); it != tensors_j.end(); ++it) {
        specs.push_back({it.key(), it.value().at("offset").get<uint64_t>(), it.value().at("nbytes").get<size_t>()});
        block_tensor_names_.push_back(it.key());
    }

    block_banks_.resize(kDitLayers);
    std::vector<TensorBank *> bank_ptrs;
    std::vector<int> fds;
    auto close_all = [&]() {
        for (int fd : fds) ::close(fd);
        fds.clear();
    };
    try {
        for (int b = 0; b < kDitLayers; ++b) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "dit/blocks/block_%02d.bin", b);
            std::string p = dir_.file(fname);
            int fd = ::open(p.c_str(), O_RDONLY);
            if (fd < 0) fail("Qi21Dit: cannot open " + p);
            fds.push_back(fd);
            block_banks_[b] = std::make_unique<TensorBank>("qi21-dit-b" + std::to_string(b));
            for (const auto &sp : specs) {
                block_banks_[b]->add_file(sp.name, fd, sp.offset, sp.nbytes);
            }
            bank_ptrs.push_back(block_banks_[b].get());
        }
        materialize_parallel(bank_ptrs, 6);
    } catch (...) {
        close_all();
        throw;
    }
    close_all();

    // 3. Load host aux weights and upload img_in / proj_out weights for NPU aux kernels.
    aux_st_ = std::make_unique<SafeTensors>(dir_.file("dit/aux_weights.safetensors"));
    aux_st_->read_all();
    aux_view_.txt_in_norm_w = bf16_ptr(*aux_st_, "txt_in.text_norm.weight");
    aux_view_.txt_in_in_w = bf16_ptr(*aux_st_, "txt_in.in_layer.weight");
    aux_view_.txt_in_out_w = bf16_ptr(*aux_st_, "txt_in.out_layer.weight");
    aux_view_.time_lin1_w = bf16_ptr(*aux_st_, "time_text_embed.timestep_embedder.linear_1.weight");
    aux_view_.time_lin2_w = bf16_ptr(*aux_st_, "time_text_embed.timestep_embedder.linear_2.weight");
    aux_view_.mod_w = bf16_ptr(*aux_st_, "modulation.1.weight");
    aux_view_.norm_out_w = bf16_ptr(*aux_st_, "norm_out.linear.weight");
    aux_view_.img_in_w = bf16_ptr(*aux_st_, "img_in.weight");
    aux_view_.proj_out_w = bf16_ptr(*aux_st_, "proj_out.weight");

    const auto &img_in_v = aux_st_->get("img_in.weight");
    img_in_w_dev_ = DeviceBuffer(img_in_v.nbytes, "qi21-dit-img-in-w");
    img_in_w_dev_.buf().upload(img_in_v.data, img_in_v.nbytes);

    const auto &proj_out_v = aux_st_->get("proj_out.weight");
    proj_out_w_dev_ = DeviceBuffer(proj_out_v.nbytes, "qi21-dit-proj-out-w");
    proj_out_w_dev_.buf().upload(proj_out_v.data, proj_out_v.nbytes);
}

Qi21Dit::~Qi21Dit() {
    active_aux_.reset();
    active_target_.reset();
    active_prefill_.reset();
    k_pfx_.clear();
    v_pfx_.clear();
    block_banks_.clear();
}

std::vector<int> Qi21Dit::lora_ranks() const {
    std::vector<int> out;
    for (const auto &kv : prefill_paths_) {
        if (kv.first > 0 && target_paths_.count(kv.first)) out.push_back(kv.first);
    }
    std::sort(out.begin(), out.end());
    return out;
}

int Qi21Dit::max_prefill_tokens(int rank) const {
    auto it = prefill_paths_.find(rank);
    if (it == prefill_paths_.end() || it->second.empty()) return 0;
    return it->second.rbegin()->first;
}

int Qi21Dit::max_prefix_tokens(int target_tokens, int rank) const {
    auto it = target_paths_.find(rank);
    if (it == target_paths_.end()) return 0;
    int best = 0;
    for (const auto &kv : it->second) {
        if (kv.first[0] >= target_tokens) best = std::max(best, kv.first[1]);
    }
    return best;
}

Qi21Dit::PrefillSlot &Qi21Dit::get_prefill(int s_prefill, int rank) {
    if (active_prefill_ && active_prefill_->s_prefill == s_prefill && active_prefill_->rank == rank) {
        return *active_prefill_;
    }
    active_prefill_.reset();
    auto s = std::make_unique<PrefillSlot>();
    s->s_prefill = s_prefill;
    s->rank = rank;
    s->model = std::make_unique<Model>(prefill_paths_.at(rank).at(s_prefill));
    s->x_a = DeviceBuffer(s->model->input_size("x"), "qi21-pre-xa");
    s->x_b = DeviceBuffer(s->model->output_size("output"), "qi21-pre-xb");
    s->s1 = DeviceBuffer(s->model->input_size("scale1_p1"), "qi21-pre-s1");
    s->g1 = DeviceBuffer(s->model->input_size("tanh_gate1"), "qi21-pre-g1");
    s->s2 = DeviceBuffer(s->model->input_size("scale2_p1"), "qi21-pre-s2");
    s->g2 = DeviceBuffer(s->model->input_size("tanh_gate2"), "qi21-pre-g2");
    s->mod_idx = DeviceBuffer(s->model->input_size("mod_indices"), "qi21-pre-modidx");
    s->rke = DeviceBuffer(s->model->input_size("row_kv_end"), "qi21-pre-rke");
    s->rope = DeviceBuffer(s->model->input_size("rope_cache"), "qi21-pre-rope");
    s->k_ws = DeviceBuffer(s->model->output_size("k_workspace"), "qi21-pre-kws");
    s->v_ws = DeviceBuffer(s->model->output_size("v_workspace"), "qi21-pre-vws");
    for (const auto &name : s->model->input_names()) {
        if (ends_with(name, "_workspace")) {
            DeviceBuffer b(s->model->input_size(name), "qi21-pre-" + name);
            b.buf().fill_zero();
            s->extra_ws.emplace(name, std::move(b));
        }
    }
    active_prefill_ = std::move(s);
    return *active_prefill_;
}

Qi21Dit::TargetSlot &Qi21Dit::get_target(int s_target, int s_prefix, int rank) {
    if (active_target_ && active_target_->s_target == s_target && active_target_->s_prefix == s_prefix &&
        active_target_->rank == rank) {
        return *active_target_;
    }
    active_target_.reset();
    auto s = std::make_unique<TargetSlot>();
    s->s_target = s_target;
    s->s_prefix = s_prefix;
    s->rank = rank;
    s->model = std::make_unique<Model>(target_paths_.at(rank).at({s_target, s_prefix}));
    s->x_a = DeviceBuffer(s->model->input_size("x"), "qi21-tgt-xa");
    s->x_a.buf().fill_zero();
    s->x_b = DeviceBuffer(s->model->output_size("output"), "qi21-tgt-xb");
    s->s1 = DeviceBuffer(s->model->input_size("scale1_p1"), "qi21-tgt-s1");
    s->g1 = DeviceBuffer(s->model->input_size("tanh_gate1"), "qi21-tgt-g1");
    s->s2 = DeviceBuffer(s->model->input_size("scale2_p1"), "qi21-tgt-s2");
    s->g2 = DeviceBuffer(s->model->input_size("tanh_gate2"), "qi21-tgt-g2");
    s->vlens = DeviceBuffer(s->model->input_size("valid_lens"), "qi21-tgt-vlens");
    s->rope = DeviceBuffer(s->model->input_size("rope_cache"), "qi21-tgt-rope");
    for (const auto &name : s->model->input_names()) {
        if (ends_with(name, "_workspace")) {
            DeviceBuffer b(s->model->input_size(name), "qi21-tgt-" + name);
            b.buf().fill_zero();
            s->extra_ws.emplace(name, std::move(b));
        }
    }
    active_target_ = std::move(s);
    return *active_target_;
}

Qi21Dit::AuxSlot *Qi21Dit::get_aux(int s_target) {
    if (!img_in_paths_.count(s_target) || !norm_proj_paths_.count(s_target)) return nullptr;
    if (active_aux_ && active_aux_->s_target == s_target) return active_aux_.get();
    active_aux_.reset();
    auto a = std::make_unique<AuxSlot>();
    a->s_target = s_target;
    a->img_in = std::make_unique<Model>(img_in_paths_.at(s_target));
    a->norm_proj = std::make_unique<Model>(norm_proj_paths_.at(s_target));
    a->lat_in = DeviceBuffer(a->img_in->input_size("x"), "qi21-aux-latin");
    a->scale_out = DeviceBuffer(a->norm_proj->input_size("scale_p1"), "qi21-aux-scaleout");
    a->lat_out = DeviceBuffer(a->norm_proj->output_size("output"), "qi21-aux-latout");
    active_aux_ = std::move(a);
    return active_aux_.get();
}

void Qi21Dit::ensure_prefix_kv(int s_prefix, size_t kv_bytes) {
    if (kv_s_prefix_ == s_prefix && kv_bytes_ == kv_bytes && k_pfx_.size() == kDitLayers) return;
    k_pfx_.clear();
    v_pfx_.clear();
    k_pfx_.reserve(kDitLayers);
    v_pfx_.reserve(kDitLayers);
    for (int b = 0; b < kDitLayers; ++b) {
        k_pfx_.emplace_back(kv_bytes, "qi21-kpfx-b" + std::to_string(b));
        v_pfx_.emplace_back(kv_bytes, "qi21-vpfx-b" + std::to_string(b));
    }
    kv_s_prefix_ = s_prefix;
    kv_bytes_ = kv_bytes;
}

Qi21Dit::RunStats Qi21Dit::run(const std::vector<uint16_t> &prompt_embeds_bf16,
                               const std::vector<uint8_t> &image_pad_mask_kept,
                               const std::vector<std::array<int, 3>> &img_shapes,
                               const std::vector<uint16_t> &ref_latents_bf16,
                               std::vector<uint16_t> &latents_bf16,
                               int steps,
                               int blocks,
                               const Qi21LoraSet *lora,
                               Progress &progress,
                               Timing &timing) {
    timing = Timing{};
    const double t_all = now_s();
    const int n_blocks = (blocks > 0 && blocks < kDitLayers) ? blocks : kDitLayers;
    const int rank = lora ? lora->rank : 0;
    const int text_len = int(prompt_embeds_bf16.size() / kDitHidden);
    if (int(image_pad_mask_kept.size()) != text_len) {
        fail("Qi21Dit::run: prompt_embeds rows != image_pad_mask_kept length");
    }

    // 1. One-time host setup: txt_in, sigmas, time modulations, RoPE & block-causal metadata.
    const double t_setup0 = now_s();
    auto txt_h = host_txt_in(prompt_embeds_bf16.data(), text_len, aux_view_);
    auto seq = compute_dit_rope_and_meta(img_shapes, image_pad_mask_kept);
    if (int(latents_bf16.size()) != seq.target_len * kLatentChannels) {
        fail("Qi21Dit::run: latents_bf16 size mismatch with target_len");
    }

    auto sigmas = compute_sigmas(steps, seq.target_len);
    std::vector<float> timesteps(size_t(steps) + 1);
    for (int s = 0; s < steps; ++s) timesteps[s] = sigmas[s] * 1000.0f;
    timesteps[steps] = 0.0f;  // t=0 modulation row for prefix
    auto mods = host_time_mod_and_norm_out(timesteps, aux_view_);

    // Select prefill and target tiers for `rank`.
    if (!prefill_paths_.count(rank) || !target_paths_.count(rank)) {
        fail("Qi21Dit::run: no compiled kernels for LoRA rank " + std::to_string(rank));
    }
    std::vector<int> pre_tiers;
    for (const auto &kv : prefill_paths_.at(rank)) pre_tiers.push_back(kv.first);
    std::vector<std::array<int, 2>> tgt_pairs;
    for (const auto &kv : target_paths_.at(rank)) tgt_pairs.push_back(kv.first);

    const int s_prefill = pick_tier_1d(pre_tiers, seq.used_len, "dit-prefill");
    const auto tgt_tier = pick_dit_target_tier(tgt_pairs, seq.target_len, seq.prefix_len);
    const int s_target = tgt_tier[0];
    const int s_prefix = tgt_tier[1];

    PrefillSlot &pre = get_prefill(s_prefill, rank);
    TargetSlot &tgt = get_target(s_target, s_prefix, rank);
    AuxSlot *aux = get_aux(s_target);
    ensure_prefix_kv(s_prefix, tgt.model->input_size("k_prefix"));

    // Upload static metadata for prefill and target.
    std::vector<int32_t> mod_idx_arr(size_t(s_prefill), 0);
    for (int i = 0; i < seq.prefix_len; ++i) mod_idx_arr[i] = 1;
    std::vector<int32_t> rke_arr(size_t(s_prefill), 1);
    std::memcpy(rke_arr.data(), seq.row_kv_end.data(), size_t(seq.used_len) * sizeof(int32_t));

    const uint16_t bf16_one = 0x3F80u;
    std::vector<uint16_t> rope_pre(size_t(s_prefill) * 128, 0);
    for (int r = 0; r < s_prefill; ++r) {
        std::fill_n(rope_pre.data() + size_t(r) * 128, 64, bf16_one);
    }
    std::memcpy(rope_pre.data(), seq.rope_bf16.data(), size_t(seq.used_len) * 128 * 2);

    std::vector<uint16_t> rope_tgt(size_t(s_target) * 128, 0);
    for (int r = 0; r < s_target; ++r) {
        std::fill_n(rope_tgt.data() + size_t(r) * 128, 64, bf16_one);
    }
    std::memcpy(rope_tgt.data(), seq.rope_bf16.data() + size_t(seq.prefix_len) * 128,
                size_t(seq.target_len) * 128 * 2);

    int32_t vlens[2] = {seq.prefix_len, seq.target_len};
    pre.mod_idx.buf().upload(mod_idx_arr.data(), mod_idx_arr.size() * sizeof(int32_t));
    pre.rke.buf().upload(rke_arr.data(), rke_arr.size() * sizeof(int32_t));
    pre.rope.buf().upload(rope_pre.data(), rope_pre.size() * 2);
    tgt.rope.buf().upload(rope_tgt.data(), rope_tgt.size() * 2);
    tgt.vlens.buf().upload(vlens, sizeof(vlens));
    timing.setup_s = now_s() - t_setup0;

    // 2. Step 0: Prefill over [prefix | target] + extract 32-layer prefix KV directly in CMM.
    if (progress.cancel.load()) throw Cancelled();
    const double t_pre0 = now_s();

    std::vector<uint16_t> lat_in_padded(size_t(s_target) * kLatentChannels, 0);
    std::vector<uint16_t> img_in_raw;
    img_in_raw.reserve(ref_latents_bf16.size() + latents_bf16.size());
    img_in_raw.insert(img_in_raw.end(), ref_latents_bf16.begin(), ref_latents_bf16.end());
    img_in_raw.insert(img_in_raw.end(), latents_bf16.begin(), latents_bf16.end());
    const int n_img_raw = int(img_in_raw.size() / kLatentChannels);

    std::vector<uint16_t> img_h_step0(size_t(n_img_raw) * kDitHidden);
    {
        const double ta0 = now_s();
        if (aux) {
            Bindings in_b = {{"x", aux->lat_in.buf()}, {"weight", img_in_w_dev_.buf()}};
            Bindings out_b = {{"output", tgt.x_a.buf()}};
            for (int off = 0; off < n_img_raw; off += s_target) {
                const int n_c = std::min(s_target, n_img_raw - off);
                std::memset(lat_in_padded.data(), 0, lat_in_padded.size() * 2);
                std::memcpy(lat_in_padded.data(), img_in_raw.data() + size_t(off) * kLatentChannels,
                            size_t(n_c) * kLatentChannels * 2);
                aux->lat_in.buf().upload(lat_in_padded.data(), lat_in_padded.size() * 2);
                aux->img_in->run(in_b, out_b);
                tgt.x_a.buf().download(img_h_step0.data() + size_t(off) * kDitHidden,
                                       size_t(n_c) * kDitHidden * 2);
            }
            tgt.x_a.buf().fill_zero();
        } else {
            img_h_step0 = host_img_in(img_in_raw.data(), n_img_raw, aux_view_);
        }
        timing.aux_s += now_s() - ta0;
    }

    // Expand [txt_h; target placeholders] using seq.repeats and scatter img_h_step0 at expanded_pad_mask.
    std::vector<uint16_t> x_pre_padded(size_t(s_prefill) * kDitHidden, 0);
    {
        int dst_row = 0;
        const int base_rows = int(seq.repeats.size());
        for (int i = 0; i < base_rows; ++i) {
            const int rep = seq.repeats[i];
            if (i < text_len) {
                const uint16_t *src = txt_h.data() + size_t(i) * kDitHidden;
                for (int r = 0; r < rep; ++r, ++dst_row) {
                    std::memcpy(x_pre_padded.data() + size_t(dst_row) * kDitHidden, src,
                                size_t(kDitHidden) * 2);
                }
            } else {
                dst_row += rep;  // already zero
            }
        }
        if (dst_row != seq.used_len) fail("Qi21Dit::run: expanded row count mismatch");
        int img_idx = 0;
        for (int r = 0; r < seq.used_len; ++r) {
            if (!seq.expanded_pad_mask[r]) continue;
            if (img_idx >= n_img_raw) fail("Qi21Dit::run: expanded_pad_mask exceeds img_h_step0");
            std::memcpy(x_pre_padded.data() + size_t(r) * kDitHidden,
                        img_h_step0.data() + size_t(img_idx) * kDitHidden, size_t(kDitHidden) * 2);
            ++img_idx;
        }
        if (img_idx != n_img_raw) fail("Qi21Dit::run: expanded_pad_mask count != n_img_raw");
    }
    pre.x_a.buf().upload(x_pre_padded.data(), x_pre_padded.size() * 2);

    // Step 0 modulations: [row 0 = step 0 target, row 1 = t=0 prefix (mods row steps)].
    auto upload_pre_mod = [&](DeviceBuffer &dst, const std::vector<uint16_t> &src) {
        std::vector<uint16_t> pair(size_t(2) * kDitHidden);
        std::memcpy(pair.data(), src.data(), size_t(kDitHidden) * 2);
        std::memcpy(pair.data() + kDitHidden, src.data() + size_t(steps) * kDitHidden, size_t(kDitHidden) * 2);
        dst.buf().upload(pair.data(), pair.size() * 2);
    };
    upload_pre_mod(pre.s1, mods.scale1_p1);
    upload_pre_mod(pre.g1, mods.tanh_gate1);
    upload_pre_mod(pre.s2, mods.scale2_p1);
    upload_pre_mod(pre.g2, mods.tanh_gate2);

    Bindings pre_ins;
    pre_ins["scale1_p1"] = pre.s1.buf();
    pre_ins["tanh_gate1"] = pre.g1.buf();
    pre_ins["scale2_p1"] = pre.s2.buf();
    pre_ins["tanh_gate2"] = pre.g2.buf();
    pre_ins["mod_indices"] = pre.mod_idx.buf();
    pre_ins["row_kv_end"] = pre.rke.buf();
    pre_ins["rope_cache"] = pre.rope.buf();
    for (const auto &kv : pre.extra_ws) pre_ins[kv.first] = kv.second.buf();
    Bindings pre_outs = {{"k_workspace", pre.k_ws.buf()}, {"v_workspace", pre.v_ws.buf()}};

    Buf cur_in = pre.x_a.buf(), cur_out = pre.x_b.buf();
    const size_t src_head_stride = size_t(s_prefill) * kDitHeadDim * 2;
    const size_t dst_head_stride = size_t(s_prefix) * kDitHeadDim * 2;
    for (int b = 0; b < n_blocks; ++b) {
        pre_ins["x"] = cur_in;
        pre_outs["output"] = cur_out;
        for (const auto &tname : block_tensor_names_) pre_ins[tname] = block_banks_[b]->get(tname);
        if (lora) {
            for (int li = 0; li < 8; ++li) pre_ins[kQi21LoraInputs[li]] = lora->block_ab[b][li];
        }
        pre.model->run(pre_ins, pre_outs);

        Buf kd = k_pfx_[b].buf(), vd = v_pfx_[b].buf();
        for (int h = 0; h < kDitHeads; ++h) {
            const size_t s_off = size_t(h) * src_head_stride;
            const size_t d_off = size_t(h) * dst_head_stride;
            kd.copy_from(pre.k_ws.buf(), dst_head_stride, d_off, s_off);
            vd.copy_from(pre.v_ws.buf(), dst_head_stride, d_off, s_off);
        }
        std::swap(cur_in, cur_out);
    }

    // Step 0 norm_out + proj_out + Euler step.
    std::vector<uint16_t> noise_pred(size_t(seq.target_len) * kLatentChannels);
    {
        const double ta0 = now_s();
        const size_t row_bytes = size_t(kDitHidden) * 2;
        if (aux) {
            tgt.x_a.buf().copy_from(cur_in, size_t(seq.target_len) * row_bytes, 0,
                                    size_t(seq.prefix_len) * row_bytes);
            aux->scale_out.buf().upload(mods.scale_out_p1.data(), size_t(kDitHidden) * 2);
            Bindings in_b = {
                {"x", tgt.x_a.buf()},
                {"scale_p1", aux->scale_out.buf()},
                {"weight", proj_out_w_dev_.buf()},
            };
            Bindings out_b = {{"output", aux->lat_out.buf()}};
            aux->norm_proj->run(in_b, out_b);
            aux->lat_out.buf().download(noise_pred.data(), noise_pred.size() * 2);
        } else {
            std::vector<uint16_t> h_final(size_t(seq.target_len) * kDitHidden);
            cur_in.download(h_final.data(), h_final.size() * 2, size_t(seq.prefix_len) * row_bytes);
            noise_pred = host_norm_proj_out(h_final.data(), seq.target_len, mods.scale_out_p1.data(), aux_view_);
        }
        timing.aux_s += now_s() - ta0;
    }
    {
        const double ts0 = now_s();
        const float dt0 = sigmas[1] - sigmas[0];
        for (size_t i = 0; i < latents_bf16.size(); ++i) {
            latents_bf16[i] = f32_to_bf16(bf16_to_f32(latents_bf16[i]) + dt0 * bf16_to_f32(noise_pred[i]));
        }
        timing.sched_s += now_s() - ts0;
    }
    timing.prefill_s = now_s() - t_pre0;
    progress("dit", 1, steps);

    // 3. Steps 1..steps-1: Target 32-layer loop with resident prefix KV.
    const double t_tgt0 = now_s();
    Bindings tgt_ins;
    tgt_ins["scale1_p1"] = tgt.s1.buf();
    tgt_ins["tanh_gate1"] = tgt.g1.buf();
    tgt_ins["scale2_p1"] = tgt.s2.buf();
    tgt_ins["tanh_gate2"] = tgt.g2.buf();
    tgt_ins["valid_lens"] = tgt.vlens.buf();
    tgt_ins["rope_cache"] = tgt.rope.buf();
    for (const auto &kv : tgt.extra_ws) tgt_ins[kv.first] = kv.second.buf();
    Bindings tgt_outs;

    std::vector<uint16_t> x_tgt_padded;
    if (!aux) x_tgt_padded.assign(size_t(s_target) * kDitHidden, 0);

    for (int step = 1; step < steps; ++step) {
        if (progress.cancel.load()) throw Cancelled();

        // img_in -> tgt.x_a
        {
            const double ta0 = now_s();
            if (aux) {
                std::memset(lat_in_padded.data(), 0, lat_in_padded.size() * 2);
                std::memcpy(lat_in_padded.data(), latents_bf16.data(), latents_bf16.size() * 2);
                aux->lat_in.buf().upload(lat_in_padded.data(), lat_in_padded.size() * 2);
                Bindings in_b = {{"x", aux->lat_in.buf()}, {"weight", img_in_w_dev_.buf()}};
                Bindings out_b = {{"output", tgt.x_a.buf()}};
                aux->img_in->run(in_b, out_b);
            } else {
                auto h = host_img_in(latents_bf16.data(), seq.target_len, aux_view_);
                std::memcpy(x_tgt_padded.data(), h.data(), h.size() * 2);
                tgt.x_a.buf().upload(x_tgt_padded.data(), x_tgt_padded.size() * 2);
            }
            timing.aux_s += now_s() - ta0;
        }

        // Per-step modulation vectors (32 KiB total).
        const size_t m_off = size_t(step) * kDitHidden;
        tgt.s1.buf().upload(mods.scale1_p1.data() + m_off, size_t(kDitHidden) * 2);
        tgt.g1.buf().upload(mods.tanh_gate1.data() + m_off, size_t(kDitHidden) * 2);
        tgt.s2.buf().upload(mods.scale2_p1.data() + m_off, size_t(kDitHidden) * 2);
        tgt.g2.buf().upload(mods.tanh_gate2.data() + m_off, size_t(kDitHidden) * 2);

        Buf t_in = tgt.x_a.buf(), t_out = tgt.x_b.buf();
        for (int b = 0; b < n_blocks; ++b) {
            tgt_ins["x"] = t_in;
            tgt_outs["output"] = t_out;
            tgt_ins["k_prefix"] = k_pfx_[b].buf();
            tgt_ins["v_prefix"] = v_pfx_[b].buf();
            for (const auto &tname : block_tensor_names_) tgt_ins[tname] = block_banks_[b]->get(tname);
            if (lora) {
                for (int li = 0; li < 8; ++li) tgt_ins[kQi21LoraInputs[li]] = lora->block_ab[b][li];
            }
            tgt.model->run(tgt_ins, tgt_outs);
            std::swap(t_in, t_out);
        }

        // norm_out + proj_out
        {
            const double ta0 = now_s();
            if (aux) {
                aux->scale_out.buf().upload(mods.scale_out_p1.data() + m_off, size_t(kDitHidden) * 2);
                Bindings in_b = {
                    {"x", t_in},
                    {"scale_p1", aux->scale_out.buf()},
                    {"weight", proj_out_w_dev_.buf()},
                };
                Bindings out_b = {{"output", aux->lat_out.buf()}};
                aux->norm_proj->run(in_b, out_b);
                aux->lat_out.buf().download(noise_pred.data(), noise_pred.size() * 2);
            } else {
                std::vector<uint16_t> h_final(size_t(seq.target_len) * kDitHidden);
                t_in.download(h_final.data(), h_final.size() * 2);
                noise_pred = host_norm_proj_out(h_final.data(), seq.target_len,
                                                mods.scale_out_p1.data() + m_off, aux_view_);
            }
            timing.aux_s += now_s() - ta0;
        }

        // FlowMatchEuler step
        {
            const double ts0 = now_s();
            const float dt = sigmas[step + 1] - sigmas[step];
            for (size_t i = 0; i < latents_bf16.size(); ++i) {
                latents_bf16[i] = f32_to_bf16(bf16_to_f32(latents_bf16[i]) + dt * bf16_to_f32(noise_pred[i]));
            }
            timing.sched_s += now_s() - ts0;
        }

        progress("dit", step + 1, steps);
    }

    timing.target_s = now_s() - t_tgt0;
    timing.total_s = now_s() - t_all;

    RunStats st;
    st.used_len = seq.used_len;
    st.prefix_len = seq.prefix_len;
    st.target_len = seq.target_len;
    st.s_prefill = s_prefill;
    st.s_target = s_target;
    st.s_prefix = s_prefix;
    st.lora_rank = rank;
    return st;
}

}  // namespace qi21
}  // namespace axd
