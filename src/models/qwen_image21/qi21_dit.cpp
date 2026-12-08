#include "qi21_dit.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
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

    const bool prof = std::getenv("AXD_PROF") != nullptr;
    // 1. One-time host setup: compact txt_in (non-image tokens only), RoPE metadata, cached time modulations.
    const double t_setup0 = now_s();

    int text_only_count = 0;
    for (int i = 0; i < text_len; ++i) {
        if (!image_pad_mask_kept[i]) ++text_only_count;
    }
    std::vector<uint16_t> txt_h;
    if (text_only_count == text_len) {
        txt_h = host_txt_in(prompt_embeds_bf16.data(), text_len, aux_view_);
    } else if (text_only_count > 0) {
        std::vector<uint16_t> text_only_embeds(size_t(text_only_count) * kDitHidden);
        int dst = 0;
        for (int i = 0; i < text_len; ++i) {
            if (image_pad_mask_kept[i]) continue;
            std::memcpy(text_only_embeds.data() + size_t(dst) * kDitHidden,
                        prompt_embeds_bf16.data() + size_t(i) * kDitHidden, size_t(kDitHidden) * 2);
            ++dst;
        }
        txt_h = host_txt_in(text_only_embeds.data(), text_only_count, aux_view_);
    }
    const double t_after_txt = now_s();

    auto seq = compute_dit_rope_and_meta(img_shapes, image_pad_mask_kept);
    if (int(latents_bf16.size()) != seq.target_len * kLatentChannels) {
        fail("Qi21Dit::run: latents_bf16 size mismatch with target_len");
    }
    const double t_after_rope = now_s();

    auto sigmas = compute_sigmas(steps, seq.target_len);
    const std::pair<int, int> mod_key{steps, seq.target_len};
    auto mod_it = mod_cache_.find(mod_key);
    if (mod_it == mod_cache_.end()) {
        std::vector<float> timesteps(static_cast<size_t>(steps));
        for (int s = 0; s < steps; ++s) timesteps[s] = sigmas[s] * 1000.0f;
        mod_it = mod_cache_.emplace(mod_key, host_time_mod_and_norm_out(timesteps, aux_view_)).first;
    }
    const DitModulations &mods = mod_it->second;
    const double t_after_mod = now_s();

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
    const double t_after_tier = now_s();

    // Upload static per-request prefill/target metadata (mod_indices, row_kv_end, rope_cache, valid_lens).
    std::vector<int32_t> mod_idx_arr(size_t(s_prefill), 0);
    for (int i = 0; i < seq.prefix_len; ++i) mod_idx_arr[i] = 1;
    std::vector<int32_t> rke_arr(size_t(s_prefill), 1);
    std::memcpy(rke_arr.data(), seq.row_kv_end.data(), size_t(seq.used_len) * sizeof(int32_t));

    const uint16_t bf16_one = 0x3F80u;
    std::vector<uint16_t> rope_pre(size_t(s_prefill) * 128, 0);
    std::memcpy(rope_pre.data(), seq.rope_bf16.data(), size_t(seq.used_len) * 128 * 2);
    for (int r = seq.used_len; r < s_prefill; ++r) {
        std::fill_n(rope_pre.data() + size_t(r) * 128, 64, bf16_one);
    }

    std::vector<uint16_t> rope_tgt(size_t(s_target) * 128, 0);
    std::memcpy(rope_tgt.data(), seq.rope_bf16.data() + size_t(seq.prefix_len) * 128,
                size_t(seq.target_len) * 128 * 2);
    for (int r = seq.target_len; r < s_target; ++r) {
        std::fill_n(rope_tgt.data() + size_t(r) * 128, 64, bf16_one);
    }

    int32_t vlens[2] = {seq.prefix_len, seq.target_len};
    pre.mod_idx.buf().upload(mod_idx_arr.data(), mod_idx_arr.size() * sizeof(int32_t));
    pre.rke.buf().upload(rke_arr.data(), rke_arr.size() * sizeof(int32_t));
    pre.rope.buf().upload(rope_pre.data(), rope_pre.size() * 2);
    tgt.rope.buf().upload(rope_tgt.data(), rope_tgt.size() * 2);
    tgt.vlens.buf().upload(vlens, sizeof(vlens));
    timing.setup_s = now_s() - t_setup0;
    if (prof) {
        std::fprintf(stderr,
                     "[prof][dit_setup] total=%.3fs txt_in(L=%d/%d)=%.3fs rope_meta=%.3fs time_mod(S=%d)=%.3fs "
                     "tier_load=%.3fs meta_up=%.3fs\n",
                     timing.setup_s, text_only_count, text_len, t_after_txt - t_setup0, t_after_rope - t_after_txt,
                     steps, t_after_mod - t_after_rope, t_after_tier - t_after_mod, now_s() - t_after_tier);
    }

    // 2. Step 0: Prefill over [prefix | target] + extract 32-layer prefix KV directly in CMM.
    if (progress.cancel.load()) throw Cancelled();
    const double t_pre0 = now_s();
    const size_t row_bytes = size_t(kDitHidden) * 2;
    const int n_ref_tokens = int(ref_latents_bf16.size() / kLatentChannels);
    const int n_img_raw = n_ref_tokens + seq.target_len;

    std::vector<uint16_t> lat_in_padded;
    if (seq.target_len < s_target || n_ref_tokens > 0) {
        lat_in_padded.assign(size_t(s_target) * kLatentChannels, 0);
    }

    auto upload_img_chunk_and_run = [&](const uint16_t *src_lat, int n_c) {
        const double ta0 = now_s();
        if (n_c == s_target) {
            aux->lat_in.buf().upload(src_lat, size_t(s_target) * kLatentChannels * 2);
        } else {
            std::memcpy(lat_in_padded.data(), src_lat, size_t(n_c) * kLatentChannels * 2);
            std::memset(lat_in_padded.data() + size_t(n_c) * kLatentChannels, 0,
                        size_t(s_target - n_c) * kLatentChannels * 2);
            aux->lat_in.buf().upload(lat_in_padded.data(), lat_in_padded.size() * 2);
        }
        Bindings in_b = {{"x", aux->lat_in.buf()}, {"weight", img_in_w_dev_.buf()}};
        Bindings out_b = {{"output", tgt.x_a.buf()}};
        aux->img_in->run(in_b, out_b);
        timing.aux_s += now_s() - ta0;
    };

    double tp_imgin_end = t_pre0;
    if (aux) {
        // Zero-D2H assembly into pre.x_a: upload only text runs and D2D-copy NPU img_in outputs per image run.
        int txt_idx = 0;
        int img_idx = 0;
        for (int r = 0; r < seq.used_len;) {
            const uint8_t is_img = seq.expanded_pad_mask[r];
            int r_end = r + 1;
            while (r_end < seq.used_len && seq.expanded_pad_mask[r_end] == is_img) ++r_end;
            const int run_len = r_end - r;
            if (!is_img) {
                if (txt_idx + run_len > text_only_count) fail("Qi21Dit::run: text token run exceeds txt_h");
                pre.x_a.buf().upload(txt_h.data() + size_t(txt_idx) * kDitHidden, size_t(run_len) * row_bytes,
                                     size_t(r) * row_bytes);
                txt_idx += run_len;
            } else {
                int dst_r = r;
                int rem = run_len;
                while (rem > 0) {
                    const bool in_ref = (img_idx < n_ref_tokens);
                    const int avail = in_ref ? (n_ref_tokens - img_idx) : (n_img_raw - img_idx);
                    const int n_c = std::min({s_target, rem, avail});
                    const uint16_t *src_lat = in_ref
                                                  ? (ref_latents_bf16.data() + size_t(img_idx) * kLatentChannels)
                                                  : (latents_bf16.data() + size_t(img_idx - n_ref_tokens) * kLatentChannels);
                    upload_img_chunk_and_run(src_lat, n_c);
                    pre.x_a.buf().copy_from(tgt.x_a.buf(), size_t(n_c) * row_bytes, size_t(dst_r) * row_bytes, 0);
                    dst_r += n_c;
                    img_idx += n_c;
                    rem -= n_c;
                }
            }
            r = r_end;
        }
        if (txt_idx != text_only_count || img_idx != n_img_raw) {
            fail("Qi21Dit::run: step 0 token assembly mismatch");
        }
        if (seq.used_len < s_prefill) {
            pre.x_a.buf().view(size_t(seq.used_len) * row_bytes, size_t(s_prefill - seq.used_len) * row_bytes).fill_zero();
        }
        if (seq.target_len < s_target) {
            tgt.x_a.buf().view(size_t(seq.target_len) * row_bytes, size_t(s_target - seq.target_len) * row_bytes).fill_zero();
        }
        tp_imgin_end = now_s();
    } else {
        std::vector<uint16_t> img_in_raw;
        img_in_raw.reserve(ref_latents_bf16.size() + latents_bf16.size());
        img_in_raw.insert(img_in_raw.end(), ref_latents_bf16.begin(), ref_latents_bf16.end());
        img_in_raw.insert(img_in_raw.end(), latents_bf16.begin(), latents_bf16.end());
        const double ta0 = now_s();
        auto img_h_step0 = host_img_in(img_in_raw.data(), n_img_raw, aux_view_);
        timing.aux_s += now_s() - ta0;
        tp_imgin_end = now_s();

        std::vector<uint16_t> x_pre_padded(size_t(s_prefill) * kDitHidden, 0);
        int txt_idx = 0, img_idx = 0;
        for (int r = 0; r < seq.used_len; ++r) {
            if (!seq.expanded_pad_mask[r]) {
                std::memcpy(x_pre_padded.data() + size_t(r) * kDitHidden,
                            txt_h.data() + size_t(txt_idx++) * kDitHidden, row_bytes);
            } else {
                std::memcpy(x_pre_padded.data() + size_t(r) * kDitHidden,
                            img_h_step0.data() + size_t(img_idx++) * kDitHidden, row_bytes);
            }
        }
        if (txt_idx != text_only_count || img_idx != n_img_raw) fail("Qi21Dit::run: host scatter count mismatch");
        pre.x_a.buf().upload(x_pre_padded.data(), x_pre_padded.size() * 2);
    }

    // Step 0 modulations: [row 0 = step 0 target, row 1 = t=0 prefix (mods row steps)].
    auto upload_pre_mod = [&](DeviceBuffer &dst, const std::vector<uint16_t> &src) {
        std::vector<uint16_t> pair(size_t(2) * kDitHidden);
        std::memcpy(pair.data(), src.data(), row_bytes);
        std::memcpy(pair.data() + kDitHidden, src.data() + size_t(steps) * kDitHidden, row_bytes);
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
    const double tp_scat_end = now_s();
    double tp_pre_exec = 0.0, tp_kv_d2d = 0.0;
    for (int b = 0; b < n_blocks; ++b) {
        pre_ins["x"] = cur_in;
        pre_outs["output"] = cur_out;
        for (const auto &tname : block_tensor_names_) pre_ins[tname] = block_banks_[b]->get(tname);
        if (lora) {
            for (int li = 0; li < 8; ++li) pre_ins[kQi21LoraInputs[li]] = lora->block_ab[b][li];
        }
        const double tb0 = now_s();
        pre.model->run(pre_ins, pre_outs);
        const double tb1 = now_s();
        tp_pre_exec += tb1 - tb0;

        Buf kd = k_pfx_[b].buf(), vd = v_pfx_[b].buf();
        for (int h = 0; h < kDitHeads; ++h) {
            const size_t s_off = size_t(h) * src_head_stride;
            const size_t d_off = size_t(h) * dst_head_stride;
            kd.copy_from(pre.k_ws.buf(), dst_head_stride, d_off, s_off);
            vd.copy_from(pre.v_ws.buf(), dst_head_stride, d_off, s_off);
        }
        tp_kv_d2d += now_s() - tb1;
        std::swap(cur_in, cur_out);
    }

    auto euler_step = [&](float dt, const std::vector<uint16_t> &pred) {
        const size_t n = latents_bf16.size();
        uint16_t *lat = latents_bf16.data();
        const uint16_t *p = pred.data();
        size_t i = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        const float32x4_t vdt = vdupq_n_f32(dt);
        const uint32x4_t v7fff = vdupq_n_u32(0x7FFFu);
        const uint32x4_t vone = vdupq_n_u32(1u);
        for (; i + 8 <= n; i += 8) {
            uint16x8_t lx = vld1q_u16(lat + i);
            uint16x8_t px = vld1q_u16(p + i);
            float32x4_t lf0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(lx)), 16));
            float32x4_t pf0 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(px)), 16));
            float32x4_t lf1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(lx), 16));
            float32x4_t pf1 = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(px), 16));
            uint32x4_t u0 = vreinterpretq_u32_f32(vaddq_f32(lf0, vmulq_f32(vdt, pf0)));
            uint32x4_t u1 = vreinterpretq_u32_f32(vaddq_f32(lf1, vmulq_f32(vdt, pf1)));
            uint32x4_t r0 = vaddq_u32(u0, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u0, 16), vone)));
            uint32x4_t r1 = vaddq_u32(u1, vaddq_u32(v7fff, vandq_u32(vshrq_n_u32(u1, 16), vone)));
            uint16x4_t o0 = vmovn_u32(vshrq_n_u32(r0, 16));
            uint16x4_t o1 = vmovn_u32(vshrq_n_u32(r1, 16));
            vst1q_u16(lat + i, vcombine_u16(o0, o1));
        }
#endif
        for (; i < n; ++i) {
            lat[i] = f32_to_bf16(bf16_to_f32(lat[i]) + dt * bf16_to_f32(p[i]));
        }
    };

    // Step 0 norm_out + proj_out + Euler step.
    std::vector<uint16_t> noise_pred(size_t(seq.target_len) * kLatentChannels);
    {
        const double ta0 = now_s();
        if (aux) {
            tgt.x_a.buf().copy_from(cur_in, size_t(seq.target_len) * row_bytes, 0,
                                    size_t(seq.prefix_len) * row_bytes);
            aux->scale_out.buf().upload(mods.scale_out_p1.data(), row_bytes);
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
        euler_step(sigmas[1] - sigmas[0], noise_pred);
        timing.sched_s += now_s() - ts0;
    }
    timing.prefill_s = now_s() - t_pre0;
    if (prof) {
        std::fprintf(stderr,
                     "[prof][dit_pre] total=%.3fs img_in_d2d=%.3fs mod_up=%.3fs blocks=%.3fs kv_d2d=%.3fs aux_sched=%.3fs\n",
                     timing.prefill_s, tp_imgin_end - t_pre0, tp_scat_end - tp_imgin_end, tp_pre_exec, tp_kv_d2d,
                     timing.prefill_s - (tp_scat_end - t_pre0) - tp_pre_exec - tp_kv_d2d);
    }
    progress("denoise", 1, steps);

    // 3. Steps 1..steps-1: Target 32-layer loop with pre-built per-block Bindings & resident prefix KV.
    const double t_tgt0 = now_s();
    Bindings tgt_base;
    tgt_base["scale1_p1"] = tgt.s1.buf();
    tgt_base["tanh_gate1"] = tgt.g1.buf();
    tgt_base["scale2_p1"] = tgt.s2.buf();
    tgt_base["tanh_gate2"] = tgt.g2.buf();
    tgt_base["valid_lens"] = tgt.vlens.buf();
    tgt_base["rope_cache"] = tgt.rope.buf();
    for (const auto &kv : tgt.extra_ws) tgt_base[kv.first] = kv.second.buf();

    std::vector<Bindings> tgt_block_ins(static_cast<size_t>(n_blocks));
    std::vector<Bindings> tgt_block_outs(static_cast<size_t>(n_blocks));
    {
        Buf t_in = tgt.x_a.buf(), t_out = tgt.x_b.buf();
        for (int b = 0; b < n_blocks; ++b) {
            Bindings ins = tgt_base;
            ins["x"] = t_in;
            ins["k_prefix"] = k_pfx_[b].buf();
            ins["v_prefix"] = v_pfx_[b].buf();
            for (const auto &tname : block_tensor_names_) ins[tname] = block_banks_[b]->get(tname);
            if (lora) {
                for (int li = 0; li < 8; ++li) ins[kQi21LoraInputs[li]] = lora->block_ab[b][li];
            }
            tgt_block_ins[b] = std::move(ins);
            tgt_block_outs[b] = {{"output", t_out}};
            std::swap(t_in, t_out);
        }
    }
    const Buf final_t_in = (n_blocks % 2 == 0) ? tgt.x_a.buf() : tgt.x_b.buf();

    Bindings aux_img_in_b, aux_img_out_b, aux_norm_in_b, aux_norm_out_b;
    if (aux) {
        aux_img_in_b = {{"x", aux->lat_in.buf()}, {"weight", img_in_w_dev_.buf()}};
        aux_img_out_b = {{"output", tgt.x_a.buf()}};
        aux_norm_in_b = {{"x", final_t_in}, {"scale_p1", aux->scale_out.buf()}, {"weight", proj_out_w_dev_.buf()}};
        aux_norm_out_b = {{"output", aux->lat_out.buf()}};
    }

    std::vector<uint16_t> x_tgt_padded;
    if (!aux) x_tgt_padded.assign(size_t(s_target) * kDitHidden, 0);

    double tt_imgin = 0.0, tt_modup = 0.0, tt_exec = 0.0, tt_norm = 0.0, tt_euler = 0.0;
    for (int step = 1; step < steps; ++step) {
        if (progress.cancel.load()) throw Cancelled();

        // img_in -> tgt.x_a
        {
            const double ta0 = now_s();
            if (aux) {
                if (seq.target_len == s_target) {
                    aux->lat_in.buf().upload(latents_bf16.data(), latents_bf16.size() * 2);
                } else {
                    std::memcpy(lat_in_padded.data(), latents_bf16.data(), latents_bf16.size() * 2);
                    std::memset(lat_in_padded.data() + latents_bf16.size(), 0,
                                (lat_in_padded.size() - latents_bf16.size()) * 2);
                    aux->lat_in.buf().upload(lat_in_padded.data(), lat_in_padded.size() * 2);
                }
                aux->img_in->run(aux_img_in_b, aux_img_out_b);
            } else {
                auto h = host_img_in(latents_bf16.data(), seq.target_len, aux_view_);
                std::memcpy(x_tgt_padded.data(), h.data(), h.size() * 2);
                tgt.x_a.buf().upload(x_tgt_padded.data(), x_tgt_padded.size() * 2);
            }
            const double dta = now_s() - ta0;
            timing.aux_s += dta;
            tt_imgin += dta;
        }

        // Per-step modulation vectors (32 KiB total).
        const double tm0 = now_s();
        const size_t m_off = size_t(step) * kDitHidden;
        tgt.s1.buf().upload(mods.scale1_p1.data() + m_off, row_bytes);
        tgt.g1.buf().upload(mods.tanh_gate1.data() + m_off, row_bytes);
        tgt.s2.buf().upload(mods.scale2_p1.data() + m_off, row_bytes);
        tgt.g2.buf().upload(mods.tanh_gate2.data() + m_off, row_bytes);
        tt_modup += now_s() - tm0;

        const double tbe0 = now_s();
        for (int b = 0; b < n_blocks; ++b) {
            tgt.model->run(tgt_block_ins[b], tgt_block_outs[b]);
        }
        tt_exec += now_s() - tbe0;

        // norm_out + proj_out
        {
            const double ta0 = now_s();
            if (aux) {
                aux->scale_out.buf().upload(mods.scale_out_p1.data() + m_off, row_bytes);
                aux->norm_proj->run(aux_norm_in_b, aux_norm_out_b);
                aux->lat_out.buf().download(noise_pred.data(), noise_pred.size() * 2);
            } else {
                std::vector<uint16_t> h_final(size_t(seq.target_len) * kDitHidden);
                final_t_in.download(h_final.data(), h_final.size() * 2);
                noise_pred = host_norm_proj_out(h_final.data(), seq.target_len,
                                                mods.scale_out_p1.data() + m_off, aux_view_);
            }
            const double dtn = now_s() - ta0;
            timing.aux_s += dtn;
            tt_norm += dtn;
        }

        // FlowMatchEuler step
        {
            const double ts0 = now_s();
            euler_step(sigmas[step + 1] - sigmas[step], noise_pred);
            const double dte = now_s() - ts0;
            timing.sched_s += dte;
            tt_euler += dte;
        }

        progress("denoise", step + 1, steps);
    }

    timing.target_s = now_s() - t_tgt0;
    if (prof) {
        std::fprintf(stderr,
                     "[prof][dit_tgt] total=%.3fs img_in=%.3fs mod_up=%.3fs blocks=%.3fs norm_proj=%.3fs euler=%.3fs\n",
                     timing.target_s, tt_imgin, tt_modup, tt_exec, tt_norm, tt_euler);
    }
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
