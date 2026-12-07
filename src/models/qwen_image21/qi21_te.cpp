#include "qi21_te.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>

#include "common.hpp"

namespace axd {
namespace qi21 {

namespace {

int open_ro(const std::string &path, size_t &size_out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + path);
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        ::close(fd);
        fail("cannot stat " + path);
    }
    size_out = size_t(st.st_size);
    return fd;
}

}  // namespace

// =========================================================================
// Qi21VisionEncoder
// =========================================================================

bool Qi21VisionEncoder::available(const ModelDir &dir) {
    return dir.has_axmodel("vit-patch-embed") && dir.has_axmodel("vit-merger-main") &&
           dir.has_axmodel("vit-merger-ds") && !dir.tiers("vit-block", "padded ").empty() &&
           dir.exists("vit/pos_embed.safetensors");
}

Qi21VisionEncoder::Qi21VisionEncoder(const ModelDir &dir) : dir_(dir) {
    tier_paths_ = dir_.tiers("vit-block", "padded ");
    for (auto &kv : tier_paths_) sorted_tiers_.push_back(kv.first);
    std::sort(sorted_tiers_.begin(), sorted_tiers_.end());
}

Qi21VisionEncoder::~Qi21VisionEncoder() {
    active_tier_.reset();
    k_pe_.reset();
    k_mm_.reset();
    k_md_.reset();
    weights_.reset();
}

void Qi21VisionEncoder::ensure_loaded() {
    if (loaded_) return;
    double t0 = now_s();

    pos_st_ = std::make_unique<SafeTensors>(dir_.file("vit/pos_embed.safetensors"));
    pos_st_->read_all();
    const auto &pv = pos_st_->get("pos_embed");
    if (pv.dtype != "BF16" || pv.shape.size() != 2 || pv.shape[1] != kVitHidden) {
        fail("vit/pos_embed.safetensors: unexpected pos_embed shape/dtype");
    }
    pos_embed_ = reinterpret_cast<const uint16_t *>(pv.data);
    num_pos_ = int(pv.shape[0]);

    k_pe_ = std::make_unique<Model>(dir_.axmodel("vit-patch-embed"));
    k_mm_ = std::make_unique<Model>(dir_.axmodel("vit-merger-main"));
    k_md_ = std::make_unique<Model>(dir_.axmodel("vit-merger-ds"));

    weights_ = std::make_unique<TensorBank>("qi21-vit-weights");
    std::vector<int> fds;
    auto close_all = [&]() {
        for (int fd : fds) ::close(fd);
        fds.clear();
    };
    try {
        auto add_w = [&](const std::string &key, const std::string &filename, size_t expected_sz) {
            size_t sz = 0;
            std::string p = dir_.file("vit/weights/" + filename);
            int fd = open_ro(p, sz);
            fds.push_back(fd);
            if (expected_sz > 0 && sz != expected_sz) {
                fail("ViT weight " + p + " size " + std::to_string(sz) + " != expected " +
                     std::to_string(expected_sz));
            }
            weights_->add_file(key, fd, 0, sz);
        };

        add_w("patch_embed.w", "patch_embed.w.bin", k_pe_->input_size("w_patch"));
        add_w("patch_embed.b", "patch_embed.b.bin", k_pe_->input_size("b_patch"));

        static const char *const kBlkFields[] = {
            "ln1_w", "ln1_b", "w_qkv", "b_qkv", "w_o", "b_o",
            "ln2_w", "ln2_b", "w_up", "b_up", "w_down", "b_down",
        };
        for (int l = 0; l < kVitDepth; ++l) {
            std::string pf = "blk" + std::to_string(l) + ".";
            for (const char *f : kBlkFields) {
                add_w(pf + f, pf + f + ".bin", 0);
            }
        }

        static const char *const kMrgFields[] = {"post_w", "post_b", "w0", "b0", "w2", "b2"};
        for (const char *f : kMrgFields) {
            add_w(std::string("merger_main.") + f, std::string("merger_main.") + f + ".bin", k_mm_->input_size(f));
        }
        for (int j = 0; j < 3; ++j) {
            std::string pf = "merger_ds" + std::to_string(j) + ".";
            for (const char *f : kMrgFields) {
                add_w(pf + f, pf + f + ".bin", k_md_->input_size(f));
            }
        }

        materialize_parallel({weights_.get()}, 6);
    } catch (...) {
        close_all();
        throw;
    }
    close_all();

    px_chunk_ = DeviceBuffer(k_pe_->input_size("px"), "qi21-vit-px");
    pos_chunk_ = DeviceBuffer(k_pe_->input_size("pos"), "qi21-vit-pos");
    mrg_out_chunk_ = DeviceBuffer(k_mm_->output_size("out"), "qi21-vit-mrg-out");
    nblk_buf_ = DeviceBuffer(4, "qi21-vit-nblk");

    loaded_ = true;
    AXD_LOG("ViT loaded in %.2f s (weights %.1f MiB)", now_s() - t0, weights_->bytes() / 1048576.0);
}

Qi21VisionEncoder::BlockTier &Qi21VisionEncoder::get_block_tier(int n_tier) {
    if (active_tier_ && active_tier_->n_tier == n_tier) return *active_tier_;
    active_tier_.reset();
    auto t = std::make_unique<BlockTier>();
    t->n_tier = n_tier;
    t->model = std::make_unique<Model>(tier_paths_.at(n_tier));
    const size_t x_bytes = t->model->input_size("x_in");
    t->x_ping = DeviceBuffer(x_bytes, "qi21-vit-x0");
    t->x_pong = DeviceBuffer(x_bytes, "qi21-vit-x1");
    for (int j = 0; j < 3; ++j) {
        t->ds_snap[j] = DeviceBuffer(x_bytes, "qi21-vit-ds" + std::to_string(j));
    }
    t->cos_buf = DeviceBuffer(t->model->input_size("cos"), "qi21-vit-cos");
    t->sin_buf = DeviceBuffer(t->model->input_size("sin"), "qi21-vit-sin");
    t->kmask_buf = DeviceBuffer(t->model->input_size("kmask"), "qi21-vit-kmask");
    active_tier_ = std::move(t);
    return *active_tier_;
}

VitFeatures Qi21VisionEncoder::encode(const Image &ref_img_aligned) {
    ensure_loaded();

    std::array<int, 3> grid = {1, 0, 0};
    auto px = vit_pixel_values_bf16(ref_img_aligned, grid);
    const int gh = grid[1];
    const int gw = grid[2];
    const int real_rows = gh * gw;
    const int real_tokens = real_rows / (kVitMerge * kVitMerge);
    const int n_chunks = (real_rows + kVitChunkM - 1) / kVitChunkM;
    const int n_tier = pick_tier_1d(sorted_tiers_, std::max(real_rows, n_chunks * kVitChunkM), "vit-block");

    auto host_in = vit_pos_and_rope(pos_embed_, num_pos_, gh, gw);
    auto km = vit_build_kmask(n_tier, real_rows);

    BlockTier &bt = get_block_tier(n_tier);

    // Pad cos / sin to n_tier and upload along with kmask and nblk.
    constexpr int kHalf = kVitHeadDim / 2;  // 36
    std::vector<uint16_t> cos_pad(size_t(n_tier) * kHalf, 0);
    std::vector<uint16_t> sin_pad(size_t(n_tier) * kHalf, 0);
    std::memcpy(cos_pad.data(), host_in.cos_t.data(), host_in.cos_t.size() * 2);
    std::memcpy(sin_pad.data(), host_in.sin_t.data(), host_in.sin_t.size() * 2);
    bt.cos_buf.buf().upload(cos_pad.data(), cos_pad.size() * 2);
    bt.sin_buf.buf().upload(sin_pad.data(), sin_pad.size() * 2);
    bt.kmask_buf.buf().upload(km.kmask.data(), km.kmask.size() * 2);
    nblk_buf_.buf().upload(&km.nblk_active, sizeof(int32_t));

    // Zero x_ping padding tail beyond n_chunks * CHUNK_M.
    const size_t x_cb = size_t(kVitChunkM) * kVitHidden * 2;
    const size_t filled_bytes = size_t(n_chunks) * x_cb;
    if (filled_bytes < bt.x_ping.size()) {
        bt.x_ping.buf().view(filled_bytes, bt.x_ping.size() - filled_bytes).fill_zero();
    }

    // 1. Patch embed (n_chunks x 512) directly into x_ping slices (zero-copy).
    std::vector<uint16_t> px_tmp(size_t(kVitChunkM) * kVitPatchWidth);
    std::vector<uint16_t> pos_tmp(size_t(kVitChunkM) * kVitHidden);
    for (int c = 0; c < n_chunks; ++c) {
        const int row0 = c * kVitChunkM;
        const int cnt = std::min(kVitChunkM, real_rows - row0);
        std::memset(px_tmp.data(), 0, px_tmp.size() * 2);
        std::memset(pos_tmp.data(), 0, pos_tmp.size() * 2);
        std::memcpy(px_tmp.data(), px.data() + size_t(row0) * kVitPatchWidth, size_t(cnt) * kVitPatchWidth * 2);
        std::memcpy(pos_tmp.data(), host_in.pos.data() + size_t(row0) * kVitHidden, size_t(cnt) * kVitHidden * 2);
        px_chunk_.buf().upload(px_tmp.data(), px_tmp.size() * 2);
        pos_chunk_.buf().upload(pos_tmp.data(), pos_tmp.size() * 2);

        Bindings ins = {
            {"px", px_chunk_.buf()},
            {"pos", pos_chunk_.buf()},
            {"w_patch", weights_->get("patch_embed.w")},
            {"b_patch", weights_->get("patch_embed.b")},
        };
        Bindings outs = {{"x_out", bt.x_ping.buf().view(size_t(c) * x_cb, x_cb)}};
        k_pe_->run(ins, outs);
    }

    // 2. 27 ViT blocks with zero-copy ping-pong & direct deepstack capture at layers 8, 16, 24.
    Buf cur = bt.x_ping.buf();
    static const char *const kBlkFields[] = {
        "ln1_w", "ln1_b", "w_qkv", "b_qkv", "w_o", "b_o",
        "ln2_w", "ln2_b", "w_up", "b_up", "w_down", "b_down",
    };
    for (int l = 0; l < kVitDepth; ++l) {
        Buf nxt;
        if (l == 8) nxt = bt.ds_snap[0].buf();
        else if (l == 16) nxt = bt.ds_snap[1].buf();
        else if (l == 24) nxt = bt.ds_snap[2].buf();
        else nxt = (cur.ptr == bt.x_ping.buf().ptr) ? bt.x_pong.buf() : bt.x_ping.buf();

        std::string pf = "blk" + std::to_string(l) + ".";
        Bindings ins = {
            {"x_in", cur},
            {"cos", bt.cos_buf.buf()},
            {"sin", bt.sin_buf.buf()},
            {"kmask", bt.kmask_buf.buf()},
            {"nblk", nblk_buf_.buf()},
        };
        for (const char *f : kBlkFields) ins[f] = weights_->get(pf + f);
        Bindings outs = {{"x_out", nxt}};
        bt.model->run(ins, outs);
        cur = nxt;
    }

    // 3. Mergers (output FP32 [128, 4096] per chunk -> converted to BF16 [real_tokens, 4096]).
    VitFeatures feat;
    feat.grid = grid;
    feat.tokens = real_tokens;
    feat.main_bf16.resize(size_t(real_tokens) * kTextHidden);
    for (int j = 0; j < 3; ++j) feat.ds_bf16[j].resize(size_t(real_tokens) * kTextHidden);

    constexpr int kChunkTokens = kVitChunkM / (kVitMerge * kVitMerge);  // 128
    std::vector<float> fp32_tmp(size_t(kChunkTokens) * kTextHidden);

    auto run_merger = [&](Model &km, const std::string &w_prefix, Buf x_src, std::vector<uint16_t> &dst_bf16) {
        static const char *const kMrgFields[] = {"post_w", "post_b", "w0", "b0", "w2", "b2"};
        Bindings ins;
        for (const char *f : kMrgFields) ins[f] = weights_->get(w_prefix + f);
        Bindings outs = {{"out", mrg_out_chunk_.buf()}};
        for (int c = 0; c < n_chunks; ++c) {
            ins["x_in"] = x_src.view(size_t(c) * x_cb, x_cb);
            km.run(ins, outs);
            mrg_out_chunk_.buf().download(fp32_tmp.data(), fp32_tmp.size() * sizeof(float));
            const int tok0 = c * kChunkTokens;
            const int cnt = std::min(kChunkTokens, real_tokens - tok0);
            if (cnt <= 0) break;
            const size_t n_elem = size_t(cnt) * kTextHidden;
            uint16_t *dst = dst_bf16.data() + size_t(tok0) * kTextHidden;
            for (size_t i = 0; i < n_elem; ++i) dst[i] = f32_to_bf16(fp32_tmp[i]);
        }
    };

    for (int j = 0; j < 3; ++j) {
        run_merger(*k_md_, "merger_ds" + std::to_string(j) + ".", bt.ds_snap[j].buf(), feat.ds_bf16[j]);
    }
    run_merger(*k_mm_, "merger_main.", cur, feat.main_bf16);

    return feat;
}

// =========================================================================
// Qi21TextEncoder
// =========================================================================

Qi21TextEncoder::Qi21TextEncoder(const ModelDir &dir) {
    emb_st_ = std::make_unique<SafeTensors>(dir.file("text_encoder/embed_tokens.safetensors"));
    const auto &ev = emb_st_->get("embed_tokens");
    if (ev.dtype != "BF16" || ev.shape.size() != 2 || ev.shape[1] != kTextHidden) {
        fail("text_encoder/embed_tokens.safetensors: unexpected shape/dtype");
    }
    embed_tokens_ = reinterpret_cast<const uint16_t *>(ev.data);
    vocab_size_ = int(ev.shape[0]);

    if (dir.exists("text_encoder/prefix3.safetensors")) {
        prefix3_st_ = std::make_unique<SafeTensors>(dir.file("text_encoder/prefix3.safetensors"));
        prefix3_st_->read_all();
        const auto &p3 = prefix3_st_->get("prefix3");
        if (p3.dtype != "BF16" || p3.shape.size() != 2 || p3.shape[0] != 3 || p3.shape[1] != kTextHidden) {
            fail("text_encoder/prefix3.safetensors: expected [3, 4096] BF16");
        }
        prefix3_.resize(size_t(3) * kTextHidden);
        std::memcpy(prefix3_.data(), p3.data, prefix3_.size() * 2);
    }

    k_pre_ = std::make_unique<Model>(dir.axmodel("text-prefill"));

    // Cap each TensorBank shard at 2 GiB so FP8 36-layer banks (~6.47 GiB total) stay well
    // below AXCL's 4 GiB single-allocation limit and parallelize cleanly across threads.
    constexpr size_t kMaxWeightBankBytes = size_t(2) << 30;
    std::vector<std::vector<std::string>> shard_names;
    size_t total_weight_bytes = 0;

    std::vector<int> fds;
    auto close_all = [&]() {
        for (int fd : fds) ::close(fd);
        fds.clear();
    };
    try {
        for (const auto &name : k_pre_->input_names()) {
            const size_t expected = k_pre_->input_size(name);
            if (name == "g0_b0_kv") {
                kv_ = DeviceBuffer(expected, "qi21-llm-kv");
            } else if (name.rfind("g0_b0_", 0) == 0) {
                size_t fsz = 0;
                std::string p = dir.file("text_encoder/weights/" + name + ".bin");
                int fd = open_ro(p, fsz);
                fds.push_back(fd);
                if (fsz != expected) {
                    fail("LLM weight " + p + " size " + std::to_string(fsz) + " != expected " +
                         std::to_string(expected));
                }
                if (weight_banks_.empty() ||
                    (weight_banks_.back()->bytes() > 0 &&
                     weight_banks_.back()->bytes() + fsz + 256 > kMaxWeightBankBytes)) {
                    const size_t idx = weight_banks_.size();
                    weight_banks_.push_back(
                        std::make_unique<TensorBank>("qi21-llm-weights-" + std::to_string(idx)));
                    shard_names.emplace_back();
                }
                weight_banks_.back()->add_file(name, fd, 0, fsz);
                shard_names.back().push_back(name);
                weight_names_.push_back(name);
                total_weight_bytes += fsz;
            }
        }
        std::vector<TensorBank *> bank_ptrs;
        bank_ptrs.reserve(weight_banks_.size());
        for (auto &bank : weight_banks_) bank_ptrs.push_back(bank.get());
        materialize_parallel(bank_ptrs, 6);
        for (size_t i = 0; i < weight_banks_.size(); ++i) {
            for (const auto &wname : shard_names[i]) {
                weight_bufs_[wname] = weight_banks_[i]->get(wname);
            }
        }
    } catch (...) {
        close_all();
        throw;
    }
    close_all();
    AXD_LOG("qi21_te: loaded %zu LLM weight tensors in %zu bank shards (%.2f GiB, prefix3=%s)",
            weight_names_.size(), weight_banks_.size(),
            double(total_weight_bytes) / double(size_t(1) << 30),
            prefix3_.empty() ? "off" : "on");

    x_buf_ = DeviceBuffer(k_pre_->input_size("x"), "qi21-llm-x");
    pos_buf_ = DeviceBuffer(k_pre_->input_size("position_ids"), "qi21-llm-pos");
    indptr_buf_ = DeviceBuffer(k_pre_->input_size("indptr"), "qi21-llm-indptr");
    indices_buf_ = DeviceBuffer(k_pre_->input_size("indices"), "qi21-llm-indices");
    last_buf_ = DeviceBuffer(k_pre_->input_size("last_page_len"), "qi21-llm-last");
    loc_buf_ = DeviceBuffer(k_pre_->input_size("cache_location"), "qi21-llm-loc");
    ds_buf_ = DeviceBuffer(k_pre_->input_size("deepstack"), "qi21-llm-ds");
    ds_run_buf_ = DeviceBuffer(k_pre_->input_size("ds_run"), "qi21-llm-dsrun");
    cos_buf_ = DeviceBuffer(k_pre_->input_size("cos"), "qi21-llm-cos");
    sin_buf_ = DeviceBuffer(k_pre_->input_size("sin"), "qi21-llm-sin");
    has_valid_tokens_ = k_pre_->has_input("valid_tokens");
    if (has_valid_tokens_) {
        vt_buf_ = DeviceBuffer(k_pre_->input_size("valid_tokens"), "qi21-llm-vt");
    }
    out_buf_ = DeviceBuffer(k_pre_->output_size("output"), "qi21-llm-out");

    // Initialize constant tables matching te_board_runner.cpp.
    std::vector<int32_t> pos_init(kTextRowsPerPage);
    for (int r = 0; r < kTextRowsPerPage; ++r) pos_init[r] = r;
    pos_buf_.buf().upload(pos_init.data(), pos_init.size() * sizeof(int32_t));

    std::vector<int32_t> idx_init(kTextMaxPages);
    for (int p = 0; p < kTextMaxPages; ++p) idx_init[p] = p;
    indices_buf_.buf().upload(idx_init.data(), idx_init.size() * sizeof(int32_t));

    int32_t zero_i32 = 0;
    last_buf_.buf().upload(&zero_i32, sizeof(int32_t));

    uint16_t bf16_one = 0x3F80u;
    ds_run_buf_.buf().upload(&bf16_one, sizeof(uint16_t));
}

Qi21TextEncoder::~Qi21TextEncoder() {
    k_pre_.reset();
    weight_bufs_.clear();
    weight_banks_.clear();
}

std::vector<uint16_t> Qi21TextEncoder::encode(const std::vector<int32_t> &ids,
                                              const std::vector<float> &cos_all,
                                              const std::vector<float> &sin_all,
                                              const std::vector<uint8_t> *vis_mask,
                                              const uint16_t *vit_main_bf16,
                                              const uint16_t *vit_ds0_bf16,
                                              const uint16_t *vit_ds1_bf16,
                                              const uint16_t *vit_ds2_bf16,
                                              int vit_total_tokens) {
    const int seq_len = int(ids.size());
    if (seq_len <= kDropIdx || seq_len > kTextMaxTokens) {
        fail("Qi21TextEncoder::encode: seq_len=" + std::to_string(seq_len) + " out of valid range");
    }
    if (cos_all.size() != size_t(seq_len) * kTextHalfHeadDim ||
        sin_all.size() != size_t(seq_len) * kTextHalfHeadDim) {
        fail("Qi21TextEncoder::encode: cos/sin size mismatch");
    }

    const size_t row_bytes = size_t(kTextHidden) * sizeof(uint16_t);
    std::vector<uint16_t> embeds(size_t(seq_len) * kTextHidden);
    std::vector<uint16_t> ds0, ds1, ds2;
    const bool has_vis = (vis_mask != nullptr && vit_main_bf16 != nullptr && vit_total_tokens > 0);
    if (has_vis) {
        if (int(vis_mask->size()) != seq_len) fail("Qi21TextEncoder::encode: vis_mask size mismatch");
        ds0.assign(size_t(seq_len) * kTextHidden, 0);
        ds1.assign(size_t(seq_len) * kTextHidden, 0);
        ds2.assign(size_t(seq_len) * kTextHidden, 0);
    }

    int vi = 0;
    for (int t = 0; t < seq_len; ++t) {
        if (has_vis && (*vis_mask)[t]) {
            if (vi >= vit_total_tokens) fail("Qi21TextEncoder::encode: vis_mask exceeds vit_total_tokens");
            std::memcpy(embeds.data() + size_t(t) * kTextHidden, vit_main_bf16 + size_t(vi) * kTextHidden, row_bytes);
            if (vit_ds0_bf16) {
                std::memcpy(ds0.data() + size_t(t) * kTextHidden, vit_ds0_bf16 + size_t(vi) * kTextHidden, row_bytes);
            }
            if (vit_ds1_bf16) {
                std::memcpy(ds1.data() + size_t(t) * kTextHidden, vit_ds1_bf16 + size_t(vi) * kTextHidden, row_bytes);
            }
            if (vit_ds2_bf16) {
                std::memcpy(ds2.data() + size_t(t) * kTextHidden, vit_ds2_bf16 + size_t(vi) * kTextHidden, row_bytes);
            }
            ++vi;
        } else {
            int32_t tok = ids[t];
            if (tok < 0 || tok >= vocab_size_) fail("Qi21TextEncoder::encode: token id out of vocab range");
            std::memcpy(embeds.data() + size_t(t) * kTextHidden, embed_tokens_ + size_t(tok) * kTextHidden, row_bytes);
        }
    }
    if (has_vis && vi != vit_total_tokens) {
        fail("Qi21TextEncoder::encode: vis_mask count " + std::to_string(vi) + " != vit_total_tokens " +
             std::to_string(vit_total_tokens));
    }

    Bindings ins;
    for (const auto &wname : weight_names_) ins[wname] = weight_bufs_.at(wname);
    ins["g0_b0_kv"] = kv_.buf();
    ins["x"] = x_buf_.buf();
    ins["position_ids"] = pos_buf_.buf();
    ins["indptr"] = indptr_buf_.buf();
    ins["indices"] = indices_buf_.buf();
    ins["last_page_len"] = last_buf_.buf();
    ins["cache_location"] = loc_buf_.buf();
    ins["deepstack"] = ds_buf_.buf();
    ins["ds_run"] = ds_run_buf_.buf();
    ins["cos"] = cos_buf_.buf();
    ins["sin"] = sin_buf_.buf();
    if (has_valid_tokens_) ins["valid_tokens"] = vt_buf_.buf();
    Bindings outs = {{"output", out_buf_.buf()}};

    const int n_pages = (seq_len + kTextRowsPerPage - 1) / kTextRowsPerPage;
    std::vector<uint16_t> hidden_all(size_t(seq_len) * kTextHidden);
    std::vector<uint16_t> x_page(size_t(kTextRowsPerPage) * kTextHidden);
    std::vector<float> cos_page(size_t(kTextRowsPerPage) * kTextHalfHeadDim);
    std::vector<float> sin_page(size_t(kTextRowsPerPage) * kTextHalfHeadDim);
    const size_t plane_elems = size_t(kTextRowsPerPage) * kTextHidden;
    std::vector<uint16_t> ds_planes(5 * plane_elems, 0);

    if (!has_vis) {
        ds_buf_.buf().fill_zero();
    }

    for (int p = 0; p < n_pages; ++p) {
        const int off = p * kTextRowsPerPage;
        const int rows = std::min(kTextRowsPerPage, seq_len - off);
        for (int r = 0; r < kTextRowsPerPage; ++r) {
            const int s = (r < rows) ? (off + r) : (off + (r % rows));
            std::memcpy(x_page.data() + size_t(r) * kTextHidden, embeds.data() + size_t(s) * kTextHidden, row_bytes);
            std::memcpy(cos_page.data() + size_t(r) * kTextHalfHeadDim,
                        cos_all.data() + size_t(s) * kTextHalfHeadDim, kTextHalfHeadDim * sizeof(float));
            std::memcpy(sin_page.data() + size_t(r) * kTextHalfHeadDim,
                        sin_all.data() + size_t(s) * kTextHalfHeadDim, kTextHalfHeadDim * sizeof(float));
        }
        x_buf_.buf().upload(x_page.data(), x_page.size() * 2);
        cos_buf_.buf().upload(cos_page.data(), cos_page.size() * sizeof(float));
        sin_buf_.buf().upload(sin_page.data(), sin_page.size() * sizeof(float));

        if (has_vis) {
            const uint16_t *dss[3] = {ds0.data(), ds1.data(), ds2.data()};
            for (int j = 0; j < 3; ++j) {
                uint16_t *dst_plane = ds_planes.data() + size_t(j + 1) * plane_elems;
                for (int r = 0; r < kTextRowsPerPage; ++r) {
                    const int s = (r < rows) ? (off + r) : (off + (r % rows));
                    std::memcpy(dst_plane + size_t(r) * kTextHidden, dss[j] + size_t(s) * kTextHidden, row_bytes);
                }
            }
            ds_buf_.buf().upload(ds_planes.data(), ds_planes.size() * 2);
        }

        int32_t ind[2] = {0, p};
        indptr_buf_.buf().upload(ind, sizeof(ind));
        int32_t loc[2] = {p, 0};
        loc_buf_.buf().upload(loc, sizeof(loc));
        if (has_valid_tokens_) {
            int32_t vt = rows;
            vt_buf_.buf().upload(&vt, sizeof(vt));
        }

        k_pre_->run(ins, outs);
        out_buf_.buf().download(hidden_all.data() + size_t(off) * kTextHidden, size_t(rows) * row_bytes);
    }

    const int kept_len = seq_len - kDropIdx;
    std::vector<uint16_t> kept(size_t(kept_len) * kTextHidden);
    std::memcpy(kept.data(), hidden_all.data() + size_t(kDropIdx) * kTextHidden, size_t(kept_len) * row_bytes);
    if (!prefix3_.empty()) {
        const int fix_rows = std::min(3, kept_len);
        std::memcpy(kept.data(), prefix3_.data(), size_t(fix_rows) * row_bytes);
    }
    return kept;
}

}  // namespace qi21
}  // namespace axd
