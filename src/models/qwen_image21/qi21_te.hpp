// Qwen-Image-2.1 Text Encoder (Qwen3-VL-8B FP8/NVFP4 headless prefill) and Vision Encoder (modular BF16 ViT).
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"
#include "qi21_host.hpp"
#include "safetensors.hpp"

namespace axd {
namespace qi21 {

struct VitFeatures {
    std::array<int, 3> grid = {1, 0, 0};  // {1, gh, gw}
    int tokens = 0;                       // (gh/2)*(gw/2)
    std::vector<uint16_t> main_bf16;      // [tokens, 4096] BF16
    std::array<std::vector<uint16_t>, 3> ds_bf16;  // 3 x [tokens, 4096] BF16
};

class Qi21VisionEncoder {
public:
    explicit Qi21VisionEncoder(const ModelDir &dir);
    ~Qi21VisionEncoder();

    static bool available(const ModelDir &dir);
    void ensure_loaded();
    VitFeatures encode(const Image &ref_img_aligned);

private:
    struct BlockTier {
        int n_tier = 0;
        std::unique_ptr<Model> model;
        DeviceBuffer x_ping, x_pong;
        DeviceBuffer ds_snap[3];
        DeviceBuffer cos_buf, sin_buf, kmask_buf;
    };

    BlockTier &get_block_tier(int n_tier);

    const ModelDir &dir_;
    bool loaded_ = false;
    std::map<int, std::string> tier_paths_;
    std::vector<int> sorted_tiers_;

    std::unique_ptr<SafeTensors> pos_st_;
    const uint16_t *pos_embed_ = nullptr;
    int num_pos_ = 0;

    std::unique_ptr<TensorBank> weights_;
    std::unique_ptr<Model> k_pe_, k_mm_, k_md_;
    DeviceBuffer px_chunk_, pos_chunk_, mrg_out_chunk_, nblk_buf_;

    std::unique_ptr<BlockTier> active_tier_;
};

class Qi21TextEncoder {
public:
    explicit Qi21TextEncoder(const ModelDir &dir);
    ~Qi21TextEncoder();

    int max_tokens() const { return kTextMaxTokens; }

    // Encodes token IDs with 3D M-RoPE cos/sin and optional vision features (for edit mode).
    // Drops the first kDropIdx (14) system-prompt rows and applies optional prefix3 correction (NVFP4 only).
    // Returns [seq_len - kDropIdx, 4096] BF16.
    std::vector<uint16_t> encode(const std::vector<int32_t> &ids,
                                 const std::vector<float> &cos_all,
                                 const std::vector<float> &sin_all,
                                 const std::vector<uint8_t> *vis_mask = nullptr,
                                 const uint16_t *vit_main_bf16 = nullptr,
                                 const uint16_t *vit_ds0_bf16 = nullptr,
                                 const uint16_t *vit_ds1_bf16 = nullptr,
                                 const uint16_t *vit_ds2_bf16 = nullptr,
                                 int vit_total_tokens = 0);

private:
    std::unique_ptr<SafeTensors> emb_st_;
    const uint16_t *embed_tokens_ = nullptr;
    int vocab_size_ = 0;

    std::unique_ptr<SafeTensors> prefix3_st_;
    std::vector<uint16_t> prefix3_;  // [3, 4096] BF16

    std::unique_ptr<Model> k_pre_;
    std::vector<std::unique_ptr<TensorBank>> weight_banks_;
    std::map<std::string, Buf> weight_bufs_;
    std::vector<std::string> weight_names_;
    DeviceBuffer kv_;
    DeviceBuffer x_buf_, pos_buf_, indptr_buf_, indices_buf_, last_buf_, loc_buf_;
    DeviceBuffer ds_buf_, ds_run_buf_, cos_buf_, sin_buf_, vt_buf_, out_buf_;
    bool has_valid_tokens_ = false;
};

}  // namespace qi21
}  // namespace axd
