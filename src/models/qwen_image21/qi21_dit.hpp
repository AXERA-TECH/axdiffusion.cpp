// Qwen-Image-2.1 32-layer NVFP4 DiT runner (prefill once + target loop with resident prefix KV + online LoRA).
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
#include "qi21_lora.hpp"
#include "safetensors.hpp"
#include "task.hpp"

namespace axd {
namespace qi21 {

class Qi21Dit {
public:
    explicit Qi21Dit(const ModelDir &dir);
    ~Qi21Dit();

    struct Timing {
        double setup_s = 0;
        double prefill_s = 0;
        double target_s = 0;
        double aux_s = 0;
        double sched_s = 0;
        double total_s = 0;
    };

    struct RunStats {
        int used_len = 0;
        int prefix_len = 0;
        int target_len = 0;
        int s_prefill = 0;
        int s_target = 0;
        int s_prefix = 0;
        int lora_rank = 0;
    };

    std::vector<int> lora_ranks() const;
    int max_prefill_tokens(int rank = 0) const;
    int max_prefix_tokens(int target_tokens, int rank = 0) const;

    // Runs full denoising loop in-place on `latents_bf16` ([target_len, 64] BF16).
    // `ref_latents_bf16` is concatenated packed BF16 latents for reference images (empty for T2I).
    RunStats run(const std::vector<uint16_t> &prompt_embeds_bf16,
                 const std::vector<uint8_t> &image_pad_mask_kept,
                 const std::vector<std::array<int, 3>> &img_shapes,
                 const std::vector<uint16_t> &ref_latents_bf16,
                 std::vector<uint16_t> &latents_bf16,
                 int steps,
                 int blocks,
                 const Qi21LoraSet *lora,
                 Progress &progress,
                 Timing &timing);

private:
    struct PrefillSlot {
        int s_prefill = 0;
        int rank = 0;
        std::unique_ptr<Model> model;
        DeviceBuffer x_a, x_b;
        DeviceBuffer s1, g1, s2, g2;
        DeviceBuffer mod_idx, rke, rope;
        DeviceBuffer k_ws, v_ws;
        std::map<std::string, DeviceBuffer> extra_ws;
    };

    struct TargetSlot {
        int s_target = 0;
        int s_prefix = 0;
        int rank = 0;
        std::unique_ptr<Model> model;
        DeviceBuffer x_a, x_b;
        DeviceBuffer s1, g1, s2, g2;
        DeviceBuffer vlens, rope;
        std::map<std::string, DeviceBuffer> extra_ws;
    };

    struct AuxSlot {
        int s_target = 0;
        std::unique_ptr<Model> img_in;
        std::unique_ptr<Model> norm_proj;
        DeviceBuffer lat_in, scale_out, lat_out;
    };

    PrefillSlot &get_prefill(int s_prefill, int rank);
    TargetSlot &get_target(int s_target, int s_prefix, int rank);
    AuxSlot *get_aux(int s_target);
    void ensure_prefix_kv(int s_prefix, size_t kv_bytes);

    const ModelDir &dir_;

    // Resident 32-layer NVFP4 weights (one TensorBank per block for clean CMM placement).
    std::vector<std::unique_ptr<TensorBank>> block_banks_;
    std::vector<std::string> block_tensor_names_;

    // Host aux weights (BF16) + NPU copies of img_in.weight and proj_out.weight.
    std::unique_ptr<SafeTensors> aux_st_;
    DitAuxWeightsView aux_view_;
    DeviceBuffer img_in_w_dev_, proj_out_w_dev_;

    // Manifest catalog: rank -> tiers/pairs -> axmodel path.
    std::map<int, std::map<int, std::string>> prefill_paths_;
    std::map<int, std::map<std::array<int, 2>, std::string>> target_paths_;
    std::map<int, std::string> img_in_paths_;
    std::map<int, std::string> norm_proj_paths_;

    // Active cached kernels & prefix KV buffers.
    std::unique_ptr<PrefillSlot> active_prefill_;
    std::unique_ptr<TargetSlot> active_target_;
    std::unique_ptr<AuxSlot> active_aux_;

    std::map<std::pair<int, int>, DitModulations> mod_cache_;

    int kv_s_prefix_ = 0;
    size_t kv_bytes_ = 0;
    std::vector<DeviceBuffer> k_pfx_, v_pfx_;
};

}  // namespace qi21
}  // namespace axd
