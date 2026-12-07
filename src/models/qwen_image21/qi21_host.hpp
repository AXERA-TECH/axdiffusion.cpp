// Pure-host math, preprocessing, scheduling, tiling, and LoRA helpers for Qwen-Image-2.1.
// No NPU/AXCL dependencies so it can be unit-tested directly on x86 host.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "image_io.hpp"
#include "tokenizer.hpp"

namespace axd {
namespace qi21 {

constexpr int kVaeScale = 16;
constexpr int kSizeMultiple = 32;
constexpr int kMinDim = 384;  // lat >= 24 for lat24 VAE kernels
constexpr int kLatentChannels = 64;
constexpr int kDitHidden = 4096;
constexpr int kDitLayers = 32;
constexpr int kDitHeads = 32;
constexpr int kDitHeadDim = 128;
constexpr int kDitFfn = 12288;

constexpr int kTextHidden = 4096;
constexpr int kTextRowsPerPage = 256;
constexpr int kTextMaxPages = 36;
constexpr int kTextMaxTokens = kTextRowsPerPage * kTextMaxPages;
constexpr int kTextHalfHeadDim = 64;
constexpr int kDropIdx = 14;

constexpr int kVitHidden = 1152;
constexpr int kVitDepth = 27;
constexpr int kVitPatch = 16;
constexpr int kVitMerge = 2;
constexpr int kVitTemporal = 2;
constexpr int kVitPatchWidth = 3 * kVitTemporal * kVitPatch * kVitPatch;  // 1536
constexpr int kVitHeadDim = 72;
constexpr int kVitChunkM = 512;
constexpr int kVitBlockBC = 128;
constexpr int kVitBlockQB = 512;

constexpr int32_t kImStartId = 151644;
constexpr int32_t kImEndId = 151645;
constexpr int32_t kVisionStartId = 151652;
constexpr int32_t kVisionEndId = 151653;
constexpr int32_t kImagePadId = 151655;

constexpr int kDefaultSteps = 40;
constexpr int kDefault8StepLoraSteps = 8;

// Official QwenImage21Pipeline calculate_dimensions: target_area -> {w, h} multiples of 32.
std::array<int, 2> calculate_dimensions(int64_t target_area, double ratio);

// Align output canvas to multiples of 32 and validate >= kMinDim.
std::array<int, 2> align_output_size(int width, int height);

// Crop image down to multiples of `multiple` (defensive guard before packing).
Image crop_to_multiple(const Image &in, int multiple = kSizeMultiple);

// Bicubic resize (Catmull-Rom a = -0.5 with antialiasing, matching PIL.Image.BICUBIC).
Image resize_bicubic(const Image &in, int out_w, int out_h);

// Resize reference image via calculate_dimensions(target_area, w/h), guaranteed multiple of 32.
Image prepare_ref_image(const Image &in, int64_t target_area = 1024LL * 1024LL);

// ViT preprocessing: validates shape (% 32 == 0), outputs [gh*gw, 1536] BF16 and grid {1, gh, gw}.
std::vector<uint16_t> vit_pixel_values_bf16(const Image &img, std::array<int, 3> &grid);

struct VitHostInputs {
    std::vector<uint16_t> pos;    // [gh*gw, 1152] BF16
    std::vector<uint16_t> cos_t;  // [gh*gw, 36] BF16
    std::vector<uint16_t> sin_t;  // [gh*gw, 36] BF16
};
VitHostInputs vit_pos_and_rope(const uint16_t *pos_embed_bf16, int num_pos, int gh, int gw);

struct VitKMask {
    std::vector<uint16_t> kmask;  // [n_tier / 128, 512, 128] BF16
    int32_t nblk_active = 0;
};
VitKMask vit_build_kmask(int n_tier, int real_rows);

// Prompt tokenization & chat templating (exact match to QwenImage21Pipeline).
struct PromptTokens {
    std::vector<int32_t> ids;
    std::vector<uint8_t> mm_types;            // 0 = text/special, 1 = vision pad
    std::vector<uint8_t> image_pad_mask_kept; // length = ids.size() - kDropIdx
    int drop_idx = kDropIdx;
};
PromptTokens build_prompt_tokens(const Tokenizer &tok, const std::string &prompt,
                                 const std::vector<std::array<int, 3>> &vit_grids);

// 3D M-RoPE positions & interleaved FP32 cos/sin ([L, 64]) for Qwen3-VL-8B.
std::vector<std::array<int32_t, 3>> mrope_positions(const std::vector<uint8_t> &mm_types,
                                                    const std::vector<std::array<int, 3>> &vit_grids);
void compute_mrope_cos_sin(const std::vector<std::array<int32_t, 3>> &pos3d,
                           std::vector<float> &cos_out, std::vector<float> &sin_out);

// FlowMatchEulerDiscreteScheduler with dynamic shift + terminal stretch (length = steps + 1, ends with 0.0).
std::vector<float> compute_sigmas(int steps, int target_tokens);

// DiT sequence metadata, block-causal row_kv_end, and 3D RoPE table ([used_len, 128] BF16).
struct DitSeqMeta {
    std::vector<int> repeats;
    std::vector<uint8_t> expanded_pad_mask;  // length = used_len
    std::vector<int32_t> row_kv_end;         // length = used_len
    std::vector<uint16_t> rope_bf16;         // [used_len, 128] BF16 (cos[64] | sin[64])
    int used_len = 0;
    int prefix_len = 0;
    int target_len = 0;
};
DitSeqMeta compute_dit_rope_and_meta(const std::vector<std::array<int, 3>> &img_shapes,
                                     const std::vector<uint8_t> &image_pad_mask_kept);

// Host BF16 auxiliary computations for DiT (exact match to board_e2e_dit.py).
struct DitAuxWeightsView {
    const uint16_t *txt_in_norm_w = nullptr;      // [4096]
    const uint16_t *txt_in_in_w = nullptr;        // [4096, 4096]
    const uint16_t *txt_in_out_w = nullptr;       // [4096, 4096]
    const uint16_t *time_lin1_w = nullptr;        // [4096, 256]
    const uint16_t *time_lin2_w = nullptr;        // [4096, 4096]
    const uint16_t *mod_w = nullptr;              // [16384, 4096]
    const uint16_t *norm_out_w = nullptr;         // [4096, 4096]
    const uint16_t *img_in_w = nullptr;           // [4096, 64]
    const uint16_t *proj_out_w = nullptr;         // [64, 4096]
};

std::vector<uint16_t> host_txt_in(const uint16_t *prompt_embeds_bf16, int seq_len, const DitAuxWeightsView &aux);

struct DitModulations {
    int num_rows = 0;  // steps + 1 (last row = t=0 prefix)
    std::vector<uint16_t> scale1_p1;     // [num_rows, 4096]
    std::vector<uint16_t> tanh_gate1;    // [num_rows, 4096]
    std::vector<uint16_t> scale2_p1;     // [num_rows, 4096]
    std::vector<uint16_t> tanh_gate2;    // [num_rows, 4096]
    std::vector<uint16_t> scale_out_p1;  // [num_rows, 4096]
};
DitModulations host_time_mod_and_norm_out(const std::vector<float> &timesteps, const DitAuxWeightsView &aux);
std::vector<uint16_t> host_img_in(const uint16_t *lat_bf16, int n_tokens, const DitAuxWeightsView &aux);
std::vector<uint16_t> host_norm_proj_out(const uint16_t *h_bf16, int n_tokens, const uint16_t *scale_out_p1_bf16,
                                         const DitAuxWeightsView &aux);

// Latent packing/unpacking (with shape validation at entry):
// NCHW [64, lat_h, lat_w] <-> packed [lat_h * lat_w, 64].
std::vector<uint16_t> pack_latents_nchw_to_bf16(const std::vector<float> &nchw, int lat_h, int lat_w);
std::vector<float> unpack_latents_bf16_to_nchw(const std::vector<uint16_t> &packed, int lat_h, int lat_w);

// VAE image conversions (validate % 32 == 0 at entry):
// RGB Image -> RGBA FP32 NCHW [4, H, W] in [-1, 1] with opaque alpha = 1.0.
std::vector<float> image_to_vae_rgba(const Image &img);
// RGBA FP32 NCHW [4, H, W] in [-1, 1] -> RGB uint8 HWC Image (clamped, rounded).
Image vae_rgba_to_image(const std::vector<float> &rgba, int h, int w);

// VAE tiling & midpoint center-crop stitching (matches board_phase3_eval.py exactly).
std::vector<int> vae_tile_starts(int full_size, int tile_size, int overlap);
std::vector<float> vae_assemble_center_crop(const std::vector<std::vector<float>> &tiles, int ny, int nx,
                                            const std::vector<int> &ys, const std::vector<int> &xs,
                                            int channels, int out_h, int out_w, int tile_h, int tile_w);

// Tier selection helpers.
int pick_tier_1d(const std::vector<int> &sorted_tiers, int need, const char *what);
std::array<int, 2> pick_dit_target_tier(const std::vector<std::array<int, 2>> &pairs, int need_target, int need_prefix);

// LoRA math helpers (Neox RoPE head permutation + Cholesky-Jacobi truncated SVD).
void permute_rows_interleaved_to_neox(const float *src, float *dst, int num_heads, int head_dim, int cols);
double truncate_rank_svd(std::vector<float> &B, std::vector<float> &A, int out, int in, int n, int k);

// Helper: detect if a LoRA spec list looks like an 8-step distilled LoRA.
bool is_8step_lora_name(const std::string &name);

}  // namespace qi21
}  // namespace axd
