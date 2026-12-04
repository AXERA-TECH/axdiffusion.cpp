// Host-side geometry and tensor transforms for MiniMax-H3 video.
//
// Nothing in this header touches the NPU runtime.  The model, the decoder
// orchestrators and the x86 unit tests all use these routines, so the row
// order, RoPE tables and sampling update have one implementation.
#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace axd::vhost {

constexpr int kLatentChannels = 24;
constexpr int kAudioChannels = 32;
constexpr int kPatchDim = 96;  // 24 * 1 * 2 * 2
constexpr int kAudioPatchDim = 32;
constexpr int kHidden = 5376;
constexpr int kTextDim = 5120;
constexpr int kAudioT = 40;
constexpr int kFps = 24;
constexpr int kPatchT = 1;
constexpr int kPatchH = 2;
constexpr int kPatchW = 2;

// Per-channel latent normalisation constants, copied from the VAE safetensors
// metadata without rounding.  The decoder must use these exact FP32 values;
// BF16-rounded copies differ by ~3.7e-3 in the denormalised latent.
inline constexpr std::array<float, kLatentChannels> kSolMean = {
    0.858090341f,   -0.960659146f, 1.06616402f,   -0.509032547f, -0.272758186f,
    -1.36754143f,   -0.255325496f, -0.269075543f, -0.537684083f, -0.0464097299f,
    0.665737033f,   0.196901277f,  -0.546060801f, -0.403534204f, -0.236830249f,
    0.259284526f,   -0.301339447f, 0.211341992f,  -1.12068486f,  0.358193338f,
    -0.0422514379f, 0.260482997f,  0.228640929f,  0.705603182f,
};
inline constexpr std::array<float, kLatentChannels> kSolStd = {
    1.22237742f,  1.27672637f,  1.68317747f,  1.75494552f,  1.56362164f,
    2.19414353f,  0.965313792f, 1.0569886f,   0.841948926f, 0.772995293f,
    1.89559376f,  0.946841836f, 0.799680948f, 0.449889004f, 0.719739974f,
    0.693629324f, 2.96109509f,  2.76941991f,  3.04961848f,  2.10880542f,
    3.27622628f,  3.1627357f,   2.2816813f,   2.61278439f,
};
inline constexpr std::array<float, kAudioChannels> kAudioMean = {
    -0.0202116875f, 0.387646648f,   -0.043982798f,  -0.285915149f,  0.0817968621f,
    -0.357826414f,  0.04062381f,    -0.015525345f,  -0.223362482f,  0.182100684f,
    0.294177878f,   -0.079011676f,  -0.0568150728f, -0.369902822f,  -0.316163156f,
    0.590595138f,   -0.0521395681f, 0.0136731603f,  -0.0369164786f, 0.0973266065f,
    -0.339466233f,  -0.306856775f,  -0.245045989f,  -0.0346985245f, 0.0286803218f,
    -0.212177793f,  -0.167826317f,  0.322128789f,   -0.122305585f,  0.435660493f,
    -0.0502599202f, 0.397925838f,
};
inline constexpr std::array<float, kAudioChannels> kAudioStd = {
    1.68955242f,  2.76263727f,  1.79453443f,  1.68016818f,  1.63902265f,
    2.77882983f,  1.76590901f,  1.61997576f,  2.63365256f,  1.85393567f,
    2.50564979f,  1.81101924f,  1.95796578f,  1.66854982f,  1.49224693f,
    3.2986702f,   1.94918045f,  1.87200033f,  1.83340801f,  1.64880704f,
    1.61769577f,  1.91314492f,  1.56952454f,  1.69436599f,  1.83184208f,
    1.55406374f,  1.93449303f,  1.59919822f,  1.71804599f,  1.63072192f,
    1.86612261f,  1.56137682f,
};

// Sol video VAE geometry.
constexpr int kSolBlock = 5;
constexpr int kSolGlobal = 5;
constexpr int kSolRing = 2;
constexpr int kSolWindow = 16;
constexpr int kSolTimeShift = 2;
constexpr int kSolBandRows = 4096;
constexpr int kSolHidden = 2048;
constexpr int kSolHeads = 32;
constexpr int kSolHeadDim = 64;
constexpr int kSolPatchDim = 3072;
constexpr int kSolPatchH = 16;
constexpr int kSolPatchW = 16;

struct Geometry {
    int frame_count = 0;
    int latent_t = 0;
    int audio_t = 0;
    int latent_h = 0, latent_w = 0;
    int frame_rows = 0, video_rows = 0, audio_rows = 0;
};

struct Layout {
    Geometry g;
    int text_len = 0;
    int cond_frames = 0;
    // Ref2VA stores one entry per reference image, in request order.  The
    // entries carry each image's own latent grid; FL2VA leaves this empty.
    struct CondBlock {
        int latent_h = 0, latent_w = 0, rows = 0;
    };
    std::vector<CondBlock> cond_blocks;
    // FL2VA: the frame each condition block pins (0 first, -1 last), in block order.
    std::vector<int> keyframe_indices;
    std::vector<int32_t> text_tags;  // per text row: 1 text, 0 vision
    int cond_rows = 0;
    int used = 0;
};

struct TextPresentation {
    std::vector<int32_t> ids;
    std::vector<int32_t> tags;      // per packed text row: 1 text, 0 vision
    std::vector<int32_t> mm_types;  // per row: 1 image-pad token, 0 text
    int prompt_tokens = 0;
    int image_tokens = 0;
};

struct VideoTier {
    int padded = 0;
    int granule = 0;
};

int align_frame_count(int frames);
int video_latent_t(int frame_count);
int decoded_frame_count(int latent_t);
Geometry video_geometry(double duration_seconds, int width, int height);
Geometry video_geometry_frames(int frame_count, int width, int height);
// The FL2VA keyframe signatures upstream accepts: [0], [-1], [0, -1].
bool valid_keyframe_indices(const std::vector<int> &indices);
Layout packed_layout(const Geometry &g, int text_len, int cond_frames,
                     const std::vector<int32_t> *text_tags = nullptr,
                     const std::vector<int> *keyframe_indices = nullptr);
// Ref2VA packed layout: one independently sized reference block per image.
Layout packed_layout(const Geometry &g, int text_len, const std::vector<std::array<int, 2>> &reference_latent_hw,
                     const std::vector<int32_t> *text_tags = nullptr);
// FL2VA presentation: optional "<Picture 1>: " label + vision block, then the prompt.
TextPresentation text_presentation(const std::vector<int32_t> &label_ids,
                                   const std::vector<int32_t> &prompt_ids, int image_tokens,
                                   int vision_start_id, int image_pad_id, int vision_end_id);
// Ref2VA presentation: one "<Picture i>: " label and vision block per image,
// in request order, followed by the untouched prompt.
TextPresentation text_presentation_multi(const std::vector<std::vector<int32_t>> &label_ids,
                                         const std::vector<int32_t> &prompt_ids,
                                         const std::vector<int> &image_tokens, int vision_start_id,
                                         int image_pad_id, int vision_end_id);
// Keep the aspect ratio, scale the short edge to `short_edge`, then round each
// axis to the nearest multiple of 32 (minimum 32).  Returns {width, height}.
std::array<int, 2> reference_image_size(int width, int height, int short_edge);
std::vector<float> time_shift_sigmas(int steps, float shift);
// Output aspect ratios the serving API accepts (upstream task_profiles MINIMAX_H3_FINITE_ASPECT_RATIOS).
const std::vector<std::string> &video_aspect_ratios();
// Parse "W:H" with positive integers; false on anything else.
bool parse_aspect_ratio(const std::string &text, int &w, int &h);
// Upstream adapt_shape_v1 canvas: nominal short edge `short_edge`, area capped at the 16:9 canvas of that
// short edge (768 -> 1344x768, 480 -> 864x480, 360 -> 640x352, 240 -> 416x256; no other short edge), both axes
// rounded to the nearest multiple of 32.
// The ratio must lie within 1:4..4:1.  Returns {width, height}.
std::array<int, 2> video_canvas(int short_edge, double aspect_w, double aspect_h);
// The listed aspect ratio closest to width:height (by log ratio).
std::string nearest_video_aspect(int width, int height);
bool valid_preset(int width, int height, double duration);
// Runtime-tier rule from DESIGN.md section 8: padded-granule < used <= padded.
// Tiers are considered in the supplied order; 0 means no tier fits.
int select_video_tier(int used, const std::vector<VideoTier> &tiers);

struct StepIndices {
    float timesteps[3] = {0, 0, 0};  // the unique values, last repeated to length 3
    std::vector<uint32_t> combined;   // padded rows, tag + 3 * slot
    std::vector<int32_t> inverse;     // padded rows, slot
};
StepIndices step_indices(const Layout &layout, int padded, float sigma_video, float sigma_audio);

std::vector<std::array<double, 3>> packed_positions(const Layout &layout);
// inv_freq: the 16 fp32 values exported as rope.inv_freq.
std::vector<uint16_t> rope_cache(const std::vector<std::array<double, 3>> &positions, int padded,
                                 const std::vector<float> &inv_freq);
std::vector<int32_t> duplicated_position_ids(int padded);

// [C,T,H,W] (channel-major) -> rows [(T*H/2*W/2),96], with patch order (t,y,x)
// and within a patch c*4 + ph*2 + pw.
std::vector<float> patchify_video(const std::vector<float> &latent, int channels, int t, int h, int w);
std::vector<float> unpatchify_video(const std::vector<float> &rows, int channels, int t, int h, int w);
// Upstream condition noise draws [1,C,T+1,H,W] then slices [:, :, :1].  A
// contiguous prefix is wrong because each channel owns T+1 frames.
std::vector<float> first_frame_of_noise(const std::vector<float> &noise, int channels, int frames, int h, int w);
// [2,T,32] channel-major -> [2*T,32].
std::vector<float> audio_rows(const std::vector<float> &latent, int audio_t);
std::vector<float> audio_latent_from_rows(const std::vector<float> &rows, int audio_t);

std::vector<uint16_t> linear_bf16(const std::vector<float> &rows, int k, const std::vector<float> &w,
                                  const std::vector<float> &b, int n);
// Condition noise augmentation: timestep*clean + (1-timestep)*noise.
std::vector<float> condition_noise_aug(const std::vector<float> &clean, const std::vector<float> &noise,
                                       double timestep);
std::vector<float> euler_update(const std::vector<float> &state, const std::vector<float> &velocity,
                                float sigma_cur, float sigma_next);
// Undo the DiT-side per-channel normalisation.  video keeps its [C,T,H,W]
// channel-major layout, audio keeps the saved [C,2,T] channel-major layout
// and the extra /4 baked into the audio VAE input.
std::vector<float> denormalize_video_latent(const std::vector<float> &latent, int t, int h, int w);
std::vector<float> denormalize_audio_latent(const std::vector<float> &latent, int audio_t);

std::vector<float> lerp_timestep_table(const std::vector<float> &table, const float *timesteps, int count);
std::vector<uint16_t> block_adaln(const std::vector<uint16_t> &adaln_w, const std::vector<uint16_t> &adaln_b,
                                  const std::vector<float> &t_emb, int blocks, int slots);
std::vector<uint16_t> final_adaln(const std::vector<uint16_t> &adaln_w, const std::vector<uint16_t> &adaln_b,
                                  const std::vector<float> &t_emb);

// Sol VAE row/window schedule (CPU only).
struct SolWindowBatch {
    std::vector<int32_t> q_idx, kv_idx;
    int n_w = 0, width = 0, kv_width = 0, out_off = 0, block = 0;
};
struct SolShift {
    std::vector<uint16_t> cos_f16, sin_f16;  // [pad_rows,24] FP16 bits
    std::vector<std::vector<SolWindowBatch>> windows_at;
    std::vector<std::vector<int>> blocks_at;
    std::vector<std::vector<int32_t>> perm;
    std::vector<int> global_off;
};
struct SolGeometry {
    int T = 0, H = 0, W = 0, HW = 0, nb = 0, band_rows = kSolBandRows;
    std::vector<int> starts, real_rows, extent, global_rows;
    int slot_pad = 0, pad_rows = 0, ring_rows = 0;
    std::vector<int> token_src, token_rows, gslot;
    std::vector<int> frames_per_block;
    int frames = 0;
    std::vector<SolShift> shifts;
};
SolGeometry build_sol_geometry(int T, int H, int W, int band_rows = kSolBandRows);

// BigVGAN chunk plan: zero-pad T to 200, decode 200-step chunks with a
// 42-step receptive-field halo, then retain each chunk's own samples.
constexpr int kAudioMaxLatentSteps = 200;
constexpr int kAudioHalo = 42;
constexpr int kAudioHop = 800;
struct AudioChunk {
    int c0 = 0, c1 = 0, a = 0, b = 0;  // [a,b) latent span, [c0,c1) retained chunk
};
int audio_padded_steps(int audio_t);
std::vector<AudioChunk> audio_chunk_plan(int audio_t);

}  // namespace axd::vhost
