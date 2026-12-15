// MiniMax-H3 video DiT: packed text/keyframe/audio/video sequence, host
// projections and precomputed AdaLN, 50 blocks, dual video/audio final
// head.  All geometric and sampling math lives in video_host so the x86 tests
// exercise the same code.
//
// Two block implementations, chosen by what the model directory holds:
//  - NVFP4 blocks: one fused kernel per block and sequence-length tier (dit/).
//  - FP8 stream blocks (dit_fp8/): fixed 512-row QKV / attention / MLP / final kernels launched chunk by chunk,
//    so one kernel set serves every sequence length up to its K/V capacity. Weights are FP8 codes with block
//    scales and the turbo LoRA is a runtime bypass input.
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "h3_dit.hpp"
#include "layer_stream.hpp"
#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"
#include "task.hpp"
#include "video_host.hpp"

namespace axd {

struct VideoDitWeights {
    bool fp8 = false;  // FP8 stream weights (dit_fp8/), else NVFP4 (dit/)
    std::unique_ptr<TensorBank> shared, blocks;
    std::vector<float> condition_w, condition_b;
    std::vector<float> video_w, video_b;
    std::vector<float> audio_w, audio_b;
    std::vector<float> t_table;                 // [1025,8]
    std::vector<float> rope_inv_freq;           // [16]
    std::vector<std::vector<uint16_t>> adaln_w;  // per block, [18*5376,8]
    std::vector<std::vector<uint16_t>> adaln_b;  // per block, [18*5376]
    std::vector<uint16_t> final_adaln_w;         // [2*5376,8]
    std::vector<uint16_t> final_adaln_b;         // [2*5376]

    // Low-memory serving: `shared` is placed in an arena and loaded per request, `blocks` stays empty and the
    // 50 block files are streamed through two arena slots while the DiT runs.
    std::vector<std::unique_ptr<SafeTensors>> files;  // kept open for reloads and streaming
    struct Range {
        size_t offset = 0, size = 0;  // inside the slot
    };
    std::vector<LayerStreamer::Layer> block_layers;          // file ranges of each block
    std::vector<std::map<std::string, Range>> block_index;   // tensor name -> place in the slot
    std::unique_ptr<LayerStreamer> stream;                    // exists between begin_stream() and end_stream()
    size_t stream_bytes() const;                              // arena bytes begin_stream() takes
    void begin_stream(Arena &arena, unsigned io_threads = 6);
    void end_stream();
};
// deferred: the weights are only described. The caller places `shared` in an arena and materializes it; the
// blocks are read by the streamer.
std::unique_ptr<VideoDitWeights> load_video_dit_weights(const ModelDir &dir, bool deferred = false);

struct VideoDitResult {
    std::vector<float> video_rows;  // [video_rows,96], final latent-space rows
    std::vector<float> audio_rows;  // [2*audio_t,32]
    int used = 0, padded = 0;
};

// Debug tensors collected during one sampling step.  Declared here because
// run_step fills them and run() writes the grouped step file after the Euler
// update, when both the pre-update outputs and the next state are available.
struct VideoDitStepDebug {
    std::vector<uint16_t> x, block0, block49, final_video, final_audio;
    std::vector<uint16_t> block0_params, final_adaln, adaln;
    std::vector<uint8_t> token_tags;
    std::vector<uint32_t> combined;
    std::vector<int32_t> inverse;
};

class VideoDit {
public:
    struct Timing {
        double prepare = 0, refiner = 0, steps = 0, decode_head = 0;
        std::vector<double> step_seconds;
    };
    VideoDit(const ModelDir &dir, const VideoDitWeights &w);
    ~VideoDit();

    // Largest text length accepted for this geometry and LoRA mode, or 0.
    int max_text_rows(const vhost::Geometry &g, int cond_frames, bool lora) const;
    int max_text_rows(const vhost::Geometry &g, const std::vector<std::array<int, 2>> &reference_latent_hw,
                      bool lora) const;
    int pick_padded(int used, bool lora) const;

    // cond_rows is empty for text-to-video.  FL2VA uses cond_frames=1..2 and an
    // empty reference_latent_hw; Ref2VA uses one reference_latent_hw entry per
    // image and cond_frames=0.  cond_rows is already condition-noised and
    // patchified to [sum(rows),96].
    // The initial video/audio rows are updated in place through the sampler.
    std::vector<uint16_t> refine_text_rows(const std::vector<uint16_t> &text_hidden, int text_rows);
    VideoDitResult run(const std::vector<uint16_t> &text_hidden, int text_rows, const vhost::Geometry &g,
                       int cond_frames, const std::vector<std::array<int, 2>> &reference_latent_hw,
                       const std::vector<int32_t> &text_tags,
                       const std::vector<float> &cond_rows, std::vector<float> &video_rows,
                       std::vector<float> &audio_rows, int steps, bool lora, Timing &timing,
                       Progress *progress = nullptr, const char *stage = "denoise",
                       const std::vector<uint16_t> *refined_override = nullptr,
                       const std::vector<int> *keyframe_indices = nullptr);

private:
    struct Kernel {
        std::string path, what;
        int padded = 0, granule = 0, rows = 0;
        int kv = 0;         // stream kernels: K/V workspace rows
        bool lora = false;  // stream kernels: takes the LoRA bypass inputs
        int used = 0;       // stream kernels: built for exactly this many sequence rows (0 = any)
        std::unique_ptr<Model> model;
        Model &get();
    };
    struct Shape;
    struct Refiner;
    struct StreamWs;

    Kernel &block_kernel(int padded, int used, bool lora);
    Kernel &final_kernel(int padded);
    Kernel &refiner_kernel(int rows, bool norm);
    Shape &shape(int padded);
    Refiner &refiner_workspace(int rows);
    // FP8 stream blocks
    // K/V capacity in rows of the stream kernel set: the largest one, or the smallest that holds `need` rows
    int stream_kv(bool lora, int need = 0) const;
    Kernel &stream_kernel(std::vector<Kernel> &set, const char *what, bool lora, int kv);
    StreamWs &stream_workspace(int kv, int chunks);
    Buf run_blocks_stream(Shape &s, const vhost::Layout &layout, int padded, const std::vector<float> &t_emb, bool lora,
                          VideoDitStepDebug *debug);
    void run_final_stream(Shape &s, const Buf &x, int padded);
    void refine_text(const std::vector<uint16_t> &text_hidden, int text_rows, std::vector<uint16_t> &out);
    void run_step(int step, const vhost::Layout &layout, int padded, const std::vector<uint16_t> &refined,
                  const std::vector<float> &video_rows, const std::vector<float> &audio_rows,
                  const std::vector<float> &cond_rows, float sigma_video, float sigma_audio, bool lora,
                  Timing &timing,
                  std::vector<float> &video_velocity, std::vector<float> &audio_velocity,
                  VideoDitStepDebug *debug = nullptr);

    const ModelDir &dir_;
    const VideoDitWeights &w_;
    std::vector<Kernel> blocks_, lora_blocks_, finals_, refiners_, refiner_norms_;
    std::vector<Kernel> stream_qkv_, stream_attn_, stream_mlp_, stream_final_;
    std::vector<Kernel> stream_attn_exact_, stream_mlp_exact_;
    std::unique_ptr<StreamWs> stream_ws_;
    std::map<int, std::unique_ptr<Shape>> shapes_;
    std::map<int, std::unique_ptr<Refiner>> refiners_ws_;
    std::unique_ptr<Stream> stream_;
    // Last packed hidden state, kept for AXD_LOAD/dump hooks in the model.
    std::vector<uint16_t> packed_hidden_;
};

}  // namespace axd
