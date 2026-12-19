// Stage 2 of the two-stage video flow: a few Euler steps of the LTX video transformer over the adapter's latent.
// The 48 block weight files are streamed through two arena slots; the first block uses dense self-attention, the
// others the block-sparse one. Host orchestration only.
#pragma once

#include <map>
#include <memory>
#include <string>
#include <vector>

#include "arena.hpp"
#include "layer_stream.hpp"
#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"
#include "shape_kernels.hpp"
#include "task.hpp"

namespace axd {

struct LtxRefinerWeights {
    std::unique_ptr<SafeTensors> shared_file, prompt_file;
    std::vector<std::unique_ptr<SafeTensors>> block_files;
    std::unique_ptr<TensorBank> shared;  // patchify, output projection, prompt context
    struct Range {
        size_t offset = 0, size = 0;
    };
    std::vector<LayerStreamer::Layer> layers;
    std::vector<std::map<std::string, Range>> index;        // per block: tensor name -> place in the slot
    std::vector<std::vector<float>> table, prompt_table;    // per block: [9,D] and [2,D]
    std::vector<float> final_table;                          // [2,D]
    std::unique_ptr<LayerStreamer> stream;
    size_t stream_bytes() const;
    void begin_stream(Arena &arena, unsigned io_threads = 6);
    void end_stream();
};
std::unique_ptr<LtxRefinerWeights> load_ltx_refiner_weights(const ModelDir &dir, bool deferred = false);

// Token order used by the refiner: frame 0 in 4x8 tiles (its tokens stay a contiguous prefix), the other frames
// in 4x4x8 cubes. order[p] is the raster index (t*H+h)*W+w of the token at position p.
std::vector<int32_t> ltx_cube_order(int T, int H, int W);
// Split rotary tables for tokens in `order`: cos and sin, [tokens, heads, head_dim/2] BF16.
void ltx_rope_tables(const std::vector<int32_t> &order, int T, int H, int W, double fps, std::vector<uint16_t> &cos,
                     std::vector<uint16_t> &sin);

class LtxRefiner {
public:
    struct Timing {
        double prepare = 0, steps = 0, blocks = 0, wait = 0, io = 0;
        int step_count = 0;
    };
    LtxRefiner(const ModelDir &dir, LtxRefinerWeights &w);
    ~LtxRefiner();
    // latent: LTX-normalized [128,T,H,W] from the adapter; returns the refined latent in the same layout. With
    // keep_first_frame, frame 0 is kept as given and conditions the others (an image-conditioned video whose first
    // frame is already final); otherwise every frame is refined. The block stream of `w` must have been started.
    // `sigmas` is the descending noise schedule, ending at 0; the refiner starts from the latent noised to sigmas[0]
    // and takes one Euler step per pair. At most three steps (one sparse attention threshold kernel per step).
    std::vector<float> run(const std::vector<float> &latent, int T, int H, int W, uint64_t seed, bool keep_first_frame,
                           const std::vector<float> &sigmas, Timing &timing, Progress *progress = nullptr,
                           const char *stage = "refine");

private:
    struct Ada;
    void block(int index, const Buf &slot, const Ada &ada, const Ada &clean, const Buf &prompt_mod, const char *tau,
               Buf &x, Buf &y);
    LtxRefinerWeights &w_;
    ShapeKernels k_;
    struct State;
    std::unique_ptr<State> s_;
    std::string trace_;  // debugging: name prefix of intermediate dumps, empty when off
};

}  // namespace axd
