// Stage 3 of the two-stage video flow: the LTX convolutional video VAE decoder, run tile by tile in time with the
// overlaps cross-faded and the frames converted to RGB on the device. Host orchestration only.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"
#include "shape_kernels.hpp"
#include "vae_sol.hpp"

namespace axd {

struct LtxVaeWeights {
    std::unique_ptr<TensorBank> bank;
    std::unique_ptr<SafeTensors> file;
    std::vector<float> mean, std;        // per latent channel
    std::vector<std::string> blocks;     // "res" | "all" | "time" | "space", in decoding order
    std::vector<int> layers;             // residual layers of a "res" block
};
std::unique_ptr<LtxVaeWeights> load_ltx_vae_weights(const ModelDir &dir, bool deferred = false);

// One temporal tile: latent frames [start, start+frames), padded to the tile length with copies of its last frame.
// Of its decoded frames, [0,blend) is cross-faded with the tail kept from the previous tile, [blend,emit_end) is
// output as is, and [emit_end,pixels) is kept for the next tile.
struct LtxVaeTile {
    int start = 0, frames = 0, pixels = 0, blend = 0, emit_end = 0;
};
std::vector<LtxVaeTile> ltx_vae_tile_plan(int latent_frames, int tile = 9, int overlap = 2);

class LtxVideoDecoder {
public:
    struct Timing {
        double decode = 0, rgb = 0;
        int tiles = 0;
    };
    LtxVideoDecoder(const ModelDir &dir, const LtxVaeWeights &w);
    // latent: LTX-normalized [128,T,H,W]. Output: (T-1)*8+1 frames of 32H x 32W.
    SolVideo decode(const std::vector<float> &latent, int T, int H, int W, Timing &timing, Progress *progress = nullptr,
                    const char *stage = "vae");

private:
    const LtxVaeWeights &w_;
    ShapeKernels k_;
};

}  // namespace axd
