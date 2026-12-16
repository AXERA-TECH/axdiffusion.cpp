// Image-to-video refinement: the LTX convolutional VAE encoder turns the first frame, at the size of the finished
// video, into the refiner's first latent frame. A single frame needs only 1x3x3 convolutions (the causal temporal
// taps see the same frame and are summed offline). Host orchestration only.
#pragma once

#include <memory>
#include <string>
#include <vector>

#include "image_io.hpp"
#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"
#include "shape_kernels.hpp"

namespace axd {

struct LtxFrameEncoderWeights {
    std::unique_ptr<TensorBank> bank;
    std::unique_ptr<SafeTensors> file;
    std::vector<float> mean, std;  // per latent channel
    struct Block {
        int layers = 0;                    // residual layers, or 0 for a downsampling block
        int st = 1, sh = 1, sw = 1, group = 1;  // downsampling: stride and the channel group the shortcut averages
    };
    std::vector<Block> blocks;
};
std::unique_ptr<LtxFrameEncoderWeights> load_ltx_frame_encoder_weights(const ModelDir &dir, bool deferred = false);

class LtxFrameEncoder {
public:
    LtxFrameEncoder(const ModelDir &dir, const LtxFrameEncoderWeights &w);
    // image: already cropped and resized to the finished video's size (multiples of 32). Returns the LTX-normalized
    // latent frame [128, height/32, width/32].
    std::vector<float> encode(const Image &image);

private:
    const LtxFrameEncoderWeights &w_;
    ShapeKernels k_;
};

}  // namespace axd
