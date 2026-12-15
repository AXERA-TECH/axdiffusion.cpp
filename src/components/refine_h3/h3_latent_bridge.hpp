// Stage 1.5 of the two-stage video flow: the H3 latent upscaler (2x in space) followed by the H3 -> LTX latent
// adapter. Host orchestration only; every kernel takes its weights as runtime inputs.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"

namespace axd {

struct LatentBridgeWeights {
    std::unique_ptr<TensorBank> bank;
    std::unique_ptr<SafeTensors> file;
};
// deferred: the weights are only described. The caller places the bank in an arena and materializes it.
std::unique_ptr<LatentBridgeWeights> load_latent_bridge_weights(const ModelDir &dir, bool deferred = false);

// Temporal alignment of H3 latent frames to LTX latent frames (linear resampling plus nearest-frame slots).
struct BridgeAlignPlan {
    int source_frames = 0, target_frames = 0, slots = 3;
    std::vector<int32_t> left, right;  // [target]
    std::vector<float> lerp;           // [target]
    std::vector<int32_t> slot_index;   // [target, slots]
    std::vector<float> slot_mask;      // [target, slots]
};
int bridge_ltx_pixel_frames(int h3_frames);  // largest 8k+1 that is not more than h3_frames
BridgeAlignPlan bridge_align_plan(int ltx_pixel_frames, int slots = 3);

// One temporal segment of the upscaler. [lo,hi) indexes the input padded with `overlap` copies of the first and
// last frame; rows [s0,s1) of the segment's output land on output frames [out_start,out_end) with `weights`.
struct UpscaleSegment {
    int lo = 0, hi = 0, s0 = 0, s1 = 0, out_start = 0, out_end = 0;
    std::vector<float> weights;
};
std::vector<UpscaleSegment> upscale_segment_plan(int frames, int chunk = 32, int overlap = 5);

class LatentBridge {
public:
    struct Timing {
        double upscale = 0, adapt = 0;
    };
    LatentBridge(const ModelDir &dir, const LatentBridgeWeights &w);
    ~LatentBridge();
    // latent: normalized H3 latent [24,T,H,W] as the DiT produced it; frame_count: H3 pixel frames.
    // Returns the LTX-normalized latent [128,out_t,H,W]. `upscaled` (optional) receives [24,T,2H,2W].
    std::vector<float> run(const std::vector<float> &latent, int T, int H, int W, int frame_count, int &out_t,
                           Timing &timing, std::vector<float> *upscaled = nullptr);

private:
    using Shapes = std::vector<std::pair<std::string, std::vector<int64_t>>>;
    Model &model(const char *purpose, const Shapes &in);
    struct In {
        const char *name;
        Buf buf;
        std::vector<int64_t> shape;
    };
    void call(const char *purpose, const std::vector<In> &in, const Buf &out);
    DeviceBuffer upscale(const std::vector<float> &latent, int T, int H, int W);
    std::vector<float> adapt(const Buf &upscaled, int T, int H, int W, int frame_count, int &out_t);

    const ModelDir &dir_;
    const LatentBridgeWeights &w_;
    std::vector<ModelEntry> entries_;
    std::map<std::string, std::unique_ptr<Model>> models_;
    DeviceBuffer none_;  // placeholder for an unused residual input
};

}  // namespace axd
