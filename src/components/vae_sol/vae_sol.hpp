// Sol-H3 video VAE decoder host orchestration (24-layer ViT, MXFP8 weights).
#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"
#include "task.hpp"
#include "video_host.hpp"

namespace axd {

struct SolVaeWeights {
    std::unique_ptr<TensorBank> bank;
    // Low-memory serving (bank placed in an arena, loaded per request): sources kept for reloads.
    std::unique_ptr<SafeTensors> file;
    std::deque<std::vector<uint8_t>> host;
};
// deferred: the weights are only described. The caller places the bank in an arena and materializes it.
std::unique_ptr<SolVaeWeights> load_sol_vae_weights(const ModelDir &dir, bool deferred = false);

struct SolVideo {
    int frames = 0, width = 0, height = 0;
    std::vector<uint8_t> rgb;  // frames * height * width * 3
};

class SolVae {
public:
    struct Timing {
        double embed = 0, layers = 0, final = 0, total = 0;
    };
    SolVae(const ModelDir &dir, const SolVaeWeights &w);
    ~SolVae();
    // latent is normalized [24,T,H,W] (the form produced by the DiT).
    SolVideo decode(const std::vector<float> &latent, int T, int H, int W, Timing &timing,
                    Progress *progress = nullptr, const char *stage = "vae");
    int max_band_rows() const { return vhost::kSolBandRows; }

private:
    struct Kernel;
    struct Workspace;
    Model &model(const char *purpose, const std::vector<std::pair<std::string, std::vector<int64_t>>> &in);
    Workspace &workspace(int T, int H, int W);
    const ModelDir &dir_;
    const SolVaeWeights &w_;
    std::vector<Kernel> kernels_;
    std::map<std::string, std::unique_ptr<Model>> models_;
    std::map<std::string, std::unique_ptr<Workspace>> workspaces_;
};

}  // namespace axd
