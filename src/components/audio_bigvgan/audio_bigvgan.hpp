// BigVGAN audio decoder host orchestration for MiniMax-H3 (32 kHz stereo).
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"

namespace axd {

struct AudioVaeWeights {
    std::unique_ptr<TensorBank> bank;
    std::unique_ptr<SafeTensors> file;  // low-memory serving: kept open for reloads
};
// deferred: the weights are only described. The caller places the bank in an arena and materializes it.
std::unique_ptr<AudioVaeWeights> load_audio_vae_weights(const ModelDir &dir, bool deferred = false);
// Reverse the DiT-side per-channel normalisation.  The returned tensor keeps
// the saved [32,2,T] channel-major layout.
std::vector<float> audio_latent_denormalize(const std::vector<float> &latent, int audio_t);

struct AudioWave {
    int sample_rate = 32000;
    int channels = 2;
    std::vector<float> samples;  // interleaved
};

class AudioBigVGAN {
public:
    struct Timing {
        double total = 0;
    };
    AudioBigVGAN(const ModelDir &dir, const AudioVaeWeights &w);
    ~AudioBigVGAN();
    // latent is [32,2,T] channel-major (saved DiT output layout).
    AudioWave decode(const std::vector<float> &latent, int audio_t, Timing &timing);

private:
    struct Kernel;
    Model &model(const char *purpose, const std::string &input, const std::vector<int64_t> &shape);
    std::vector<float> decode_span(const std::vector<float> &latent, int rows);
    const ModelDir &dir_;
    const AudioVaeWeights &w_;
    std::vector<Kernel> kernels_;
    std::map<std::string, std::unique_ptr<Model>> models_;
};

}  // namespace axd
