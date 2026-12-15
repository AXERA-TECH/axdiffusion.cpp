#include "audio_bigvgan.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

#include "common.hpp"
#include "safetensors.hpp"
#include "video_host.hpp"

namespace axd {

std::vector<float> audio_latent_denormalize(const std::vector<float> &latent, int audio_t) {
    return vhost::denormalize_audio_latent(latent, audio_t);
}

struct AudioBigVGAN::Kernel {
    ModelEntry entry;
    std::unique_ptr<Model> model;
};

std::unique_ptr<AudioVaeWeights> load_audio_vae_weights(const ModelDir &dir, bool deferred) {
    auto w = std::make_unique<AudioVaeWeights>();
    w->file = std::make_unique<SafeTensors>(dir.file("vae/audio_vae_baked.safetensors"));
    SafeTensors &st = *w->file;
    w->bank = std::make_unique<TensorBank>("audio-bigvgan");
    for (auto &name : st.names()) {
        auto &t = st.get(name);
        w->bank->add_file(name, st.fd(), st.file_offset(t), t.nbytes);
    }
    AXD_LOG("audio VAE weights: %.1f MiB", w->bank->bytes() / 1048576.0);
    if (deferred) return w;
    w->bank->materialize();
    w->file.reset();
    return w;
}

AudioBigVGAN::AudioBigVGAN(const ModelDir &dir, const AudioVaeWeights &w) : dir_(dir), w_(w) {
    for (auto purpose : {"audio-prenet", "audio-upsample", "audio-postnet"})
        for (auto &e : dir_.entries(purpose)) kernels_.push_back({e, nullptr});
}

AudioBigVGAN::~AudioBigVGAN() = default;

Model &AudioBigVGAN::model(const char *purpose, const std::string &input, const std::vector<int64_t> &shape) {
    const std::string key = std::string(purpose) + "/" + input + ":" + std::to_string(shape.empty() ? 0 : shape[0]);
    auto it = models_.find(key);
    if (it != models_.end()) return *it->second;
    const ModelEntry *hit = nullptr;
    for (auto &k : kernels_) {
        if (k.entry.purpose != purpose) continue;
        auto *s = k.entry.input(input);
        if (s && *s == shape) { hit = &k.entry; break; }
    }
    if (!hit) fail("no " + std::string(purpose) + " kernel for " + input + "[" +
                   std::to_string(shape.empty() ? 0 : shape[0]) + "]");
    auto m = std::make_unique<Model>(dir_.file("axmodels/" + hit->file));
    auto &ref = *m;
    models_[key] = std::move(m);
    return ref;
}

std::vector<float> AudioBigVGAN::decode_span(const std::vector<float> &latent, int rows) {
    auto &b = *w_.bank;
    std::vector<uint16_t> input(size_t(rows) * 32);
    for (size_t i = 0; i < latent.size(); ++i) input[i] = f32_to_bf16(latent[i]);
    DeviceBuffer in(size_t(rows) * 32 * 2, "audio-latent");
    in.buf().upload(input.data(), input.size() * 2);
    DeviceBuffer x(size_t(rows) * 1024 * 2, "audio-prenet");
    model("audio-prenet", "latent", {rows, 32})
        .run({{"latent", in}, {"in_proj_weight", b.get("in_proj_weight")},
              {"in_proj_bias", b.get("in_proj_bias")}, {"conv_pre_weight", b.get("conv_pre_weight")},
              {"conv_pre_scale", b.get("conv_pre_scale")}, {"conv_pre_scale2", b.get("conv_pre_scale2")},
              {"conv_pre_bias", b.get("conv_pre_bias")}},
             {{"out", x}});

    const int rates[7] = {5, 5, 2, 2, 2, 2, 2};
    const int channels[7] = {512, 256, 128, 64, 32, 16, 8};
    int len = rows, ch = 1024;
    for (int stage = 0; stage < 7; ++stage) {
        const int out_len = len * rates[stage], out_ch = channels[stage];
        DeviceBuffer y(size_t(out_len) * out_ch * 2, "audio-stage");
        const std::string p = "stages." + std::to_string(stage) + ".";
        Bindings in = {{"x", x}};
        for (auto name : {"convt_weight", "convt_scale", "convt_scale2", "convt_bias"})
            in[name] = b.get(p + name);
        for (int block = 0; block < 3; ++block) {
            const std::string bp = p + "b" + std::to_string(block) + "_";
            for (auto name : {"c1_weight", "c1_scale", "c1_scale2", "c1_bias", "c2_weight", "c2_scale",
                              "c2_scale2", "c2_bias", "snake_alpha", "snake_beta"})
                in["b" + std::to_string(block) + "_" + name] = b.get(bp + name);
        }
        model("audio-upsample", "x", {len, ch}).run(in, {{"out", y}});
        x = std::move(y);
        len = out_len;
        ch = out_ch;
    }
    // After the seven upsampling stages `len` is already at the 32 kHz rate
    // (rows * 800).  The postnet maps [len, 8] -> [len, 1].
    DeviceBuffer wav(size_t(len) * 2, "audio-postnet");
    model("audio-postnet", "x", {len, 8})
        .run({{"x", x}, {"snake_alpha", b.get("post_snake_alpha")}, {"snake_beta", b.get("post_snake_beta")},
              {"conv_post_weight", b.get("conv_post_weight")}},
             {{"out", wav}});
    std::vector<uint16_t> h(size_t(len), 0);
    wav.buf().download(h.data(), h.size() * 2);
    std::vector<float> out(h.size());
    for (size_t i = 0; i < h.size(); ++i) out[i] = bf16_to_f32(h[i]);
    return out;
}

AudioWave AudioBigVGAN::decode(const std::vector<float> &latent, int audio_t, Timing &timing) {
    if (int(latent.size()) != 32 * 2 * audio_t) fail("audio VAE latent shape mismatch");
    const double t0 = now_s();
    const int padded = vhost::audio_padded_steps(audio_t);
    const auto chunks = vhost::audio_chunk_plan(audio_t);
    AudioWave out;
    out.samples.assign(size_t(2) * audio_t * vhost::kAudioHop, 0.0f);
    std::vector<float> plane(size_t(padded) * 32, 0.0f);
    for (int stereo = 0; stereo < 2; ++stereo) {
        for (int t = 0; t < audio_t; ++t)
            for (int c = 0; c < 32; ++c)
                plane[size_t(t) * 32 + c] =
                    latent[(size_t(c) * 2 + stereo) * audio_t + t] * vhost::kAudioStd[c] +
                    vhost::kAudioMean[c];
        for (auto &chunk : chunks) {
            std::vector<float> span(plane.begin() + size_t(chunk.a) * 32,
                                    plane.begin() + size_t(chunk.b) * 32);
            auto wav = decode_span(span, chunk.b - chunk.a);
            const size_t lo = size_t(chunk.c0 - chunk.a) * vhost::kAudioHop;
            const size_t hi = size_t(chunk.c1 - chunk.a) * vhost::kAudioHop;
            if (hi > wav.size()) fail("audio span returned short waveform");
            // `wav` starts at latent step chunk.a: place each kept sample at its absolute position.
            const size_t base = size_t(chunk.a) * vhost::kAudioHop, end = size_t(audio_t) * vhost::kAudioHop;
            for (size_t i = lo; i < hi && base + i < end; ++i)
                out.samples[(base + i) * 2 + stereo] = std::clamp(wav[i], -1.0f, 1.0f);
        }
    }
    timing.total = now_s() - t0;
    return out;
}

}  // namespace axd
