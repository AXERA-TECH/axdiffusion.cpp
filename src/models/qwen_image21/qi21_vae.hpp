// Qwen-Image-2.1 VAE Decoder (hybrid_24_16) and Encoder (lat24) with zero-copy stage chaining.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "image_io.hpp"
#include "model_dir.hpp"
#include "npu.hpp"

namespace axd {
namespace qi21 {

class Qi21Vae {
public:
    explicit Qi21Vae(const ModelDir &dir);
    ~Qi21Vae();

    static bool encoder_available(const ModelDir &dir);

    // Decode normalized latents [64, lat_h, lat_w] FP32 -> RGB Image (lat_w*16 x lat_h*16).
    Image decode(const std::vector<float> &latents_nchw, int lat_h, int lat_w, double &elapsed_s);

    // Encode aligned RGB Image (w%32==0, h%32==0) -> normalized latents [64, h/16, w/16] FP32.
    std::vector<float> encode(const Image &img_aligned, double &elapsed_s);

private:
    struct MidAttnSlot {
        int bucket = 0;
        std::unique_ptr<Model> model;
        DeviceBuffer x_buf, vlen_buf, out_buf;
        std::map<std::string, DeviceBuffer> extra_ws;
    };

    static std::unique_ptr<MidAttnSlot> load_mid_slot(const std::string &path, int bucket, const char *tag);
    void ensure_encoder_loaded();
    MidAttnSlot &get_dec_mid(int bucket);
    MidAttnSlot &get_enc_mid(int bucket);
    std::vector<float> run_mid_attn(MidAttnSlot &slot, const std::vector<float> &x_nchw, int dim, int lh, int lw,
                                    const std::string &w_prefix);

    const ModelDir &dir_;
    std::vector<float> latents_mean_, latents_std_;
    std::unique_ptr<TensorBank> mid_w_;

    // Decoder static conv stages + reusable CMM buffers (zero-copy between s12->s3 and s4a->s4b->s5).
    std::unique_ptr<Model> dec_s0_pre_, dec_s0_post_;
    std::unique_ptr<Model> dec_s12_, dec_s3_;
    std::unique_ptr<Model> dec_s4a_, dec_s4b_, dec_s5_;
    DeviceBuffer dec_s0_pre_in_, dec_s0_pre_out_;
    DeviceBuffer dec_s0_post_in_, dec_s0_post_out_;
    DeviceBuffer dec_s12_in_, dec_h2_dev_, dec_s3_out_;
    DeviceBuffer dec_h3_tile_dev_, dec_h4a_dev_, dec_h4b_dev_, dec_s5_out_;

    std::map<int, std::string> dec_mid_paths_;
    std::vector<int> dec_mid_buckets_;
    std::unique_ptr<MidAttnSlot> active_dec_mid_;

    // Encoder lazy conv stages + reusable CMM buffers (zero-copy between s0a->s0b).
    bool enc_loaded_ = false;
    std::unique_ptr<Model> enc_s0a_, enc_s0b_;
    std::unique_ptr<Model> enc_s1_, enc_s2_, enc_s3_pre_, enc_s3_post_;
    DeviceBuffer enc_s0a_in_, enc_h0a_dev_, enc_s0b_out_;
    DeviceBuffer enc_s1_in_, enc_s1_out_;
    DeviceBuffer enc_s2_in_, enc_s2_out_;
    DeviceBuffer enc_s3_pre_in_, enc_s3_pre_out_;
    DeviceBuffer enc_s3_post_in_, enc_s3_post_out_;

    std::map<int, std::string> enc_mid_paths_;
    std::vector<int> enc_mid_buckets_;
    std::unique_ptr<MidAttnSlot> active_enc_mid_;
};

}  // namespace qi21
}  // namespace axd
