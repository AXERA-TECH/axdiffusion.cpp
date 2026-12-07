#include "qi21_vae.hpp"

#include <algorithm>
#include <cstring>
#include <fstream>

#include "common.hpp"
#include "json.hpp"
#include "qi21_host.hpp"
#include "safetensors.hpp"

namespace axd {
namespace qi21 {

namespace {

// Extract [C, th, tw] tile from [C, H, W] NCHW FP32 buffer at (y0, x0).
void crop_nchw_tile_ptr(const float *src, int c_cnt, int h, int w, int y0, int x0, int th, int tw,
                        std::vector<float> &dst) {
    dst.resize(size_t(c_cnt) * th * tw);
    auto copy_c = [&](size_t c0, size_t c1) {
        for (size_t c = c0; c < c1; ++c) {
            const float *sc = src + c * h * w;
            float *dc = dst.data() + c * th * tw;
            for (int dy = 0; dy < th; ++dy) {
                std::memcpy(dc + size_t(dy) * tw, sc + size_t(y0 + dy) * w + x0, size_t(tw) * sizeof(float));
            }
        }
    };
    if (c_cnt >= 16 && size_t(c_cnt) * th * tw >= 262144) {
        parallel_for(size_t(c_cnt), copy_c);
    } else {
        copy_c(0, size_t(c_cnt));
    }
}

void crop_nchw_tile(const std::vector<float> &src, int c_cnt, int h, int w, int y0, int x0, int th, int tw,
                    std::vector<float> &dst) {
    crop_nchw_tile_ptr(src.data(), c_cnt, h, w, y0, x0, th, tw, dst);
}

void tile_crop_bounds(const std::vector<int> &starts, int full_size, int tile_size,
                      std::vector<int> &lo, std::vector<int> &hi) {
    const int n = int(starts.size());
    lo.resize(n);
    hi.resize(n);
    lo[0] = 0;
    for (int i = 1; i < n; ++i) lo[i] = (starts[i - 1] + tile_size + starts[i]) / 2;
    for (int i = 0; i < n - 1; ++i) hi[i] = (starts[i] + tile_size + starts[i + 1]) / 2;
    hi[n - 1] = full_size;
}

void scatter_tile_center_crop(const float *tile, int channels, int tile_h, int tile_w,
                              int ys_i, int xs_j, int y_lo, int y_hi, int x_lo, int x_hi,
                              float *out, int out_h, int out_w) {
    const int ly0 = y_lo - ys_i;
    const int ly1 = y_hi - ys_i;
    const int lx0 = x_lo - xs_j;
    const int cw = x_hi - x_lo;
    auto copy_c = [&](size_t c0, size_t c1) {
        for (size_t c = c0; c < c1; ++c) {
            for (int y = ly0; y < ly1; ++y) {
                const int dy = ys_i + y;
                const float *sp = tile + (c * tile_h + y) * tile_w + lx0;
                float *dp = out + (c * out_h + dy) * out_w + x_lo;
                std::memcpy(dp, sp, size_t(cw) * sizeof(float));
            }
        }
    };
    if (channels >= 16 && size_t(channels) * size_t(ly1 - ly0) * size_t(cw) >= 262144) {
        parallel_for(size_t(channels), copy_c);
    } else {
        copy_c(0, size_t(channels));
    }
}

void run_single_conv(Model &m, DeviceBuffer &in_dev, DeviceBuffer &out_dev, const std::vector<float> &in_host,
                     std::vector<float> &out_host) {
    const auto in_names = m.input_names();
    const auto out_names = m.output_names();
    if (in_names.size() != 1 || out_names.size() != 1) {
        fail("Qi21Vae: expected 1-in 1-out conv kernel for " + m.path());
    }
    const size_t in_bytes = in_host.size() * sizeof(float);
    if (in_bytes != m.input_size(in_names[0])) {
        fail("Qi21Vae: input size mismatch on " + m.path());
    }
    in_dev.buf().upload(in_host.data(), in_bytes);
    m.run({{in_names[0], in_dev.buf()}}, {{out_names[0], out_dev.buf()}});
    const size_t out_bytes = m.output_size(out_names[0]);
    out_host.resize(out_bytes / sizeof(float));
    out_dev.buf().download(out_host.data(), out_bytes);
}

bool ends_with(const std::string &s, const char *sfx) {
    const size_t n = std::strlen(sfx);
    return s.size() >= n && s.compare(s.size() - n, n, sfx) == 0;
}

}  // namespace

std::unique_ptr<Qi21Vae::MidAttnSlot> Qi21Vae::load_mid_slot(const std::string &path, int bucket, const char *tag) {
    auto s = std::make_unique<Qi21Vae::MidAttnSlot>();
    s->bucket = bucket;
    s->model = std::make_unique<Model>(path);
    s->x_buf = DeviceBuffer(s->model->input_size("x"), std::string(tag) + "-x");
    s->vlen_buf = DeviceBuffer(s->model->input_size("valid_len"), std::string(tag) + "-vlen");
    const auto outs = s->model->output_names();
    if (outs.empty()) fail("Qi21Vae: mid_attn model has no outputs: " + path);
    s->out_buf = DeviceBuffer(s->model->output_size(outs[0]), std::string(tag) + "-out");
    for (const auto &iname : s->model->input_names()) {
        if (ends_with(iname, "_workspace")) {
            DeviceBuffer b(s->model->input_size(iname), std::string(tag) + "-" + iname);
            b.buf().fill_zero();
            s->extra_ws.emplace(iname, std::move(b));
        }
    }
    return s;
}

bool Qi21Vae::encoder_available(const ModelDir &dir) {
    return dir.has_axmodel("vae-enc-s0a") && dir.has_axmodel("vae-enc-s0b") && dir.has_axmodel("vae-enc-s1") &&
           dir.has_axmodel("vae-enc-s2") && dir.has_axmodel("vae-enc-s3-pre") && dir.has_axmodel("vae-enc-s3-post") &&
           !dir.tiers("vae-enc-mid-attn", "padded ").empty();
}

Qi21Vae::Qi21Vae(const ModelDir &dir) : dir_(dir) {
    std::ifstream cf(dir_.file("vae/config.json"));
    if (!cf) fail("Qi21Vae: cannot open vae/config.json");
    auto cfg = nlohmann::json::parse(cf);
    latents_mean_ = cfg.at("latents_mean").get<std::vector<float>>();
    latents_std_ = cfg.at("latents_std").get<std::vector<float>>();
    if (latents_mean_.size() != size_t(kLatentChannels) || latents_std_.size() != size_t(kLatentChannels)) {
        fail("Qi21Vae: vae/config.json latents_mean/std must have 64 entries");
    }

    // Load mid_attn weights (both enc and dec, ~16 MiB total) to CMM once.
    SafeTensors mw(dir_.file("vae/mid_attn_weights.safetensors"));
    mw.read_all();
    mid_w_ = std::make_unique<TensorBank>("qi21-vae-mid-w");
    for (const auto &name : mw.names()) {
        const auto &v = mw.get(name);
        mid_w_->add(name, v.data, v.nbytes);
    }
    mid_w_->materialize();

    // Load decoder static conv stages.
    dec_s0_pre_ = std::make_unique<Model>(dir_.axmodel("vae-dec-s0-pre"));
    dec_s0_post_ = std::make_unique<Model>(dir_.axmodel("vae-dec-s0-post"));
    dec_s12_ = std::make_unique<Model>(dir_.axmodel("vae-dec-s12"));
    dec_s3_ = std::make_unique<Model>(dir_.axmodel("vae-dec-s3"));
    dec_s4a_ = std::make_unique<Model>(dir_.axmodel("vae-dec-s4a"));
    dec_s4b_ = std::make_unique<Model>(dir_.axmodel("vae-dec-s4b"));
    dec_s5_ = std::make_unique<Model>(dir_.axmodel("vae-dec-s5"));

    dec_s0_pre_in_ = DeviceBuffer(dec_s0_pre_->input_size(dec_s0_pre_->input_names()[0]), "qi21-dec-s0pre-in");
    dec_s0_pre_out_ = DeviceBuffer(dec_s0_pre_->output_size(dec_s0_pre_->output_names()[0]), "qi21-dec-s0pre-out");
    dec_s0_post_in_ = DeviceBuffer(dec_s0_post_->input_size(dec_s0_post_->input_names()[0]), "qi21-dec-s0post-in");
    dec_s0_post_out_ = DeviceBuffer(dec_s0_post_->output_size(dec_s0_post_->output_names()[0]), "qi21-dec-s0post-out");

    // Zero-copy chain: dec_s12 -> dec_h2_dev_ -> dec_s3.
    dec_s12_in_ = DeviceBuffer(dec_s12_->input_size(dec_s12_->input_names()[0]), "qi21-dec-s12-in");
    const size_t h2_sz = dec_s12_->output_size(dec_s12_->output_names()[0]);
    if (h2_sz != dec_s3_->input_size(dec_s3_->input_names()[0])) {
        fail("Qi21Vae: dec_s12 output size != dec_s3 input size");
    }
    dec_h2_dev_ = DeviceBuffer(h2_sz, "qi21-dec-h2");
    dec_s3_out_ = DeviceBuffer(dec_s3_->output_size(dec_s3_->output_names()[0]), "qi21-dec-s3-out");

    // Zero-copy chain: dec_h3_tile_dev_ -> dec_s4a -> dec_h4a_dev_ -> dec_s4b (+ dec_h3_tile_dev_) -> dec_h4b_dev_ -> dec_s5.
    const size_t h3_sz = dec_s4a_->input_size(dec_s4a_->input_names()[0]);
    const size_t h4a_sz = dec_s4a_->output_size(dec_s4a_->output_names()[0]);
    const auto s4b_ins = dec_s4b_->input_names();
    if (s4b_ins.size() != 2 || dec_s4b_->input_size(s4b_ins[0]) != h4a_sz || dec_s4b_->input_size(s4b_ins[1]) != h3_sz) {
        fail("Qi21Vae: dec_s4b input signatures do not match (h4a, h3_tile)");
    }
    const size_t h4b_sz = dec_s4b_->output_size(dec_s4b_->output_names()[0]);
    if (h4b_sz != dec_s5_->input_size(dec_s5_->input_names()[0])) {
        fail("Qi21Vae: dec_s4b output size != dec_s5 input size");
    }
    dec_h3_tile_dev_ = DeviceBuffer(h3_sz, "qi21-dec-h3tile");
    dec_h4a_dev_ = DeviceBuffer(h4a_sz, "qi21-dec-h4a");
    dec_h4b_dev_ = DeviceBuffer(h4b_sz, "qi21-dec-h4b");
    dec_s5_out_ = DeviceBuffer(dec_s5_->output_size(dec_s5_->output_names()[0]), "qi21-dec-s5-out");

    dec_mid_paths_ = dir_.tiers("vae-dec-mid-attn", "padded ");
    for (const auto &kv : dec_mid_paths_) dec_mid_buckets_.push_back(kv.first);
    std::sort(dec_mid_buckets_.begin(), dec_mid_buckets_.end());

    enc_mid_paths_ = dir_.tiers("vae-enc-mid-attn", "padded ");
    for (const auto &kv : enc_mid_paths_) enc_mid_buckets_.push_back(kv.first);
    std::sort(enc_mid_buckets_.begin(), enc_mid_buckets_.end());
}

Qi21Vae::~Qi21Vae() {
    active_enc_mid_.reset();
    active_dec_mid_.reset();
    enc_s3_post_.reset();
    enc_s3_pre_.reset();
    enc_s2_.reset();
    enc_s1_.reset();
    enc_s0b_.reset();
    enc_s0a_.reset();
    dec_s5_.reset();
    dec_s4b_.reset();
    dec_s4a_.reset();
    dec_s3_.reset();
    dec_s12_.reset();
    dec_s0_post_.reset();
    dec_s0_pre_.reset();
    mid_w_.reset();
}

void Qi21Vae::ensure_encoder_loaded() {
    if (enc_loaded_) return;
    double t0 = now_s();
    enc_s0a_ = std::make_unique<Model>(dir_.axmodel("vae-enc-s0a"));
    enc_s0b_ = std::make_unique<Model>(dir_.axmodel("vae-enc-s0b"));
    enc_s1_ = std::make_unique<Model>(dir_.axmodel("vae-enc-s1"));
    enc_s2_ = std::make_unique<Model>(dir_.axmodel("vae-enc-s2"));
    enc_s3_pre_ = std::make_unique<Model>(dir_.axmodel("vae-enc-s3-pre"));
    enc_s3_post_ = std::make_unique<Model>(dir_.axmodel("vae-enc-s3-post"));

    enc_s0a_in_ = DeviceBuffer(enc_s0a_->input_size(enc_s0a_->input_names()[0]), "qi21-enc-s0a-in");
    const size_t h0a_sz = enc_s0a_->output_size(enc_s0a_->output_names()[0]);
    if (h0a_sz != enc_s0b_->input_size(enc_s0b_->input_names()[0])) {
        fail("Qi21Vae: enc_s0a output size != enc_s0b input size");
    }
    enc_h0a_dev_ = DeviceBuffer(h0a_sz, "qi21-enc-h0a");
    enc_s0b_out_ = DeviceBuffer(enc_s0b_->output_size(enc_s0b_->output_names()[0]), "qi21-enc-s0b-out");

    enc_s1_in_ = DeviceBuffer(enc_s1_->input_size(enc_s1_->input_names()[0]), "qi21-enc-s1-in");
    enc_s1_out_ = DeviceBuffer(enc_s1_->output_size(enc_s1_->output_names()[0]), "qi21-enc-s1-out");
    enc_s2_in_ = DeviceBuffer(enc_s2_->input_size(enc_s2_->input_names()[0]), "qi21-enc-s2-in");
    enc_s2_out_ = DeviceBuffer(enc_s2_->output_size(enc_s2_->output_names()[0]), "qi21-enc-s2-out");
    enc_s3_pre_in_ = DeviceBuffer(enc_s3_pre_->input_size(enc_s3_pre_->input_names()[0]), "qi21-enc-s3pre-in");
    enc_s3_pre_out_ = DeviceBuffer(enc_s3_pre_->output_size(enc_s3_pre_->output_names()[0]), "qi21-enc-s3pre-out");
    enc_s3_post_in_ = DeviceBuffer(enc_s3_post_->input_size(enc_s3_post_->input_names()[0]), "qi21-enc-s3post-in");
    enc_s3_post_out_ = DeviceBuffer(enc_s3_post_->output_size(enc_s3_post_->output_names()[0]), "qi21-enc-s3post-out");

    enc_loaded_ = true;
    AXD_LOG("VAE encoder loaded in %.2f s", now_s() - t0);
}

Qi21Vae::MidAttnSlot &Qi21Vae::get_dec_mid(int bucket) {
    if (active_dec_mid_ && active_dec_mid_->bucket == bucket) return *active_dec_mid_;
    active_dec_mid_.reset();
    active_dec_mid_ = load_mid_slot(dec_mid_paths_.at(bucket), bucket, "qi21-dec-mid");
    return *active_dec_mid_;
}

Qi21Vae::MidAttnSlot &Qi21Vae::get_enc_mid(int bucket) {
    if (active_enc_mid_ && active_enc_mid_->bucket == bucket) return *active_enc_mid_;
    active_enc_mid_.reset();
    active_enc_mid_ = load_mid_slot(enc_mid_paths_.at(bucket), bucket, "qi21-enc-mid");
    return *active_enc_mid_;
}

std::vector<float> Qi21Vae::run_mid_attn(MidAttnSlot &slot, const std::vector<float> &x_nchw, int dim, int lh, int lw,
                                         const std::string &w_prefix) {
    const int ntok = lh * lw;
    const int seq = slot.bucket;
    std::vector<uint16_t> x_bf16(size_t(seq) * dim, 0);
    parallel_for(size_t(ntok), [&](size_t t0, size_t t1) {
        for (size_t t = t0; t < t1; ++t) {
            uint16_t *dst_t = x_bf16.data() + t * dim;
            for (int c = 0; c < dim; ++c) {
                dst_t[c] = f32_to_bf16(x_nchw[size_t(c) * ntok + t]);
            }
        }
    });
    slot.x_buf.buf().upload(x_bf16.data(), x_bf16.size() * 2);
    int32_t vlen = ntok;
    slot.vlen_buf.buf().upload(&vlen, sizeof(int32_t));

    Bindings ins = {
        {"x", slot.x_buf.buf()},
        {"valid_len", slot.vlen_buf.buf()},
        {"norm_gamma", mid_w_->get(w_prefix + ".norm_gamma")},
        {"qkv_weight", mid_w_->get(w_prefix + ".qkv_weight")},
        {"qkv_bias", mid_w_->get(w_prefix + ".qkv_bias")},
        {"proj_weight", mid_w_->get(w_prefix + ".proj_weight")},
        {"proj_bias", mid_w_->get(w_prefix + ".proj_bias")},
    };
    for (const auto &kv : slot.extra_ws) ins[kv.first] = kv.second.buf();
    const std::string out_name = slot.model->output_names()[0];
    slot.model->run(ins, {{out_name, slot.out_buf.buf()}});

    std::vector<uint16_t> out_bf16(size_t(ntok) * dim);
    slot.out_buf.buf().download(out_bf16.data(), out_bf16.size() * 2);

    std::vector<float> out_nchw(size_t(dim) * ntok);
    parallel_for(size_t(dim), [&](size_t c0, size_t c1) {
        for (size_t c = c0; c < c1; ++c) {
            float *dst_c = out_nchw.data() + c * ntok;
            for (int t = 0; t < ntok; ++t) {
                dst_c[t] = bf16_to_f32(out_bf16[size_t(t) * dim + c]);
            }
        }
    });
    return out_nchw;
}

Image Qi21Vae::decode(const std::vector<float> &latents_nchw, int lat_h, int lat_w, double &elapsed_s) {
    const bool prof = std::getenv("AXD_PROF") != nullptr;
    const double t0 = now_s();
    if (lat_h < 24 || lat_w < 24 || latents_nchw.size() != size_t(kLatentChannels) * lat_h * lat_w) {
        fail("Qi21Vae::decode: invalid latent shape (" + std::to_string(lat_h) + "x" + std::to_string(lat_w) + ")");
    }
    const int ntok = lat_h * lat_w;
    const int out_h = lat_h * kVaeScale;
    const int out_w = lat_w * kVaeScale;

    // 0. Denormalize latents: z_raw = z_norm * std + mean.
    std::vector<float> z_raw(latents_nchw.size());
    for (int c = 0; c < kLatentChannels; ++c) {
        const float std_c = latents_std_[c];
        const float mean_c = latents_mean_[c];
        const float *src = latents_nchw.data() + size_t(c) * ntok;
        float *dst = z_raw.data() + size_t(c) * ntok;
        for (int i = 0; i < ntok; ++i) dst[i] = src[i] * std_c + mean_c;
    }

    const auto ys0 = vae_tile_starts(lat_h, 24, 6);
    const auto xs0 = vae_tile_starts(lat_w, 24, 6);
    const auto yst = vae_tile_starts(lat_h, 24, 2);
    const auto xst = vae_tile_starts(lat_w, 24, 2);
    const auto ys16 = vae_tile_starts(lat_h, 16, 2);
    const auto xs16 = vae_tile_starts(lat_w, 16, 2);

    std::vector<float> tile_in;

    // 1. dec_s0_pre_lat24 -> [1152, lat_h, lat_w]
    std::vector<std::vector<float>> t_pre;
    t_pre.reserve(ys0.size() * xs0.size());
    for (int y : ys0) {
        for (int x : xs0) {
            crop_nchw_tile(z_raw, kLatentChannels, lat_h, lat_w, y, x, 24, 24, tile_in);
            std::vector<float> tout;
            run_single_conv(*dec_s0_pre_, dec_s0_pre_in_, dec_s0_pre_out_, tile_in, tout);
            t_pre.push_back(std::move(tout));
        }
    }
    auto h_pre = vae_assemble_center_crop(t_pre, int(ys0.size()), int(xs0.size()), ys0, xs0, 1152, lat_h, lat_w, 24, 24);
    t_pre.clear();

    // 2. Global dec_mid_attn
    const int bkt = pick_tier_1d(dec_mid_buckets_, ntok, "vae-dec-mid-attn");
    auto h_att = run_mid_attn(get_dec_mid(bkt), h_pre, 1152, lat_h, lat_w, "dec");
    h_pre.clear();

    const double tv_s0mid = now_s();
    // 3. dec_s0_post_lat24 -> [1152, lat_h, lat_w]
    std::vector<std::vector<float>> t_post;
    t_post.reserve(ys0.size() * xs0.size());
    for (int y : ys0) {
        for (int x : xs0) {
            crop_nchw_tile(h_att, 1152, lat_h, lat_w, y, x, 24, 24, tile_in);
            std::vector<float> tout;
            run_single_conv(*dec_s0_post_, dec_s0_post_in_, dec_s0_post_out_, tile_in, tout);
            t_post.push_back(std::move(tout));
        }
    }
    auto h0 = vae_assemble_center_crop(t_post, int(ys0.size()), int(xs0.size()), ys0, xs0, 1152, lat_h, lat_w, 24, 24);
    t_post.clear();
    h_att.clear();

    const double tv_s0post = now_s();
    // 4. dec_s12_lat24 -> dec_s3_lat24 (ZERO-COPY via dec_h2_dev_) -> [c_h3, lat_h*8, lat_w*8]
    const std::string s12_in = dec_s12_->input_names()[0];
    const std::string s12_out = dec_s12_->output_names()[0];
    const std::string s3_in = dec_s3_->input_names()[0];
    const std::string s3_out = dec_s3_->output_names()[0];
    const size_t s3_out_bytes = dec_s3_->output_size(s3_out);
    const int c_h3 = int(s3_out_bytes / (sizeof(float) * 192 * 192));

    std::vector<int> yst8(yst.size()), xst8(xst.size()), yst8_lo, yst8_hi, xst8_lo, xst8_hi;
    for (size_t i = 0; i < yst.size(); ++i) yst8[i] = yst[i] * 8;
    for (size_t i = 0; i < xst.size(); ++i) xst8[i] = xst[i] * 8;
    tile_crop_bounds(yst8, lat_h * 8, 192, yst8_lo, yst8_hi);
    tile_crop_bounds(xst8, lat_w * 8, 192, xst8_lo, xst8_hi);

    std::unique_ptr<float[]> h3_full(new float[size_t(c_h3) * (lat_h * 8) * (lat_w * 8)]);
    std::unique_ptr<float[]> s3_tile(new float[s3_out_bytes / sizeof(float)]);
    for (size_t yi = 0; yi < yst.size(); ++yi) {
        for (size_t xi = 0; xi < xst.size(); ++xi) {
            crop_nchw_tile(h0, 1152, lat_h, lat_w, yst[yi], xst[xi], 24, 24, tile_in);
            dec_s12_in_.buf().upload(tile_in.data(), tile_in.size() * sizeof(float));
            dec_s12_->run({{s12_in, dec_s12_in_.buf()}}, {{s12_out, dec_h2_dev_.buf()}});
            dec_s3_->run({{s3_in, dec_h2_dev_.buf()}}, {{s3_out, dec_s3_out_.buf()}});
            dec_s3_out_.buf().download(s3_tile.get(), s3_out_bytes);
            scatter_tile_center_crop(s3_tile.get(), c_h3, 192, 192, yst8[yi], xst8[xi],
                                     yst8_lo[yi], yst8_hi[yi], xst8_lo[xi], xst8_hi[xi],
                                     h3_full.get(), lat_h * 8, lat_w * 8);
        }
    }
    s3_tile.reset();
    h0.clear();

    const double tv_s123 = now_s();
    // 5. dec_s4a -> dec_s4b -> dec_s5 (ZERO-COPY via dec_h3_tile_dev_, dec_h4a_dev_, dec_h4b_dev_) -> [4, out_h, out_w]
    const std::string s4a_in = dec_s4a_->input_names()[0];
    const std::string s4a_out = dec_s4a_->output_names()[0];
    const auto s4b_ins = dec_s4b_->input_names();
    const std::string s4b_out = dec_s4b_->output_names()[0];
    const std::string s5_in = dec_s5_->input_names()[0];
    const std::string s5_out = dec_s5_->output_names()[0];
    const size_t s5_out_bytes = dec_s5_->output_size(s5_out);

    std::vector<int> ys16_px(ys16.size()), xs16_px(xs16.size()), ys16_lo, ys16_hi, xs16_lo, xs16_hi;
    for (size_t i = 0; i < ys16.size(); ++i) ys16_px[i] = ys16[i] * 16;
    for (size_t i = 0; i < xs16.size(); ++i) xs16_px[i] = xs16[i] * 16;
    tile_crop_bounds(ys16_px, out_h, 256, ys16_lo, ys16_hi);
    tile_crop_bounds(xs16_px, out_w, 256, xs16_lo, xs16_hi);

    std::vector<float> y_rgba(size_t(4) * out_h * out_w);
    std::unique_ptr<float[]> s5_tile(new float[s5_out_bytes / sizeof(float)]);
    for (size_t yi = 0; yi < ys16.size(); ++yi) {
        for (size_t xi = 0; xi < xs16.size(); ++xi) {
            crop_nchw_tile_ptr(h3_full.get(), c_h3, lat_h * 8, lat_w * 8, ys16[yi] * 8, xs16[xi] * 8, 128, 128, tile_in);
            dec_h3_tile_dev_.buf().upload(tile_in.data(), tile_in.size() * sizeof(float));
            dec_s4a_->run({{s4a_in, dec_h3_tile_dev_.buf()}}, {{s4a_out, dec_h4a_dev_.buf()}});
            dec_s4b_->run({{s4b_ins[0], dec_h4a_dev_.buf()}, {s4b_ins[1], dec_h3_tile_dev_.buf()}},
                          {{s4b_out, dec_h4b_dev_.buf()}});
            dec_s5_->run({{s5_in, dec_h4b_dev_.buf()}}, {{s5_out, dec_s5_out_.buf()}});
            dec_s5_out_.buf().download(s5_tile.get(), s5_out_bytes);
            scatter_tile_center_crop(s5_tile.get(), 4, 256, 256, ys16_px[yi], xs16_px[xi],
                                     ys16_lo[yi], ys16_hi[yi], xs16_lo[xi], xs16_hi[xi],
                                     y_rgba.data(), out_h, out_w);
        }
    }
    const double tv_s45_loop = now_s();
    s5_tile.reset();
    h3_full.reset();
    const double tv_assem = now_s();
    Image img = vae_rgba_to_image(y_rgba, out_h, out_w);
    elapsed_s = now_s() - t0;
    if (prof) {
        std::fprintf(stderr, "[prof][vae_dec] total=%.3fs s0pre+mid=%.3fs s0post=%.3fs s123=%.3fs s45_tiles=%.3fs assem=%.3fs rgba2img=%.3fs\n",
                     elapsed_s, tv_s0mid - t0, tv_s0post - tv_s0mid, tv_s123 - tv_s0post,
                     tv_s45_loop - tv_s123, tv_assem - tv_s45_loop, now_s() - tv_assem);
    }
    return img;
}

std::vector<float> Qi21Vae::encode(const Image &img_aligned, double &elapsed_s) {
    ensure_encoder_loaded();
    const double t0 = now_s();
    auto rgba = image_to_vae_rgba(img_aligned);
    const int h = img_aligned.height;
    const int w = img_aligned.width;
    const int lh = h / kVaeScale;
    const int lw = w / kVaeScale;
    if (lh < 24 || lw < 24) {
        fail("Qi21Vae::encode: aligned image too small for lat24 encoder (" + std::to_string(w) + "x" +
             std::to_string(h) + ")");
    }
    const int ntok = lh * lw;

    const auto ys16 = vae_tile_starts(lh, 16, 4);
    const auto xs16 = vae_tile_starts(lw, 16, 4);
    const auto ys24 = vae_tile_starts(lh, 24, 8);
    const auto xs24 = vae_tile_starts(lw, 24, 8);

    std::vector<float> tile_in;

    // 1. enc_s0a -> enc_s0b (ZERO-COPY via enc_h0a_dev_) -> [c0, lh*2, lw*2]
    const std::string s0a_in = enc_s0a_->input_names()[0];
    const std::string s0a_out = enc_s0a_->output_names()[0];
    const std::string s0b_in = enc_s0b_->input_names()[0];
    const std::string s0b_out = enc_s0b_->output_names()[0];
    const size_t s0b_out_bytes = enc_s0b_->output_size(s0b_out);
    const int c0 = int(s0b_out_bytes / (sizeof(float) * 32 * 32));

    std::vector<std::vector<float>> t_s0;
    t_s0.reserve(ys16.size() * xs16.size());
    for (int yl : ys16) {
        for (int xl : xs16) {
            crop_nchw_tile(rgba, 4, h, w, yl * 16, xl * 16, 256, 256, tile_in);
            enc_s0a_in_.buf().upload(tile_in.data(), tile_in.size() * sizeof(float));
            enc_s0a_->run({{s0a_in, enc_s0a_in_.buf()}}, {{s0a_out, enc_h0a_dev_.buf()}});
            enc_s0b_->run({{s0b_in, enc_h0a_dev_.buf()}}, {{s0b_out, enc_s0b_out_.buf()}});
            std::vector<float> tout(s0b_out_bytes / sizeof(float));
            enc_s0b_out_.buf().download(tout.data(), s0b_out_bytes);
            t_s0.push_back(std::move(tout));
        }
    }
    rgba.clear();
    std::vector<int> ys16_2(ys16.size()), xs16_2(xs16.size());
    for (size_t i = 0; i < ys16.size(); ++i) ys16_2[i] = ys16[i] * 2;
    for (size_t i = 0; i < xs16.size(); ++i) xs16_2[i] = xs16[i] * 2;
    auto h0 = vae_assemble_center_crop(t_s0, int(ys16.size()), int(xs16.size()), ys16_2, xs16_2, c0, lh * 2, lw * 2,
                                       32, 32);
    t_s0.clear();

    // 2. enc_s1_lat24 -> [c1, lh, lw]
    const int c1 = int(enc_s1_->output_size(enc_s1_->output_names()[0]) / (sizeof(float) * 24 * 24));
    std::vector<std::vector<float>> t_s1;
    t_s1.reserve(ys24.size() * xs24.size());
    for (int y : ys24) {
        for (int x : xs24) {
            crop_nchw_tile(h0, c0, lh * 2, lw * 2, y * 2, x * 2, 48, 48, tile_in);
            std::vector<float> tout;
            run_single_conv(*enc_s1_, enc_s1_in_, enc_s1_out_, tile_in, tout);
            t_s1.push_back(std::move(tout));
        }
    }
    auto h1 = vae_assemble_center_crop(t_s1, int(ys24.size()), int(xs24.size()), ys24, xs24, c1, lh, lw, 24, 24);
    t_s1.clear();
    h0.clear();

    // 3. enc_s2_lat24 -> [c2, lh, lw]
    const int c2 = int(enc_s2_->output_size(enc_s2_->output_names()[0]) / (sizeof(float) * 24 * 24));
    std::vector<std::vector<float>> t_s2;
    t_s2.reserve(ys24.size() * xs24.size());
    for (int y : ys24) {
        for (int x : xs24) {
            crop_nchw_tile(h1, c1, lh, lw, y, x, 24, 24, tile_in);
            std::vector<float> tout;
            run_single_conv(*enc_s2_, enc_s2_in_, enc_s2_out_, tile_in, tout);
            t_s2.push_back(std::move(tout));
        }
    }
    auto h2 = vae_assemble_center_crop(t_s2, int(ys24.size()), int(xs24.size()), ys24, xs24, c2, lh, lw, 24, 24);
    t_s2.clear();
    h1.clear();

    // 4. enc_s3_pre_lat24 -> [768, lh, lw]
    std::vector<std::vector<float>> t_s3p;
    t_s3p.reserve(ys24.size() * xs24.size());
    for (int y : ys24) {
        for (int x : xs24) {
            crop_nchw_tile(h2, c2, lh, lw, y, x, 24, 24, tile_in);
            std::vector<float> tout;
            run_single_conv(*enc_s3_pre_, enc_s3_pre_in_, enc_s3_pre_out_, tile_in, tout);
            t_s3p.push_back(std::move(tout));
        }
    }
    auto h3p = vae_assemble_center_crop(t_s3p, int(ys24.size()), int(xs24.size()), ys24, xs24, 768, lh, lw, 24, 24);
    t_s3p.clear();
    h2.clear();

    // 5. Global enc_mid_attn -> [768, lh, lw]
    const int bkt = pick_tier_1d(enc_mid_buckets_, ntok, "vae-enc-mid-attn");
    auto h3a = run_mid_attn(get_enc_mid(bkt), h3p, 768, lh, lw, "enc");
    h3p.clear();

    // 6. enc_s3_post_lat24 -> [128, lh, lw], take first 64 channels (posterior mean) and normalize.
    std::vector<std::vector<float>> t_s3q;
    t_s3q.reserve(ys24.size() * xs24.size());
    for (int y : ys24) {
        for (int x : xs24) {
            crop_nchw_tile(h3a, 768, lh, lw, y, x, 24, 24, tile_in);
            std::vector<float> tout;
            run_single_conv(*enc_s3_post_, enc_s3_post_in_, enc_s3_post_out_, tile_in, tout);
            t_s3q.push_back(std::move(tout));
        }
    }
    auto z128 = vae_assemble_center_crop(t_s3q, int(ys24.size()), int(xs24.size()), ys24, xs24, 128, lh, lw, 24, 24);
    t_s3q.clear();
    h3a.clear();

    std::vector<float> z_norm(size_t(kLatentChannels) * ntok);
    for (int c = 0; c < kLatentChannels; ++c) {
        const float mean_c = latents_mean_[c];
        const float inv_std_c = 1.0f / latents_std_[c];
        const float *src = z128.data() + size_t(c) * ntok;
        float *dst = z_norm.data() + size_t(c) * ntok;
        for (int i = 0; i < ntok; ++i) dst[i] = (src[i] - mean_c) * inv_std_c;
    }
    elapsed_s = now_s() - t0;
    return z_norm;
}

}  // namespace qi21
}  // namespace axd
