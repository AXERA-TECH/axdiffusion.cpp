// MiniMax-H3 video plugin: Qwen3-VL text/vision -> packed H3 DiT -> Sol VAE + BigVGAN.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <map>

#include "arena.hpp"
#include "audio_bigvgan.hpp"
#include "common.hpp"
#include "debug_io.hpp"
#include "edit_host.hpp"
#include "h3_image_vae_encoder.hpp"
#include "h3_latent_bridge.hpp"
#include "ltx_frame_encoder.hpp"
#include "ltx_refiner.hpp"
#include "ltx_video_decoder.hpp"
#include "h3_video_dit.hpp"
#include "json.hpp"
#include "model.hpp"
#include "model_dir.hpp"
#include "qwen_text_encoder.hpp"
#include "qwen_vision.hpp"
#include "random.hpp"
#include "safetensors.hpp"
#include "tokenizer.hpp"
#include "vae_sol.hpp"
#include "video_host.hpp"

namespace axd {

namespace {

constexpr int kVideoFps = 24;
constexpr int kKeyframeEncodeSeed = 42;

struct Preset {
    std::string name;
    int width = 0, height = 0;
    double duration = 0;
    int frame_count = 0, latent_t = 0, latent_h = 0, latent_w = 0, audio_t = 0;
    bool sol_ready = false;
    bool refined = false;  // stage 1 of the two-stage flow: the latent goes to the refiner, not the Sol VAE
    int out_width = 0, out_height = 0;  // two-stage: size of the finished video, which is what a request names
    std::vector<float> refine_sigmas;   // two-stage: the refiner's noise schedule
};

std::string shape_text(const std::vector<int64_t> &shape) {
    std::string s = "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i) s += ",";
        s += std::to_string(shape[i]);
    }
    return s + "]";
}

std::vector<float> read_float_file(const std::string &path, const std::string &what,
                                   const std::string &preferred = {}) {
    SafeTensors st(path);
    auto names = st.names();
    if (names.empty()) fail(what + ": " + path + " contains no tensors");
    auto it = preferred.empty() ? names.end() : std::find(names.begin(), names.end(), preferred);
    auto &t = st.get(it == names.end() ? names.front() : *it);
    if (t.dtype == "F32") {
        std::vector<float> out(size_t(t.numel()));
        std::memcpy(out.data(), t.data, t.nbytes);
        return out;
    }
    if (t.dtype == "BF16" || t.dtype == "F16") return to_f32(t);
    fail(what + " must be F32/BF16/F16, got " + t.dtype + " in " + path);
}

std::vector<uint16_t> read_bf16_file(const std::string &path, const std::string &what,
                                     const std::string &preferred = {}) {
    SafeTensors st(path);
    auto names = st.names();
    if (names.empty()) fail(what + ": " + path + " contains no tensors");
    auto it = preferred.empty() ? names.end() : std::find(names.begin(), names.end(), preferred);
    auto &t = st.get(it == names.end() ? names.front() : *it);
    if (t.dtype == "BF16") {
        std::vector<uint16_t> out(size_t(t.numel()));
        std::memcpy(out.data(), t.data, t.nbytes);
        return out;
    }
    if (t.dtype == "F32" || t.dtype == "F16") return to_bf16(t);
    fail(what + " must be BF16/F32/F16, got " + t.dtype + " in " + path);
}

void dump_tensor(const std::string &name, const std::string &dtype, const std::vector<int64_t> &shape,
                 const void *data, size_t bytes) {
    if (debug_dump_dir().empty()) return;
    write_safetensors(debug_dump_dir() + "/" + name,
                      {{name.substr(0, name.find('.')), dtype, shape, data, bytes}});
}

void dump_f32(const std::string &name, const std::vector<int64_t> &shape, const std::vector<float> &v) {
    dump_tensor(name, "F32", shape, v.data(), v.size() * 4);
}

void dump_bf16(const std::string &name, const std::vector<int64_t> &shape, const std::vector<uint16_t> &v) {
    dump_tensor(name, "BF16", shape, v.data(), v.size() * 2);
}

std::vector<Preset> load_presets(const ModelDir &dir) {
    std::ifstream f(dir.file("config/presets.json"));
    if (!f) fail("video model directory has no config/presets.json");
    auto j = nlohmann::json::parse(f);
    std::vector<Preset> out;
    for (auto &p : j.at("presets")) {
        Preset v;
        v.name = p.value("name", std::string());
        v.width = p.at("width").get<int>();
        v.height = p.at("height").get<int>();
        v.duration = p.at("duration_seconds").get<double>();
        v.frame_count = p.at("frame_count").get<int>();
        auto lat = p.at("latent").get<std::vector<int>>();
        if (lat.size() != 3 || lat[0] <= 0 || lat[1] <= 0 || lat[2] <= 0) fail(v.name + ": bad latent geometry");
        v.latent_t = lat[0], v.latent_h = lat[1], v.latent_w = lat[2];
        v.audio_t = p.at("audio_t").get<int>();
        v.sol_ready = p.value("sol_ready", false);
        v.refined = p.value("refined", false);
        if (v.refined) {
            auto o = p.at("output").get<std::vector<int>>();
            if (o.size() != 2 || o[0] <= 0 || o[1] <= 0) fail(v.name + ": a two-stage preset needs output [width, height]");
            v.out_width = o[0], v.out_height = o[1];
            // the official two-stage schedule unless the preset names its own
            v.refine_sigmas = p.value("refine_sigmas", std::vector<float>{0.909375f, 0.725f, 0.421875f, 0.0f});
        }
        out.push_back(std::move(v));
    }
    if (out.empty()) fail("config/presets.json has no presets");
    return out;
}

struct TextPresentation {
    std::vector<int32_t> ids;
    std::vector<int32_t> tags;       // packed AdaLN tags: 1 text, 0 vision
    std::vector<int32_t> mm_types;   // Qwen M-RoPE image-pad mask
    std::array<int, 3> grid{1, 0, 0};
    std::vector<std::array<int, 3>> grids;
    int prompt_tokens = 0;
    int image_tokens = 0;
    bool truncated = false;
};

TextPresentation make_text_presentation(Tokenizer &tok, const std::string &prompt,
                                        const std::vector<int32_t> &prompt_ids, int width, int height,
                                        bool with_image) {
    TextPresentation p;
    if (with_image) {
        if (width % 32 || height % 32) fail("img2video canvas must be a multiple of 32 pixels");
        auto label = tok.encode("<Picture 1>: ");
        p.grid = {1, height / 16, width / 16};
        p.image_tokens = p.grid[1] * p.grid[2] / (edit::kVitMerge * edit::kVitMerge);
        auto core = vhost::text_presentation(label, prompt_ids, p.image_tokens, edit::kVisionStartId,
                                             edit::kImageTokenId, edit::kVisionEndId);
        p.grids = {p.grid};
        p.ids = std::move(core.ids);
        p.tags = std::move(core.tags);
        p.mm_types = std::move(core.mm_types);
        p.prompt_tokens = core.prompt_tokens;
    } else {
        auto core = vhost::text_presentation({}, prompt_ids, 0, edit::kVisionStartId, edit::kImageTokenId,
                                             edit::kVisionEndId);
        p.ids = std::move(core.ids);
        p.tags = std::move(core.tags);
        p.mm_types = std::move(core.mm_types);
        p.prompt_tokens = core.prompt_tokens;
    }
    if (prompt.empty() && prompt_ids.empty()) fail("prompt produced no tokens");
    return p;
}

TextPresentation make_text_presentation_multi(Tokenizer &tok, const std::string &prompt,
                                              const std::vector<int32_t> &prompt_ids,
                                              const std::vector<std::array<int, 3>> &grids) {
    TextPresentation p;
    std::vector<std::vector<int32_t>> labels;
    std::vector<int> image_tokens;
    p.grids = grids;
    for (size_t i = 0; i < grids.size(); ++i) {
        if (grids[i][1] <= 0 || grids[i][2] <= 0 || grids[i][1] % edit::kVitMerge || grids[i][2] % edit::kVitMerge)
            fail("reference image grid must be a positive multiple of the 2x2 ViT merge");
        labels.push_back(tok.encode("<Picture " + std::to_string(i + 1) + ">: "));
        image_tokens.push_back(grids[i][1] * grids[i][2] / (edit::kVitMerge * edit::kVitMerge));
    }
    auto core = vhost::text_presentation_multi(labels, prompt_ids, image_tokens, edit::kVisionStartId,
                                               edit::kImageTokenId, edit::kVisionEndId);
    p.ids = std::move(core.ids);
    p.tags = std::move(core.tags);
    p.mm_types = std::move(core.mm_types);
    p.prompt_tokens = core.prompt_tokens;
    p.image_tokens = core.image_tokens;
    if (prompt.empty() && prompt_ids.empty()) fail("prompt produced no tokens");
    return p;
}

// Human-readable presentation string matching the GPU golden's
// template_text_utf8.  The special tokens stay as literal text; only the
// tokenizer turns them into ids.
std::string template_text(const std::string &prompt, bool with_image, int image_tokens) {
    if (!with_image) return prompt;
    std::string s = "<Picture 1>: <|vision_start|>";
    s.reserve(s.size() + size_t(image_tokens) * 13 + 32 + prompt.size());
    for (int i = 0; i < image_tokens; ++i) s += "<|image_pad|>";
    s += "<|vision_end|>";
    s += prompt;
    return s;
}

std::string template_text_multi(const std::string &prompt, const std::vector<int> &image_tokens) {
    std::string s;
    for (size_t i = 0; i < image_tokens.size(); ++i) {
        s += "<Picture " + std::to_string(i + 1) + ">: <|vision_start|>";
        s.reserve(s.size() + size_t(image_tokens[i]) * 13 + 32);
        for (int k = 0; k < image_tokens[i]; ++k) s += "<|image_pad|>";
        s += "<|vision_end|>";
    }
    s += prompt;
    return s;
}

std::vector<int32_t> truncate_prompt(Tokenizer &tok, const std::string &prompt, int limit, bool &truncated) {
    auto ids = tok.encode(prompt);
    truncated = false;
    if (int(ids.size()) <= limit) return ids;
    truncated = true;
    if (limit <= 0) return {};
    std::vector<size_t> starts;
    for (size_t i = 0; i < prompt.size(); ++i)
        if ((static_cast<unsigned char>(prompt[i]) & 0xC0) != 0x80) starts.push_back(i);
    size_t lo = 0, hi = starts.size();
    while (lo < hi) {
        size_t mid = (lo + hi + 1) / 2;
        size_t bytes = mid < starts.size() ? starts[mid] : prompt.size();
        if (int(tok.encode(prompt.substr(0, bytes)).size()) <= limit) lo = mid;
        else hi = mid - 1;
    }
    size_t bytes = lo < starts.size() ? starts[lo] : prompt.size();
    ids = tok.encode(prompt.substr(0, bytes));
    while (int(ids.size()) > limit) ids.pop_back();
    return ids;
}

std::vector<float> video_rows_to_latent(const std::vector<float> &rows, const vhost::Geometry &g) {
    return vhost::unpatchify_video(rows, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w);
}

std::vector<float> audio_rows_to_latent(const std::vector<float> &rows, int audio_t) {
    return vhost::audio_latent_from_rows(rows, audio_t);
}

// Centre crop to the aspect ratio of the output, so that the following resize does not stretch the picture.
// An image within 3% of the output aspect ratio is returned unchanged: the reference pipeline resizes such a
// picture straight to the canvas (e.g. 16:9 to 1344x768), and so do we.
Image crop_to_aspect(const Image &in, int out_w, int out_h) {
    int w = in.width, h = in.height;
    const double skew = (double(w) * out_h) / (double(h) * out_w);
    if (skew > 0.97 && skew < 1.03) return in;
    if (int64_t(w) * out_h > int64_t(h) * out_w) w = int((int64_t(h) * out_w + out_h / 2) / out_h);
    else h = int((int64_t(w) * out_h + out_w / 2) / out_w);
    w = std::max(1, std::min(w, in.width));
    h = std::max(1, std::min(h, in.height));
    if (w == in.width && h == in.height) return in;
    const int x0 = (in.width - w) / 2, y0 = (in.height - h) / 2;
    Image out;
    out.width = w;
    out.height = h;
    out.rgb.resize(size_t(w) * h * 3);
    for (int y = 0; y < h; ++y)
        std::memcpy(&out.rgb[size_t(y) * w * 3], &in.rgb[(size_t(y0 + y) * in.width + x0) * 3], size_t(w) * 3);
    return out;
}

struct RefImageState {
    Image prepared;
    int height = 0, width = 0;
    int latent_h = 0, latent_w = 0, rows = 0;
    std::array<int, 3> grid{1, 0, 0};
    std::vector<float> vit_pixels;
    std::vector<float> latent;
    std::vector<float> clean_rows, noisy_rows;
};

class H3VideoModel : public ModelPlugin {
public:
    H3VideoModel(const std::string &model_dir, const ModelOptions &opt) {
        const double t0 = now_s();
        rt_ = std::make_unique<Runtime>(opt.device);
        dir_ = std::make_unique<ModelDir>(model_dir);
        {
            std::ifstream cfg(dir_->file("axdiffusion.json"));
            if (!cfg) fail("model directory has no axdiffusion.json");
            auto j = nlohmann::json::parse(cfg);
            if (j.contains("tasks")) {
                for (auto &s : j["tasks"]) {
                    Task t;
                    if (!parse_task(s.get<std::string>(), t))
                        fail("unsupported task in axdiffusion.json: " + s.get<std::string>());
                    configured_tasks_.push_back(t);
                }
            }
            if (configured_tasks_.empty()) configured_tasks_ = {Task::txt2video, Task::img2video};
            reference_short_edge_ = j.value("reference_short_edge", reference_short_edge_);
            if (reference_short_edge_ <= 0) fail("axdiffusion.json reference_short_edge must be positive");
        }
        presets_ = load_presets(*dir_);
        tok_ = std::make_unique<Tokenizer>(dir_->file("text_encoder/tokenizer/tokenizer.json"));
        double tp = now_s();
        auto phase = [&](const char *what) {
            AXD_LOG("%s: %.1f s", what, now_s() - tp);
            tp = now_s();
        };
        low_memory_ = opt.low_memory;
        text_w_ = load_text_weights(*dir_, low_memory_);
        phase("text encoder weights");
        dit_w_ = load_video_dit_weights(*dir_, low_memory_);
        phase("video DiT weights");
        sol_w_ = load_sol_vae_weights(*dir_, low_memory_);
        phase("Sol VAE weights");
        audio_w_ = load_audio_vae_weights(*dir_, low_memory_);
        phase("audio VAE weights");
        // The two-stage preset streams the LTX refiner from disk, so its parts load only in low memory mode; a
        // resident process serves the single-stage presets and refuses the two-stage one.
        if (low_memory_ && dir_->exists("refine/stage15.safetensors")) {
            bridge_w_ = load_latent_bridge_weights(*dir_, low_memory_);
            phase("latent bridge weights");
        }
        if (low_memory_ && dir_->exists("refine/ltx_vae.safetensors")) {
            ltx_vae_w_ = load_ltx_vae_weights(*dir_, low_memory_);
            phase("LTX VAE weights");
        }
        if (low_memory_ && dir_->exists("refine/ltx_vae_encoder.safetensors")) {
            frame_enc_w_ = load_ltx_frame_encoder_weights(*dir_, low_memory_);
            phase("LTX frame encoder weights");
        }
        if (low_memory_ && dir_->exists("refine/ltx_dit/shared.safetensors")) {
            refiner_w_ = load_ltx_refiner_weights(*dir_, true);
            phase("LTX refiner weights");
        }
        if (low_memory_) {
            // One arena, as large as the largest phase; the phases of a request use it in turn.
            const size_t text = text_w_->embed_bank->bytes() + text_w_->stream_bytes();
            const size_t dit = dit_w_->shared->bytes() + dit_w_->stream_bytes();
            const size_t decode = sol_w_->bank->bytes() + audio_w_->bank->bytes();
            const size_t bridge = bridge_w_ ? bridge_w_->bank->bytes() : 0;
            const size_t ltx_vae = ltx_vae_w_ ? ltx_vae_w_->bank->bytes() : 0;
            const size_t refine = refiner_w_ ? refiner_w_->shared->bytes() + refiner_w_->stream_bytes() : 0;
            const size_t frame_enc = frame_enc_w_ ? frame_enc_w_->bank->bytes() : 0;
            const size_t need = std::max({text, dit, decode, bridge, ltx_vae, refine, frame_enc});
            // room for alignment and for the ends of slabs that the next tensor does not fit into
            const size_t bytes = (need + need / 16 + (size_t(256) << 20) + 4095) / 4096 * 4096;
            arena_ = std::make_unique<Arena>("weights", bytes, size_t(2) << 30);
            text_w_->embed_bank->place_in(*arena_);
            dit_w_->shared->place_in(*arena_);
            sol_w_->bank->place_in(*arena_);
            audio_w_->bank->place_in(*arena_);
            if (bridge_w_) bridge_w_->bank->place_in(*arena_);
            if (ltx_vae_w_) ltx_vae_w_->bank->place_in(*arena_);
            if (refiner_w_) refiner_w_->shared->place_in(*arena_);
            if (frame_enc_w_) frame_enc_w_->bank->place_in(*arena_);
            AXD_LOG("low memory: weight arena %.2f GiB in %zu slabs (text %.2f, DiT %.2f, decoders %.2f GiB)",
                    arena_->capacity() / 1073741824.0, arena_->slabs(), text / 1073741824.0, dit / 1073741824.0,
                    decode / 1073741824.0);
            phase("weight arena");
        }
        text_ = std::make_unique<TextEncoder>(*dir_, *text_w_);
        dit_ = std::make_unique<VideoDit>(*dir_, *dit_w_);
        sol_ = std::make_unique<SolVae>(*dir_, *sol_w_);
        audio_ = std::make_unique<AudioBigVGAN>(*dir_, *audio_w_);
        if (bridge_w_) bridge_ = std::make_unique<LatentBridge>(*dir_, *bridge_w_);
        if (ltx_vae_w_) ltx_vae_ = std::make_unique<LtxVideoDecoder>(*dir_, *ltx_vae_w_);
        if (refiner_w_) refiner_ = std::make_unique<LtxRefiner>(*dir_, *refiner_w_);
        if (frame_enc_w_) frame_enc_ = std::make_unique<LtxFrameEncoder>(*dir_, *frame_enc_w_);
        phase("video kernels");
        load_s_ = now_s() - t0;
        size_t used = 0, total = 0;
        rt_->cmm(used, total);
        AXD_LOG("video ready in %.1f s, CMM %.2f / %.2f GiB", load_s_, used / 1073741824.0,
                total / 1073741824.0);
    }

    ~H3VideoModel() override {
        frame_enc_.reset();
        refiner_.reset();
        ltx_vae_.reset();
        bridge_.reset();
        frame_enc_w_.reset();
        refiner_w_.reset();
        ltx_vae_w_.reset();
        bridge_w_.reset();
        sol_.reset();
        audio_.reset();
        vae_enc_.reset();
        vit_.reset();
        dit_.reset();
        text_.reset();
        audio_w_.reset();
        sol_w_.reset();
        dit_w_.reset();
        text_w_.reset();
        arena_.reset();
        dir_.reset();
        rt_.reset();
    }

    ModelInfo info() const override {
        ModelInfo i;
        i.arch = "minimax-h3-video";
        i.name = "minimax-h3-video";
        i.tasks = configured_tasks_;
        for (auto &p : presets_) {
            if (p.refined) {  // listed by the size of the finished video
                const bool ready = two_stage_ready();
                if (ready) i.sizes.push_back({p.out_width, p.out_height});
                i.presets.push_back({p.name, p.out_width, p.out_height, p.duration, ready});
                continue;
            }
            if (p.sol_ready) i.sizes.push_back({p.width, p.height});
            i.presets.push_back({p.name, p.width, p.height, p.duration, p.sol_ready});
        }
        auto g = vhost::video_geometry(3.0, 864, 480);
        if (supports_ref2video())
            i.max_prompt_tokens = std::min(
                text_->max_tokens(),
                dit_->max_text_rows(g, std::vector<std::array<int, 2>>{{reference_short_edge_ / 16,
                                                                       reference_short_edge_ / 16}},
                                    true));
        else
            i.max_prompt_tokens = std::min(text_->max_tokens(), dit_->max_text_rows(g, 0, true));
        i.max_references = supports_ref2video() ? 3 : 1;
        i.lora = false;
        return i;
    }

    PromptBudget prompt_budget(const std::string &prompt, int width, int height,
                               const std::vector<std::array<int, 2>> &reference_sizes) const override {
        PromptBudget b;
        auto g = vhost::video_geometry(3.0, width, height);
        int overhead = 0;
        std::vector<std::array<int, 2>> latent_hw;
        if (supports_ref2video()) {
            for (auto s : reference_sizes) {
                auto prepared = vhost::reference_image_size(s[0], s[1], reference_short_edge_);
                const int lh = prepared[1] / 16, lw = prepared[0] / 16;
                latent_hw.push_back({lh, lw});
                overhead += int(tok_->encode("<Picture " + std::to_string(latent_hw.size()) + ">: ").size()) + 2;
                overhead += (lh / 2) * (lw / 2);
            }
        } else if (!reference_sizes.empty()) {
            auto label = tok_->encode("<Picture 1>: ");
            overhead = int(label.size()) + 2 + (height / 16) * (width / 16) / 4;
        }
        const int max_text = std::min(
            text_->max_tokens(),
            supports_ref2video() ? dit_->max_text_rows(g, latent_hw, true)
                                 : dit_->max_text_rows(g, reference_sizes.empty() ? 0 : 1, true));
        b.limit = std::max(0, max_text - overhead);
        b.tokens = int(tok_->encode(prompt).size());
        if (b.tokens > b.limit) {
            bool truncated = false;
            truncate_prompt(*tok_, prompt, b.limit, truncated);
            b.cut_chars = 0;
            std::vector<size_t> starts;
            for (size_t i = 0; i < prompt.size(); ++i)
                if ((static_cast<unsigned char>(prompt[i]) & 0xC0) != 0x80) starts.push_back(i);
            size_t lo = 0, hi = starts.size();
            while (lo < hi) {
                size_t mid = (lo + hi + 1) / 2;
                size_t bytes = mid < starts.size() ? starts[mid] : prompt.size();
                if (int(tok_->encode(prompt.substr(0, bytes)).size()) <= b.limit) lo = mid;
                else hi = mid - 1;
            }
            b.cut_chars = int(lo);
        }
        return b;
    }

    double load_seconds() const override { return load_s_; }
    bool two_stage_ready() const { return refiner_ && bridge_ && ltx_vae_; }
    Runtime &runtime() override { return *rt_; }

    // A two-stage preset is requested by the size of the finished video; stage 1 then runs on the preset's own
    // (half-size) canvas. When the two-stage files are not loaded (resident mode) and a single-stage preset of the
    // same size and length exists, that one makes the video instead.
    Result run(const Request &req, Progress &progress) override {
        const int frame_count = req.frames > 1 ? req.frames : int(std::llround(3.0 * kVideoFps));
        const int single_frames = vhost::video_geometry_frames(frame_count, req.width, req.height).frame_count;
        const bool single_stage = std::any_of(presets_.begin(), presets_.end(), [&](const Preset &q) {
            return !q.refined && q.sol_ready && q.width == req.width && q.height == req.height &&
                   q.frame_count == single_frames;
        });
        for (auto &p : presets_) {
            if (!p.refined) continue;
            const bool frames_match = vhost::video_geometry_frames(frame_count, p.width, p.height).frame_count == p.frame_count;
            if (p.out_width == req.width && p.out_height == req.height && frames_match) {
                if (!two_stage_ready() && single_stage) break;
                if (!two_stage_ready())
                    fail("preset " + p.name + (low_memory_ ? " needs the refine/ files in the model directory"
                                                           : " runs in low memory mode only (--memory low)"));
                Request canvas = req;
                canvas.width = p.width;
                canvas.height = p.height;
                return run_canvas(canvas, progress);
            }
            if (p.width == req.width && p.height == req.height && frames_match)
                fail("preset " + p.name + " makes a " + std::to_string(p.out_width) + "x" + std::to_string(p.out_height) +
                     " video; request that size");
        }
        return run_canvas(req, progress);
    }

    Result run_canvas(const Request &req, Progress &progress) {
        if (std::find(configured_tasks_.begin(), configured_tasks_.end(), req.task) == configured_tasks_.end())
            fail(std::string("task ") + task_name(req.task) + " is not supported by this model");
        const bool is_ref = req.task == Task::ref2video;
        if (req.task == Task::img2video && req.images.empty()) fail("img2video needs --image first.png");
        if (is_ref && req.images.empty()) fail("ref2video needs one to three --image references");
        if (req.task == Task::txt2video && !req.images.empty())
            fail("txt2video does not accept images; use --task img2video");
        if (req.prompt.empty()) fail("prompt is empty");
        std::vector<int> keyframe_indices;
        if (req.task == Task::img2video) {
            if (req.images.size() > 2) fail("img2video takes a first frame, a last frame, or both");
            keyframe_indices = !req.keyframe_indices.empty() ? req.keyframe_indices
                               : req.images.size() == 2       ? std::vector<int>{0, -1}
                                                              : std::vector<int>{0};
            if (keyframe_indices.size() != req.images.size() || !vhost::valid_keyframe_indices(keyframe_indices))
                fail("img2video keyframes must be the first frame, the last frame, or both (in that order)");
        }
        if (is_ref && (req.images.size() < 1 || req.images.size() > 3))
            fail("ref2video accepts one to three reference images, got " + std::to_string(req.images.size()));
        if (!req.loras.empty()) fail("video uses its built-in turbo LoRA; request-specific LoRAs are not supported");
        const int steps = req.steps ? req.steps : 4;
        if (steps != 4 && steps != 8) fail("video steps must be 4 (turbo LoRA) or 8 (base)");
        if (req.blocks) fail("--blocks is not supported by the video model");
        const bool use_lora = steps == 4;

        const int frame_count = req.frames > 1 ? req.frames : int(std::llround(3.0 * kVideoFps));
        auto g = vhost::video_geometry_frames(frame_count, req.width, req.height);
        const Preset &preset = select_preset(req.width, req.height, g);
        if (!preset.sol_ready && !preset.refined)
            fail("preset " + preset.name + " has no Sol VAE decoder kernels in this model directory");
        if (preset.refined) progress("two-stage");  // lets the server weigh the stages of the two-stage flow
        if (preset.frame_count == g.frame_count) {
            if (g.latent_t != preset.latent_t || g.latent_h != preset.latent_h || g.latent_w != preset.latent_w ||
                g.audio_t != preset.audio_t)
                fail("config/presets.json geometry disagrees with host video geometry for " + preset.name);
        }

        rt_->bind_thread();
        Result r;
        const double t_all = now_s();
        const int cond_frames = req.task == Task::img2video ? int(req.images.size()) : 0;
        // Every keyframe is cropped/resized to the target canvas and shown to Qwen as its own picture.
        std::vector<std::array<int, 3>> keyframe_grids(size_t(cond_frames),
                                                       std::array<int, 3>{1, req.height / 16, req.width / 16});
        std::vector<RefImageState> refs;
        std::vector<std::array<int, 2>> ref_latent_hw;
        std::vector<std::array<int, 3>> ref_grids;
        if (is_ref) {
            for (size_t i = 0; i < req.images.size(); ++i) {
                RefImageState ref;
                auto target = vhost::reference_image_size(req.images[i].width, req.images[i].height,
                                                          reference_short_edge_);
                ref.width = target[0];
                ref.height = target[1];
                ref.prepared = edit::resize_lanczos(req.images[i], ref.width, ref.height);
                ref.latent_h = ref.height / 16;
                ref.latent_w = ref.width / 16;
                ref.rows = (ref.latent_h / 2) * (ref.latent_w / 2);
                ref.grid = {1, ref.height / edit::kVitPatch, ref.width / edit::kVitPatch};
                refs.push_back(std::move(ref));
                ref_latent_hw.push_back({refs.back().latent_h, refs.back().latent_w});
                ref_grids.push_back(refs.back().grid);
            }
        }
        // Keep the host-side tensors that feed the sampler so AXD_DUMP_DIR can write
        // the same keys as the GPU golden cases.
        std::vector<float> keyframe_latent, keyframe_clean_rows, keyframe_noisy_rows;
        std::vector<uint16_t> keyframe_clean_hidden, keyframe_noisy_hidden;
        std::vector<float> initial_video_noise_raw, initial_video_noise_rows, initial_audio_noise_rows;
        std::vector<float> vit_pixels;
        std::array<int, 3> image_grid{1, 0, 0};

        // stages 1.5 and 2 of a two-stage preset: bridge into the refiner latent space, then refine
        auto refine_stages = [&](const std::vector<float> &latent, std::vector<float> &ltx, int &ltx_t) {
            if (!preset.refined) return;
            if (!bridge_ || !ltx_vae_ || !refiner_)
                fail("preset " + preset.name +
                     " needs the refiner files (refine/stage15.safetensors, refine/ltx_dit, refine/ltx_prompt.safetensors, "
                     "refine/ltx_vae.safetensors)");
            const std::string injected_ltx = debug_load_path("stage15_ltx_latent");
            if (!injected_ltx.empty()) {
                // debugging: start the refiner from a saved stage 1.5 result
                ltx = read_float_file(injected_ltx, "AXD_LOAD_stage15_ltx_latent", "stage15_ltx_latent");
                ltx_t = int(ltx.size() / (size_t(128) * g.latent_h * g.latent_w));
            } else {
                // stage 1.5: 2x latent upscaler, then the adapter into the refiner's latent space
                progress("bridge", 0, 1);
                PhaseScope phase = bridge_phase(r);
                LatentBridge::Timing bt;
                std::vector<float> upscaled;
                ltx = bridge_->run(latent, g.latent_t, g.latent_h, g.latent_w, g.frame_count, ltx_t, bt,
                                        debug_dump_dir().empty() ? nullptr : &upscaled);
                phase.end();
                r.seconds["upscale"] = bt.upscale;
                r.seconds["adapt"] = bt.adapt;
                AXD_LOG("video bridge: upscale %.2f s, adapter %.2f s, refiner latent %dx%dx%d", bt.upscale, bt.adapt, ltx_t,
                        g.latent_h, g.latent_w);
                if (!upscaled.empty())
                    dump_f32("stage15_upscaled.safetensors",
                             {1, vhost::kLatentChannels, g.latent_t, 2 * g.latent_h, 2 * g.latent_w}, upscaled);
                dump_f32("stage15_ltx_latent.safetensors", {1, 128, ltx_t, g.latent_h, g.latent_w}, ltx);
            }
            // An image-conditioned video that starts from a given picture: that picture, encoded at the size of the
            // finished video, becomes the first latent frame and stays fixed while the refiner works on the rest.
            const auto first = std::find(keyframe_indices.begin(), keyframe_indices.end(), 0);
            const bool keep_first = cond_frames > 0 && first != keyframe_indices.end();
            if (keep_first) {
                if (!frame_enc_)
                    fail("preset " + preset.name + " needs refine/ltx_vae_encoder.safetensors for an image-to-video request");
                const Image &src = req.images[size_t(first - keyframe_indices.begin())];
                const double te = now_s();
                PhaseScope enc_phase = frame_encoder_phase(r);
                const Image frame0 = edit::resize_lanczos(crop_to_aspect(src, preset.out_width, preset.out_height),
                                                          preset.out_width, preset.out_height);
                dump_tensor("first_frame_image.safetensors", "U8", {frame0.height, frame0.width, 3}, frame0.rgb.data(),
                            frame0.rgb.size());
                const auto f0 = frame_enc_->encode(frame0);
                dump_f32("first_frame_latent.safetensors", {128, g.latent_h, g.latent_w}, f0);
                enc_phase.end();
                const size_t hw = size_t(g.latent_h) * g.latent_w;
                if (f0.size() != size_t(128) * hw) fail("the first-frame latent does not match the refiner canvas");
                for (int c = 0; c < 128; ++c)
                    std::copy(&f0[size_t(c) * hw], &f0[size_t(c + 1) * hw], &ltx[size_t(c) * ltx_t * hw]);
                r.seconds["first_frame_encode"] = now_s() - te;
                AXD_LOG("video first frame encoded at %dx%d: %.2f s", preset.out_width, preset.out_height, now_s() - te);
            }
            // stage 2: the refiner denoises the adapter's latent
            progress("refine", 0, int(preset.refine_sigmas.size()) - 1);
            PhaseScope refine = refine_phase(r);
            LtxRefiner::Timing rt;
            // a video that starts from a given image keeps its first latent frame as the refiner's clean condition
            ltx = refiner_->run(ltx, ltx_t, g.latent_h, g.latent_w, req.seed, keep_first, preset.refine_sigmas, rt, &progress,
                                 "refine");
            refine.end();
            r.seconds["refine"] = rt.steps;
            r.metrics["refine_prepare_s"] = rt.prepare;
            r.metrics["refine_blocks_s"] = rt.blocks;
            r.metrics["refine_weight_wait_s"] = rt.wait;
            AXD_LOG("video refine: %d steps %.2f s (blocks %.2f s, waited %.2f s for weights, read time %.2f s), prepare %.2f s",
                    rt.step_count, rt.steps, rt.blocks, rt.wait, rt.io, rt.prepare);
            dump_f32("stage2_ltx_latent.safetensors", {1, 128, ltx_t, g.latent_h, g.latent_w}, ltx);
        };

        // Final-latent injection is a decoder-only debugging path.  It is useful when a failure has
        // already been localized past the sampler.
        const std::string injected_video = debug_load_path("final_video_latent");
        const std::string injected_audio = debug_load_path("final_audio_latent");
        if (!injected_video.empty() || !injected_audio.empty()) {
            if (injected_video.empty() || injected_audio.empty())
                fail("AXD_LOAD_final_video_latent and AXD_LOAD_final_audio_latent must be supplied together");
            auto latent = read_float_file(injected_video, "AXD_LOAD_final_video_latent", "final_video_latent");
            auto alat = read_float_file(injected_audio, "AXD_LOAD_final_audio_latent", "final_audio_latent");
            if (int(latent.size()) != size_t(vhost::kLatentChannels) * g.latent_t * g.latent_h * g.latent_w)
                fail("final video latent has " + std::to_string(latent.size()) + " values, expected " +
                     std::to_string(size_t(vhost::kLatentChannels) * g.latent_t * g.latent_h * g.latent_w));
            if (int(alat.size()) != size_t(vhost::kAudioChannels) * 2 * g.audio_t)
                fail("final audio latent has " + std::to_string(alat.size()) + " values, expected " +
                     std::to_string(size_t(vhost::kAudioChannels) * 2 * g.audio_t));
            std::vector<float> ltx;
            int ltx_t = 0;
            refine_stages(latent, ltx, ltx_t);
            progress("vae", 0, 1);
            decode_and_finish(latent, alat, g, r, progress, t_all, preset.refined ? &ltx : nullptr, ltx_t);
            return r;
        }

        progress("text_encoder");
        double t0 = now_s();
        auto text_capacity = [&]() {
            const int dit_rows = is_ref ? dit_->max_text_rows(g, ref_latent_hw, use_lora)
                                        : dit_->max_text_rows(g, cond_frames, use_lora);
            return std::min(text_->max_tokens(), dit_rows);
        };
        auto build_presentation = [&](const std::vector<int32_t> &ids) {
            if (is_ref) return make_text_presentation_multi(*tok_, req.prompt, ids, ref_grids);
            if (cond_frames > 1) return make_text_presentation_multi(*tok_, req.prompt, ids, keyframe_grids);
            return make_text_presentation(*tok_, req.prompt, ids, req.width, req.height, cond_frames != 0);
        };
        auto prompt_ids = truncate_prompt(*tok_, req.prompt, text_capacity(), r.truncated);
        auto pres = build_presentation(prompt_ids);
        const int max_text = text_capacity();
        if (int(pres.ids.size()) > max_text) {
            const int overhead = int(pres.ids.size()) - int(prompt_ids.size());
            prompt_ids = truncate_prompt(*tok_, req.prompt, max_text - overhead, r.truncated);
            pres = build_presentation(prompt_ids);
            if (int(pres.ids.size()) > max_text) {
                if (cond_frames > 1)
                    fail("first+last keyframes at " + std::to_string(req.width) + "x" + std::to_string(req.height) +
                         " for " + std::to_string(frame_count) +
                         " frames exceed the longest video sequence; use 3 s, a 4:3/1:1/3:4 canvas, or 480p");
                fail("prompt template exceeds the DiT text budget");
            }
        }
        r.token_ids = pres.ids;
        std::string tmpl_text;
        if (is_ref) {
            std::vector<int> per_image;
            for (auto grid : ref_grids) per_image.push_back(grid[1] * grid[2] / (edit::kVitMerge * edit::kVitMerge));
            tmpl_text = template_text_multi(req.prompt, per_image);
        } else if (cond_frames > 1) {
            std::vector<int> per_image;
            for (auto grid : keyframe_grids) per_image.push_back(grid[1] * grid[2] / (edit::kVitMerge * edit::kVitMerge));
            tmpl_text = template_text_multi(req.prompt, per_image);
        } else {
            tmpl_text = template_text(req.prompt, cond_frames != 0, pres.image_tokens);
        }
        std::vector<int64_t> ids64(pres.ids.begin(), pres.ids.end());
        dump_tensor("input_ids.safetensors", "I64", {int64_t(ids64.size())}, ids64.data(),
                    ids64.size() * sizeof(int64_t));
        std::vector<int64_t> tags64(pres.tags.begin(), pres.tags.end());
        dump_tensor("token_tags.safetensors", "I64", {int64_t(tags64.size())}, tags64.data(),
                    tags64.size() * sizeof(int64_t));
        Image prepared;
        std::vector<Image> keyframes_prepared;
        std::vector<uint16_t> text_hidden;
        for (int i = 0; i < cond_frames; ++i)
            keyframes_prepared.push_back(
                edit::resize_lanczos(crop_to_aspect(req.images[i], req.width, req.height), req.width, req.height));
        if (cond_frames) prepared = keyframes_prepared[0];
        const std::string text_load = debug_load_path("text_hidden");
        if (!text_load.empty()) {
            text_hidden = read_bf16_file(text_load, "AXD_LOAD_text_hidden", "text_encoder_hidden_states");
            if (text_hidden.size() != pres.ids.size() * size_t(kDitTextDim))
                fail("AXD_LOAD_text_hidden has " + std::to_string(text_hidden.size() / kDitTextDim) +
                     " rows, expected " + std::to_string(pres.ids.size()));
        } else if (is_ref) {
            if (!VisionEncoder::available(*dir_) || !text_->supports_vision())
                fail("ref2video text encoding needs the image model's ViT/deepstack kernels");
            if (!vit_) vit_ = std::make_unique<VisionEncoder>(*dir_);
            std::vector<uint16_t> merger, ds[3];
            TextVision tv;
            for (int i = 0; i < int(pres.mm_types.size()); ++i)
                if (pres.mm_types[i] == 1) tv.rows.push_back(i);
            for (auto &ref : refs) {
                std::array<int, 3> grid{};
                ref.vit_pixels = edit::vit_pixel_values(ref.prepared, grid);
                if (grid != ref.grid) fail("reference ViT grid disagrees with the presentation grid");
                auto f = vit_->encode(ref.vit_pixels, grid[1], grid[2]);
                const size_t tokens = size_t(grid[1] / edit::kVitMerge) * (grid[2] / edit::kVitMerge);
                if (f.merger.size() != tokens * kDitTextDim) fail("vision token count does not match its reference grid");
                merger.insert(merger.end(), f.merger.begin(), f.merger.end());
                for (int k = 0; k < 3; ++k) ds[k].insert(ds[k].end(), f.deepstack[k].begin(), f.deepstack[k].end());
            }
            if (merger.size() != tv.rows.size() * size_t(kDitTextDim))
                fail("vision tokens do not match the text presentation");
            tv.merger = merger.data();
            for (int k = 0; k < 3; ++k) tv.deepstack[k] = ds[k].data();
            auto mrope = edit::mrope_positions(edit::Presentation{pres.ids, pres.tags, pres.mm_types}, ref_grids);
            {
                PhaseScope phase = text_phase(r);
                text_hidden = text_->encode(pres.ids, &mrope, &tv);
            }
        } else if (cond_frames) {
            if (!VisionEncoder::available(*dir_) || !text_->supports_vision())
                fail("img2video text encoding needs the image model's ViT/deepstack kernels");
            if (!vit_) vit_ = std::make_unique<VisionEncoder>(*dir_);
            std::vector<uint16_t> merger, ds[3];
            std::vector<std::array<int, 3>> grids;
            for (int k = 0; k < cond_frames; ++k) {
                std::array<int, 3> grid{};
                auto px = edit::vit_pixel_values(keyframes_prepared[k], grid);
                auto f = vit_->encode(px, grid[1], grid[2]);
                if (k == 0) {
                    vit_pixels = std::move(px);
                    image_grid = grid;
                }
                grids.push_back(grid);
                merger.insert(merger.end(), f.merger.begin(), f.merger.end());
                for (int d = 0; d < 3; ++d) ds[d].insert(ds[d].end(), f.deepstack[d].begin(), f.deepstack[d].end());
            }
            if (cond_frames > 1 && grids != keyframe_grids) fail("keyframe ViT grid disagrees with the presentation");
            TextVision tv;
            for (int i = 0; i < int(pres.mm_types.size()); ++i)
                if (pres.mm_types[i] == 1) tv.rows.push_back(i);
            if (merger.size() != tv.rows.size() * size_t(kDitTextDim))
                fail("vision tokens do not match the text presentation");
            tv.merger = merger.data();
            for (int i = 0; i < 3; ++i) tv.deepstack[i] = ds[i].data();
            auto mrope = edit::mrope_positions(
                edit::Presentation{pres.ids, pres.tags, pres.mm_types}, grids);
            {
                PhaseScope phase = text_phase(r);
                text_hidden = text_->encode(pres.ids, &mrope, &tv);
            }
        } else {
            PhaseScope phase = text_phase(r);
            text_hidden = text_->encode(pres.ids);
        }
        if (text_hidden.size() != pres.ids.size() * size_t(kDitTextDim))
            fail("text encoder returned the wrong hidden shape");
        dump_bf16("text_encoder_hidden_states.safetensors", {int64_t(pres.ids.size()), kDitTextDim}, text_hidden);
        if (is_ref) {
            std::vector<float> all_pixels;
            std::vector<int64_t> grids;
            for (auto &ref : refs) {
                all_pixels.insert(all_pixels.end(), ref.vit_pixels.begin(), ref.vit_pixels.end());
                grids.insert(grids.end(), ref.grid.begin(), ref.grid.end());
            }
            if (!all_pixels.empty()) {
                auto px_bf16 = to_bf16(all_pixels);
                dump_bf16("pixel_values.safetensors", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16);
                dump_tensor("image_grid_thw.safetensors", "I64", {int64_t(refs.size()), 3}, grids.data(),
                            grids.size() * 8);
            }
            for (size_t i = 0; i < refs.size(); ++i)
                dump_tensor("prepared_image_" + std::to_string(i) + "_uint8.safetensors", "U8",
                            {refs[i].height, refs[i].width, 3}, refs[i].prepared.rgb.data(),
                            refs[i].prepared.rgb.size());
        } else if (cond_frames == 1 && !vit_pixels.empty()) {
            auto px_bf16 = to_bf16(vit_pixels);
            dump_bf16("pixel_values.safetensors", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16);
            std::vector<int64_t> grid64(image_grid.begin(), image_grid.end());
            dump_tensor("image_grid_thw.safetensors", "I64", {1, 3}, grid64.data(), grid64.size() * 8);
            dump_tensor("prepared_image_uint8.safetensors", "U8",
                        {prepared.height, prepared.width, 3}, prepared.rgb.data(), prepared.rgb.size());
        }
        r.seconds["text_encoder"] = now_s() - t0;
        AXD_LOG("video text_encoder: %.2f s", r.seconds["text_encoder"]);

        progress("text_refiner");
        t0 = now_s();
        // The DiT phase lasts until the latents are final: the shared weights and the two block slots.
        PhaseScope dit_phase = this->dit_phase(r);
        auto refined_text = dit_->refine_text_rows(text_hidden, int(pres.ids.size()));
        r.seconds["text_refiner"] = now_s() - t0;
        AXD_LOG("video text_refiner: %.2f s", r.seconds["text_refiner"]);

        progress(is_ref ? "reference" : "keyframe");
        t0 = now_s();
        std::vector<float> cond_rows;
        std::vector<uint16_t> reference_condition_hidden;
        if (is_ref) {
            const std::string load_combined = debug_load_path("reference_condition_rows");
            for (size_t i = 0; i < refs.size(); ++i) {
                auto &ref = refs[i];
                ref.latent = encode_or_load_reference(ref, i, req, r);
                ref.clean_rows = vhost::patchify_video(ref.latent, vhost::kLatentChannels, 1, ref.latent_h,
                                                       ref.latent_w);
                if (load_combined.empty()) {
                    // Upstream draws latent_t + image_count frames from a fresh
                    // seed-per-image generator and keeps only frame zero.
                    TorchGenerator gen(req.seed);
                    const size_t draw_frames = size_t(g.latent_t) + refs.size();
                    auto noise_raw = gen.randn(size_t(vhost::kLatentChannels) * draw_frames * ref.latent_h *
                                               ref.latent_w);
                    auto first = vhost::first_frame_of_noise(noise_raw, vhost::kLatentChannels, int(draw_frames),
                                                             ref.latent_h, ref.latent_w);
                    auto noise = vhost::patchify_video(first, vhost::kLatentChannels, 1, ref.latent_h, ref.latent_w);
                    ref.noisy_rows = vhost::condition_noise_aug(ref.clean_rows, noise, 0.999);
                }
                if (!ref.noisy_rows.empty()) {
                    cond_rows.insert(cond_rows.end(), ref.noisy_rows.begin(), ref.noisy_rows.end());
                }
            }
            if (!load_combined.empty()) {
                cond_rows = read_float_file(load_combined, "AXD_LOAD_reference_condition_rows",
                                            "reference_condition_rows_noisy");
            }
            int expected_rows = 0;
            for (auto &ref : refs) expected_rows += ref.rows;
            if (cond_rows.size() != size_t(expected_rows) * vhost::kPatchDim)
                fail("reference condition rows have the wrong shape");
            if (!debug_dump_dir().empty()) {
                reference_condition_hidden = vhost::linear_bf16(cond_rows, vhost::kPatchDim, dit_w_->video_w,
                                                                dit_w_->video_b, kDitHidden);
                std::vector<int32_t> sizes, rows;
                for (auto &ref : refs) {
                    sizes.push_back(ref.height);
                    sizes.push_back(ref.width);
                    rows.push_back(ref.rows);
                    dump_f32("reference_" + std::to_string(&ref - refs.data()) + "_latent_normalized.safetensors",
                             {1, vhost::kLatentChannels, 1, ref.latent_h, ref.latent_w}, ref.latent);
                    dump_f32("reference_" + std::to_string(&ref - refs.data()) + "_latent_rows.safetensors",
                             {int64_t(ref.rows), vhost::kPatchDim}, ref.clean_rows);
                }
                dump_tensor("reference_image_sizes_hw.safetensors", "I32", {int64_t(refs.size()), 2}, sizes.data(),
                            sizes.size() * 4);
                dump_tensor("reference_image_rows.safetensors", "I32", {int64_t(refs.size())}, rows.data(),
                            rows.size() * 4);
                dump_f32("reference_condition_rows_noisy.safetensors", {int64_t(expected_rows), vhost::kPatchDim},
                         cond_rows);
                dump_bf16("reference_condition_hidden_rows.safetensors", {int64_t(expected_rows), kDitHidden},
                          reference_condition_hidden);
            }
        } else if (cond_frames) {
            const std::string load_rows = debug_load_path("keyframe_cond_rows");
            if (!load_rows.empty()) {
                cond_rows = read_float_file(load_rows, "AXD_LOAD_keyframe_cond_rows",
                                            "keyframe_noisy_latent_rows");
            } else {
                if (cond_frames > 1 && !debug_load_path("keyframe_latent").empty())
                    fail("AXD_LOAD_keyframe_latent supports a single keyframe");
                for (int k = 0; k < cond_frames; ++k) {
                    auto latent = encode_or_load_keyframe(keyframes_prepared[k], g, r);
                    auto clean = vhost::patchify_video(latent, vhost::kLatentChannels, 1, g.latent_h, g.latent_w);
                    // The visual-condition noise uses the request seed (upstream condition_noise.py): a fresh
                    // generator per keyframe drawing latent_t + keyframe-count frames, keeping frame zero.
                    TorchGenerator gen(req.seed);
                    const int draw = g.latent_t + cond_frames;
                    auto noise_raw = gen.randn(size_t(vhost::kLatentChannels) * draw * g.latent_h * g.latent_w);
                    auto first = vhost::first_frame_of_noise(noise_raw, vhost::kLatentChannels, draw, g.latent_h,
                                                             g.latent_w);
                    auto noise = vhost::patchify_video(first, vhost::kLatentChannels, 1, g.latent_h, g.latent_w);
                    auto noisy = vhost::condition_noise_aug(clean, noise, 0.999);
                    keyframe_latent.insert(keyframe_latent.end(), latent.begin(), latent.end());
                    keyframe_clean_rows.insert(keyframe_clean_rows.end(), clean.begin(), clean.end());
                    keyframe_noisy_rows.insert(keyframe_noisy_rows.end(), noisy.begin(), noisy.end());
                }
                cond_rows = keyframe_noisy_rows;
                keyframe_clean_hidden = vhost::linear_bf16(keyframe_clean_rows, vhost::kPatchDim,
                                                           dit_w_->video_w, dit_w_->video_b, kDitHidden);
                keyframe_noisy_hidden = vhost::linear_bf16(keyframe_noisy_rows, vhost::kPatchDim,
                                                           dit_w_->video_w, dit_w_->video_b, kDitHidden);
            }
            if (cond_rows.size() != size_t(cond_frames) * g.frame_rows * vhost::kPatchDim)
                fail("keyframe condition rows have the wrong shape");
            if (!keyframe_clean_rows.empty()) {
                dump_f32("keyframe_latent_rows.safetensors", {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim},
                         keyframe_clean_rows);
                dump_f32("keyframe_noisy_latent_rows.safetensors", {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim},
                         keyframe_noisy_rows);
                dump_bf16("keyframe_clean_hidden_rows.safetensors", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                          keyframe_clean_hidden);
                dump_bf16("keyframe_hidden_rows.safetensors", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                          keyframe_noisy_hidden);
            }
        }
        r.seconds[is_ref ? "reference" : "keyframe"] = now_s() - t0;
        AXD_LOG("video %s: %.2f s", is_ref ? "reference" : "keyframe", r.seconds[is_ref ? "reference" : "keyframe"]);

        progress("noise");
        t0 = now_s();
        std::vector<float> video_rows, audio_rows;
        const std::string vn = debug_load_path("video_noise");
        const std::string an = debug_load_path("audio_noise");
        if (!vn.empty()) video_rows = read_float_file(vn, "AXD_LOAD_video_noise", "initial_video_noise_rows");
        else {
            TorchGenerator gen(req.seed);
            initial_video_noise_raw =
                gen.randn(size_t(vhost::kLatentChannels) * g.latent_t * g.latent_h * g.latent_w);
            video_rows = vhost::patchify_video(initial_video_noise_raw, vhost::kLatentChannels, g.latent_t, g.latent_h,
                                               g.latent_w);
            initial_video_noise_rows = video_rows;
        }
        if (!an.empty()) audio_rows = read_float_file(an, "AXD_LOAD_audio_noise", "initial_audio_noise_rows");
        else {
            TorchGenerator gen(req.seed);
            audio_rows = gen.randn(size_t(g.audio_t) * 2 * vhost::kAudioChannels);
            initial_audio_noise_rows = audio_rows;
        }
        if (video_rows.size() != size_t(g.video_rows) * vhost::kPatchDim)
            fail("video noise row count mismatch");
        if (audio_rows.size() != size_t(g.audio_rows) * vhost::kAudioPatchDim)
            fail("audio noise row count mismatch");
        if (!initial_video_noise_raw.empty())
            dump_f32("initial_video_noise_raw.safetensors",
                     {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w}, initial_video_noise_raw);
        if (!initial_video_noise_rows.empty())
            dump_f32("initial_video_noise_rows.safetensors", {int64_t(g.video_rows), vhost::kPatchDim},
                     initial_video_noise_rows);
        if (!initial_audio_noise_rows.empty())
            dump_f32("initial_audio_noise_rows.safetensors", {int64_t(g.audio_rows), vhost::kAudioPatchDim},
                     initial_audio_noise_rows);
        const auto sigmas_video = vhost::time_shift_sigmas(steps, 12.0f);
        const auto sigmas_audio = vhost::time_shift_sigmas(steps, 3.0f);
        dump_f32("video_sigmas.safetensors", {int64_t(sigmas_video.size())}, sigmas_video);
        dump_f32("audio_sigmas.safetensors", {int64_t(sigmas_audio.size())}, sigmas_audio);
        r.seconds["noise"] = now_s() - t0;
        AXD_LOG("video noise: %.2f s", r.seconds["noise"]);

        if (!debug_dump_dir().empty()) {
            std::vector<DumpTensor> batch;
            auto add = [&](const std::string &name, const std::string &dtype, std::vector<int64_t> shape,
                           const void *data, size_t bytes) {
                batch.push_back({name, dtype, std::move(shape), data, bytes});
            };
            add("input_ids", "I64", {int64_t(ids64.size())}, ids64.data(), ids64.size() * 8);
            add("token_tags", "I64", {int64_t(tags64.size())}, tags64.data(), tags64.size() * 8);
            add("text_encoder_hidden_states", "BF16", {int64_t(pres.ids.size()), kDitTextDim},
                text_hidden.data(), text_hidden.size() * 2);
            add("refined_text_rows", "BF16",
                {int64_t(refined_text.size() / kDitHidden), kDitHidden}, refined_text.data(),
                refined_text.size() * 2);
            if (!req.prompt.empty())
                add("prompt_utf8", "U8", {int64_t(req.prompt.size())}, req.prompt.data(), req.prompt.size());
            if (!tmpl_text.empty())
                add("template_text_utf8", "U8", {int64_t(tmpl_text.size())}, tmpl_text.data(), tmpl_text.size());
            // referenced by `batch` until it is written, so they must outlive the block below
            std::vector<uint16_t> px_bf16;
            std::vector<int64_t> grid64;
            std::vector<int32_t> sizes, rows;
            if (is_ref) {
                std::vector<float> all_pixels;
                for (auto &ref : refs) {
                    all_pixels.insert(all_pixels.end(), ref.vit_pixels.begin(), ref.vit_pixels.end());
                    grid64.insert(grid64.end(), ref.grid.begin(), ref.grid.end());
                    sizes.push_back(ref.height);
                    sizes.push_back(ref.width);
                    rows.push_back(ref.rows);
                }
                if (!all_pixels.empty()) {
                    px_bf16 = to_bf16(all_pixels);
                    add("pixel_values", "BF16", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16.data(),
                        px_bf16.size() * 2);
                }
                add("image_grid_thw", "I64", {int64_t(refs.size()), 3}, grid64.data(), grid64.size() * 8);
                add("reference_image_sizes_hw", "I32", {int64_t(refs.size()), 2}, sizes.data(), sizes.size() * 4);
                add("reference_image_rows", "I32", {int64_t(refs.size())}, rows.data(), rows.size() * 4);
                for (size_t i = 0; i < refs.size(); ++i) {
                    auto &ref = refs[i];
                    const std::string suffix = std::to_string(i);
                    add("prepared_image_" + suffix + "_uint8", "U8", {ref.height, ref.width, 3},
                        ref.prepared.rgb.data(), ref.prepared.rgb.size());
                    add("reference_" + suffix + "_latent_normalized", "F32",
                        {1, vhost::kLatentChannels, 1, ref.latent_h, ref.latent_w}, ref.latent.data(),
                        ref.latent.size() * 4);
                    add("reference_" + suffix + "_latent_rows", "F32", {int64_t(ref.rows), vhost::kPatchDim},
                        ref.clean_rows.data(), ref.clean_rows.size() * 4);
                }
                int ref_rows = 0;
                for (auto &ref : refs) ref_rows += ref.rows;
                add("reference_condition_rows_noisy", "F32", {int64_t(ref_rows), vhost::kPatchDim},
                    cond_rows.data(), cond_rows.size() * 4);
                add("reference_condition_hidden_rows", "BF16", {int64_t(ref_rows), kDitHidden},
                    reference_condition_hidden.data(), reference_condition_hidden.size() * 2);
            } else if (cond_frames) {
                if (!vit_pixels.empty()) {
                    px_bf16 = to_bf16(vit_pixels);
                    add("pixel_values", "BF16", {int64_t(px_bf16.size() / 1536), 1536}, px_bf16.data(),
                        px_bf16.size() * 2);
                }
                grid64.assign(image_grid.begin(), image_grid.end());
                add("image_grid_thw", "I64", {1, 3}, grid64.data(), grid64.size() * 8);
                add("prepared_image_uint8", "U8", {prepared.height, prepared.width, 3}, prepared.rgb.data(),
                    prepared.rgb.size());
                if (!keyframe_latent.empty())
                    add("keyframe_latent_normalized", "F32",
                        {int64_t(cond_frames), vhost::kLatentChannels, 1, g.latent_h, g.latent_w}, keyframe_latent.data(),
                        keyframe_latent.size() * 4);
                if (!keyframe_clean_rows.empty()) {
                    add("keyframe_latent_rows", "F32", {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim},
                        keyframe_clean_rows.data(), keyframe_clean_rows.size() * 4);
                    add("keyframe_noisy_latent_rows", "F32", {int64_t(cond_frames) * g.frame_rows, vhost::kPatchDim},
                        keyframe_noisy_rows.data(), keyframe_noisy_rows.size() * 4);
                    add("keyframe_clean_hidden_rows", "BF16", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                        keyframe_clean_hidden.data(), keyframe_clean_hidden.size() * 2);
                    add("keyframe_hidden_rows", "BF16", {int64_t(cond_frames) * g.frame_rows, kDitHidden},
                        keyframe_noisy_hidden.data(), keyframe_noisy_hidden.size() * 2);
                }
            }
            if (!initial_video_noise_raw.empty())
                add("initial_video_noise_raw", "F32",
                    {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w},
                    initial_video_noise_raw.data(), initial_video_noise_raw.size() * 4);
            if (!initial_video_noise_rows.empty())
                add("initial_video_noise_rows", "F32", {int64_t(g.video_rows), vhost::kPatchDim},
                    initial_video_noise_rows.data(), initial_video_noise_rows.size() * 4);
            if (!initial_audio_noise_rows.empty())
                add("initial_audio_noise_rows", "F32", {int64_t(g.audio_rows), vhost::kAudioPatchDim},
                    initial_audio_noise_rows.data(), initial_audio_noise_rows.size() * 4);
            add("video_sigmas", "F32", {int64_t(sigmas_video.size())}, sigmas_video.data(),
                sigmas_video.size() * 4);
            add("audio_sigmas", "F32", {int64_t(sigmas_audio.size())}, sigmas_audio.data(),
                sigmas_audio.size() * 4);
            write_safetensors(debug_dump_dir() + "/inputs.safetensors", batch);
        }

        progress("denoise", 0, steps);
        VideoDit::Timing dt;
        t0 = now_s();
        auto dres = dit_->run(text_hidden, int(pres.ids.size()), g, cond_frames, ref_latent_hw, pres.tags, cond_rows,
                              video_rows, audio_rows, steps, use_lora, dt, &progress, "denoise", &refined_text,
                              cond_frames ? &keyframe_indices : nullptr);
        r.seconds["dit"] = now_s() - t0;
        r.seconds["dit_prepare"] = dt.prepare;
        r.seconds["dit_steps"] = dt.steps;
        r.metrics["sequence"] = dres.used;
        r.metrics["padded"] = dres.padded;
        r.metrics["tokens"] = double(pres.ids.size());
        r.metrics["vision_tokens"] = pres.image_tokens;
        if (is_ref) r.metrics["reference_images"] = int(refs.size());
        if (cond_frames) r.metrics["keyframes"] = cond_frames;
        r.metrics["steps"] = steps;
        r.metrics["lora"] = use_lora ? 1.0 : 0.0;
        for (size_t i = 0; i < dt.step_seconds.size(); ++i)
            r.metrics["step_" + std::to_string(i + 1) + "_s"] = dt.step_seconds[i];
        AXD_LOG("video dit: %.2f s (prepare %.2f s, steps %.2f s)", r.seconds["dit"],
                r.seconds["dit_prepare"], r.seconds["dit_steps"]);

        dit_phase.end();
        auto latent = video_rows_to_latent(dres.video_rows, g);
        auto alatent = audio_rows_to_latent(dres.audio_rows, g.audio_t);
        dump_f32("final_video_latent.safetensors",
                 {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w}, latent);
        dump_f32("final_audio_latent.safetensors", {1, vhost::kAudioChannels, 2, g.audio_t}, alatent);
        std::vector<float> ltx;
        int ltx_t = 0;
        refine_stages(latent, ltx, ltx_t);
        decode_and_finish(latent, alatent, g, r, progress, t_all, preset.refined ? &ltx : nullptr, ltx_t);
        return r;
    }

private:
    // One phase of a low-memory request: its weights are loaded into the arena on entry and dropped on end()
    // (or when the scope is left by an exception). A no-op when the weights are resident.
    class PhaseScope {
    public:
        PhaseScope() = default;
        PhaseScope(H3VideoModel *m, const char *name, Result &r, std::function<void()> load, std::function<void()> drop)
            : m_(m), name_(name), drop_(std::move(drop)), mark_(m->arena_->mark()) {
            const double t0 = now_s();
            try {
                load();
            } catch (...) {
                drop_();
                m_->arena_->reset_to(mark_);
                throw;
            }
            const double s = now_s() - t0;
            r.seconds[std::string("load_") + name_] = s;
            size_t used = 0, total = 0;
            m_->rt_->cmm(used, total);
            m_->cmm_peak_ = std::max(m_->cmm_peak_, used);
            AXD_LOG("low memory: %s phase loaded in %.2f s, arena %.2f / %.2f GiB, CMM %.2f GiB", name_, s,
                    m_->arena_->used() / 1073741824.0, m_->arena_->capacity() / 1073741824.0, used / 1073741824.0);
        }
        PhaseScope(PhaseScope &&o) noexcept : m_(o.m_), name_(o.name_), drop_(std::move(o.drop_)), mark_(std::move(o.mark_)) {
            o.m_ = nullptr;
        }
        PhaseScope &operator=(PhaseScope &&) = delete;
        ~PhaseScope() { end(); }
        void end() {
            if (!m_) return;
            // every launch of this model is synchronous, so nothing still reads the weights here
            size_t used = 0, total = 0;
            m_->rt_->cmm(used, total);
            m_->cmm_peak_ = std::max(m_->cmm_peak_, used);
            drop_();
            m_->arena_->reset_to(mark_);
            m_ = nullptr;
        }

    private:
        H3VideoModel *m_ = nullptr;
        const char *name_ = "";
        std::function<void()> drop_;
        Arena::Mark mark_;
    };

    PhaseScope text_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "text", r,
            [this] {
                text_w_->embed_bank->materialize();
                text_w_->begin_stream(*arena_);
            },
            [this] {
                text_w_->end_stream();
                text_w_->embed_bank->unload();
            });
    }
    PhaseScope dit_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "dit", r,
            [this] {
                dit_w_->shared->materialize();
                dit_w_->begin_stream(*arena_);
            },
            [this] {
                dit_w_->end_stream();
                dit_w_->shared->unload();
            });
    }
    PhaseScope bridge_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "bridge", r, [this] { bridge_w_->bank->materialize(); }, [this] { bridge_w_->bank->unload(); });
    }
    PhaseScope frame_encoder_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "ltx frame encoder", r, [this] { frame_enc_w_->bank->materialize(); }, [this] { frame_enc_w_->bank->unload(); });
    }
    PhaseScope refine_phase(Result &r) {
        return PhaseScope(
            this, "refine", r,
            [this] {
                refiner_w_->shared->materialize();
                refiner_w_->begin_stream(*arena_);
            },
            [this] {
                refiner_w_->end_stream();
                refiner_w_->shared->unload();
            });
    }
    PhaseScope ltx_vae_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "ltx vae", r, [this] { ltx_vae_w_->bank->materialize(); }, [this] { ltx_vae_w_->bank->unload(); });
    }
    PhaseScope audio_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "audio decoder", r, [this] { audio_w_->bank->materialize(); }, [this] { audio_w_->bank->unload(); });
    }
    PhaseScope decode_phase(Result &r) {
        if (!low_memory_) return {};
        return PhaseScope(
            this, "decoders", r,
            [this] { materialize_parallel({sol_w_->bank.get(), audio_w_->bank.get()}); },
            [this] {
                sol_w_->bank->unload();
                audio_w_->bank->unload();
            });
    }

    bool supports_ref2video() const {
        return std::find(configured_tasks_.begin(), configured_tasks_.end(), Task::ref2video) !=
               configured_tasks_.end();
    }

    const Preset &select_preset(int width, int height, const vhost::Geometry &g) const {
        for (auto &p : presets_) {
            if (p.width != width || p.height != height) continue;
            if (p.frame_count == g.frame_count) return p;
        }
        fail("unsupported video preset " + std::to_string(width) + "x" + std::to_string(height) + " (" +
             std::to_string(g.frame_count) + " frames); config/presets.json lists the available canvases");
    }

    // Mean/logvar moments of one frame, encoded like the official pipeline (vae_encoder_tiling): 256 px tiles
    // with at least 64 px overlap, blended in latent space. One tile kernel serves every frame size.
    std::vector<float> tiled_moments(const std::vector<float> &px, int h, int w) {
        if (!dir_->has_axmodel("image-vae-encode"))
            fail("the model directory has no image-vae-encode kernel (256 px VAE encoder tile)");
        if (h < kVaeEncTile || w < kVaeEncTile) fail("image is smaller than one VAE tile");
        if (!vae_enc_) vae_enc_ = std::make_unique<VaeEncoder>(*dir_);
        std::vector<int> ys, yo, xs, xo;
        edit::split_tiles(h, kVaeEncTile, 64, 16, ys, yo);
        edit::split_tiles(w, kVaeEncTile, 64, 16, xs, xo);
        std::vector<std::vector<float>> tiles;
        for (int ty : ys)
            for (int tx : xs) {
                std::vector<float> t(size_t(3) * kVaeEncTile * kVaeEncTile);
                for (int c = 0; c < 3; ++c)
                    for (int y = 0; y < kVaeEncTile; ++y)
                        std::copy_n(&px[(size_t(c) * h + ty + y) * w + tx], kVaeEncTile,
                                    &t[(size_t(c) * kVaeEncTile + y) * kVaeEncTile]);
                tiles.push_back(std::move(t));
            }
        auto moments_tiles = vae_enc_->encode_tiles(tiles);
        for (auto &v : yo) v /= 16;
        for (auto &v : xo) v /= 16;
        return edit::stitch_tiles(moments_tiles, kVaeEncMoments, kVaeEncTileLatent, kVaeEncTileLatent, yo, xo, h / 16,
                                  w / 16);
    }

    std::vector<float> encode_or_load_reference(RefImageState &ref, size_t index, const Request &req, Result &r) {
        const std::string load = debug_load_path("reference_" + std::to_string(index) + "_latent");
        if (!load.empty()) {
            auto v = read_float_file(load, "AXD_LOAD_reference_" + std::to_string(index) + "_latent",
                                     "reference_" + std::to_string(index) + "_latent_normalized");
            if (v.size() != size_t(vhost::kLatentChannels) * ref.latent_h * ref.latent_w)
                fail("AXD_LOAD_reference_" + std::to_string(index) + "_latent has the wrong shape");
            return v;
        }
        const double t0 = now_s();
        int h = 0, w = 0;
        auto px = edit::vae_pixels(ref.prepared, h, w);
        if (h != ref.height || w != ref.width || h % 32 || w % 32)
            fail("reference VAE pixels do not match the prepared image size");
        auto moments = tiled_moments(px, h, w);
        TorchGenerator gen(kKeyframeEncodeSeed);
        auto eps = gen.randn(size_t(vhost::kLatentChannels) * ref.latent_h * ref.latent_w);
        auto latent = edit::posterior_latent(moments, eps, ref.latent_h, ref.latent_w, vhost::kSolMean.data(),
                                             vhost::kSolStd.data());
        r.seconds["reference_encode_" + std::to_string(index)] = now_s() - t0;
        return latent;
    }

    std::vector<float> encode_or_load_keyframe(const Image &prepared, const vhost::Geometry &g, Result &r) {
        const std::string load = debug_load_path("keyframe_latent");
        if (!load.empty()) {
            auto v = read_float_file(load, "AXD_LOAD_keyframe_latent", "keyframe_latent_normalized");
            if (v.size() != size_t(vhost::kLatentChannels) * g.latent_h * g.latent_w)
                fail("AXD_LOAD_keyframe_latent must contain 24*T*H*W floats with T=1");
            dump_f32("keyframe_latent_normalized.safetensors",
                     {1, vhost::kLatentChannels, 1, g.latent_h, g.latent_w}, v);
            return v;
        }
        const double t0 = now_s();
        int h = 0, w = 0;
        auto px = edit::vae_pixels(prepared, h, w);
        const int lh = h / 16, lw = w / 16;
        if (lh != g.latent_h || lw != g.latent_w) fail("keyframe latent grid does not match the target canvas");
        auto moments = tiled_moments(px, h, w);
        TorchGenerator gen(kKeyframeEncodeSeed);
        auto eps = gen.randn(size_t(vhost::kLatentChannels) * lh * lw);
        auto latent = edit::posterior_latent(moments, eps, lh, lw, vhost::kSolMean.data(), vhost::kSolStd.data());
        r.seconds["keyframe_encode"] = now_s() - t0;
        dump_f32("keyframe_latent_normalized.safetensors", {1, vhost::kLatentChannels, 1, lh, lw}, latent);
        return latent;
    }

    void decode_and_finish(const std::vector<float> &latent, const std::vector<float> &audio_latent,
                           const vhost::Geometry &g, Result &r, Progress &progress, double t_all,
                           const std::vector<float> *refiner_latent = nullptr, int refiner_t = 0) {
        SolVae::Timing st;
        SolVideo frames;
        double t0 = now_s();
        if (refiner_latent) {
            // two-stage flow: the picture comes from the refiner's latent through the LTX video VAE
            progress("vae", 0, 1);
            PhaseScope phase = ltx_vae_phase(r);
            LtxVideoDecoder::Timing lt;
            frames = ltx_vae_->decode(*refiner_latent, refiner_t, g.latent_h, g.latent_w, lt, &progress, "vae");
            phase.end();
            r.metrics["ltx_vae_decode_s"] = lt.decode;
            r.metrics["ltx_vae_rgb_s"] = lt.rgb;
            AXD_LOG("video ltx_vae: %d tiles, decode %.2f s, to RGB %.2f s", lt.tiles, lt.decode, lt.rgb);
            r.seconds["vae"] = now_s() - t0;
        }
        PhaseScope decode_phase = refiner_latent ? this->audio_phase(r) : this->decode_phase(r);
        if (!refiner_latent) {
            progress("vae", 0, 2);
            t0 = now_s();
            frames = sol_->decode(latent, g.latent_t, g.latent_h, g.latent_w, st, &progress, "vae");
            r.seconds["vae"] = now_s() - t0;
        }
        r.video.width = frames.width;
        r.video.height = frames.height;
        r.video.fps = kVideoFps;
        r.video.frames.resize(frames.frames);
        for (int i = 0; i < frames.frames; ++i) {
            auto &f = r.video.frames[i];
            f.width = frames.width;
            f.height = frames.height;
            f.rgb.assign(frames.rgb.begin() + size_t(i) * frames.width * frames.height * 3,
                         frames.rgb.begin() + size_t(i + 1) * frames.width * frames.height * 3);
        }
        std::vector<uint8_t>().swap(frames.rgb);
        r.metrics["frames"] = frames.frames;
        r.metrics["sol_embed_s"] = st.embed;
        r.metrics["sol_layers_s"] = st.layers;
        r.metrics["sol_final_s"] = st.final;
        AXD_LOG("video sol_vae: %.2f s (embed %.2f, layers %.2f, final %.2f)", r.seconds["vae"], st.embed,
                st.layers, st.final);
        progress("audio_vae", 0, 1);
        t0 = now_s();
        AudioBigVGAN::Timing at;
        auto wave = audio_->decode(audio_latent, g.audio_t, at);
        r.audio.sample_rate = wave.sample_rate;
        r.audio.channels = wave.channels;
        r.audio.samples = std::move(wave.samples);
        r.seconds["audio_vae"] = now_s() - t0;
        r.metrics["audio_samples"] = double(r.audio.samples.size() / 2);
        AXD_LOG("video audio_vae: %.2f s", r.seconds["audio_vae"]);
        decode_phase.end();
        if (!debug_dump_dir().empty()) {
            std::vector<uint8_t> decoded;
            decoded.reserve(size_t(frames.frames) * frames.width * frames.height * 3);
            for (auto &f : r.video.frames) decoded.insert(decoded.end(), f.rgb.begin(), f.rgb.end());
            auto video_denorm = vhost::denormalize_video_latent(latent, g.latent_t, g.latent_h, g.latent_w);
            auto audio_denorm = audio_latent_denormalize(audio_latent, g.audio_t);
            const size_t n = r.audio.samples.size() / 2;
            std::vector<float> planar(size_t(2) * n);
            for (size_t i = 0; i < n; ++i)
                for (int c = 0; c < 2; ++c) planar[size_t(c) * n + i] = r.audio.samples[i * 2 + c];
            int32_t sample_rate = r.audio.sample_rate;
            std::vector<DumpTensor> batch = {
                {"final_video_latent", "F32", {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w},
                 latent.data(), latent.size() * 4},
                {"final_audio_latent", "F32", {1, vhost::kAudioChannels, 2, g.audio_t}, audio_latent.data(),
                 audio_latent.size() * 4},
                {"video_denormalized_before_decode", "F32",
                 {1, vhost::kLatentChannels, g.latent_t, g.latent_h, g.latent_w}, video_denorm.data(),
                 video_denorm.size() * 4},
                {"audio_denormalized_before_decode", "F32", {1, vhost::kAudioChannels, 2, g.audio_t},
                 audio_denorm.data(), audio_denorm.size() * 4},
                {"decoded_frames_uint8", "U8", {frames.frames, frames.height, frames.width, 3},
                 decoded.data(), decoded.size()},
                {"decoded_audio_waveform", "F32", {2, int64_t(n)}, planar.data(), planar.size() * 4},
                {"decoded_audio_sample_rate", "I32", {}, &sample_rate, sizeof(sample_rate)},
            };
            write_safetensors(debug_dump_dir() + "/final.safetensors", batch);
        }
        r.seconds["total"] = now_s() - t_all;
        AXD_LOG("video total: %.2f s", r.seconds["total"]);
        progress("done", 1, 1);
    }

    std::unique_ptr<Runtime> rt_;
    std::unique_ptr<ModelDir> dir_;
    std::unique_ptr<Tokenizer> tok_;
    std::unique_ptr<TextWeights> text_w_;
    std::unique_ptr<VideoDitWeights> dit_w_;
    std::unique_ptr<SolVaeWeights> sol_w_;
    std::unique_ptr<AudioVaeWeights> audio_w_;
    std::unique_ptr<TextEncoder> text_;
    std::unique_ptr<VideoDit> dit_;
    std::unique_ptr<SolVae> sol_;
    std::unique_ptr<AudioBigVGAN> audio_;
    std::unique_ptr<LatentBridgeWeights> bridge_w_;
    std::unique_ptr<LatentBridge> bridge_;
    std::unique_ptr<LtxVaeWeights> ltx_vae_w_;
    std::unique_ptr<LtxVideoDecoder> ltx_vae_;
    std::unique_ptr<LtxRefinerWeights> refiner_w_;
    std::unique_ptr<LtxRefiner> refiner_;
    std::unique_ptr<LtxFrameEncoderWeights> frame_enc_w_;
    std::unique_ptr<LtxFrameEncoder> frame_enc_;
    std::unique_ptr<VisionEncoder> vit_;
    std::unique_ptr<VaeEncoder> vae_enc_;
    std::vector<Preset> presets_;
    std::vector<Task> configured_tasks_;
    int reference_short_edge_ = 768;
    double load_s_ = 0;
    bool low_memory_ = false;
    std::unique_ptr<Arena> arena_;  // low memory: the one weight arena all phases share
    size_t cmm_peak_ = 0;
};

}  // namespace

std::unique_ptr<ModelPlugin> create_minimax_h3_video(const std::string &dir, const ModelOptions &opt) {
    return std::make_unique<H3VideoModel>(dir, opt);
}

}  // namespace axd
