// Qwen-Image-2.1 plugin: tokenizer -> (optional ViT + VAE encode) -> Qwen3-VL-8B TE -> 32L DiT (+ LoRA) -> VAE decode.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "common.hpp"
#include "model.hpp"
#include "model_dir.hpp"
#include "qi21_dit.hpp"
#include "qi21_host.hpp"
#include "qi21_lora.hpp"
#include "qi21_te.hpp"
#include "qi21_vae.hpp"
#include "random.hpp"
#include "tokenizer.hpp"

namespace axd {

namespace {

template <typename T>
void dump_vec(const std::string &dir, const std::string &name, const std::vector<T> &v) {
    if (dir.empty()) return;
    std::ofstream f(dir + "/" + name, std::ios::binary);
    f.write(reinterpret_cast<const char *>(v.data()), std::streamsize(v.size() * sizeof(T)));
}

const std::vector<std::array<int, 2>> &qi21_preset_sizes() {
    static const std::vector<std::array<int, 2>> s = {
        {1024, 1024}, {768, 1344}, {1344, 768}, {896, 1152}, {1152, 896},
        {768, 1024},  {1024, 768}, {1536, 1536}, {2048, 2048},
    };
    return s;
}

class QwenImage21Model : public ModelPlugin {
public:
    QwenImage21Model(const std::string &model_dir, const ModelOptions &opt) {
        double t0 = now_s();
        rt_ = std::make_unique<Runtime>(opt.device);
        dir_ = std::make_unique<ModelDir>(model_dir);
        tok_ = std::make_unique<Tokenizer>(dir_->file("tokenizer/tokenizer.json"));

        double tp = now_s();
        auto phase = [&](const char *what) {
            AXD_LOG("qi21 %s: %.2f s", what, now_s() - tp);
            tp = now_s();
        };

        dit_ = std::make_unique<qi21::Qi21Dit>(*dir_);
        phase("DiT weights & manifest");

        text_ = std::make_unique<qi21::Qi21TextEncoder>(*dir_);
        phase("Text encoder weights & kernel");

        vae_ = std::make_unique<qi21::Qi21Vae>(*dir_);
        phase("VAE decoder kernels & mid_attn weights");

        edit_ready_ = qi21::Qi21VisionEncoder::available(*dir_) && qi21::Qi21Vae::encoder_available(*dir_);
        if (edit_ready_) {
            vit_ = std::make_unique<qi21::Qi21VisionEncoder>(*dir_);
        }

        if (!opt.lora_dir.empty()) {
            lora_ = std::make_unique<qi21::Qi21LoraManager>(opt.lora_dir, opt.lora_cache, dit_->lora_ranks());
            phase("LoRA manager");
        }

        load_s_ = now_s() - t0;
        size_t used = 0, total = 0;
        rt_->cmm(used, total);
        AXD_LOG("qi21 ready in %.2f s, CMM %.2f / %.2f GiB (edit=%d, lora=%d)", load_s_, used / 1073741824.0,
                total / 1073741824.0, int(edit_ready_), int(lora_ != nullptr));
    }

    ~QwenImage21Model() override {
        // Release all NPU objects before Runtime.
        lora_.reset();
        vit_.reset();
        vae_.reset();
        text_.reset();
        dit_.reset();
        rt_.reset();
    }

    ModelInfo info() const override {
        ModelInfo i;
        i.arch = "qwen_image21";
        i.name = "qwen_image21";
        i.tasks = {Task::txt2img};
        if (edit_ready_) i.tasks.push_back(Task::edit);
        i.sizes = qi21_preset_sizes();
        i.max_prompt_tokens = std::min(text_->max_tokens() - 64, dit_->max_prefix_tokens(4096) - 32);
        i.max_references = edit_ready_ ? 3 : 0;
        i.lora = lora_ != nullptr;
        return i;
    }

    PromptBudget prompt_budget(const std::string &prompt, int width, int height,
                               const std::vector<std::array<int, 2>> &reference_sizes) const override {
        PromptBudget b;
        auto prompt_ids = tok_->encode(prompt);
        b.tokens = int(prompt_ids.size());

        auto dims = qi21::align_output_size(width, height);
        const int tgt_tokens = (dims[0] / qi21::kVaeScale) * (dims[1] / qi21::kVaeScale);

        int ref_vision_tokens = 0;
        int ref_dit_tokens = 0;
        for (const auto &rs : reference_sizes) {
            auto rd = qi21::calculate_dimensions(1024LL * 1024LL, double(std::max(1, rs[0])) / double(std::max(1, rs[1])));
            int rw = std::max(qi21::kMinDim, rd[0]);
            int rh = std::max(qi21::kMinDim, rd[1]);
            int lh = rh / qi21::kVaeScale;
            int lw = rw / qi21::kVaeScale;
            ref_vision_tokens += (lh / 2) * (lw / 2) + 8;  // image_pad + wrapper tags
            ref_dit_tokens += lh * lw + 8;
        }

        const int te_lim = std::max(0, text_->max_tokens() - 32 - ref_vision_tokens);
        const int dit_pfx_lim = std::max(0, dit_->max_prefix_tokens(tgt_tokens) - 16 - ref_dit_tokens);
        const int dit_pre_lim = std::max(0, dit_->max_prefill_tokens() - tgt_tokens - 16 - ref_dit_tokens);
        b.limit = std::min(te_lim, std::min(dit_pfx_lim, dit_pre_lim));
        b.cut_chars = (b.tokens <= b.limit) ? -1 : b.limit;
        return b;
    }

    std::vector<std::string> loras() const override { return lora_ ? lora_->available() : std::vector<std::string>{}; }
    double load_seconds() const override { return load_s_; }
    Runtime &runtime() override { return *rt_; }

    Result run(const Request &req, Progress &progress) override {
        if (req.task != Task::txt2img && req.task != Task::edit) {
            fail(std::string("qwen_image21 does not support task ") + task_name(req.task));
        }
        const bool is_edit = (req.task == Task::edit) || !req.images.empty();
        if (is_edit) {
            if (!edit_ready_) fail("qwen_image21 edit mode requires ViT and VAE encoder kernels");
            if (req.images.empty()) fail("edit task requires at least one reference image");
            if (req.images.size() > 3) fail("qwen_image21 supports at most 3 reference images");
        }

        const double t_all = now_s();
        Result r;

        // 1. Align output dimensions (multiples of 32, >= 384).
        const auto dims = qi21::align_output_size(req.width, req.height);
        const int out_w = dims[0];
        const int out_h = dims[1];
        const int lat_h = out_h / qi21::kVaeScale;
        const int lat_w = out_w / qi21::kVaeScale;

        // 2. Resolve optional online LoRA & step count.
        const qi21::Qi21LoraSet *lora_set = nullptr;
        bool has_8step_lora = false;
        if (!req.loras.empty()) {
            if (!lora_) fail("LoRA requested, but no --lora-dir was configured");
            progress("lora");
            const double t_lora = now_s();
            lora_set = &lora_->get(req.loras);
            r.seconds["lora"] = now_s() - t_lora;
            for (const auto &sp : req.loras) {
                if (qi21::is_8step_lora_name(sp.name)) has_8step_lora = true;
            }
        }
        const int steps = (req.steps > 0) ? req.steps : (has_8step_lora ? qi21::kDefault8StepLoraSteps : qi21::kDefaultSteps);

        // 3. Process reference images (Edit mode: resize/crop -> VAE encode + ViT encode).
        std::vector<std::array<int, 3>> vit_grids;
        std::vector<std::array<int, 3>> img_shapes;
        std::vector<uint16_t> ref_latents_bf16;
        std::vector<uint16_t> vit_main_all;
        std::array<std::vector<uint16_t>, 3> vit_ds_all;
        int vit_total_tokens = 0;

        if (is_edit) {
            double vae_enc_total = 0.0;
            double vit_total = 0.0;
            for (size_t k = 0; k < req.images.size(); ++k) {
                if (progress.cancel.load()) throw Cancelled();
                Image ref_aligned = qi21::prepare_ref_image(req.images[k], 1024LL * 1024LL);
                const int rlh = ref_aligned.height / qi21::kVaeScale;
                const int rlw = ref_aligned.width / qi21::kVaeScale;

                progress("vae_encode");
                double ve_s = 0.0;
                auto z_ref = vae_->encode(ref_aligned, ve_s);
                vae_enc_total += ve_s;
                auto z_packed = qi21::pack_latents_nchw_to_bf16(z_ref, rlh, rlw);
                ref_latents_bf16.insert(ref_latents_bf16.end(), z_packed.begin(), z_packed.end());
                img_shapes.push_back({1, rlh, rlw});

                progress("vision");
                const double tv0 = now_s();
                auto vf = vit_->encode(ref_aligned);
                vit_total += now_s() - tv0;
                vit_grids.push_back(vf.grid);
                vit_total_tokens += vf.tokens;
                vit_main_all.insert(vit_main_all.end(), vf.main_bf16.begin(), vf.main_bf16.end());
                for (int j = 0; j < 3; ++j) {
                    vit_ds_all[j].insert(vit_ds_all[j].end(), vf.ds_bf16[j].begin(), vf.ds_bf16[j].end());
                }
            }
            r.seconds["vae_encode"] = vae_enc_total;
            r.seconds["vision"] = vit_total;
        }
        img_shapes.push_back({1, lat_h, lat_w});

        // 4. Tokenize prompt + M-RoPE + Qwen3-VL-8B headless text encoder.
        if (progress.cancel.load()) throw Cancelled();
        progress("text_encoder");
        const double t_te0 = now_s();
        auto pt = qi21::build_prompt_tokens(*tok_, req.prompt, vit_grids);
        auto pos3d = qi21::mrope_positions(pt.mm_types, vit_grids);
        std::vector<float> cos_all, sin_all;
        qi21::compute_mrope_cos_sin(pos3d, cos_all, sin_all);

        std::vector<uint16_t> prompt_embeds = text_->encode(
            pt.ids, cos_all, sin_all,
            is_edit ? &pt.mm_types : nullptr,
            is_edit ? vit_main_all.data() : nullptr,
            is_edit ? vit_ds_all[0].data() : nullptr,
            is_edit ? vit_ds_all[1].data() : nullptr,
            is_edit ? vit_ds_all[2].data() : nullptr,
            vit_total_tokens);
        r.seconds["text_encoder"] = now_s() - t_te0;
        r.token_ids = pt.ids;
        dump_vec(req.dump_dir, "text_hidden.bf16", prompt_embeds);

        // 5. Initial latent noise (bit-exact with torch.Generator("cpu").manual_seed(seed)).
        TorchGenerator rng(req.seed);
        auto noise_nchw = rng.randn(size_t(qi21::kLatentChannels) * lat_h * lat_w);
        auto latents_bf16 = qi21::pack_latents_nchw_to_bf16(noise_nchw, lat_h, lat_w);
        dump_vec(req.dump_dir, "init_latent.bf16", latents_bf16);

        // 6. 32-layer DiT denoising (prefill once + target steps with resident prefix KV).
        qi21::Qi21Dit::Timing dt;
        auto st = dit_->run(prompt_embeds, pt.image_pad_mask_kept, img_shapes, ref_latents_bf16, latents_bf16,
                            steps, req.blocks, lora_set, progress, dt);
        r.seconds["dit"] = dt.total_s;
        r.seconds["dit_setup"] = dt.setup_s;
        r.seconds["dit_prefill"] = dt.prefill_s;
        r.seconds["dit_target"] = dt.target_s;
        r.seconds["dit_aux"] = dt.aux_s;
        dump_vec(req.dump_dir, "final_latent.bf16", latents_bf16);

        // 7. VAE decode.
        if (progress.cancel.load()) throw Cancelled();
        progress("vae");
        auto latents_nchw = qi21::unpack_latents_bf16_to_nchw(latents_bf16, lat_h, lat_w);
        double vae_s = 0.0;
        Image img = vae_->decode(latents_nchw, lat_h, lat_w, vae_s);
        r.seconds["vae"] = vae_s;
        r.seconds["total"] = now_s() - t_all;
        r.images.push_back(std::move(img));

        r.metrics["tokens"] = double(pt.ids.size());
        r.metrics["kept_tokens"] = double(pt.image_pad_mask_kept.size());
        r.metrics["steps"] = double(steps);
        r.metrics["references"] = double(req.images.size());
        r.metrics["used_len"] = double(st.used_len);
        r.metrics["prefix_len"] = double(st.prefix_len);
        r.metrics["target_len"] = double(st.target_len);
        r.metrics["s_prefill"] = double(st.s_prefill);
        r.metrics["s_target"] = double(st.s_target);
        r.metrics["s_prefix"] = double(st.s_prefix);
        r.metrics["lora_rank"] = double(st.lora_rank);
        return r;
    }

private:
    std::unique_ptr<Runtime> rt_;
    std::unique_ptr<ModelDir> dir_;
    std::unique_ptr<Tokenizer> tok_;
    std::unique_ptr<qi21::Qi21Dit> dit_;
    std::unique_ptr<qi21::Qi21TextEncoder> text_;
    std::unique_ptr<qi21::Qi21Vae> vae_;
    std::unique_ptr<qi21::Qi21VisionEncoder> vit_;
    std::unique_ptr<qi21::Qi21LoraManager> lora_;
    bool edit_ready_ = false;
    double load_s_ = 0;
};

}  // namespace

std::unique_ptr<ModelPlugin> create_qwen_image21(const std::string &dir, const ModelOptions &opt) {
    return std::make_unique<QwenImage21Model>(dir, opt);
}

}  // namespace axd
