#include "qi21_lora.hpp"

#include <dirent.h>
#include <sys/stat.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#include "common.hpp"
#include "qi21_host.hpp"
#include "safetensors.hpp"

namespace axd {
namespace qi21 {

const char *const kQi21LoraInputs[8] = {
    "lora_a_qkv", "lora_b_qkv", "lora_a_out", "lora_b_out",
    "lora_a_fc1", "lora_b_fc1", "lora_a_fc2", "lora_b_fc2",
};

namespace {

// Per-projection shapes (out_dim, in_dim) for the 4 fused kernel branches.
constexpr int kProjOut[4] = {12288, 4096, 24576, 4096};
constexpr int kProjIn[4] = {4096, 4096, 4096, 12288};

enum class SubMod { to_q, to_k, to_v, to_out, gate_layer, proj, mlp_out };

struct Piece {
    int rank = 0;
    int in_dim = 0;
    int out_dim = 0;
    int out_offset = 0;
    bool neox_heads = false;
    std::vector<float> A;  // [rank, in_dim]
    std::vector<float> B;  // [out_dim, rank] (scale already folded)
};

std::string fmt_scale(float s) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.4f", double(s));
    return buf;
}

bool strip_prefix(std::string &s, const char *pfx) {
    const size_t n = std::strlen(pfx);
    if (s.size() >= n && s.compare(0, n, pfx) == 0) {
        s.erase(0, n);
        return true;
    }
    return false;
}

bool parse_module_key(const std::string &raw_key, int &block, SubMod &mod, std::string &kind) {
    std::string k = raw_key;
    strip_prefix(k, "base_model.model.");
    strip_prefix(k, "diffusion_model.");
    strip_prefix(k, "transformer.");
    strip_prefix(k, "model.");

    if (!strip_prefix(k, "transformer_blocks.")) return false;
    auto dot = k.find('.');
    if (dot == std::string::npos) return false;
    try {
        block = std::stoi(k.substr(0, dot));
    } catch (...) {
        return false;
    }
    if (block < 0 || block >= kDitLayers) return false;
    std::string rest = k.substr(dot + 1);

    auto match_mod = [&](const char *pfx, SubMod m) -> bool {
        const size_t n = std::strlen(pfx);
        if (rest.size() > n && rest.compare(0, n, pfx) == 0 && rest[n] == '.') {
            mod = m;
            kind = rest.substr(n + 1);
            return true;
        }
        return false;
    };

    if (match_mod("attn.to_q", SubMod::to_q)) return true;
    if (match_mod("attn.to_k", SubMod::to_k)) return true;
    if (match_mod("attn.to_v", SubMod::to_v)) return true;
    if (match_mod("attn.to_out.0", SubMod::to_out)) return true;
    if (match_mod("img_mlp.gate_layer", SubMod::gate_layer)) return true;
    if (match_mod("img_mlp.proj", SubMod::proj)) return true;
    if (match_mod("img_mlp.out", SubMod::mlp_out)) return true;
    return false;
}

int proj_of(SubMod m) {
    switch (m) {
        case SubMod::to_q:
        case SubMod::to_k:
        case SubMod::to_v:
            return 0;  // qkv
        case SubMod::to_out:
            return 1;  // out
        case SubMod::gate_layer:
        case SubMod::proj:
            return 2;  // fc1
        case SubMod::mlp_out:
            return 3;  // fc2
    }
    return 0;
}

int out_offset_of(SubMod m) {
    switch (m) {
        case SubMod::to_q: return 0;
        case SubMod::to_k: return 4096;
        case SubMod::to_v: return 8192;
        case SubMod::to_out: return 0;
        case SubMod::gate_layer: return 0;
        case SubMod::proj: return 12288;
        case SubMod::mlp_out: return 0;
    }
    return 0;
}

std::array<size_t, 8> tensor_sizes(int rank) {
    std::array<size_t, 8> sz{};
    for (int p = 0; p < 4; ++p) {
        sz[p * 2 + 0] = size_t(rank) * size_t(kProjIn[p]) * sizeof(uint16_t);
        sz[p * 2 + 1] = size_t(kProjOut[p]) * size_t(rank) * sizeof(uint16_t);
    }
    return sz;
}

// Pack a list of pieces targeting projection `proj` (out_dim x in_dim) into BF16 A[rank, in] and B[out, rank].
void pack_projection(int proj, int rank_tier, const std::vector<Piece> &pieces,
                     std::vector<uint16_t> &a_bf16, std::vector<uint16_t> &b_bf16) {
    const int out_dim = kProjOut[proj];
    const int in_dim = kProjIn[proj];
    a_bf16.assign(size_t(rank_tier) * in_dim, 0);
    b_bf16.assign(size_t(out_dim) * rank_tier, 0);
    if (pieces.empty()) return;

    int total_r = 0;
    for (const auto &pc : pieces) total_r += pc.rank;

    // Build combined dense factors A_all [total_r, in_dim] and B_all [out_dim, total_r].
    // Apply Neox head permutation directly on Q/K rows of B_all (orthogonal transform, commutes with SVD).
    std::vector<float> A_all(size_t(total_r) * in_dim, 0.0f);
    std::vector<float> B_all(size_t(out_dim) * total_r, 0.0f);
    int r_off = 0;
    for (const auto &pc : pieces) {
        std::memcpy(A_all.data() + size_t(r_off) * in_dim, pc.A.data(), size_t(pc.rank) * in_dim * sizeof(float));
        std::vector<float> b_tmp;
        const float *b_src = pc.B.data();
        if (pc.neox_heads) {
            b_tmp.resize(pc.B.size());
            permute_rows_interleaved_to_neox(pc.B.data(), b_tmp.data(), kDitHeads, kDitHeadDim, pc.rank);
            b_src = b_tmp.data();
        }
        for (int row = 0; row < pc.out_dim; ++row) {
            float *dst_row = B_all.data() + size_t(pc.out_offset + row) * total_r + r_off;
            std::memcpy(dst_row, b_src + size_t(row) * pc.rank, size_t(pc.rank) * sizeof(float));
        }
        r_off += pc.rank;
    }

    int eff_r = total_r;
    if (total_r > rank_tier) {
        truncate_rank_svd(B_all, A_all, out_dim, in_dim, total_r, rank_tier);
        eff_r = rank_tier;
    }

    // Copy into padded [rank_tier, in_dim] and [out_dim, rank_tier] BF16 buffers.
    for (int r = 0; r < eff_r; ++r) {
        const float *src = A_all.data() + size_t(r) * in_dim;
        uint16_t *dst = a_bf16.data() + size_t(r) * in_dim;
        for (int c = 0; c < in_dim; ++c) dst[c] = f32_to_bf16(src[c]);
    }
    for (int row = 0; row < out_dim; ++row) {
        const float *src = B_all.data() + size_t(row) * eff_r;
        uint16_t *dst = b_bf16.data() + size_t(row) * rank_tier;
        for (int r = 0; r < eff_r; ++r) dst[r] = f32_to_bf16(src[r]);
    }
}

}  // namespace

Qi21LoraManager::Qi21LoraManager(std::string lora_dir, int cache_size, std::vector<int> ranks)
    : dir_(std::move(lora_dir)), cache_size_(std::max(1, cache_size)), ranks_(std::move(ranks)) {
    if (ranks_.empty()) ranks_ = {64, 128};
    std::sort(ranks_.begin(), ranks_.end());
    ranks_.erase(std::unique(ranks_.begin(), ranks_.end()), ranks_.end());

    for (int R : ranks_) {
        auto sz = tensor_sizes(R);
        size_t off[8]{}, total = 0;
        for (int i = 0; i < 8; ++i) {
            off[i] = (total + 255) / 256 * 256;
            total = off[i] + sz[i];
        }
        auto &z = zero_[R];
        z.buf = DeviceBuffer(total, "qi21-lora-zero-r" + std::to_string(R));
        z.buf.buf().fill_zero();
        for (int i = 0; i < 8; ++i) z.ab[i] = z.buf.buf().view(off[i], sz[i]);
    }
}

Qi21LoraManager::~Qi21LoraManager() = default;

std::vector<std::string> Qi21LoraManager::available() const {
    std::vector<std::string> out;
    if (dir_.empty()) return out;
    if (DIR *d = ::opendir(dir_.c_str())) {
        while (auto *e = ::readdir(d)) {
            std::string n = e->d_name;
            if (n.size() > 12 && n.compare(n.size() - 12, 12, ".safetensors") == 0) {
                out.push_back(n.substr(0, n.size() - 12));
            }
        }
        ::closedir(d);
    }
    std::sort(out.begin(), out.end());
    return out;
}

std::string Qi21LoraManager::resolve(const std::string &name) const {
    struct stat st {};
    if (name.find('/') != std::string::npos) {
        if (::stat(name.c_str(), &st) == 0) return name;
        fail("LoRA file not found: " + name);
    }
    std::string p = dir_ + "/" + name;
    if (::stat(p.c_str(), &st) == 0) return p;
    p += ".safetensors";
    if (::stat(p.c_str(), &st) == 0) return p;
    fail("LoRA '" + name + "' not found in " + dir_);
}

const Qi21LoraSet &Qi21LoraManager::get(const std::vector<LoraSpec> &specs) {
    std::vector<LoraSpec> sorted = specs;
    std::sort(sorted.begin(), sorted.end(), [](const LoraSpec &a, const LoraSpec &b) { return a.name < b.name; });
    std::string key;
    for (const auto &s : sorted) key += s.name + "@" + fmt_scale(s.scale) + ";";

    for (auto it = cache_.begin(); it != cache_.end(); ++it) {
        if ((*it)->key == key) {
            cache_.splice(cache_.begin(), cache_, it);
            return *cache_.front();
        }
    }

    double t0 = now_s();
    auto set = build(sorted, key);
    AXD_LOG("Qi21 LoRA [%s] built in %.2f s (rank %d, %.1f MiB)", key.c_str(), now_s() - t0, set->rank,
            set->bytes / 1048576.0);
    cache_.push_front(std::move(set));
    while (int(cache_.size()) > cache_size_) cache_.pop_back();
    return *cache_.front();
}

std::unique_ptr<Qi21LoraSet> Qi21LoraManager::build(const std::vector<LoraSpec> &specs, const std::string &key) {
    // [block][proj] -> pieces
    std::array<std::array<std::vector<Piece>, 4>, kDitLayers> by_bp;

    for (const auto &spec : specs) {
        if (std::abs(spec.scale) < 1e-8f) continue;
        SafeTensors st(resolve(spec.name));
        st.read_all();

        struct RawMod {
            const TensorView *a = nullptr;
            const TensorView *b = nullptr;
            const TensorView *alpha = nullptr;
        };
        std::map<std::pair<int, SubMod>, RawMod> parsed;

        for (const auto &name : st.names()) {
            int blk = -1;
            SubMod mod = SubMod::to_q;
            std::string kind;
            if (!parse_module_key(name, blk, mod, kind)) {
                fail("Qi21LoraManager: unsupported LoRA key '" + name + "' in " + spec.name);
            }
            auto &rm = parsed[{blk, mod}];
            if (kind == "lora_A.weight" || kind == "lora_down.weight") rm.a = &st.get(name);
            else if (kind == "lora_B.weight" || kind == "lora_up.weight") rm.b = &st.get(name);
            else if (kind == "alpha") rm.alpha = &st.get(name);
            else fail("Qi21LoraManager: unexpected tensor suffix '" + kind + "' in " + name);
        }

        for (const auto &kv : parsed) {
            const int blk = kv.first.first;
            const SubMod mod = kv.first.second;
            const RawMod &rm = kv.second;
            if (!rm.a || !rm.b) fail("Qi21LoraManager: incomplete LoRA pair in block " + std::to_string(blk));
            if (rm.a->shape.size() != 2 || rm.b->shape.size() != 2 || rm.a->shape[0] != rm.b->shape[1]) {
                fail("Qi21LoraManager: invalid LoRA A/B shapes in block " + std::to_string(blk));
            }
            const int rank = int(rm.a->shape[0]);
            const int in_dim = int(rm.a->shape[1]);
            const int out_dim = int(rm.b->shape[0]);
            const int proj = proj_of(mod);
            if (in_dim != kProjIn[proj]) {
                fail("Qi21LoraManager: in_dim mismatch in block " + std::to_string(blk));
            }
            float alpha = float(rank);
            if (rm.alpha) {
                auto av = to_f32(*rm.alpha);
                if (!av.empty()) alpha = av[0];
            }
            const float scale = spec.scale * (alpha / float(rank));

            Piece pc;
            pc.rank = rank;
            pc.in_dim = in_dim;
            pc.out_dim = out_dim;
            pc.out_offset = out_offset_of(mod);
            pc.neox_heads = (mod == SubMod::to_q || mod == SubMod::to_k);
            pc.A = to_f32(*rm.a);
            pc.B = to_f32(*rm.b);
            for (float &v : pc.B) v *= scale;
            by_bp[blk][proj].push_back(std::move(pc));
        }
    }

    int max_proj_rank = 0;
    std::array<bool, kDitLayers> active{};
    int active_blocks = 0;
    for (int b = 0; b < kDitLayers; ++b) {
        for (int p = 0; p < 4; ++p) {
            int sum_r = 0;
            for (const auto &pc : by_bp[b][p]) sum_r += pc.rank;
            if (sum_r > 0) active[b] = true;
            max_proj_rank = std::max(max_proj_rank, sum_r);
        }
        if (active[b]) ++active_blocks;
    }

    int rank_tier = ranks_.back();
    for (int R : ranks_) {
        if (R >= max_proj_rank) {
            rank_tier = R;
            break;
        }
    }

    // Pack all active blocks in parallel on CPU.
    struct PackedBlock {
        std::array<std::vector<uint16_t>, 8> tensors;
    };
    std::vector<PackedBlock> packed(kDitLayers);
    parallel_for(kDitLayers, [&](size_t b0, size_t b1) {
        for (size_t b = b0; b < b1; ++b) {
            if (!active[b]) continue;
            for (int p = 0; p < 4; ++p) {
                pack_projection(p, rank_tier, by_bp[b][p], packed[b].tensors[p * 2 + 0], packed[b].tensors[p * 2 + 1]);
            }
        }
    });

    auto sz = tensor_sizes(rank_tier);
    size_t blk_off[8]{}, blk_stride = 0;
    for (int i = 0; i < 8; ++i) {
        blk_off[i] = (blk_stride + 255) / 256 * 256;
        blk_stride = blk_off[i] + sz[i];
    }
    blk_stride = (blk_stride + 255) / 256 * 256;

    auto set = std::make_unique<Qi21LoraSet>();
    set->key = key;
    set->rank = rank_tier;
    set->block_ab.resize(kDitLayers);
    set->block_active.assign(active.begin(), active.end());
    set->bytes = size_t(active_blocks) * blk_stride;

    const auto &z = zero_.at(rank_tier);
    if (active_blocks > 0) {
        std::vector<uint8_t> staging(set->bytes, 0);
        set->storage = DeviceBuffer(set->bytes, "qi21-lora-r" + std::to_string(rank_tier));
        int slot = 0;
        for (int b = 0; b < kDitLayers; ++b) {
            if (!active[b]) {
                set->block_ab[b] = z.ab;
                continue;
            }
            size_t base = size_t(slot) * blk_stride;
            for (int i = 0; i < 8; ++i) {
                std::memcpy(staging.data() + base + blk_off[i], packed[b].tensors[i].data(), sz[i]);
                set->block_ab[b][i] = set->storage.buf().view(base + blk_off[i], sz[i]);
            }
            ++slot;
        }
        set->storage.buf().upload(staging.data(), staging.size());
    } else {
        for (int b = 0; b < kDitLayers; ++b) set->block_ab[b] = z.ab;
    }

    return set;
}

}  // namespace qi21
}  // namespace axd
