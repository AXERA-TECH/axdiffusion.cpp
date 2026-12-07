#include "qi21_lora.hpp"

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>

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

struct CacheHeader {
    char magic[8];
    uint32_t version;
    uint32_t rank_tier;
    uint64_t active_mask;
    uint64_t blk_stride;
    uint64_t blk_off[8];
    uint64_t sz[8];
    uint64_t payload_bytes;
    uint32_t fp_len;
    uint32_t reserved;
};

constexpr char kCacheMagic[8] = {'Q', '2', '1', 'L', 'O', 'R', 'A', '1'};
constexpr uint32_t kCacheVersion = 1;

std::string fmt_scale(float s) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.4f", double(s));
    return buf;
}

uint64_t fnv1a64(const std::string &s) {
    uint64_t h = 14695981039346656037ULL;
    for (unsigned char c : s) {
        h ^= uint64_t(c);
        h *= 1099511628211ULL;
    }
    return h;
}

std::string hex64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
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
            return 0;
        case SubMod::to_out:
            return 1;
        case SubMod::gate_layer:
        case SubMod::proj:
            return 2;
        case SubMod::mlp_out:
            return 3;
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

void compute_block_layout(int rank_tier, std::array<size_t, 8> &sz, size_t blk_off[8], size_t &blk_stride) {
    sz = tensor_sizes(rank_tier);
    blk_stride = 0;
    for (int i = 0; i < 8; ++i) {
        blk_off[i] = (blk_stride + 255) / 256 * 256;
        blk_stride = blk_off[i] + sz[i];
    }
    blk_stride = (blk_stride + 255) / 256 * 256;
}

void pack_projection_into(int proj, int rank_tier, const std::vector<Piece> &pieces,
                          uint16_t *a_dst, uint16_t *b_dst) {
    const int out_dim = kProjOut[proj];
    const int in_dim = kProjIn[proj];
    const size_t a_elems = size_t(rank_tier) * in_dim;
    const size_t b_elems = size_t(out_dim) * rank_tier;
    if (pieces.empty()) {
        std::memset(a_dst, 0, a_elems * sizeof(uint16_t));
        std::memset(b_dst, 0, b_elems * sizeof(uint16_t));
        return;
    }

    int total_r = 0;
    for (const auto &pc : pieces) total_r += pc.rank;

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

    for (int r = 0; r < eff_r; ++r) {
        const float *src = A_all.data() + size_t(r) * in_dim;
        uint16_t *dst = a_dst + size_t(r) * in_dim;
        for (int c = 0; c < in_dim; ++c) dst[c] = f32_to_bf16(src[c]);
    }
    if (eff_r < rank_tier) {
        std::memset(a_dst + size_t(eff_r) * in_dim, 0, size_t(rank_tier - eff_r) * in_dim * sizeof(uint16_t));
    }

    for (int row = 0; row < out_dim; ++row) {
        const float *src = B_all.data() + size_t(row) * eff_r;
        uint16_t *dst = b_dst + size_t(row) * rank_tier;
        for (int r = 0; r < eff_r; ++r) dst[r] = f32_to_bf16(src[r]);
        if (eff_r < rank_tier) {
            std::memset(dst + eff_r, 0, size_t(rank_tier - eff_r) * sizeof(uint16_t));
        }
    }
}

bool write_all(int fd, const void *buf, size_t n) {
    const auto *p = static_cast<const uint8_t *>(buf);
    for (size_t done = 0; done < n;) {
        ssize_t w = ::write(fd, p + done, n - done);
        if (w <= 0) return false;
        done += size_t(w);
    }
    return true;
}

bool read_all_at(int fd, void *buf, size_t n, off_t off) {
    auto *p = static_cast<uint8_t *>(buf);
    for (size_t done = 0; done < n;) {
        ssize_t r = ::pread(fd, p + done, n - done, off + off_t(done));
        if (r <= 0) return false;
        done += size_t(r);
    }
    return true;
}

std::string cache_dir_for(const std::string &lora_dir) {
    if (const char *nc = std::getenv("AXD_LORA_NO_CACHE")) {
        if (nc[0] != '\0' && std::strcmp(nc, "0") != 0) return "";
    }
    if (const char *env = std::getenv("AXD_LORA_CACHE_DIR")) {
        if (env[0] != '\0') return env;
    }
    if (lora_dir.empty() || lora_dir == ".") return "";
    return lora_dir + "/.qi21_cache";
}

bool ensure_dir_exists(const std::string &dir) {
    struct stat st {};
    if (::stat(dir.c_str(), &st) == 0) return S_ISDIR(st.st_mode);
    return ::mkdir(dir.c_str(), 0755) == 0;
}

std::string build_fingerprint(const std::vector<std::pair<std::string, float>> &resolved,
                              const std::vector<int> &ranks) {
    std::string fp = "v1;ranks=";
    for (int r : ranks) fp += std::to_string(r) + ",";
    fp += ";";
    for (const auto &rs : resolved) {
        struct stat st {};
        if (::stat(rs.first.c_str(), &st) != 0) return "";
        fp += rs.first + "|" + std::to_string(st.st_size) + "|" + std::to_string(st.st_mtime) + "|" +
              fmt_scale(rs.second) + ";";
    }
    return fp;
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
    AXD_LOG("Qi21 LoRA [%s] ready in %.2f s (rank %d, %.1f MiB)", key.c_str(), now_s() - t0, set->rank,
            set->bytes / 1048576.0);
    cache_.push_front(std::move(set));
    while (int(cache_.size()) > cache_size_) cache_.pop_back();
    return *cache_.front();
}

std::unique_ptr<Qi21LoraSet> Qi21LoraManager::build(const std::vector<LoraSpec> &specs, const std::string &key) {
    const bool prof = std::getenv("AXD_PROF") != nullptr;
    const double tp0 = now_s();

    // Resolve all active specs up front for disk cache fingerprinting.
    std::vector<std::pair<std::string, float>> resolved;
    for (const auto &spec : specs) {
        if (std::abs(spec.scale) < 1e-8f) continue;
        resolved.emplace_back(resolve(spec.name), spec.scale);
    }

    const std::string cdir = cache_dir_for(dir_);
    const std::string fp = !cdir.empty() ? build_fingerprint(resolved, ranks_) : "";
    const std::string cache_path = !fp.empty() ? (cdir + "/" + hex64(fnv1a64(fp)) + ".q21lora") : "";

    // Fast path: try loading pre-packed binary directly from disk cache into CMM with 4 parallel workers.
    if (!cache_path.empty()) {
        int fd = ::open(cache_path.c_str(), O_RDONLY);
        if (fd >= 0) {
            auto close_fd = [&]() {
                if (fd >= 0) {
                    ::close(fd);
                    fd = -1;
                }
            };
            CacheHeader hdr{};
            struct stat cst {};
            bool valid = (::fstat(fd, &cst) == 0) &&
                         read_all_at(fd, &hdr, sizeof(hdr), 0) &&
                         std::memcmp(hdr.magic, kCacheMagic, 8) == 0 &&
                         hdr.version == kCacheVersion &&
                         hdr.fp_len == fp.size() &&
                         zero_.count(int(hdr.rank_tier)) > 0;
            const size_t payload_off = (sizeof(hdr) + hdr.fp_len + 255) / 256 * 256;
            if (valid && size_t(cst.st_size) == payload_off + size_t(hdr.payload_bytes)) {
                std::string disk_fp(hdr.fp_len, '\0');
                if (read_all_at(fd, &disk_fp[0], hdr.fp_len, off_t(sizeof(hdr))) && disk_fp == fp) {
                    const int rank_tier = int(hdr.rank_tier);
                    std::array<size_t, 8> sz{};
                    size_t blk_off[8]{}, blk_stride = 0;
                    compute_block_layout(rank_tier, sz, blk_off, blk_stride);
                    bool layout_ok = (hdr.blk_stride == blk_stride);
                    for (int i = 0; i < 8 && layout_ok; ++i) {
                        layout_ok = (hdr.blk_off[i] == blk_off[i] && hdr.sz[i] == sz[i]);
                    }
                    int active_blocks = 0;
                    for (int b = 0; b < kDitLayers; ++b) {
                        if ((hdr.active_mask >> b) & 1ULL) ++active_blocks;
                    }
                    if (layout_ok && size_t(active_blocks) * blk_stride == size_t(hdr.payload_bytes)) {
                        auto set = std::make_unique<Qi21LoraSet>();
                        set->key = key;
                        set->rank = rank_tier;
                        set->block_ab.resize(kDitLayers);
                        set->block_active.assign(kDitLayers, false);
                        set->bytes = size_t(hdr.payload_bytes);
                        const auto &z = zero_.at(rank_tier);
                        if (active_blocks > 0) {
                            set->storage = DeviceBuffer(set->bytes, "qi21-lora-r" + std::to_string(rank_tier));
                            int slot = 0;
                            for (int b = 0; b < kDitLayers; ++b) {
                                if (!((hdr.active_mask >> b) & 1ULL)) {
                                    set->block_ab[b] = z.ab;
                                    continue;
                                }
                                set->block_active[b] = true;
                                size_t base = size_t(slot) * blk_stride;
                                for (int i = 0; i < 8; ++i) {
                                    set->block_ab[b][i] = set->storage.buf().view(base + blk_off[i], sz[i]);
                                }
                                ++slot;
                            }
                            // Stream chunks from NVMe directly into CMM in parallel (zero 544 MiB host buffer).
                            constexpr size_t kChunk = 16u << 20;
                            const size_t total = set->bytes;
                            std::atomic<size_t> next{0};
                            std::atomic<bool> io_bad{false};
                            std::string err_msg;
                            std::mutex err_mu;
                            Buf dst_all = set->storage.buf();
                            auto worker = [&]() {
                                try {
                                    Runtime::bind_current_thread();
                                    std::vector<uint8_t> tmp(kChunk);
                                    for (size_t o; (o = next.fetch_add(kChunk)) < total;) {
                                        const size_t n = std::min(kChunk, total - o);
                                        if (!read_all_at(fd, tmp.data(), n, off_t(payload_off + o))) {
                                            io_bad = true;
                                            return;
                                        }
                                        ::posix_fadvise(fd, off_t(payload_off + o), off_t(n), POSIX_FADV_DONTNEED);
                                        dst_all.upload(tmp.data(), n, o);
                                    }
                                } catch (const std::exception &e) {
                                    std::lock_guard<std::mutex> lk(err_mu);
                                    if (err_msg.empty()) err_msg = e.what();
                                    io_bad = true;
                                }
                            };
                            std::vector<std::thread> pool;
                            for (int t = 0; t < 4; ++t) pool.emplace_back(worker);
                            for (auto &t : pool) t.join();
                            close_fd();
                            if (!io_bad.load()) {
                                if (prof) {
                                    std::fprintf(stderr, "[prof][lora] cache_hit=1 total=%.3fs bytes=%.1fMiB path=%s\n",
                                                 now_s() - tp0, set->bytes / 1048576.0, cache_path.c_str());
                                }
                                return set;
                            }
                        } else {
                            for (int b = 0; b < kDitLayers; ++b) set->block_ab[b] = z.ab;
                            close_fd();
                            return set;
                        }
                    }
                }
            }
            close_fd();
        }
    }

    // Cold build path.
    double t_open = 0.0, t_f32 = 0.0;
    std::array<std::array<std::vector<Piece>, 4>, kDitLayers> by_bp;

    for (const auto &rs : resolved) {
        const std::string &path = rs.first;
        const float spec_scale = rs.second;
        const double to0 = now_s();
        SafeTensors st(path);
        st.read_all();
        t_open += now_s() - to0;

        const double tf0 = now_s();
        struct RawMod {
            int blk = -1;
            SubMod mod = SubMod::to_q;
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
                fail("Qi21LoraManager: unsupported LoRA key '" + name + "' in " + path);
            }
            auto &rm = parsed[{blk, mod}];
            rm.blk = blk;
            rm.mod = mod;
            if (kind == "lora_A.weight" || kind == "lora_down.weight") rm.a = &st.get(name);
            else if (kind == "lora_B.weight" || kind == "lora_up.weight") rm.b = &st.get(name);
            else if (kind == "alpha") rm.alpha = &st.get(name);
            else fail("Qi21LoraManager: unexpected tensor suffix '" + kind + "' in " + name);
        }

        std::vector<RawMod> mods;
        mods.reserve(parsed.size());
        for (const auto &kv : parsed) {
            const RawMod &rm = kv.second;
            if (!rm.a || !rm.b) fail("Qi21LoraManager: incomplete LoRA pair in block " + std::to_string(rm.blk));
            if (rm.a->shape.size() != 2 || rm.b->shape.size() != 2 || rm.a->shape[0] != rm.b->shape[1]) {
                fail("Qi21LoraManager: invalid LoRA A/B shapes in block " + std::to_string(rm.blk));
            }
            const int in_dim = int(rm.a->shape[1]);
            const int proj = proj_of(rm.mod);
            if (in_dim != kProjIn[proj]) {
                fail("Qi21LoraManager: in_dim mismatch in block " + std::to_string(rm.blk));
            }
            mods.push_back(rm);
        }

        // Convert all tensors to FP32 and apply scaling in parallel across CPU cores.
        std::vector<Piece> pieces_flat(mods.size());
        parallel_for(mods.size(), [&](size_t i0, size_t i1) {
            for (size_t idx = i0; idx < i1; ++idx) {
                const RawMod &rm = mods[idx];
                const int rank = int(rm.a->shape[0]);
                const int in_dim = int(rm.a->shape[1]);
                const int out_dim = int(rm.b->shape[0]);
                float alpha = float(rank);
                if (rm.alpha) {
                    auto av = to_f32(*rm.alpha);
                    if (!av.empty()) alpha = av[0];
                }
                const float scale = spec_scale * (alpha / float(rank));

                Piece pc;
                pc.rank = rank;
                pc.in_dim = in_dim;
                pc.out_dim = out_dim;
                pc.out_offset = out_offset_of(rm.mod);
                pc.neox_heads = (rm.mod == SubMod::to_q || rm.mod == SubMod::to_k);
                pc.A = to_f32(*rm.a);
                pc.B = to_f32(*rm.b);
                if (scale != 1.0f) {
#pragma omp simd
                    for (size_t k = 0; k < pc.B.size(); ++k) pc.B[k] *= scale;
                }
                pieces_flat[idx] = std::move(pc);
            }
        });

        for (size_t idx = 0; idx < mods.size(); ++idx) {
            const RawMod &rm = mods[idx];
            by_bp[rm.blk][proj_of(rm.mod)].push_back(std::move(pieces_flat[idx]));
        }
        t_f32 += now_s() - tf0;
    }

    const double tp_pack0 = now_s();
    int max_proj_rank = 0;
    std::array<bool, kDitLayers> active{};
    std::array<int, kDitLayers> block_slot{};
    int active_blocks = 0;
    uint64_t active_mask = 0;
    for (int b = 0; b < kDitLayers; ++b) {
        block_slot[b] = -1;
        for (int p = 0; p < 4; ++p) {
            int sum_r = 0;
            for (const auto &pc : by_bp[b][p]) sum_r += pc.rank;
            if (sum_r > 0) active[b] = true;
            max_proj_rank = std::max(max_proj_rank, sum_r);
        }
        if (active[b]) {
            block_slot[b] = active_blocks++;
            active_mask |= (1ULL << b);
        }
    }

    int rank_tier = ranks_.back();
    for (int R : ranks_) {
        if (R >= max_proj_rank) {
            rank_tier = R;
            break;
        }
    }

    std::array<size_t, 8> sz{};
    size_t blk_off[8]{}, blk_stride = 0;
    compute_block_layout(rank_tier, sz, blk_off, blk_stride);

    auto set = std::make_unique<Qi21LoraSet>();
    set->key = key;
    set->rank = rank_tier;
    set->block_ab.resize(kDitLayers);
    set->block_active.assign(active.begin(), active.end());
    set->bytes = size_t(active_blocks) * blk_stride;

    const auto &z = zero_.at(rank_tier);
    double tp_pack1 = tp_pack0;
    double t_cmm_alloc = 0.0, t_upload = 0.0, t_cache_write = 0.0;
    std::atomic<uint64_t> svd_ns{0}, nonsvd_ns{0};
    std::atomic<int> svd_cnt{0};

    if (active_blocks > 0) {
        // Uninitialized flat staging buffer: workers write packed BF16 directly into final CMM offsets.
        std::unique_ptr<uint8_t[]> staging(new uint8_t[set->bytes]);

        parallel_for(kDitLayers, [&](size_t b0, size_t b1) {
            for (size_t b = b0; b < b1; ++b) {
                if (!active[b]) continue;
                const size_t base = size_t(block_slot[b]) * blk_stride;
                for (int p = 0; p < 4; ++p) {
                    int tr = 0;
                    for (const auto &pc : by_bp[b][p]) tr += pc.rank;
                    double t0 = prof ? now_s() : 0.0;
                    auto *a_dst = reinterpret_cast<uint16_t *>(staging.get() + base + blk_off[p * 2 + 0]);
                    auto *b_dst = reinterpret_cast<uint16_t *>(staging.get() + base + blk_off[p * 2 + 1]);
                    pack_projection_into(p, rank_tier, by_bp[b][p], a_dst, b_dst);
                    if (prof) {
                        uint64_t ns = uint64_t((now_s() - t0) * 1e9);
                        if (tr > rank_tier) { svd_ns += ns; svd_cnt += 1; } else { nonsvd_ns += ns; }
                    }
                }
                // Zero any inter-tensor alignment gaps (up to 255 B each).
                for (int i = 0; i < 8; ++i) {
                    const size_t gap_start = blk_off[i] + sz[i];
                    const size_t gap_end = (i + 1 < 8) ? blk_off[i + 1] : blk_stride;
                    if (gap_end > gap_start) {
                        std::memset(staging.get() + base + gap_start, 0, gap_end - gap_start);
                    }
                }
            }
        });
        tp_pack1 = now_s();

        const double ta0 = now_s();
        set->storage = DeviceBuffer(set->bytes, "qi21-lora-r" + std::to_string(rank_tier));
        t_cmm_alloc = now_s() - ta0;

        for (int b = 0; b < kDitLayers; ++b) {
            if (!active[b]) {
                set->block_ab[b] = z.ab;
                continue;
            }
            const size_t base = size_t(block_slot[b]) * blk_stride;
            for (int i = 0; i < 8; ++i) {
                set->block_ab[b][i] = set->storage.buf().view(base + blk_off[i], sz[i]);
            }
        }

        const double tu0 = now_s();
        set->storage.buf().upload(staging.get(), set->bytes);
        t_upload = now_s() - tu0;

        // Best-effort atomic disk cache write when free disk space is sufficient.
        if (!cache_path.empty() && ensure_dir_exists(cdir)) {
            struct statvfs vfs {};
            const uint64_t free_bytes = (::statvfs(cdir.c_str(), &vfs) == 0)
                                            ? uint64_t(vfs.f_bavail) * uint64_t(vfs.f_frsize)
                                            : 0;
            const uint64_t min_free = uint64_t(set->bytes) * 2ULL + (512ULL << 20);
            if (free_bytes >= min_free) {
                const double tw0 = now_s();
                const std::string tmp_path = cache_path + ".tmp." + std::to_string(::getpid());
                int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
                if (fd >= 0) {
                    CacheHeader hdr{};
                    std::memcpy(hdr.magic, kCacheMagic, 8);
                    hdr.version = kCacheVersion;
                    hdr.rank_tier = uint32_t(rank_tier);
                    hdr.active_mask = active_mask;
                    hdr.blk_stride = blk_stride;
                    for (int i = 0; i < 8; ++i) {
                        hdr.blk_off[i] = blk_off[i];
                        hdr.sz[i] = sz[i];
                    }
                    hdr.payload_bytes = set->bytes;
                    hdr.fp_len = uint32_t(fp.size());
                    const size_t payload_off = (sizeof(hdr) + hdr.fp_len + 255) / 256 * 256;
                    std::vector<uint8_t> pad(payload_off - sizeof(hdr) - hdr.fp_len, 0);
                    bool ok = write_all(fd, &hdr, sizeof(hdr)) &&
                              write_all(fd, fp.data(), fp.size()) &&
                              (pad.empty() || write_all(fd, pad.data(), pad.size())) &&
                              write_all(fd, staging.get(), set->bytes);
                    ::close(fd);
                    if (ok && ::rename(tmp_path.c_str(), cache_path.c_str()) == 0) {
                        t_cache_write = now_s() - tw0;
                    } else {
                        ::unlink(tmp_path.c_str());
                    }
                }
            }
        }
    } else {
        for (int b = 0; b < kDitLayers; ++b) set->block_ab[b] = z.ab;
    }

    if (prof) {
        std::fprintf(stderr,
                     "[prof][lora] cache_hit=0 total=%.3fs open=%.3fs to_f32=%.3fs pack_wall=%.3fs "
                     "(svd_cnt=%d svd_cpu=%.2fs nonsvd_cpu=%.2fs) cmm_alloc=%.3fs upload=%.3fs cache_write=%.3fs bytes=%.1fMiB\n",
                     now_s() - tp0, t_open, t_f32, tp_pack1 - tp_pack0, svd_cnt.load(), svd_ns.load() * 1e-9,
                     nonsvd_ns.load() * 1e-9, t_cmm_alloc, t_upload, t_cache_write, set->bytes / 1048576.0);
    }
    return set;
}

}  // namespace qi21
}  // namespace axd
