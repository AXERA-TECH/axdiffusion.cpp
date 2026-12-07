#include "qi21_host.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#if defined(__ARM_NEON) || defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <limits>

#include "common.hpp"

namespace axd {
namespace qi21 {

namespace {

inline float bf16_round_f32(float x) { return bf16_to_f32(f32_to_bf16(x)); }

inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

inline float gelu_tanh_f32(float x) {
    constexpr float kC = 0.7978845608028654f;  // sqrt(2 / pi)
    return 0.5f * x * (1.0f + std::tanh(kC * (x + 0.044715f * x * x * x)));
}

// Fast BF16 matrix-matrix multiply: Y[M, N] = X_f32[M, K] @ W_bf16[N, K]^T (FP32 accumulate, optional BF16 round).
void matmul_f32_bf16t(const float *X, int M, int K, const uint16_t *W_bf16, int N, float *Y, bool round_out) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    auto unpack_bf16_row = [](const uint16_t *src, float *dst, int len) {
        int k = 0;
#if defined(__ARM_NEON) || defined(__aarch64__)
        for (; k + 8 <= len; k += 8) {
            uint16x8_t v = vld1q_u16(src + k);
            float32x4_t lo = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(v)), 16));
            float32x4_t hi = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_high_u16(v), 16));
            vst1q_f32(dst + k, lo);
            vst1q_f32(dst + k + 4, hi);
        }
#endif
        for (; k < len; ++k) dst[k] = bf16_to_f32(src[k]);
    };
    if (M >= 64) {
        constexpr int kBlockN = 64;
        const int n_blocks = (N + kBlockN - 1) / kBlockN;
        parallel_for(size_t(n_blocks), [&](size_t b0, size_t b1) {
            std::vector<float> wbuf(size_t(kBlockN) * K);
            for (size_t blk = b0; blk < b1; ++blk) {
                const int n0 = int(blk) * kBlockN;
                const int bn = std::min(kBlockN, N - n0);
                for (int j = 0; j < bn; ++j) {
                    unpack_bf16_row(W_bf16 + size_t(n0 + j) * K, wbuf.data() + size_t(j) * K, K);
                }
                for (int m = 0; m < M; ++m) {
                    const float *xr = X + size_t(m) * K;
                    float *yr = Y + size_t(m) * N + n0;
                    for (int j = 0; j < bn; ++j) {
                        const float *wd = wbuf.data() + size_t(j) * K;
                        float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
                        for (int k = 0; k < K; ++k) acc += xr[k] * wd[k];
                        yr[j] = round_out ? bf16_round_f32(acc) : acc;
                    }
                }
            }
        });
    } else {
        parallel_for(size_t(N), [&](size_t n0, size_t n1) {
            std::vector<float> wrow(K);
            for (size_t j = n0; j < n1; ++j) {
                unpack_bf16_row(W_bf16 + j * K, wrow.data(), K);
                for (int m = 0; m < M; ++m) {
                    const float *xr = X + size_t(m) * K;
                    float acc = 0.0f;
#pragma omp simd reduction(+ : acc)
                    for (int k = 0; k < K; ++k) acc += xr[k] * wrow[k];
                    Y[size_t(m) * N + j] = round_out ? bf16_round_f32(acc) : acc;
                }
            }
        });
    }
}

// Pillow BICUBIC filter (Catmull-Rom a = -0.5, matching libImaging/Resample.c).
double bicubic_filter(double x) {
    constexpr double a = -0.5;
    if (x < 0.0) x = -x;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
    if (x < 2.0) return (((x - 5.0) * x + 8.0) * x - 4.0) * a;
    return 0.0;
}

constexpr int kPrecisionBits = 32 - 8 - 2;

struct ResampleCoeffs {
    int ksize = 0;
    std::vector<int> bounds;  // [out][xmin, count]
    std::vector<int32_t> k;   // [out][ksize]
};

ResampleCoeffs precompute_bicubic(int in_size, int out_size) {
    ResampleCoeffs c;
    double scale = double(in_size) / double(out_size);
    double filterscale = std::max(scale, 1.0);
    double support = 2.0 * filterscale;
    c.ksize = int(std::ceil(support)) * 2 + 1;
    c.bounds.resize(size_t(out_size) * 2);
    c.k.assign(size_t(out_size) * c.ksize, 0);
    std::vector<double> kk(c.ksize);
    for (int xx = 0; xx < out_size; ++xx) {
        double center = (xx + 0.5) * scale;
        double ww = 0.0;
        double ss = 1.0 / filterscale;
        int xmin = int(center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = int(center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        std::fill(kk.begin(), kk.end(), 0.0);
        for (int x = 0; x < xmax; ++x) {
            double w = bicubic_filter((x + xmin - center + 0.5) * ss);
            kk[x] = w;
            ww += w;
        }
        for (int x = 0; x < xmax; ++x) {
            if (ww != 0.0) kk[x] /= ww;
        }
        for (int x = 0; x < c.ksize; ++x) {
            double v = kk[x];
            c.k[size_t(xx) * c.ksize + x] =
                v < 0.0 ? int32_t(-0.5 + v * double(1 << kPrecisionBits))
                        : int32_t(0.5 + v * double(1 << kPrecisionBits));
        }
        c.bounds[xx * 2] = xmin;
        c.bounds[xx * 2 + 1] = xmax;
    }
    return c;
}

inline uint8_t clip_u8(int64_t in) {
    if (in >= (int64_t(1) << kPrecisionBits << 8)) return 255;
    if (in <= 0) return 0;
    return uint8_t(in >> kPrecisionBits);
}

// Cholesky & upper-triangular solver for truncated SVD (mirrors src/components/lora/lora.cpp).
std::vector<double> cholesky_upper(std::vector<double> G, int n) {
    double tr = 0.0;
    for (int i = 0; i < n; ++i) tr += G[size_t(i) * n + i];
    for (int i = 0; i < n; ++i) G[size_t(i) * n + i] += 1e-12 * (tr > 0.0 ? tr / n : 1.0);
    std::vector<double> R(size_t(n) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        double d = G[size_t(j) * n + j];
        for (int k = 0; k < j; ++k) d -= R[size_t(k) * n + j] * R[size_t(k) * n + j];
        double rjj = std::sqrt(std::max(d, 1e-300));
        R[size_t(j) * n + j] = rjj;
        for (int i = j + 1; i < n; ++i) {
            double v = G[size_t(j) * n + i];
            for (int k = 0; k < j; ++k) v -= R[size_t(k) * n + j] * R[size_t(k) * n + i];
            R[size_t(j) * n + i] = v / rjj;
        }
    }
    return R;
}

void solve_upper(const std::vector<double> &R, int n, std::vector<double> &Y, int m) {
    for (int i = n - 1; i >= 0; --i) {
        double *yi = &Y[size_t(i) * m];
        for (int k = i + 1; k < n; ++k) {
            const double rik = R[size_t(i) * n + k];
            if (rik == 0.0) continue;
            const double *yk = &Y[size_t(k) * m];
#pragma omp simd
            for (int c = 0; c < m; ++c) yi[c] -= rik * yk[c];
        }
        const double inv_rii = 1.0 / R[size_t(i) * n + i];
#pragma omp simd
        for (int c = 0; c < m; ++c) yi[c] *= inv_rii;
    }
}

}  // namespace

std::array<int, 2> calculate_dimensions(int64_t target_area, double ratio) {
    if (target_area <= 0 || ratio <= 0.0) fail("calculate_dimensions: invalid target_area or ratio");
    double w = std::sqrt(double(target_area) * ratio);
    double h = w / ratio;
    int wi = std::max(kSizeMultiple, int(std::nearbyint(w / double(kSizeMultiple))) * kSizeMultiple);
    int hi = std::max(kSizeMultiple, int(std::nearbyint(h / double(kSizeMultiple))) * kSizeMultiple);
    return {wi, hi};
}

std::array<int, 2> align_output_size(int width, int height) {
    int w = (width / kSizeMultiple) * kSizeMultiple;
    int h = (height / kSizeMultiple) * kSizeMultiple;
    if (w < kMinDim || h < kMinDim) {
        fail("output size " + std::to_string(width) + "x" + std::to_string(height) +
             " is below minimum " + std::to_string(kMinDim) + "x" + std::to_string(kMinDim));
    }
    return {w, h};
}

Image crop_to_multiple(const Image &in, int multiple) {
    if (in.width <= 0 || in.height <= 0 || in.rgb.size() != size_t(in.width) * in.height * 3) {
        fail("crop_to_multiple: invalid image dimensions or buffer size");
    }
    int cw = (in.width / multiple) * multiple;
    int ch = (in.height / multiple) * multiple;
    if (cw <= 0 || ch <= 0) {
        fail("crop_to_multiple: image too small (" + std::to_string(in.width) + "x" + std::to_string(in.height) + ")");
    }
    if (cw == in.width && ch == in.height) return in;
    Image out;
    out.width = cw;
    out.height = ch;
    out.rgb.resize(size_t(cw) * ch * 3);
    for (int y = 0; y < ch; ++y) {
        std::memcpy(out.rgb.data() + size_t(y) * cw * 3, in.rgb.data() + size_t(y) * in.width * 3, size_t(cw) * 3);
    }
    return out;
}

Image resize_bicubic(const Image &in, int out_w, int out_h) {
    if (in.width <= 0 || in.height <= 0 || in.rgb.size() != size_t(in.width) * in.height * 3) {
        fail("resize_bicubic: invalid input image");
    }
    if (out_w <= 0 || out_h <= 0) fail("resize_bicubic: invalid target size");
    if (in.width == out_w && in.height == out_h) return in;

    Image cur = in;
    if (out_w != in.width) {
        ResampleCoeffs c = precompute_bicubic(in.width, out_w);
        Image tmp;
        tmp.width = out_w;
        tmp.height = in.height;
        tmp.rgb.resize(size_t(out_w) * in.height * 3);
        for (int y = 0; y < in.height; ++y) {
            for (int xx = 0; xx < out_w; ++xx) {
                int xmin = c.bounds[xx * 2];
                int n = c.bounds[xx * 2 + 1];
                const int32_t *k = &c.k[size_t(xx) * c.ksize];
                for (int ch = 0; ch < 3; ++ch) {
                    int64_t ss = int64_t(1) << (kPrecisionBits - 1);
                    for (int x = 0; x < n; ++x) {
                        ss += int64_t(in.rgb[(size_t(y) * in.width + x + xmin) * 3 + ch]) * k[x];
                    }
                    tmp.rgb[(size_t(y) * out_w + xx) * 3 + ch] = clip_u8(ss);
                }
            }
        }
        cur = std::move(tmp);
    }
    if (out_h != cur.height) {
        ResampleCoeffs c = precompute_bicubic(cur.height, out_h);
        Image tmp;
        tmp.width = cur.width;
        tmp.height = out_h;
        tmp.rgb.resize(size_t(cur.width) * out_h * 3);
        for (int yy = 0; yy < out_h; ++yy) {
            int ymin = c.bounds[yy * 2];
            int n = c.bounds[yy * 2 + 1];
            const int32_t *k = &c.k[size_t(yy) * c.ksize];
            for (int x = 0; x < cur.width; ++x) {
                for (int ch = 0; ch < 3; ++ch) {
                    int64_t ss = int64_t(1) << (kPrecisionBits - 1);
                    for (int y = 0; y < n; ++y) {
                        ss += int64_t(cur.rgb[(size_t(y + ymin) * cur.width + x) * 3 + ch]) * k[y];
                    }
                    tmp.rgb[(size_t(yy) * cur.width + x) * 3 + ch] = clip_u8(ss);
                }
            }
        }
        cur = std::move(tmp);
    }
    return cur;
}

Image prepare_ref_image(const Image &in, int64_t target_area) {
    if (in.width <= 0 || in.height <= 0 || in.rgb.size() != size_t(in.width) * in.height * 3) {
        fail("prepare_ref_image: invalid reference image");
    }
    auto dims = calculate_dimensions(target_area, double(in.width) / double(in.height));
    int tw = std::max(kMinDim, dims[0]);
    int th = std::max(kMinDim, dims[1]);
    Image resized = resize_bicubic(in, tw, th);
    // Defensive crop check guarantees exact multiple of 32 before downstream packing.
    return crop_to_multiple(resized, kSizeMultiple);
}

std::vector<uint16_t> vit_pixel_values_bf16(const Image &img, std::array<int, 3> &grid) {
    if (img.width <= 0 || img.height <= 0 || img.width % kSizeMultiple != 0 || img.height % kSizeMultiple != 0 ||
        img.rgb.size() != size_t(img.width) * img.height * 3) {
        fail("vit_pixel_values_bf16: image must be valid RGB with dimensions multiple of 32 (got " +
             std::to_string(img.width) + "x" + std::to_string(img.height) + ", bytes=" +
             std::to_string(img.rgb.size()) + ")");
    }
    const int gh = img.height / kVitPatch;
    const int gw = img.width / kVitPatch;
    const int m = kVitMerge;
    const int P = kVitPatch;
    const int feat = kVitPatchWidth;
    grid = {1, gh, gw};

    std::vector<uint16_t> out(size_t(gh) * gw * feat);
    size_t row = 0;
    for (int bh = 0; bh < gh / m; ++bh) {
        for (int bw = 0; bw < gw / m; ++bw) {
            for (int mh = 0; mh < m; ++mh) {
                for (int mw = 0; mw < m; ++mw, ++row) {
                    uint16_t *o = out.data() + row * feat;
                    for (int c = 0; c < 3; ++c) {
                        for (int t = 0; t < kVitTemporal; ++t) {
                            for (int py = 0; py < P; ++py) {
                                int y = (bh * m + mh) * P + py;
                                for (int px = 0; px < P; ++px) {
                                    int x = (bw * m + mw) * P + px;
                                    float v = float(img.rgb[(size_t(y) * img.width + x) * 3 + c]) / 255.0f;
                                    o[((c * kVitTemporal + t) * P + py) * P + px] = f32_to_bf16((v - 0.5f) / 0.5f);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    return out;
}

VitHostInputs vit_pos_and_rope(const uint16_t *pos_embed_bf16, int num_pos, int gh, int gw) {
    if (gh <= 0 || gw <= 0 || gh % kVitMerge != 0 || gw % kVitMerge != 0) {
        fail("vit_pos_and_rope: gh/gw must be positive even integers");
    }
    const int n = gh * gw;
    const int side = int(std::llround(std::sqrt(double(num_pos))));
    if (side * side != num_pos) fail("vit_pos_and_rope: pos_embed num_pos must be a perfect square");

    std::vector<int> py(n), px(n);
    int idx = 0;
    for (int y = 0; y < gh; y += 2) {
        for (int x = 0; x < gw; x += 2) {
            for (int d = 0; d < 4; ++d) {
                py[idx] = y + d / 2;
                px[idx] = x + d % 2;
                ++idx;
            }
        }
    }

    VitHostInputs out;
    out.pos.resize(size_t(n) * kVitHidden);
    out.cos_t.resize(size_t(n) * (kVitHeadDim / 2));
    out.sin_t.resize(size_t(n) * (kVitHeadDim / 2));

    const float scale_y = float(side - 1) / float(std::max(gh - 1, 1));
    const float scale_x = float(side - 1) / float(std::max(gw - 1, 1));
    for (int i = 0; i < n; ++i) {
        float sy = float(py[i]) * scale_y;
        float sx = float(px[i]) * scale_x;
        int y0 = int(sy);
        int x0 = int(sx);
        int y1 = std::min(y0 + 1, side - 1);
        int x1 = std::min(x0 + 1, side - 1);
        float fy = sy - float(y0);
        float fx = sx - float(x0);
        const uint16_t *pa = pos_embed_bf16 + (size_t(y0) * side + x0) * kVitHidden;
        const uint16_t *pb = pos_embed_bf16 + (size_t(y0) * side + x1) * kVitHidden;
        const uint16_t *pc = pos_embed_bf16 + (size_t(y1) * side + x0) * kVitHidden;
        const uint16_t *pe = pos_embed_bf16 + (size_t(y1) * side + x1) * kVitHidden;
        uint16_t *dst = out.pos.data() + size_t(i) * kVitHidden;
        float w00 = (1.0f - fy) * (1.0f - fx);
        float w01 = (1.0f - fy) * fx;
        float w10 = fy * (1.0f - fx);
        float w11 = fy * fx;
        for (int h = 0; h < kVitHidden; ++h) {
            float v = w00 * bf16_to_f32(pa[h]) + w01 * bf16_to_f32(pb[h]) + w10 * bf16_to_f32(pc[h]) +
                      w11 * bf16_to_f32(pe[h]);
            dst[h] = f32_to_bf16(v);
        }
    }

    constexpr int kQuarter = kVitHeadDim / 4;  // 18
    constexpr int kHalf = kVitHeadDim / 2;     // 36
    float inv[kQuarter];
    for (int q = 0; q < kQuarter; ++q) {
        inv[q] = std::pow(10000.0f, -4.0f * float(q) / float(kVitHeadDim));
    }
    for (int i = 0; i < n; ++i) {
        uint16_t *cd = out.cos_t.data() + size_t(i) * kHalf;
        uint16_t *sd = out.sin_t.data() + size_t(i) * kHalf;
        for (int q = 0; q < kQuarter; ++q) {
            float ay = float(py[i]) * inv[q];
            float ax = float(px[i]) * inv[q];
            cd[q] = f32_to_bf16(std::cos(ay));
            sd[q] = f32_to_bf16(std::sin(ay));
            cd[kQuarter + q] = f32_to_bf16(std::cos(ax));
            sd[kQuarter + q] = f32_to_bf16(std::sin(ax));
        }
    }
    return out;
}

VitKMask vit_build_kmask(int n_tier, int real_rows) {
    if (n_tier <= 0 || n_tier % kVitBlockBC != 0 || real_rows <= 0 || real_rows > n_tier) {
        fail("vit_build_kmask: invalid n_tier=" + std::to_string(n_tier) + " real_rows=" + std::to_string(real_rows));
    }
    int nblk_total = n_tier / kVitBlockBC;
    int nblk_active = (real_rows + kVitBlockBC - 1) / kVitBlockBC;
    VitKMask out;
    out.nblk_active = int32_t(nblk_active);
    out.kmask.assign(size_t(nblk_total) * kVitBlockQB * kVitBlockBC, 0);
    const uint16_t neg_inf_bf16 = f32_to_bf16(-3.0e38f);
    int rem = real_rows % kVitBlockBC;
    if (rem != 0) {
        size_t base = size_t(nblk_active - 1) * kVitBlockQB * kVitBlockBC;
        for (int q = 0; q < kVitBlockQB; ++q) {
            for (int c = rem; c < kVitBlockBC; ++c) {
                out.kmask[base + size_t(q) * kVitBlockBC + c] = neg_inf_bf16;
            }
        }
    }
    if (nblk_active < nblk_total) {
        size_t start = size_t(nblk_active) * kVitBlockQB * kVitBlockBC;
        std::fill(out.kmask.begin() + long(start), out.kmask.end(), neg_inf_bf16);
    }
    return out;
}

PromptTokens build_prompt_tokens(const Tokenizer &tok, const std::string &prompt,
                                 const std::vector<std::array<int, 3>> &vit_grids) {
    // Exact Qwen-Image-2.1 system + user header:
    // "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n<|im_start|>user\n"
    static const int32_t kPrefix[] = {
        151644, 8948, 198, 1092, 30782, 408, 323, 23643, 279, 3897, 9934, 13, 151645, 198,  // 14 dropped
        151644, 872,  198,                                                                   // 3 kept
    };
    // "<|im_end|>\n<|im_start|>assistant\n"
    static const int32_t kSuffix[] = {151645, 198, 151644, 77091, 198};

    PromptTokens out;
    out.drop_idx = kDropIdx;
    auto push_text = [&](int32_t id) {
        out.ids.push_back(id);
        out.mm_types.push_back(0);
    };

    for (int32_t id : kPrefix) push_text(id);

    for (size_t i = 0; i < vit_grids.size(); ++i) {
        std::string tag = (i == 0 ? "<image1>" : (" <image" + std::to_string(i + 1) + ">"));
        for (int32_t id : tok.encode(tag)) push_text(id);
        push_text(kVisionStartId);
        int nv = vit_grids[i][0] * (vit_grids[i][1] / kVitMerge) * (vit_grids[i][2] / kVitMerge);
        for (int k = 0; k < nv; ++k) {
            out.ids.push_back(kImagePadId);
            out.mm_types.push_back(1);
        }
        push_text(kVisionEndId);
    }

    std::string effective_prompt = prompt.empty() ? std::string(" ") : prompt;
    for (int32_t id : tok.encode(effective_prompt)) push_text(id);
    for (int32_t id : kSuffix) push_text(id);

    if (int(out.ids.size()) <= kDropIdx) fail("build_prompt_tokens: sequence shorter than drop_idx");
    size_t kept = out.ids.size() - size_t(kDropIdx);
    out.image_pad_mask_kept.resize(kept, 0);
    for (size_t i = 0; i < kept; ++i) {
        out.image_pad_mask_kept[i] = (out.ids[size_t(kDropIdx) + i] == kImagePadId) ? 1 : 0;
    }
    return out;
}

std::vector<std::array<int32_t, 3>> mrope_positions(const std::vector<uint8_t> &mm_types,
                                                    const std::vector<std::array<int, 3>> &vit_grids) {
    const size_t n = mm_types.size();
    std::vector<std::array<int32_t, 3>> pos(n);
    size_t gi = 0;
    int32_t current = 0;
    for (size_t i = 0; i < n;) {
        uint8_t typ = mm_types[i];
        size_t j = i + 1;
        while (j < n && mm_types[j] == typ) ++j;
        if (typ == 0) {
            for (size_t k = i; k < j; ++k) {
                int32_t v = current + int32_t(k - i);
                pos[k] = {v, v, v};
            }
            current += int32_t(j - i);
        } else {
            if (gi >= vit_grids.size()) fail("mrope_positions: more image runs than vit_grids");
            int t = vit_grids[gi][0];
            int gh = vit_grids[gi][1] / kVitMerge;
            int gw = vit_grids[gi][2] / kVitMerge;
            ++gi;
            if (j - i != size_t(t) * gh * gw) fail("mrope_positions: image run length mismatch");
            for (int r = 0; r < t; ++r) {
                for (int y = 0; y < gh; ++y) {
                    for (int x = 0; x < gw; ++x) {
                        pos[i + size_t(r) * gh * gw + size_t(y) * gw + x] = {current + r, current + y, current + x};
                    }
                }
            }
            current += std::max(gh, gw) * t;
        }
        i = j;
    }
    return pos;
}

void compute_mrope_cos_sin(const std::vector<std::array<int32_t, 3>> &pos3d,
                           std::vector<float> &cos_out, std::vector<float> &sin_out) {
    constexpr double kTheta = 5000000.0;
    constexpr int kHeadDim = 128;
    constexpr int kHalf = kTextHalfHeadDim;
    double inv_freq[kHalf];
    int axis_idx[kHalf];
    for (int j = 0; j < kHalf; ++j) {
        inv_freq[j] = 1.0 / std::pow(kTheta, double(2 * j) / double(kHeadDim));
        if (j < 60 && (j % 3 == 1)) axis_idx[j] = 1;
        else if (j < 60 && (j % 3 == 2)) axis_idx[j] = 2;
        else axis_idx[j] = 0;
    }
    const size_t L = pos3d.size();
    cos_out.resize(L * kHalf);
    sin_out.resize(L * kHalf);
    for (size_t i = 0; i < L; ++i) {
        for (int j = 0; j < kHalf; ++j) {
            double ang = double(pos3d[i][axis_idx[j]]) * inv_freq[j];
            cos_out[i * kHalf + j] = float(std::cos(ang));
            sin_out[i * kHalf + j] = float(std::sin(ang));
        }
    }
}

std::vector<float> compute_sigmas(int steps, int target_tokens) {
    if (steps <= 0) fail("compute_sigmas: steps must be positive");
    const double m = (0.9 - 0.5) / (8192.0 - 256.0);
    const double b = 0.5 - m * 256.0;
    const double mu = double(target_tokens) * m + b;
    const double exp_mu = std::exp(mu);

    std::vector<double> shifted(steps);
    for (int i = 0; i < steps; ++i) {
        double s = (steps == 1) ? 1.0 : (1.0 + (1.0 / double(steps) - 1.0) * double(i) / double(steps - 1));
        shifted[i] = exp_mu / (exp_mu + (1.0 / s - 1.0));
    }
    const double one_minus_last = 1.0 - shifted.back();
    const double scale = one_minus_last / (1.0 - 0.02);

    std::vector<float> sigmas(size_t(steps) + 1);
    for (int i = 0; i < steps; ++i) {
        double one_minus_z = 1.0 - shifted[i];
        sigmas[i] = float(1.0 - one_minus_z / scale);
    }
    sigmas[steps] = 0.0f;
    return sigmas;
}

DitSeqMeta compute_dit_rope_and_meta(const std::vector<std::array<int, 3>> &img_shapes,
                                     const std::vector<uint8_t> &image_pad_mask_kept) {
    if (img_shapes.empty()) fail("compute_dit_rope_and_meta: img_shapes must not be empty");
    const auto &tgt = img_shapes.back();
    const int target_tokens = tgt[0] * tgt[1] * tgt[2];
    if (target_tokens <= 0 || target_tokens % 4 != 0) {
        fail("compute_dit_rope_and_meta: target_tokens must be positive multiple of 4");
    }

    std::vector<uint8_t> full_img_mask = image_pad_mask_kept;
    full_img_mask.insert(full_img_mask.end(), size_t(target_tokens / 4), 1);

    DitSeqMeta meta;
    meta.repeats.resize(full_img_mask.size());
    int total_len = 0;
    for (size_t i = 0; i < full_img_mask.size(); ++i) {
        meta.repeats[i] = full_img_mask[i] ? 4 : 1;
        total_len += meta.repeats[i];
    }

    meta.expanded_pad_mask.resize(total_len);
    int cur = 0;
    for (size_t i = 0; i < full_img_mask.size(); ++i) {
        for (int r = 0; r < meta.repeats[i]; ++r) {
            meta.expanded_pad_mask[cur++] = full_img_mask[i];
        }
    }

    std::vector<int> image_positions;
    image_positions.reserve(total_len);
    for (int i = 0; i < total_len; ++i) {
        if (meta.expanded_pad_mask[i]) image_positions.push_back(i);
    }

    int sum_blocks = 0;
    std::vector<int> block_lengths;
    block_lengths.reserve(img_shapes.size());
    for (const auto &s : img_shapes) {
        int bl = s[0] * s[1] * s[2];
        block_lengths.push_back(bl);
        sum_blocks += bl;
    }
    if (sum_blocks != int(image_positions.size())) {
        fail("compute_dit_rope_and_meta: sum(img_shapes)=" + std::to_string(sum_blocks) +
             " != expanded image positions=" + std::to_string(image_positions.size()));
    }

    std::vector<int32_t> image_ids(total_len, -1);
    int off = 0;
    for (size_t bi = 0; bi < block_lengths.size(); ++bi) {
        for (int k = 0; k < block_lengths[bi]; ++k) {
            image_ids[image_positions[off + k]] = int32_t(bi);
        }
        off += block_lengths[bi];
    }

    meta.used_len = total_len;
    meta.target_len = target_tokens;
    meta.prefix_len = total_len - target_tokens;

    meta.row_kv_end.resize(total_len);
    for (int i = 0; i < total_len; ++i) meta.row_kv_end[i] = i + 1;
    for (size_t bi = 0; bi < block_lengths.size(); ++bi) {
        int last_pos = -1;
        for (int i = 0; i < total_len; ++i) {
            if (image_ids[i] == int32_t(bi)) last_pos = i;
        }
        for (int i = 0; i < total_len; ++i) {
            if (image_ids[i] == int32_t(bi)) meta.row_kv_end[i] = last_pos + 1;
        }
    }

    // 3D RoPE: theta=10000, axes_dim=[16, 56, 56] -> half dims [8, 28, 28] (sum 64)
    constexpr double kTheta = 10000.0;
    constexpr int kAxesDim[3] = {16, 56, 56};
    constexpr int kAxesHalf[3] = {8, 28, 28};

    double inv_freq[3][28];
    for (int a = 0; a < 3; ++a) {
        for (int j = 0; j < kAxesHalf[a]; ++j) {
            inv_freq[a][j] = 1.0 / std::pow(kTheta, double(2 * j) / double(kAxesDim[a]));
        }
    }

    std::vector<int64_t> frame_index;
    frame_index.reserve(total_len);
    std::vector<int64_t> image_h_index, image_w_index;
    image_h_index.reserve(image_positions.size());
    image_w_index.reserve(image_positions.size());

    int cursor = 0;
    int64_t position = 0;
    for (const auto &s : img_shapes) {
        int h = s[1], w = s[2];
        int block_start = cursor;
        while (block_start < total_len && !meta.expanded_pad_mask[block_start]) ++block_start;
        int text_len = block_start - cursor;
        for (int i = 0; i < text_len; ++i) frame_index.push_back(position + i);
        position += text_len;
        cursor = block_start + h * w;
        for (int i = 0; i < h * w; ++i) frame_index.push_back(position);
        position += std::max(h, w);
        int h0 = -(h - h / 2), h1 = h / 2;
        int w0 = -(w - w / 2), w1 = w / 2;
        for (int hh = h0; hh < h1; ++hh) {
            for (int ww = w0; ww < w1; ++ww) {
                image_h_index.push_back(hh);
                image_w_index.push_back(ww);
            }
        }
    }
    for (int i = cursor; i < total_len; ++i) frame_index.push_back(position + (i - cursor));

    std::vector<int64_t> h_idx = frame_index;
    std::vector<int64_t> w_idx = frame_index;
    size_t ii = 0;
    for (int i = 0; i < total_len; ++i) {
        if (meta.expanded_pad_mask[i]) {
            h_idx[i] = image_h_index[ii];
            w_idx[i] = image_w_index[ii];
            ++ii;
        }
    }

    meta.rope_bf16.resize(size_t(total_len) * 128);
    for (int i = 0; i < total_len; ++i) {
        uint16_t *row = meta.rope_bf16.data() + size_t(i) * 128;
        int64_t coords[3] = {frame_index[i], h_idx[i], w_idx[i]};
        int col = 0;
        for (int a = 0; a < 3; ++a) {
            for (int j = 0; j < kAxesHalf[a]; ++j, ++col) {
                double ang = double(coords[a]) * inv_freq[a][j];
                row[col] = f32_to_bf16(float(std::cos(ang)));
                row[64 + col] = f32_to_bf16(float(std::sin(ang)));
            }
        }
    }
    return meta;
}

std::vector<uint16_t> host_txt_in(const uint16_t *prompt_embeds_bf16, int seq_len, const DitAuxWeightsView &aux) {
    // RMSNorm with (w_norm + 1.0), BF16 round -> Linear(4096->4096) BF16 -> GELU_tanh BF16 -> Linear(4096->4096) BF16
    std::vector<float> w_norm(kDitHidden);
    for (int c = 0; c < kDitHidden; ++c) w_norm[c] = bf16_to_f32(aux.txt_in_norm_w[c]) + 1.0f;

    std::vector<float> h0(size_t(seq_len) * kDitHidden);
    parallel_for(size_t(seq_len), [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const uint16_t *src = prompt_embeds_bf16 + r * kDitHidden;
            float *dst = h0.data() + r * kDitHidden;
            double sum2 = 0.0;
            for (int c = 0; c < kDitHidden; ++c) {
                float v = bf16_to_f32(src[c]);
                dst[c] = v;
                sum2 += double(v) * double(v);
            }
            float rrms = float(1.0 / std::sqrt(sum2 / double(kDitHidden) + 1e-6));
            for (int c = 0; c < kDitHidden; ++c) {
                dst[c] = bf16_round_f32(dst[c] * rrms * w_norm[c]);
            }
        }
    });

    std::vector<float> h1(size_t(seq_len) * kDitHidden);
    matmul_f32_bf16t(h0.data(), seq_len, kDitHidden, aux.txt_in_in_w, kDitHidden, h1.data(), true);

    parallel_for(h1.size(), [&](size_t i0, size_t i1) {
        for (size_t i = i0; i < i1; ++i) h1[i] = bf16_round_f32(gelu_tanh_f32(h1[i]));
    });

    std::vector<float> h2(size_t(seq_len) * kDitHidden);
    matmul_f32_bf16t(h1.data(), seq_len, kDitHidden, aux.txt_in_out_w, kDitHidden, h2.data(), false);

    std::vector<uint16_t> out(size_t(seq_len) * kDitHidden);
    for (size_t i = 0; i < out.size(); ++i) out[i] = f32_to_bf16(h2[i]);
    return out;
}

DitModulations host_time_mod_and_norm_out(const std::vector<float> &timesteps, const DitAuxWeightsView &aux) {
    const int n_steps = int(timesteps.size());
    const int n_rows = n_steps + 1;  // last row = t=0 prefix
    std::vector<float> all_t(n_rows);
    for (int i = 0; i < n_steps; ++i) {
        float t_bf16 = bf16_round_f32(timesteps[i]);
        all_t[i] = bf16_round_f32(t_bf16 / 1000.0f);
    }
    all_t[n_steps] = 0.0f;

    constexpr int kHalf = 128;
    float freqs[kHalf];
    for (int j = 0; j < kHalf; ++j) {
        freqs[j] = std::exp(-std::log(10000.0f) * float(j) / float(kHalf));
    }

    std::vector<float> t_proj(size_t(n_rows) * 256);
    for (int i = 0; i < n_rows; ++i) {
        float ts = 1000.0f * all_t[i];
        for (int j = 0; j < kHalf; ++j) {
            float a = ts * freqs[j];
            t_proj[size_t(i) * 256 + j] = bf16_round_f32(std::cos(a));
            t_proj[size_t(i) * 256 + kHalf + j] = bf16_round_f32(std::sin(a));
        }
    }

    std::vector<float> h1(size_t(n_rows) * kDitHidden);
    matmul_f32_bf16t(t_proj.data(), n_rows, 256, aux.time_lin1_w, kDitHidden, h1.data(), true);
    for (auto &v : h1) v = bf16_round_f32(silu_f32(v));

    std::vector<float> temb(size_t(n_rows) * kDitHidden);
    matmul_f32_bf16t(h1.data(), n_rows, kDitHidden, aux.time_lin2_w, kDitHidden, temb.data(), true);
    for (auto &v : temb) v = bf16_round_f32(silu_f32(v));

    std::vector<float> mod(size_t(n_rows) * 16384);
    matmul_f32_bf16t(temb.data(), n_rows, kDitHidden, aux.mod_w, 16384, mod.data(), true);

    std::vector<float> nout(size_t(n_rows) * kDitHidden);
    matmul_f32_bf16t(temb.data(), n_rows, kDitHidden, aux.norm_out_w, kDitHidden, nout.data(), true);

    DitModulations out;
    out.num_rows = n_rows;
    out.scale1_p1.resize(size_t(n_rows) * kDitHidden);
    out.tanh_gate1.resize(size_t(n_rows) * kDitHidden);
    out.scale2_p1.resize(size_t(n_rows) * kDitHidden);
    out.tanh_gate2.resize(size_t(n_rows) * kDitHidden);
    out.scale_out_p1.resize(size_t(n_rows) * kDitHidden);

    for (int i = 0; i < n_rows; ++i) {
        const float *m = mod.data() + size_t(i) * 16384;
        const float *no = nout.data() + size_t(i) * kDitHidden;
        size_t off = size_t(i) * kDitHidden;
        for (int c = 0; c < kDitHidden; ++c) {
            out.scale1_p1[off + c] = f32_to_bf16(1.0f + m[c]);
            out.tanh_gate1[off + c] = f32_to_bf16(std::tanh(m[kDitHidden + c]));
            out.scale2_p1[off + c] = f32_to_bf16(1.0f + m[2 * kDitHidden + c]);
            out.tanh_gate2[off + c] = f32_to_bf16(std::tanh(m[3 * kDitHidden + c]));
            out.scale_out_p1[off + c] = f32_to_bf16(1.0f + no[c]);
        }
    }
    return out;
}

std::vector<uint16_t> host_img_in(const uint16_t *lat_bf16, int n_tokens, const DitAuxWeightsView &aux) {
    std::vector<float> x(size_t(n_tokens) * kLatentChannels);
    for (size_t i = 0; i < x.size(); ++i) x[i] = bf16_to_f32(lat_bf16[i]);
    std::vector<float> y(size_t(n_tokens) * kDitHidden);
    matmul_f32_bf16t(x.data(), n_tokens, kLatentChannels, aux.img_in_w, kDitHidden, y.data(), false);
    std::vector<uint16_t> out(y.size());
    for (size_t i = 0; i < y.size(); ++i) out[i] = f32_to_bf16(y[i]);
    return out;
}

std::vector<uint16_t> host_norm_proj_out(const uint16_t *h_bf16, int n_tokens, const uint16_t *scale_out_p1_bf16,
                                         const DitAuxWeightsView &aux) {
    std::vector<float> scale(kDitHidden);
    for (int c = 0; c < kDitHidden; ++c) scale[c] = bf16_to_f32(scale_out_p1_bf16[c]);

    std::vector<float> mod(size_t(n_tokens) * kDitHidden);
    parallel_for(size_t(n_tokens), [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r) {
            const uint16_t *src = h_bf16 + r * kDitHidden;
            float *dst = mod.data() + r * kDitHidden;
            double sum = 0.0;
            for (int c = 0; c < kDitHidden; ++c) {
                float v = bf16_to_f32(src[c]);
                dst[c] = v;
                sum += double(v);
            }
            float mean = float(sum / double(kDitHidden));
            double var = 0.0;
            for (int c = 0; c < kDitHidden; ++c) {
                double d = double(dst[c]) - double(mean);
                var += d * d;
            }
            float inv_std = float(1.0 / std::sqrt(var / double(kDitHidden) + 1e-6));
            for (int c = 0; c < kDitHidden; ++c) {
                float normed = bf16_round_f32((dst[c] - mean) * inv_std);
                dst[c] = bf16_round_f32(normed * scale[c]);
            }
        }
    });

    std::vector<float> y(size_t(n_tokens) * kLatentChannels);
    matmul_f32_bf16t(mod.data(), n_tokens, kDitHidden, aux.proj_out_w, kLatentChannels, y.data(), false);
    std::vector<uint16_t> out(y.size());
    for (size_t i = 0; i < y.size(); ++i) out[i] = f32_to_bf16(y[i]);
    return out;
}

std::vector<uint16_t> pack_latents_nchw_to_bf16(const std::vector<float> &nchw, int lat_h, int lat_w) {
    if (lat_h <= 0 || lat_w <= 0 || (lat_h % 2) != 0 || (lat_w % 2) != 0) {
        fail("pack_latents_nchw_to_bf16: lat_h/lat_w must be positive even integers (got " +
             std::to_string(lat_h) + "x" + std::to_string(lat_w) + ")");
    }
    const size_t hw = size_t(lat_h) * lat_w;
    if (nchw.size() != size_t(kLatentChannels) * hw) {
        fail("pack_latents_nchw_to_bf16: buffer size mismatch (" + std::to_string(nchw.size()) + " vs expected " +
             std::to_string(size_t(kLatentChannels) * hw) + ")");
    }
    std::vector<uint16_t> packed(hw * kLatentChannels);
    for (size_t p = 0; p < hw; ++p) {
        for (int c = 0; c < kLatentChannels; ++c) {
            packed[p * kLatentChannels + c] = f32_to_bf16(nchw[size_t(c) * hw + p]);
        }
    }
    return packed;
}

std::vector<float> unpack_latents_bf16_to_nchw(const std::vector<uint16_t> &packed, int lat_h, int lat_w) {
    if (lat_h <= 0 || lat_w <= 0 || (lat_h % 2) != 0 || (lat_w % 2) != 0) {
        fail("unpack_latents_bf16_to_nchw: lat_h/lat_w must be positive even integers");
    }
    const size_t hw = size_t(lat_h) * lat_w;
    if (packed.size() != hw * kLatentChannels) {
        fail("unpack_latents_bf16_to_nchw: buffer size mismatch");
    }
    std::vector<float> nchw(size_t(kLatentChannels) * hw);
    for (size_t p = 0; p < hw; ++p) {
        for (int c = 0; c < kLatentChannels; ++c) {
            nchw[size_t(c) * hw + p] = bf16_to_f32(packed[p * kLatentChannels + c]);
        }
    }
    return nchw;
}

std::vector<float> image_to_vae_rgba(const Image &img) {
    if (img.width <= 0 || img.height <= 0 || img.width % kSizeMultiple != 0 || img.height % kSizeMultiple != 0 ||
        img.rgb.size() != size_t(img.width) * img.height * 3) {
        fail("image_to_vae_rgba: image must be valid RGB with dimensions multiple of 32 (got " +
             std::to_string(img.width) + "x" + std::to_string(img.height) + ")");
    }
    const size_t hw = size_t(img.width) * img.height;
    std::vector<float> out(4 * hw);
    parallel_for(size_t(img.height), [&](size_t y0, size_t y1) {
        float *r_ch = out.data();
        float *g_ch = out.data() + hw;
        float *b_ch = out.data() + 2 * hw;
        float *a_ch = out.data() + 3 * hw;
        for (size_t y = y0; y < y1; ++y) {
            const size_t row_off = y * size_t(img.width);
            const uint8_t *rgb = img.rgb.data() + row_off * 3;
            for (size_t x = 0; x < size_t(img.width); ++x) {
                const size_t p = row_off + x;
                r_ch[p] = float(rgb[x * 3 + 0]) / 127.5f - 1.0f;
                g_ch[p] = float(rgb[x * 3 + 1]) / 127.5f - 1.0f;
                b_ch[p] = float(rgb[x * 3 + 2]) / 127.5f - 1.0f;
                a_ch[p] = 1.0f;
            }
        }
    });
    return out;
}

Image vae_rgba_to_image(const std::vector<float> &rgba, int h, int w) {
    const size_t hw = size_t(h) * w;
    if (h <= 0 || w <= 0 || rgba.size() != 4 * hw) fail("vae_rgba_to_image: invalid RGBA buffer size");
    Image img;
    img.width = w;
    img.height = h;
    img.rgb.resize(hw * 3);
    parallel_for(size_t(h), [&](size_t y0, size_t y1) {
        const float *r_ch = rgba.data();
        const float *g_ch = rgba.data() + hw;
        const float *b_ch = rgba.data() + 2 * hw;
        for (size_t y = y0; y < y1; ++y) {
            const size_t row_off = y * size_t(w);
            uint8_t *dst = img.rgb.data() + row_off * 3;
            for (size_t x = 0; x < size_t(w); ++x) {
                const size_t p = row_off + x;
                const float vr = std::max(-1.0f, std::min(1.0f, r_ch[p]));
                const float vg = std::max(-1.0f, std::min(1.0f, g_ch[p]));
                const float vb = std::max(-1.0f, std::min(1.0f, b_ch[p]));
                const int qr = int(std::nearbyint((vr + 1.0f) * 127.5f));
                const int qg = int(std::nearbyint((vg + 1.0f) * 127.5f));
                const int qb = int(std::nearbyint((vb + 1.0f) * 127.5f));
                dst[x * 3 + 0] = uint8_t(std::max(0, std::min(255, qr)));
                dst[x * 3 + 1] = uint8_t(std::max(0, std::min(255, qg)));
                dst[x * 3 + 2] = uint8_t(std::max(0, std::min(255, qb)));
            }
        }
    });
    return img;
}

std::vector<int> vae_tile_starts(int full_size, int tile_size, int overlap) {
    if (full_size <= tile_size) return {0};
    int max_stride = tile_size - overlap;
    if (max_stride <= 0) fail("vae_tile_starts: invalid tile_size/overlap");
    int num_tiles = int(std::ceil(double(full_size - tile_size) / double(max_stride))) + 1;
    if (num_tiles <= 1) return {0};
    std::vector<int> starts(num_tiles);
    for (int idx = 0; idx < num_tiles; ++idx) {
        starts[idx] = int(std::nearbyint(double(idx) * double(full_size - tile_size) / double(num_tiles - 1)));
    }
    starts.front() = 0;
    starts.back() = full_size - tile_size;
    return starts;
}

std::vector<float> vae_assemble_center_crop(const std::vector<std::vector<float>> &tiles, int ny, int nx,
                                            const std::vector<int> &ys, const std::vector<int> &xs,
                                            int channels, int out_h, int out_w, int tile_h, int tile_w) {
    if (int(ys.size()) != ny || int(xs.size()) != nx || int(tiles.size()) != ny * nx) {
        fail("vae_assemble_center_crop: tile grid mismatch");
    }
    std::vector<int> y_lo(ny), y_hi(ny), x_lo(nx), x_hi(nx);
    y_lo[0] = 0;
    for (int i = 1; i < ny; ++i) y_lo[i] = (ys[i - 1] + tile_h + ys[i]) / 2;
    for (int i = 0; i < ny - 1; ++i) y_hi[i] = (ys[i] + tile_h + ys[i + 1]) / 2;
    y_hi[ny - 1] = out_h;

    x_lo[0] = 0;
    for (int j = 1; j < nx; ++j) x_lo[j] = (xs[j - 1] + tile_w + xs[j]) / 2;
    for (int j = 0; j < nx - 1; ++j) x_hi[j] = (xs[j] + tile_w + xs[j + 1]) / 2;
    x_hi[nx - 1] = out_w;

    std::vector<float> out(size_t(channels) * out_h * out_w);
    auto copy_channel_range = [&](size_t c0, size_t c1) {
        for (size_t c = c0; c < c1; ++c) {
            for (int i = 0; i < ny; ++i) {
                const int ly0 = y_lo[i] - ys[i];
                const int ly1 = y_hi[i] - ys[i];
                for (int j = 0; j < nx; ++j) {
                    const auto &tile = tiles[size_t(i) * nx + j];
                    const int lx0 = x_lo[j] - xs[j];
                    const int cw = x_hi[j] - x_lo[j];
                    for (int y = ly0; y < ly1; ++y) {
                        const int dy = ys[i] + y;
                        const float *sp = tile.data() + (c * tile_h + y) * tile_w + lx0;
                        float *dp = out.data() + (c * out_h + dy) * out_w + x_lo[j];
                        std::memcpy(dp, sp, size_t(cw) * sizeof(float));
                    }
                }
            }
        }
    };
    if (channels >= 16 && size_t(channels) * out_h * out_w >= 262144) {
        parallel_for(size_t(channels), copy_channel_range);
    } else if (ny * nx >= 4 && size_t(channels) * out_h * out_w >= 262144) {
        parallel_for(size_t(ny * nx), [&](size_t t0, size_t t1) {
            for (size_t tidx = t0; tidx < t1; ++tidx) {
                const int i = int(tidx) / nx;
                const int j = int(tidx) % nx;
                const auto &tile = tiles[tidx];
                const int ly0 = y_lo[i] - ys[i];
                const int ly1 = y_hi[i] - ys[i];
                const int lx0 = x_lo[j] - xs[j];
                const int cw = x_hi[j] - x_lo[j];
                for (int c = 0; c < channels; ++c) {
                    for (int y = ly0; y < ly1; ++y) {
                        const int dy = ys[i] + y;
                        const float *sp = tile.data() + (size_t(c) * tile_h + y) * tile_w + lx0;
                        float *dp = out.data() + (size_t(c) * out_h + dy) * out_w + x_lo[j];
                        std::memcpy(dp, sp, size_t(cw) * sizeof(float));
                    }
                }
            }
        });
    } else {
        copy_channel_range(0, size_t(channels));
    }
    return out;
}

int pick_tier_1d(const std::vector<int> &sorted_tiers, int need, const char *what) {
    for (int t : sorted_tiers) {
        if (t >= need) return t;
    }
    fail(std::string("no ") + what + " tier covers need=" + std::to_string(need));
}

std::array<int, 2> pick_dit_target_tier(const std::vector<std::array<int, 2>> &pairs, int need_target, int need_prefix) {
    bool found = false;
    std::array<int, 2> best = {0, 0};
    for (const auto &p : pairs) {
        if (p[0] >= need_target && p[1] >= need_prefix) {
            if (!found || p[0] < best[0] || (p[0] == best[0] && p[1] < best[1])) {
                best = p;
                found = true;
            }
        }
    }
    if (!found) {
        fail("no DiT target tier covers target=" + std::to_string(need_target) +
             ", prefix=" + std::to_string(need_prefix));
    }
    return best;
}

void permute_rows_interleaved_to_neox(const float *src, float *dst, int num_heads, int head_dim, int cols) {
    const int half = head_dim / 2;
    for (int h = 0; h < num_heads; ++h) {
        for (int d = 0; d < half; ++d) {
            int src_even = h * head_dim + 2 * d;
            int src_odd = h * head_dim + 2 * d + 1;
            int dst_lo = h * head_dim + d;
            int dst_hi = h * head_dim + half + d;
            std::memcpy(dst + size_t(dst_lo) * cols, src + size_t(src_even) * cols, size_t(cols) * sizeof(float));
            std::memcpy(dst + size_t(dst_hi) * cols, src + size_t(src_odd) * cols, size_t(cols) * sizeof(float));
        }
    }
}


double truncate_rank_svd(std::vector<float> &B, std::vector<float> &A, int out, int in, int n, int k) {
    static std::atomic<int> prof_logged{0};
    const bool do_prof = (std::getenv("AXD_PROF") != nullptr) && (prof_logged.fetch_add(1) == 0);
    const double ts0 = do_prof ? now_s() : 0.0;
    std::vector<double> GB(size_t(n) * n, 0.0), GA(size_t(n) * n, 0.0);

    for (int o = 0; o < out; ++o) {
        const float *b = &B[size_t(o) * n];
        int c0 = 0;
        while (c0 < n && b[c0] == 0.0f) ++c0;
        if (c0 == n) continue;
        int c1 = n;
        while (c1 > c0 && b[c1 - 1] == 0.0f) --c1;
        for (int i = c0; i < c1; ++i) {
            const float bv = b[i];
            if (bv == 0.0f) continue;
            const double bi = double(bv);
            double *gb_row = &GB[size_t(i) * n];
#pragma omp simd
            for (int j = i; j < c1; ++j) gb_row[j] += bi * double(b[j]);
        }
    }

    for (int i = 0; i < n; ++i) {
        const float *ai = &A[size_t(i) * in];
        int j = i;
        for (; j + 4 <= n; j += 4) {
            const float *aj0 = &A[size_t(j + 0) * in];
            const float *aj1 = &A[size_t(j + 1) * in];
            const float *aj2 = &A[size_t(j + 2) * in];
            const float *aj3 = &A[size_t(j + 3) * in];
            double d0 = 0.0, d1 = 0.0, d2 = 0.0, d3 = 0.0;
            for (int c = 0; c < in; ++c) {
                const double av = double(ai[c]);
                d0 += av * double(aj0[c]);
                d1 += av * double(aj1[c]);
                d2 += av * double(aj2[c]);
                d3 += av * double(aj3[c]);
            }
            GA[size_t(i) * n + j + 0] = d0;
            GA[size_t(i) * n + j + 1] = d1;
            GA[size_t(i) * n + j + 2] = d2;
            GA[size_t(i) * n + j + 3] = d3;
        }
        for (; j < n; ++j) {
            const float *aj = &A[size_t(j) * in];
            double d = 0.0;
            for (int c = 0; c < in; ++c) d += double(ai[c]) * double(aj[c]);
            GA[size_t(i) * n + j] = d;
        }
    }
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < i; ++j) {
            GB[size_t(i) * n + j] = GB[size_t(j) * n + i];
            GA[size_t(i) * n + j] = GA[size_t(j) * n + i];
        }
    }
    const double ts_gram = do_prof ? now_s() : 0.0;

    auto Rb = cholesky_upper(GB, n);
    auto Ra = cholesky_upper(GA, n);

    std::vector<double> Ct(size_t(n) * n, 0.0), Vt(size_t(n) * n, 0.0);
    for (int j = 0; j < n; ++j) {
        const double *ra_j = &Ra[size_t(j) * n];
        double *ct_j = &Ct[size_t(j) * n];
        for (int i = 0; i < n; ++i) {
            const double *rb_i = &Rb[size_t(i) * n];
            const int t0 = std::max(i, j);
            double d = 0.0;
            for (int t = t0; t < n; ++t) d += rb_i[t] * ra_j[t];
            ct_j[i] = d;
        }
        Vt[size_t(j) * n + j] = 1.0;
    }
    const double ts_chol_c = do_prof ? now_s() : 0.0;

    int sweeps_done = 0;
    for (int sweep = 0; sweep < 60; ++sweep) {
        sweeps_done = sweep + 1;
        double off = 0.0;
        for (int p = 0; p < n - 1; ++p) {
            double *cp_row = &Ct[size_t(p) * n];
            double *vp_row = &Vt[size_t(p) * n];
            for (int q = p + 1; q < n; ++q) {
                double *cq_row = &Ct[size_t(q) * n];
                double a = 0.0, b = 0.0, g = 0.0;
                for (int i = 0; i < n; ++i) {
                    const double cp = cp_row[i], cq = cq_row[i];
                    a += cp * cp;
                    b += cq * cq;
                    g += cp * cq;
                }
                const double ab = std::sqrt(a * b);
                if (g == 0.0 || std::fabs(g) <= 1e-15 * ab) continue;
                off = std::max(off, std::fabs(g) / ab);
                const double zeta = (b - a) / (2.0 * g);
                const double t = (zeta >= 0.0 ? 1.0 : -1.0) / (std::fabs(zeta) + std::sqrt(1.0 + zeta * zeta));
                const double c = 1.0 / std::sqrt(1.0 + t * t), s = c * t;
                double *vq_row = &Vt[size_t(q) * n];
#pragma omp simd
                for (int i = 0; i < n; ++i) {
                    const double cp = cp_row[i], cq = cq_row[i];
                    cp_row[i] = c * cp - s * cq;
                    cq_row[i] = s * cp + c * cq;
                    const double vp = vp_row[i], vq = vq_row[i];
                    vp_row[i] = c * vp - s * vq;
                    vq_row[i] = s * vp + c * vq;
                }
            }
        }
        if (off < 1e-12) break;
    }
    const double ts_jacobi = do_prof ? now_s() : 0.0;

    std::vector<double> sig(n);
    std::vector<int> order(n);
    double total = 0.0, kept = 0.0;
    for (int j = 0; j < n; ++j) {
        const double *ct_j = &Ct[size_t(j) * n];
        double s2 = 0.0;
        for (int i = 0; i < n; ++i) s2 += ct_j[i] * ct_j[i];
        sig[j] = s2;
        total += s2;
        order[j] = j;
    }
    std::sort(order.begin(), order.end(), [&](int x, int y) { return sig[x] > sig[y]; });
    for (int j = 0; j < k; ++j) kept += sig[order[j]];

    std::vector<double> TB(size_t(n) * k, 0.0), TA(size_t(n) * k, 0.0);
    for (int j = 0; j < k; ++j) {
        const int col = order[j];
        const double s = std::sqrt(std::max(sig[col], 0.0));
        const double sqrt_s = std::sqrt(s);
        const double inv_sqrt_s = s > 1e-30 ? (1.0 / sqrt_s) : 0.0;
        const double *ct_c = &Ct[size_t(col) * n];
        const double *vt_c = &Vt[size_t(col) * n];
        for (int i = 0; i < n; ++i) {
            TB[size_t(i) * k + j] = ct_c[i] * inv_sqrt_s;
            TA[size_t(i) * k + j] = vt_c[i] * sqrt_s;
        }
    }
    solve_upper(Rb, n, TB, k);
    solve_upper(Ra, n, TA, k);
    const double ts_solve = do_prof ? now_s() : 0.0;

    std::vector<float> Bn(size_t(out) * k, 0.0f);
    std::vector<double> acc(k);
    for (int o = 0; o < out; ++o) {
        const float *br = &B[size_t(o) * n];
        std::fill(acc.begin(), acc.end(), 0.0);
        for (int i = 0; i < n; ++i) {
            const float bv = br[i];
            if (bv == 0.0f) continue;
            const double bi = double(bv);
            const double *tb = &TB[size_t(i) * k];
#pragma omp simd
            for (int j = 0; j < k; ++j) acc[j] += bi * tb[j];
        }
        float *bd = &Bn[size_t(o) * k];
        for (int j = 0; j < k; ++j) bd[j] = float(acc[j]);
    }
    const double ts_bn = do_prof ? now_s() : 0.0;

    std::vector<float> An(size_t(k) * in, 0.0f);
    for (int j = 0; j < k; ++j) {
        float *ad = &An[size_t(j) * in];
        for (int i = 0; i < n; ++i) {
            const double w = TA[size_t(i) * k + j];
            if (w == 0.0) continue;
            const float *ar = &A[size_t(i) * in];
#pragma omp simd
            for (int c = 0; c < in; ++c) ad[c] += float(w * double(ar[c]));
        }
    }
    if (do_prof) {
        const double ts_an = now_s();
        std::fprintf(stderr, "[prof][svd0] out=%d in=%d n=%d k=%d total=%.3fs gram=%.3fs chol_c=%.3fs jacobi(%d)=%.3fs solve=%.3fs Bn=%.3fs An=%.3fs\n",
                     out, in, n, k, ts_an - ts0, ts_gram - ts0, ts_chol_c - ts_gram, sweeps_done, ts_jacobi - ts_chol_c,
                     ts_solve - ts_jacobi, ts_bn - ts_solve, ts_an - ts_bn);
    }
    B = std::move(Bn);
    A = std::move(An);
    return total > 0.0 ? (kept / total) : 1.0;
}

bool is_8step_lora_name(const std::string &name) {
    std::string lo;
    lo.reserve(name.size());
    for (unsigned char c : name) lo.push_back(char(std::tolower(c)));
    return lo.find("8_step") != std::string::npos || lo.find("8-step") != std::string::npos ||
           lo.find("8step") != std::string::npos;
}

}  // namespace qi21
}  // namespace axd
