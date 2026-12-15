#include "video_host.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>

#include "common.hpp"
#include "random.hpp"

namespace axd::vhost {
namespace {

constexpr double kPi = 3.141592653589793238462643383279502884;

int ceil_div(int a, int b) { return (a + b - 1) / b; }

uint16_t f16_from_f32(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return uint16_t(sign | 0x7C00u | (mant ? 0x200u : 0u));
    int e = int(exp) - 127 + 15;
    if (e <= 0) {
        if (e < -10) return uint16_t(sign);
        mant |= 0x800000u;
        const int shift = 14 - e;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    if (e >= 31) return uint16_t(sign | 0x7C00u);
    uint32_t h = (uint32_t(e) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}

std::vector<std::pair<int, int>> spans(int n, int shift, int size) {
    std::vector<std::pair<int, int>> out;
    for (int i = 0; i < ceil_div(n + shift, size); ++i) {
        int lo = std::max(i * size - shift, 0);
        int hi = std::min((i + 1) * size - shift, n);
        if (hi > lo) out.emplace_back(lo, hi);
    }
    return out;
}

}  // namespace

int align_frame_count(int frames) {
    if (frames <= 0) return 1;
    return frames + ((5 - frames) % 17 + 17) % 17;
}

int video_latent_t(int frame_count) {
    if (frame_count <= 5) return 2;
    return ((frame_count - 5) / 17) * 5 + 2;
}

int decoded_frame_count(int latent_t) {
    if (latent_t <= 0) return 0;
    return 4 * latent_t - 3 * ceil_div(latent_t, kSolBlock);
}

Geometry video_geometry(double duration_seconds, int width, int height) {
    if (!(duration_seconds > 0)) fail("video duration must be positive");
    const int raw = int(std::llround(duration_seconds * kFps));
    return video_geometry_frames(align_frame_count(raw), width, height);
}

Geometry video_geometry_frames(int frame_count, int width, int height) {
    Geometry g;
    g.frame_count = align_frame_count(frame_count);
    g.latent_t = video_latent_t(g.frame_count);
    g.audio_t = int(std::llround(double(g.frame_count) / kFps * kAudioT));
    if (width % 16 || height % 16) fail("video width and height must be multiples of 16");
    g.latent_h = height / 16;
    g.latent_w = width / 16;
    if (g.latent_h % 2 || g.latent_w % 2) fail("video latent height and width must be even");
    g.frame_rows = (g.latent_h / 2) * (g.latent_w / 2);
    g.video_rows = g.latent_t * g.frame_rows;
    g.audio_rows = 2 * g.audio_t;
    return g;
}

bool valid_keyframe_indices(const std::vector<int> &indices) {
    return indices == std::vector<int>{0} || indices == std::vector<int>{-1} || indices == std::vector<int>{0, -1};
}

Layout packed_layout(const Geometry &g, int text_len, int cond_frames,
                     const std::vector<int32_t> *text_tags, const std::vector<int> *keyframe_indices) {
    if (text_len <= 0) fail("text row count must be positive");
    if (cond_frames < 0 || cond_frames > 2) fail("FL2VA supports one or two keyframes");
    Layout l;
    l.g = g;
    l.text_len = text_len;
    l.cond_frames = cond_frames;
    if (keyframe_indices) {
        if (int(keyframe_indices->size()) != cond_frames) fail("one keyframe index per keyframe is required");
        l.keyframe_indices = *keyframe_indices;
    } else if (cond_frames == 2) {
        l.keyframe_indices = {0, -1};
    } else {
        l.keyframe_indices.assign(cond_frames, 0);
    }
    if (cond_frames && !valid_keyframe_indices(l.keyframe_indices))
        fail("FL2VA keyframes must pin the first frame, the last frame, or both (in that order)");
    if (text_tags) {
        if (int(text_tags->size()) != text_len) fail("text tag count does not match text rows");
        l.text_tags = *text_tags;
    } else {
        l.text_tags.assign(text_len, 1);
    }
    l.cond_rows = cond_frames * g.frame_rows;
    l.used = text_len + l.cond_rows + g.audio_rows + g.video_rows;
    return l;
}

Layout packed_layout(const Geometry &g, int text_len, const std::vector<std::array<int, 2>> &reference_latent_hw,
                     const std::vector<int32_t> *text_tags) {
    if (text_len <= 0) fail("text row count must be positive");
    if (reference_latent_hw.empty()) fail("Ref2VA needs at least one reference image");
    Layout l;
    l.g = g;
    l.text_len = text_len;
    l.cond_frames = int(reference_latent_hw.size());
    if (text_tags) {
        if (int(text_tags->size()) != text_len) fail("text tag count does not match text rows");
        l.text_tags = *text_tags;
    } else {
        l.text_tags.assign(text_len, 1);
    }
    for (auto hw : reference_latent_hw) {
        if (hw[0] <= 0 || hw[1] <= 0 || hw[0] % 2 || hw[1] % 2)
            fail("reference latent height/width must be positive and even");
        Layout::CondBlock b;
        b.latent_h = hw[0];
        b.latent_w = hw[1];
        b.rows = (b.latent_h / 2) * (b.latent_w / 2);
        l.cond_rows += b.rows;
        l.cond_blocks.push_back(b);
    }
    l.used = text_len + l.cond_rows + g.audio_rows + g.video_rows;
    return l;
}

TextPresentation text_presentation(const std::vector<int32_t> &label_ids,
                                   const std::vector<int32_t> &prompt_ids, int image_tokens,
                                   int vision_start_id, int image_pad_id, int vision_end_id) {
    if (image_tokens < 0) fail("image token count must be non-negative");
    TextPresentation p;
    if (image_tokens) {
        for (int32_t id : label_ids) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
        p.ids.push_back(vision_start_id), p.tags.push_back(0), p.mm_types.push_back(0);
        for (int i = 0; i < image_tokens; ++i)
            p.ids.push_back(image_pad_id), p.tags.push_back(0), p.mm_types.push_back(1);
        p.ids.push_back(vision_end_id), p.tags.push_back(0), p.mm_types.push_back(0);
        p.image_tokens = image_tokens;
    }
    for (int32_t id : prompt_ids) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
    p.prompt_tokens = int(prompt_ids.size());
    return p;
}

TextPresentation text_presentation_multi(const std::vector<std::vector<int32_t>> &label_ids,
                                         const std::vector<int32_t> &prompt_ids,
                                         const std::vector<int> &image_tokens, int vision_start_id,
                                         int image_pad_id, int vision_end_id) {
    if (label_ids.size() != image_tokens.size()) fail("one label per reference image is required");
    TextPresentation p;
    for (size_t img = 0; img < image_tokens.size(); ++img) {
        if (image_tokens[img] < 0) fail("image token count must be non-negative");
        for (int32_t id : label_ids[img]) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
        p.ids.push_back(vision_start_id), p.tags.push_back(0), p.mm_types.push_back(0);
        for (int i = 0; i < image_tokens[img]; ++i)
            p.ids.push_back(image_pad_id), p.tags.push_back(0), p.mm_types.push_back(1);
        p.ids.push_back(vision_end_id), p.tags.push_back(0), p.mm_types.push_back(0);
        p.image_tokens += image_tokens[img];
    }
    for (int32_t id : prompt_ids) p.ids.push_back(id), p.tags.push_back(1), p.mm_types.push_back(0);
    p.prompt_tokens = int(prompt_ids.size());
    return p;
}

std::array<int, 2> reference_image_size(int width, int height, int short_edge) {
    if (width <= 0 || height <= 0 || short_edge <= 0) fail("reference image size and short edge must be positive");
    if (width > 4 * height || height > 4 * width)
        fail("reference image aspect ratio is outside 1:4..4:1: " + std::to_string(width) + "x" +
             std::to_string(height));
    const double scale = double(short_edge) / std::min(width, height);
    auto axis = [&](int v) { return std::max(32, int(std::nearbyint(v * scale / 32.0)) * 32); };
    return {axis(width), axis(height)};
}

std::vector<float> time_shift_sigmas(int steps, float shift) {
    if (steps <= 0 || !(shift > 0)) fail("steps and shift must be positive");
    // torch.linspace(1, 1/N, N), computed in float32 like the upstream code.
    std::vector<float> q(steps);
    for (int i = 0; i < steps; ++i) {
        if (steps == 1) q[i] = 1.0f;
        else q[i] = 1.0f + (1.0f / steps - 1.0f) * (float(i) / float(steps - 1));
    }
    std::vector<float> out;
    out.reserve(steps + 1);
    for (float v : q) {
        float s = shift * v / (1.0f + (shift - 1.0f) * v);
        if (out.empty() || s != out.back()) out.push_back(s);
    }
    out.push_back(0.0f);
    return out;
}

const std::vector<std::string> &video_aspect_ratios() {
    static const std::vector<std::string> ratios = {"21:9", "16:9", "4:3", "1:1", "3:4", "9:16"};
    return ratios;
}

bool parse_aspect_ratio(const std::string &text, int &w, int &h) {
    const auto colon = text.find(':');
    if (colon == std::string::npos || colon == 0 || colon + 1 == text.size()) return false;
    try {
        size_t a = 0, b = 0;
        const int pw = std::stoi(text.substr(0, colon), &a), ph = std::stoi(text.substr(colon + 1), &b);
        if (a != colon || b != text.size() - colon - 1 || pw <= 0 || ph <= 0) return false;
        w = pw, h = ph;
        return true;
    } catch (...) {
        return false;
    }
}

std::array<int, 2> video_canvas(int short_edge, double aspect_w, double aspect_h) {
    if (short_edge <= 0 || !(aspect_w > 0) || !(aspect_h > 0)) fail("video canvas needs a positive short edge and ratio");
    const double ratio = aspect_w / aspect_h;
    if (ratio < 0.25 || ratio > 4.0) fail("video aspect ratio must be within 1:4..4:1");
    // The area cap is the 16:9 canvas of this short edge: 768x1344 upstream (MINIMAX_H3_MAX_PIXELS); our extra
    // 480/360/240 classes (16:9 only) use their own 16:9 canvas.
    int cap_w = 0;
    if (short_edge == 768) cap_w = 1344;
    else if (short_edge == 480) cap_w = 864;
    else if (short_edge == 360) cap_w = 640;
    else if (short_edge == 240) cap_w = 427;
    else fail("video short edge must be 240, 360, 480 or 768");
    const double max_pixels = double(short_edge) * cap_w;
    double w = ratio >= 1.0 ? short_edge * ratio : short_edge;
    double h = ratio >= 1.0 ? short_edge : short_edge / ratio;
    if (w * h > max_pixels) {
        const double s = std::sqrt(max_pixels / (w * h));
        w *= s, h *= s;
    }
    // Python round(): half to even, which is what nearbyint does in the default rounding mode.
    auto axis = [](double v) { return std::max(32, int(std::nearbyint(v / 32.0)) * 32); };
    return {axis(w), axis(h)};
}

std::string nearest_video_aspect(int width, int height) {
    if (width <= 0 || height <= 0) fail("image size must be positive");
    const double r = std::log(double(width) / height);
    std::string best;
    double best_d = 1e30;
    for (const auto &a : video_aspect_ratios()) {
        int w = 0, h = 0;
        parse_aspect_ratio(a, w, h);
        const double d = std::fabs(std::log(double(w) / h) - r);
        if (d < best_d) best_d = d, best = a;
    }
    return best;
}

bool valid_preset(int width, int height, double duration) {
    if (duration != 3 && duration != 5) return false;
    for (int se : {480, 360, 240}) {
        const auto c = video_canvas(se, 16, 9);
        if (c[0] == width && c[1] == height) return true;
    }
    for (const auto &a : video_aspect_ratios()) {
        int w = 0, h = 0;
        parse_aspect_ratio(a, w, h);
        const auto c = video_canvas(768, w, h);
        if (c[0] == width && c[1] == height) return true;
    }
    return false;
}

int select_video_tier(int used, const std::vector<VideoTier> &tiers) {
    if (used <= 0) return 0;
    for (const auto &t : tiers)
        if (used <= t.padded && t.padded - t.granule < used) return t.padded;
    return 0;
}

StepIndices step_indices(const Layout &layout, int padded, float sigma_video, float sigma_audio) {
    const float tv = 1.0f - sigma_video;
    const float ta = 1.0f - sigma_audio;
    const float tk = std::max(tv, 0.999f);
    float vals[3] = {tv, ta, tk};
    std::sort(vals, vals + 3);
    int n = 0;
    for (float v : vals)
        if (n == 0 || v != vals[n - 1]) vals[n++] = v;
    for (int i = n; i < 3; ++i) vals[i] = vals[n - 1];
    auto slot = [&](float v) {
        for (int i = 0; i < n; ++i)
            if (vals[i] == v) return i;
        fail("internal timestep slot mismatch");
    };
    StepIndices o;
    for (int i = 0; i < 3; ++i) o.timesteps[i] = vals[i];
    o.combined.assign(padded, 0);
    o.inverse.assign(padded, 0);
    const int slot_video = slot(tv), slot_text = slot(tv), slot_audio = slot(ta), slot_cond = slot(tk);
    int r = 0;
    auto fill = [&](int count, uint32_t tag, int s) {
        for (int i = 0; i < count; ++i, ++r) {
            o.combined[r] = tag + uint32_t(3 * s);
            o.inverse[r] = s;
        }
    };
    for (int i = 0; i < layout.text_len; ++i, ++r) {
        const int tag = layout.text_tags.empty() ? 1 : layout.text_tags[i];
        if (tag != 0 && tag != 1) fail("text row tag must be 0 or 1");
        o.combined[r] = uint32_t(tag) + uint32_t(3 * slot_text);
        o.inverse[r] = slot_text;
    }
    fill(layout.cond_rows, 0u, slot_cond);
    fill(layout.g.audio_rows, 2u, slot_audio);
    fill(layout.g.video_rows, 0u, slot_video);
    if (r != layout.used) fail("packed layout row mismatch");
    if (layout.cond_blocks.empty()) {
        // Existing FL2VA goldens keep both index arrays zero on padding rows.
        fill(padded - layout.used, 0u, 0);
    } else {
        // Ref2VA's padded_plan points padding at the video slot.
        for (int i = 0; i < padded - layout.used; ++i, ++r) {
            o.combined[r] = 3u * uint32_t(slot_video);
            o.inverse[r] = slot_video;
        }
    }
    return o;
}

std::vector<std::array<double, 3>> packed_positions(const Layout &layout) {
    const auto &g = layout.g;
    std::vector<std::array<double, 3>> pos(layout.used);
    // Match numpy.linspace(left, right, dim/2, endpoint=False) bit for bit:
    // the step is (right-left)/count, not ratio/count (right-left can round).
    auto axis_grid = [](int dim, int h, int w, int k) {
        const double ratio = dim / std::sqrt(double(h) * w);
        const double left = (1.0 - ratio) / 2.0;
        const double right = left + ratio;
        const double step = (right - left) / double(dim / 2);
        return (left + step * double(k)) * 32.0;
    };
    std::vector<double> hg(g.latent_h / 2), wg(g.latent_w / 2);
    for (int i = 0; i < int(hg.size()); ++i) hg[i] = axis_grid(g.latent_h, g.latent_h, g.latent_w, i);
    for (int i = 0; i < int(wg.size()); ++i) wg[i] = axis_grid(g.latent_w, g.latent_h, g.latent_w, i);
    std::vector<double> tg(g.latent_t);
    static constexpr double span[5] = {5.0 / 3, 20.0 / 3, 20.0 / 3, 20.0 / 3, 20.0 / 3};
    const int reference_count = int(layout.cond_blocks.size());
    const double audio_origin = double(layout.text_len + reference_count);
    // FL2VA starts video at text_len; Ref2VA pushes both audio and video after
    // the reference-image blocks.  They share the same temporal origin; the
    // audio rows do not advance it (verified against golden position_grid_fp64).
    const double video_origin = reference_count ? audio_origin : double(layout.text_len);
    tg[0] = video_origin;
    double acc = 0;
    for (int k = 1; k < g.latent_t; ++k) {
        acc += span[(k - 1) % 5];
        tg[k] = video_origin + acc;
    }
    int r = 0;
    for (int i = 0; i < layout.text_len; ++i) pos[r++] = {double(i), 0.0, 0.0};
    if (layout.cond_blocks.empty()) {
        // Upstream packed_sequence.py: a first-frame block sits at the video origin, a last-frame block at
        // origin + (full temporal span) - 5/3, where the span sums 5/3 * (1, 4, 4, 4, 4)[k % 5] over all
        // latent frames.
        double total_span = 0;
        for (int k = 0; k < g.latent_t; ++k) total_span += k % 5 == 0 ? 5.0 / 3 : 20.0 / 3;
        for (int b = 0; b < layout.cond_frames; ++b) {
            const int anchor = b < int(layout.keyframe_indices.size()) ? layout.keyframe_indices[b] : 0;
            const double t = anchor == 0 ? double(layout.text_len) : double(layout.text_len) + total_span - 5.0 / 3;
            for (int i = 0; i < g.frame_rows; ++i) {
                const int y = i / (g.latent_w / 2), x = i % (g.latent_w / 2);
                pos[r++] = {t, hg[y], wg[x]};
            }
        }
    } else {
        for (size_t img = 0; img < layout.cond_blocks.size(); ++img) {
            const auto &b = layout.cond_blocks[img];
            for (int y = 0; y < b.latent_h / 2; ++y)
                for (int x = 0; x < b.latent_w / 2; ++x)
                    pos[r++] = {double(layout.text_len) + double(img), axis_grid(b.latent_h, b.latent_h, b.latent_w, y),
                                axis_grid(b.latent_w, b.latent_h, b.latent_w, x)};
        }
    }
    for (int i = 0; i < g.audio_rows; ++i) {
        const int c = i / g.audio_t, t = i % g.audio_t;
        pos[r++] = {audio_origin + double(t), 0.0, c == 0 ? wg[0] : wg.back()};
    }
    for (int i = 0; i < g.video_rows; ++i) {
        const int k = i / g.frame_rows, rem = i % g.frame_rows;
        const int y = rem / (g.latent_w / 2), x = rem % (g.latent_w / 2);
        pos[r++] = {tg[k], hg[y], wg[x]};
    }
    if (r != layout.used) fail("position row mismatch");
    return pos;
}

std::vector<uint16_t> rope_cache(const std::vector<std::array<double, 3>> &positions, int padded,
                                 const std::vector<float> &inv_freq) {
    if (inv_freq.size() != 16) fail("rope.inv_freq must have 16 values");
    std::vector<uint16_t> out(size_t(padded) * 96, 0);
    for (int r = 0; r < padded; ++r) {
        const std::array<double, 3> p = r < int(positions.size()) ? positions[r] : std::array<double, 3>{0, 0, 0};
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < 16; ++i) {
                const double f = p[a] * inv_freq[i];
                out[size_t(r) * 96 + a * 16 + i] = f32_to_bf16(float(std::cos(f)));
                out[size_t(r) * 96 + 48 + a * 16 + i] = f32_to_bf16(float(std::sin(f)));
            }
    }
    return out;
}

std::vector<int32_t> duplicated_position_ids(int padded) {
    std::vector<int32_t> out(size_t(padded) * 8);
    for (int i = 0; i < padded; ++i)
        for (int j = 0; j < 8; ++j) out[size_t(i) * 8 + j] = i;
    return out;
}

std::vector<float> patchify_video(const std::vector<float> &latent, int channels, int t, int h, int w) {
    if (int(latent.size()) != channels * t * h * w) fail("patchify latent size mismatch");
    const int h2 = h / 2, w2 = w / 2;
    const int rows = t * h2 * w2;
    std::vector<float> out(size_t(rows) * channels * 4);
    for (int ti = 0; ti < t; ++ti)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < channels; ++c) {
                    const int r = (ti * h2 + y / 2) * w2 + x / 2;
                    const int col = c * 4 + (y % 2) * 2 + (x % 2);
                    out[size_t(r) * channels * 4 + col] =
                        latent[((size_t(c) * t + ti) * h + y) * w + x];
                }
    return out;
}

std::vector<float> unpatchify_video(const std::vector<float> &rows, int channels, int t, int h, int w) {
    const int h2 = h / 2, w2 = w / 2;
    if (int(rows.size()) != t * h2 * w2 * channels * 4) fail("unpatchify row size mismatch");
    std::vector<float> out(size_t(channels) * t * h * w);
    for (int ti = 0; ti < t; ++ti)
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x)
                for (int c = 0; c < channels; ++c) {
                    const int r = (ti * h2 + y / 2) * w2 + x / 2;
                    const int col = c * 4 + (y % 2) * 2 + (x % 2);
                    out[((size_t(c) * t + ti) * h + y) * w + x] = rows[size_t(r) * channels * 4 + col];
                }
    return out;
}

std::vector<float> first_frame_of_noise(const std::vector<float> &noise, int channels, int frames, int h, int w) {
    const size_t frame = size_t(h) * w;
    const size_t stride = frame * frames;
    if (noise.size() != size_t(channels) * stride) fail("condition noise shape mismatch");
    std::vector<float> out(size_t(channels) * frame);
    for (int c = 0; c < channels; ++c)
        std::copy_n(noise.begin() + size_t(c) * stride, frame, out.begin() + size_t(c) * frame);
    return out;
}

std::vector<float> audio_rows(const std::vector<float> &latent, int audio_t) {
    if (int(latent.size()) != 2 * audio_t * kAudioChannels) fail("audio latent size mismatch");
    std::vector<float> out(size_t(2 * audio_t) * kAudioChannels);
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < audio_t; ++t)
            for (int ch = 0; ch < kAudioChannels; ++ch)
                out[size_t(c * audio_t + t) * kAudioChannels + ch] =
                    latent[(size_t(ch) * 2 + c) * audio_t + t];
    return out;
}

std::vector<float> audio_latent_from_rows(const std::vector<float> &rows, int audio_t) {
    if (int(rows.size()) != 2 * audio_t * kAudioChannels) fail("audio row size mismatch");
    std::vector<float> out(size_t(audio_t) * 2 * kAudioChannels);
    for (int c = 0; c < 2; ++c)
        for (int t = 0; t < audio_t; ++t)
            for (int ch = 0; ch < kAudioChannels; ++ch)
                out[(size_t(ch) * 2 + c) * audio_t + t] =
                    rows[size_t(c * audio_t + t) * kAudioChannels + ch];
    return out;
}

std::vector<uint16_t> linear_bf16(const std::vector<float> &rows, int k, const std::vector<float> &w,
                                  const std::vector<float> &b, int n) {
    if (int(w.size()) != n * k || int(b.size()) != n) fail("linear weight shape mismatch");
    if (k && int(rows.size()) % k) fail("linear input row mismatch");
    const int count = k ? int(rows.size()) / k : 0;
    std::vector<uint16_t> out(size_t(count) * n);
    // rows are independent: split them over the cores (same summation order, so the result does not change)
    parallel_for(size_t(count), [&](size_t r0, size_t r1) {
        for (size_t r = r0; r < r1; ++r)
            for (int j = 0; j < n; ++j) {
                const float *x = rows.data() + r * k;
                const float *wj = w.data() + size_t(j) * k;
                float acc = 0;
                for (int i = 0; i < k; ++i) acc += x[i] * wj[i];
                out[r * n + j] = f32_to_bf16(acc + b[j]);
            }
    });
    return out;
}

std::vector<float> euler_update(const std::vector<float> &state, const std::vector<float> &velocity,
                                float sigma_cur, float sigma_next) {
    if (state.size() != velocity.size()) fail("Euler state/velocity size mismatch");
    std::vector<float> out(state.size());
    const float ratio = sigma_cur == 0 ? 0 : sigma_next / sigma_cur;
    for (size_t i = 0; i < state.size(); ++i) {
        const float denoised = state[i] + sigma_cur * velocity[i];
        out[i] = sigma_cur == 0 ? denoised : ratio * state[i] + (1.0f - ratio) * denoised;
    }
    return out;
}

std::vector<float> denormalize_video_latent(const std::vector<float> &latent, int t, int h, int w) {
    const size_t plane = size_t(t) * h * w;
    if (latent.size() != size_t(kLatentChannels) * plane) fail("video latent denormalise shape mismatch");
    std::vector<float> out(latent.size());
    for (int c = 0; c < kLatentChannels; ++c)
        for (size_t i = 0; i < plane; ++i)
            out[size_t(c) * plane + i] = latent[size_t(c) * plane + i] * kSolStd[c] + kSolMean[c];
    return out;
}

std::vector<float> denormalize_audio_latent(const std::vector<float> &latent, int audio_t) {
    if (latent.size() != size_t(kAudioChannels) * 2 * audio_t) fail("audio latent denormalise shape mismatch");
    std::vector<float> out(latent.size());
    for (int c = 0; c < kAudioChannels; ++c)
        for (int stereo = 0; stereo < 2; ++stereo)
            for (int t = 0; t < audio_t; ++t) {
                const size_t i = (size_t(c) * 2 + stereo) * audio_t + t;
                out[i] = latent[i] * kAudioStd[c] + kAudioMean[c];
            }
    return out;
}

std::vector<float> condition_noise_aug(const std::vector<float> &clean, const std::vector<float> &noise,
                                       double timestep) {
    if (clean.size() != noise.size()) fail("condition noise augmentation size mismatch");
    if (!(timestep >= 0.0 && timestep <= 1.0)) fail("condition noise timestep must be in [0,1]");
    // The upstream expression is `t * clean + (1.0 - t) * noise` with Python
    // double literals; each scalar is then rounded to float32 independently.
    const float keep = float(timestep), add = float(1.0 - timestep);
    std::vector<float> out(clean.size());
    for (size_t i = 0; i < clean.size(); ++i)
        out[i] = keep * clean[i] + add * noise[i];
    return out;
}

std::vector<float> lerp_timestep_table(const std::vector<float> &table, const float *timesteps, int count) {
    if (table.size() % 8 || table.size() < 16) fail("AdaLN timestep table must be [N,8]");
    const int n = int(table.size() / 8);
    std::vector<float> out(size_t(3) * 8);
    for (int q = 0; q < 3; ++q) {
        const float t = count ? timesteps[std::min(q, count - 1)] : 0.0f;
        const float pos = std::clamp(t, 0.0f, 1.0f) * (n - 1);
        const int i0 = std::min(int(std::floor(pos)), n - 2);
        const float frac = pos - i0;
        for (int j = 0; j < 8; ++j)
            out[size_t(q) * 8 + j] = table[size_t(i0) * 8 + j] +
                                    frac * (table[size_t(i0 + 1) * 8 + j] - table[size_t(i0) * 8 + j]);
    }
    return out;
}

std::vector<uint16_t> block_adaln(const std::vector<uint16_t> &adaln_w, const std::vector<uint16_t> &adaln_b,
                                  const std::vector<float> &t_emb, int blocks, int slots) {
    const size_t rows = size_t(blocks) * slots * 6 * kHidden;
    if (adaln_w.size() != rows * 8 || adaln_b.size() != rows || t_emb.size() != 24)
        fail("block AdaLN parameter shape mismatch");
    std::vector<uint16_t> out(3 * rows);  // three timestep slots, each blocks*slots*6 rows
    std::vector<float> w(adaln_w.size()), b(adaln_b.size());
    for (size_t i = 0; i < w.size(); ++i) w[i] = bf16_to_f32(adaln_w[i]);
    for (size_t i = 0; i < b.size(); ++i) b[i] = bf16_to_f32(adaln_b[i]);
    for (int q = 0; q < 3; ++q)
        for (size_t r = 0; r < rows; ++r) {
            float acc = b[r];
            for (int j = 0; j < 8; ++j) acc += t_emb[size_t(q) * 8 + j] * w[r * 8 + j];
            out[size_t(q) * rows + r] = f32_to_bf16(acc);
        }
    return out;
}

std::vector<uint16_t> final_adaln(const std::vector<uint16_t> &adaln_w, const std::vector<uint16_t> &adaln_b,
                                  const std::vector<float> &t_emb) {
    const size_t rows = size_t(2) * kHidden;
    if (adaln_w.size() != rows * 8 || adaln_b.size() != rows || t_emb.size() != 24)
        fail("final AdaLN parameter shape mismatch");
    // Kernel inputs are shift [3,H] followed by scale [3,H].  The parameter
    // rows themselves are [shift(H), scale(H)].
    std::vector<uint16_t> out(3 * rows);
    for (int q = 0; q < 3; ++q)
        for (int param = 0; param < 2; ++param)
            for (int i = 0; i < kHidden; ++i) {
                const size_t r = size_t(param) * kHidden + i;
                float acc = bf16_to_f32(adaln_b[r]);
                for (int j = 0; j < 8; ++j)
                    acc += t_emb[size_t(q) * 8 + j] * bf16_to_f32(adaln_w[r * 8 + j]);
                out[(size_t(param) * 3 + q) * kHidden + i] = f32_to_bf16(acc);
            }
    return out;
}

namespace {

std::vector<uint16_t> rotary_tables(const std::vector<std::array<double, 3>> &ids, bool sine) {
    std::vector<uint16_t> out(size_t(ids.size()) * 24);
    for (size_t r = 0; r < ids.size(); ++r)
        for (int a = 0; a < 3; ++a)
            for (int i = 0; i < 8; ++i) {
                const double inv = 1.0 / std::pow(100.0, double(i) / 8.0);
                const double angle = 2.0 * kPi * ids[r][a] * inv;
                out[r * 24 + a * 8 + i] = f16_from_f32(float(sine ? std::sin(angle) : std::cos(angle)));
            }
    return out;
}

struct GroupItem {
    std::vector<int32_t> rows, kv;
    int step = 0;
};
struct Group {
    int block = 0, width = 0, kv_width = 0, step = 0;
    std::vector<GroupItem> entries;
};

}  // namespace

SolGeometry build_sol_geometry(int T, int H, int W, int band_rows) {
    if (T <= 0 || H <= 0 || W <= 0 || band_rows <= 0) fail("invalid Sol geometry");
    SolGeometry g;
    g.T = T;
    g.H = H;
    g.W = W;
    g.HW = H * W;
    g.band_rows = band_rows;
    g.nb = ceil_div(T, kSolBlock);
    g.starts.resize(g.nb + 1);
    for (int b = 0; b <= g.nb; ++b) g.starts[b] = std::min(b * kSolBlock, T) * g.HW + b * kSolGlobal;
    g.real_rows.resize(g.nb);
    g.extent.resize(g.nb);
    for (int b = 0; b < g.nb; ++b) {
        g.real_rows[b] = g.starts[b + 1] - g.starts[b];
        g.extent[b] = ceil_div(g.real_rows[b], band_rows) * band_rows;
        g.slot_pad = std::max(g.slot_pad, g.extent[b]);
    }
    for (int e : g.extent) g.pad_rows += e;
    g.ring_rows = kSolRing * g.slot_pad;

    for (int b = 0; b < g.nb; ++b) {
        const int t0 = b * kSolBlock, t1 = std::min(t0 + kSolBlock, T);
        for (int t = t0; t < t1; ++t) {
            const int base = g.starts[b] + (t - t0) * g.HW;
            for (int yx = 0; yx < g.HW; ++yx) {
                g.token_rows.push_back(base + yx);
                g.token_src.push_back(t * g.HW + yx);
            }
        }
    }
    for (int b = 0; b < g.nb; ++b) {
        for (int r = g.starts[b + 1] - kSolGlobal; r < g.starts[b + 1]; ++r) g.global_rows.push_back(r);
        g.frames_per_block.push_back(std::max(0, (std::min((b + 1) * kSolBlock, T) - b * kSolBlock) * 4 - 3));
        g.frames += g.frames_per_block.back();
    }
    auto ring_abs = [&](int b, int row) { return (b % kSolRing) * g.slot_pad + (row - g.starts[b]); };
    for (int b = 0; b < g.nb; ++b)
        for (int r = g.starts[b + 1] - kSolGlobal; r < g.starts[b + 1]; ++r) g.gslot.push_back(ring_abs(b, r));

    for (int shift_index = 0; shift_index < 2; ++shift_index) {
        const int s = shift_index == 0 ? 0 : kSolWindow / 2;
        const int st = shift_index == 0 ? 0 : kSolTimeShift;
        SolShift sh;
        sh.windows_at.resize(g.nb);
        sh.blocks_at.resize(g.nb);
        sh.perm.resize(g.nb);
        for (int b = 0; b < g.nb; ++b) sh.perm[b].assign(g.extent[b], 0);
        sh.global_off.assign(g.nb, 0);

        std::vector<std::array<double, 3>> ids(g.pad_rows, {0, 0, 0});
        for (size_t i = 0; i < g.token_rows.size(); ++i) {
            const int src = g.token_src[i];
            const int t = src / g.HW, yx = src % g.HW, y = yx / W, x = yx % W;
            auto axis = [](int n, int o, int m) { return (double((n + o) % m) + 0.5) / m * 2.0 - 1.0; };
            ids[g.token_rows[i]] = {axis(t, st, kSolBlock), axis(y, s, kSolWindow), axis(x, s, kSolWindow)};
        }
        sh.cos_f16 = rotary_tables(ids, false);
        sh.sin_f16 = rotary_tables(ids, true);

        std::vector<Group> groups;
        std::vector<int> done_at(g.nb, 0);
        auto find_group = [&](int c, int width, int kv, int step) -> Group & {
            for (auto &gr : groups)
                if (gr.block == c && gr.width == width && gr.kv_width == kv && gr.step == step) return gr;
            groups.push_back({c, width, kv, step, {}});
            return groups.back();
        };
        for (auto [t_lo, t_hi] : spans(T, st, kSolBlock)) {
            std::vector<int> blocks = {t_lo / kSolBlock, (t_hi - 1) / kSolBlock};
            std::sort(blocks.begin(), blocks.end());
            blocks.erase(std::unique(blocks.begin(), blocks.end()), blocks.end());
            const int step = blocks.back();
            std::vector<int32_t> kv_glob;
            for (int c : blocks)
                for (int gg = g.starts[c + 1] - kSolGlobal; gg < g.starts[c + 1]; ++gg)
                    kv_glob.push_back(ring_abs(c, gg));
            for (auto [y_lo, y_hi] : spans(H, s, kSolWindow))
                for (auto [x_lo, x_hi] : spans(W, s, kSolWindow)) {
                    std::vector<int32_t> full;
                    std::vector<std::pair<int, std::vector<int32_t>>> parts;
                    for (int c : blocks) {
                        const int tt0 = std::max(t_lo, c * kSolBlock);
                        const int tt1 = std::min({t_hi, (c + 1) * kSolBlock, T});
                        std::vector<int32_t> rows;
                        for (int tt = tt0; tt < tt1; ++tt)
                            for (int y = y_lo; y < y_hi; ++y)
                                for (int x = x_lo; x < x_hi; ++x)
                                    rows.push_back(ring_abs(c, g.starts[c] + (tt - c * kSolBlock) * g.HW +
                                                                   y * W + x));
                        full.insert(full.end(), rows.begin(), rows.end());
                        parts.emplace_back(c, std::move(rows));
                    }
                    std::vector<int32_t> kv = full;
                    kv.insert(kv.end(), kv_glob.begin(), kv_glob.end());
                    for (auto &[c, rows] : parts)
                        find_group(c, int(rows.size()), int(kv.size()), step).entries.push_back(
                            {rows, kv, step});
                }
            for (int c : blocks) done_at[c] = std::max(done_at[c], blocks.back());
        }
        for (int b = 0; b < g.nb; ++b)
            for (int c = 0; c < g.nb; ++c)
                if (done_at[c] == b) sh.blocks_at[b].push_back(c);

        // Python builds groups in insertion order, then stable-sorts by the owner block.
        std::stable_sort(groups.begin(), groups.end(), [](const Group &a, const Group &b) { return a.block < b.block; });
        std::vector<int> off(g.nb, 0);
        for (auto &gr : groups) {
            for (size_t start = 0; start < gr.entries.size(); start += 64) {
                const int nw = int(std::min<size_t>(64, gr.entries.size() - start));
                SolWindowBatch batch;
                batch.n_w = nw;
                batch.width = gr.width;
                batch.kv_width = gr.kv_width;
                batch.out_off = off[gr.block];
                batch.block = gr.block;
                for (int w = 0; w < nw; ++w) {
                    const auto &entry = gr.entries[start + w];
                    batch.q_idx.insert(batch.q_idx.end(), entry.rows.begin(), entry.rows.end());
                    batch.kv_idx.insert(batch.kv_idx.end(), entry.kv.begin(), entry.kv.end());
                }
                off[gr.block] += nw * gr.width;
                for (int w = 0; w < nw; ++w) {
                    const auto &rows = gr.entries[start + w].rows;
                    for (int i = 0; i < gr.width; ++i) {
                        const int slot_row = rows[i] - (gr.block % kSolRing) * g.slot_pad;
                        if (slot_row < 0 || slot_row >= g.extent[gr.block]) fail("Sol scratch row out of range");
                        sh.perm[gr.block][slot_row] = batch.out_off + w * gr.width + i;
                    }
                }
                sh.windows_at[gr.step].push_back(std::move(batch));
            }
        }
        for (int b = 0; b < g.nb; ++b) {
            sh.global_off[b] = off[b];
            off[b] += kSolGlobal;
            for (int i = 0; i < kSolGlobal; ++i) {
                const int slot_row = (g.starts[b + 1] - kSolGlobal + i) - g.starts[b];
                sh.perm[b][slot_row] = sh.global_off[b] + i;
            }
        }
        for (int b = 0; b < g.nb; ++b) {
            std::vector<int32_t> seen(sh.perm[b].begin(), sh.perm[b].begin() + g.real_rows[b]);
            std::sort(seen.begin(), seen.end());
            for (int i = 0; i < g.real_rows[b]; ++i)
                if (seen[i] != i) fail("Sol perm does not cover block rows exactly once");
        }
        g.shifts.push_back(std::move(sh));
    }
    return g;
}

int audio_padded_steps(int audio_t) {
    if (audio_t <= 0) fail("audio_t must be positive");
    return ceil_div(audio_t, kAudioMaxLatentSteps) * kAudioMaxLatentSteps;
}

std::vector<AudioChunk> audio_chunk_plan(int audio_t) {
    const int steps = audio_padded_steps(audio_t);
    std::vector<AudioChunk> out;
    auto add = [&](int c0, int c1) {
        AudioChunk c;
        c.c0 = c0;
        c.c1 = c1;
        c.a = std::max(0, c0 - kAudioHalo);
        c.b = std::min(steps, c1 + kAudioHalo);
        out.push_back(c);
    };
    if (steps <= 2 * kAudioMaxLatentSteps) {
        for (int c0 = 0; c0 < steps; c0 += kAudioMaxLatentSteps) add(c0, std::min(steps, c0 + kAudioMaxLatentSteps));
        return out;
    }
    // Longer clips: the decoder kernels exist for a full chunk with a halo on one side. Interior chunks need a
    // halo on both sides, so they keep a narrower centre and their span has that same length.
    const int inner = kAudioMaxLatentSteps - kAudioHalo, last = steps - kAudioMaxLatentSteps;
    add(0, kAudioMaxLatentSteps);
    for (int c0 = kAudioMaxLatentSteps; c0 < last; c0 += inner) {
        const int start = std::min(c0, last - inner);
        add(start, start + inner);
    }
    add(last, steps);
    return out;
}

}  // namespace axd::vhost
