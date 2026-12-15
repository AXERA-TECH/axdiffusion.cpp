// Qwen3-VL text tower on the NPU: token embedding + the first N decoder layers, returning the
// un-normalized hidden state (MiniMax-H3 conditions on hidden_states[50]).
#pragma once

#include <array>
#include <cstdint>
#include <map>
#include <string>
#include <memory>
#include <vector>

#include "layer_stream.hpp"
#include "model_dir.hpp"
#include "npu.hpp"
#include "safetensors.hpp"

namespace axd {

constexpr int kTextDim = 5120;
constexpr int kTextLayers = 50;
constexpr int kTextHeadDim = 128;
constexpr int kTextPage = 256;
constexpr int kTextPages = 32;       // paged kernels: KV cache capacity (8192 tokens)

struct TextWeights {
    std::unique_ptr<TensorBank> embed_bank;           // "weight": [vocab,5120] bf16
    std::vector<std::unique_ptr<TensorBank>> layers;  // kernel input name -> buffer
    // Low-memory serving: `layers` stays empty. The embedding is placed in an arena and loaded per request, and
    // the 50 layer files are streamed through two arena slots while the encoder runs.
    std::vector<std::unique_ptr<SafeTensors>> files;  // kept open for reloads and streaming
    struct Range {
        size_t offset = 0, size = 0;  // inside the slot
    };
    std::vector<LayerStreamer::Layer> layer_ranges;          // file ranges of each layer
    std::vector<std::map<std::string, Range>> layer_index;   // kernel input name -> place in the slot
    std::unique_ptr<LayerStreamer> stream;                    // exists between begin_stream() and end_stream()
    size_t stream_bytes() const;                              // arena bytes begin_stream() takes
    void begin_stream(Arena &arena, unsigned io_threads = 6);
    void end_stream();
};
// deferred: the weights are only described. The caller places embed_bank in an arena and materializes it; the
// layers are read by the streamer.
std::unique_ptr<TextWeights> load_text_weights(const ModelDir &dir, bool deferred = false);

// Vision features injected into the text stream (Qwen3-VL image tokens): rows are global token indices in
// presentation order; merger / deepstack[k] are [rows.size(),5120] bf16. merger replaces the token embedding,
// deepstack[k] is added to the input of decoder layer k+1.
struct TextVision {
    std::vector<int32_t> rows;
    const uint16_t *merger = nullptr;
    const uint16_t *deepstack[3] = {nullptr, nullptr, nullptr};
};

class TextEncoder {
public:
    TextEncoder(const ModelDir &dir, const TextWeights &w);
    ~TextEncoder();
    // ids: token ids; mrope: optional [n][3] Qwen M-RoPE positions (default: i,i,i); vision: optional image rows.
    // Returns hidden_states[50] as [n,5120] bf16 words.
    std::vector<uint16_t> encode(const std::vector<int32_t> &ids, const std::vector<std::array<int32_t, 3>> *mrope = nullptr,
                                 const TextVision *vision = nullptr);
    int max_tokens() const { return kTextPage * kTextPages; }
    bool supports_vision() const { return attn_deepstack_ != nullptr; }

private:
    const TextWeights &w_;
    std::unique_ptr<Model> vocab_, attn_, mlp_, attn_deepstack_;
    std::unique_ptr<Stream> stream_;
    // paged state: every page's hidden rows, per-page control inputs, the shared KV cache, deepstack pages
    DeviceBuffer pages_x_, pages_attn_, page_ctrl_, kv_cache_, kv_page_out_, deepstack_;
    size_t deepstack_pages_ = 0;
    DeviceBuffer cos_, sin_, indices_, zero_;
};

}  // namespace axd
