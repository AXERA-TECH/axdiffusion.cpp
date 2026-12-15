// Low-memory serving: stream per-layer weights from disk through two fixed device slots.
//
// A layered model (DiT blocks) runs its layers in order, and the same kernel serves every layer with the layer's
// weights bound as inputs. Instead of keeping all layers resident, two slots hold "the layer that is running" and
// "the next one": a background thread reads layer i+1 from disk while the NPU computes layer i, so the read is
// hidden behind the compute. Both slots come from an Arena; nothing is allocated or freed while streaming.
#pragma once

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "arena.hpp"
#include "npu.hpp"

namespace axd {

class LayerStreamer {
public:
    // One file range of a layer and where it goes inside the slot.
    struct Range {
        int fd = -1;
        uint64_t file_offset = 0;
        size_t size = 0;
        size_t slot_offset = 0;
    };
    using Layer = std::vector<Range>;

    // The two slots (each as large as the largest layer) are taken from `arena` here.
    LayerStreamer(Arena &arena, std::vector<Layer> layers, unsigned io_threads = 4);
    ~LayerStreamer();
    LayerStreamer(const LayerStreamer &) = delete;
    LayerStreamer &operator=(const LayerStreamer &) = delete;

    // Start reading ahead for `passes` runs over all layers (one pass per sampling step). Layers are then taken
    // strictly in order with acquire()/release(); the read-ahead continues from the last layer of one pass into
    // the first layer of the next.
    void start(int passes = 1);
    // Wait until `layer` (the next one in order) is in its slot and return the slot.
    Buf acquire(int layer);
    // Give the slot back to the reader. The launches that read it must have finished (Stream::sync).
    void release(int layer);
    // Stop the reader. Safe to call at any point; required before the arena is rewound.
    void finish();

    size_t slot_bytes() const { return slot_bytes_; }
    int layers() const { return int(layers_.size()); }
    // Totals since construction.
    double wait_seconds() const { return wait_s_; }  // acquire() blocked on the disk
    double io_seconds() const { return io_s_; }
    uint64_t layers_read() const { return layers_read_; }

private:
    void io_loop(long total);
    void read_layer(const Layer &layer, const Buf &slot);

    std::vector<Layer> layers_;
    unsigned io_threads_;
    size_t slot_bytes_ = 0;
    Buf slots_[2];

    std::mutex mu_;
    std::condition_variable cv_;
    std::thread thread_;
    bool stop_ = false;
    std::string error_;
    long slot_seq_[2] = {-1, -1};  // sequence number held (ready) in each slot
    bool slot_free_[2] = {true, true};
    long next_seq_ = 0, total_seq_ = 0;  // next sequence number to hand out
    long held_seq_ = -1;                 // acquired and not yet released
    double wait_s_ = 0, io_s_ = 0;
    uint64_t layers_read_ = 0;
};

}  // namespace axd
