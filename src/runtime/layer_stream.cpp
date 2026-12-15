#include "layer_stream.hpp"

#include "direct_io.hpp"

#include <algorithm>
#include <atomic>

#include "common.hpp"

namespace axd {

namespace {
constexpr size_t kJob = kDirectChunk;
}

LayerStreamer::LayerStreamer(Arena &arena, std::vector<Layer> layers, unsigned io_threads)
    : layers_(std::move(layers)), io_threads_(std::max(1u, io_threads)) {
    if (layers_.empty()) fail("layer streamer needs at least one layer");
    for (auto &layer : layers_)
        for (auto &r : layer) slot_bytes_ = std::max(slot_bytes_, r.slot_offset + r.size);
    if (slot_bytes_ == 0) fail("layer streamer: layers are empty");
    for (auto &s : slots_) s = arena.alloc(slot_bytes_, 4096);
}

LayerStreamer::~LayerStreamer() {
    try {
        finish();
    } catch (...) {
    }
}

void LayerStreamer::start(int passes) {
    finish();
    if (passes < 1) fail("layer streamer: passes must be positive");
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = false;
        error_.clear();
        slot_seq_[0] = slot_seq_[1] = -1;
        slot_free_[0] = slot_free_[1] = true;
        next_seq_ = 0;
        held_seq_ = -1;
        total_seq_ = long(passes) * long(layers_.size());
    }
    thread_ = std::thread(&LayerStreamer::io_loop, this, total_seq_);
}

void LayerStreamer::read_layer(const Layer &layer, const Buf &slot) {
    struct Job {
        Buf dst;
        int fd;
        uint64_t offset;
        size_t n;
    };
    std::vector<Job> jobs;
    for (auto &r : layer)
        for (size_t o = 0; o < r.size; o += kJob) {
            const size_t n = std::min(kJob, r.size - o);
            jobs.push_back({slot.view(r.slot_offset + o, n), r.fd, r.file_offset + o, n});
        }
    std::atomic<size_t> next{0};
    std::string error;
    std::mutex error_mu;
    auto worker = [&] {
        try {
            Runtime::bind_current_thread();
            for (size_t i; (i = next++) < jobs.size();) device_read_file(jobs[i].dst, jobs[i].fd, jobs[i].offset, jobs[i].n);
        } catch (const std::exception &e) {
            std::lock_guard<std::mutex> lk(error_mu);
            if (error.empty()) error = e.what();
            next = jobs.size();
        }
    };
    const unsigned n = unsigned(std::min<size_t>(io_threads_, jobs.size()));
    std::vector<std::thread> pool;
    for (unsigned t = 1; t < n; ++t) pool.emplace_back(worker);
    worker();
    for (auto &t : pool) t.join();
    if (!error.empty()) fail(error);
}

void LayerStreamer::io_loop(long total) {
    try {
        Runtime::bind_current_thread();
        for (long seq = 0; seq < total; ++seq) {
            const int s = int(seq & 1);
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return stop_ || slot_free_[s]; });
                if (stop_) return;
                slot_free_[s] = false;
            }
            const double t0 = now_s();
            read_layer(layers_[size_t(seq % long(layers_.size()))], slots_[s]);
            {
                std::lock_guard<std::mutex> lk(mu_);
                io_s_ += now_s() - t0;
                ++layers_read_;
                slot_seq_[s] = seq;
            }
            cv_.notify_all();
        }
    } catch (const std::exception &e) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            error_ = e.what();
        }
        cv_.notify_all();
    }
}

Buf LayerStreamer::acquire(int layer) {
    std::unique_lock<std::mutex> lk(mu_);
    if (held_seq_ >= 0) fail("layer streamer: the previous layer was not released");
    if (next_seq_ >= total_seq_) fail("layer streamer: no pass in progress (call start)");
    const long seq = next_seq_;
    if (layer != int(seq % long(layers_.size())))
        fail("layer streamer: layers must be taken in order (asked for " + std::to_string(layer) + ", next is " +
             std::to_string(seq % long(layers_.size())) + ")");
    const int s = int(seq & 1);
    const double t0 = now_s();
    cv_.wait(lk, [&] { return !error_.empty() || slot_seq_[s] == seq; });
    wait_s_ += now_s() - t0;
    if (!error_.empty()) fail("layer streamer: reading layer " + std::to_string(layer) + " failed: " + error_);
    held_seq_ = seq;
    ++next_seq_;
    return slots_[s];
}

void LayerStreamer::release(int layer) {
    {
        std::lock_guard<std::mutex> lk(mu_);
        if (held_seq_ < 0 || layer != int(held_seq_ % long(layers_.size())))
            fail("layer streamer: release of a layer that is not held");
        slot_free_[held_seq_ & 1] = true;
        held_seq_ = -1;
    }
    cv_.notify_all();
}

void LayerStreamer::finish() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    std::lock_guard<std::mutex> lk(mu_);
    held_seq_ = -1;
    next_seq_ = total_seq_ = 0;
}

}  // namespace axd
