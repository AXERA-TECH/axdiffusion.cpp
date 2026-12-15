// Low-memory serving: frozen device slabs with a stack-style bump allocator.
//
// Device memory has no compaction: allocating and freeing multi-GiB weight sets in turn leaves holes that later
// allocations cannot use. An Arena takes its slabs once and never returns them; a phase (text encoder, DiT, VAE)
// places its weights and work buffers with alloc() and the whole phase is dropped at once with reset_to(mark).
// Only one phase is live at a time, so a stack is all the bookkeeping that is needed.
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "npu.hpp"

namespace axd {

class Arena {
public:
    // Per-slab cursors, as returned by mark().
    using Mark = std::vector<size_t>;

    // `bytes` of device memory in slabs of at most `slab_bytes` (0: as large as the backend allows).
    Arena(std::string name, size_t bytes, size_t slab_bytes = 0);
    Arena(const Arena &) = delete;
    Arena &operator=(const Arena &) = delete;

    // A range at the bump cursor. It never spans two slabs; running out is an error, never a fallback.
    Buf alloc(size_t n, size_t align = 256);

    Mark mark() const { return cursors_; }
    // Rewind to an earlier mark. Every launch that reads or writes the dropped ranges must have finished
    // (Stream::sync) and no reader thread may still be filling them.
    void reset_to(const Mark &m);
    // Make the current cursors the floor that reset() and reset_to() respect (what stays for the process life).
    void freeze_floor() { floor_ = cursors_; }
    void reset() { reset_to(floor_); }

    const std::string &name() const { return name_; }
    size_t capacity() const;
    size_t used() const;
    size_t peak() const { return peak_; }  // highest used() seen
    size_t largest_free() const;
    size_t slabs() const { return slabs_.size(); }

private:
    std::string name_;
    std::vector<DeviceBuffer> slabs_;
    Mark cursors_, floor_;
    size_t peak_ = 0;
};

}  // namespace axd
