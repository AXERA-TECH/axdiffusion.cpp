#include "arena.hpp"

#include <algorithm>

#include "common.hpp"

namespace axd {

Arena::Arena(std::string name, size_t bytes, size_t slab_bytes) : name_(std::move(name)) {
    if (bytes == 0) fail("arena " + name_ + ": size must be positive");
    const size_t limit = device_max_block();
    if (slab_bytes == 0 || (limit && slab_bytes > limit)) slab_bytes = limit ? limit : bytes;
    slab_bytes = std::max<size_t>(slab_bytes / 4096 * 4096, 4096);
    for (size_t left = bytes; left;) {
        const size_t n = std::min(left, slab_bytes);
        slabs_.emplace_back(n, name_);
        left -= n;
    }
    cursors_.assign(slabs_.size(), 0);
    floor_ = cursors_;
}

Buf Arena::alloc(size_t n, size_t align) {
    if (align == 0 || (align & (align - 1))) fail("arena " + name_ + ": alignment must be a power of two");
    for (size_t i = 0; i < slabs_.size(); ++i) {
        const size_t at = (cursors_[i] + align - 1) / align * align;
        if (at + n <= slabs_[i].size()) {
            cursors_[i] = at + n;
            peak_ = std::max(peak_, used());
            return slabs_[i].buf().view(at, n);
        }
    }
    fail("arena " + name_ + " is full: need " + std::to_string(n) + " B, largest free run " +
         std::to_string(largest_free()) + " B of " + std::to_string(capacity()) + " B");
}

void Arena::reset_to(const Mark &m) {
    if (m.size() != cursors_.size()) fail("arena " + name_ + ": mark does not belong to this arena");
    for (size_t i = 0; i < m.size(); ++i) {
        if (m[i] < floor_[i]) fail("arena " + name_ + ": mark is below the frozen floor");
        if (m[i] > slabs_[i].size()) fail("arena " + name_ + ": mark is beyond the slab");
    }
    cursors_ = m;
}

size_t Arena::capacity() const {
    size_t n = 0;
    for (auto &s : slabs_) n += s.size();
    return n;
}

size_t Arena::used() const {
    size_t n = 0;
    for (size_t c : cursors_) n += c;
    return n;
}

size_t Arena::largest_free() const {
    size_t n = 0;
    for (size_t i = 0; i < slabs_.size(); ++i) n = std::max(n, slabs_[i].size() - cursors_[i]);
    return n;
}

}  // namespace axd
