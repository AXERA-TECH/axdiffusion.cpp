// Host stand-in for the NPU wrapper (npu.hpp): device memory is ordinary memory, so the backend-independent
// runtime pieces (arena, layer streaming, tensor banks placed in an arena) can be tested without a board.
#include <atomic>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <unistd.h>

#include "arena.hpp"
#include "common.hpp"
#include "npu.hpp"

namespace axd {

size_t g_fake_max_block = 0;      // tests set this to exercise the multi-slab path
std::atomic<size_t> g_fake_live_bytes{0};    // device bytes currently allocated
std::atomic<size_t> g_fake_allocations{0};   // DeviceBuffer constructions so far
std::atomic<int> g_fake_read_delay_us{0};    // slow disk
std::atomic<int> g_fake_fail_read_after{-1}; // fail the n-th read from now (-1: never)

void Runtime::bind_current_thread() {}

Buf Buf::view(size_t offset, size_t n) const {
    if (offset + n > size) fail("device buffer view out of range");
    return Buf(static_cast<uint8_t *>(ptr) + offset, n);
}
void Buf::upload(const void *host, size_t n, size_t offset) const {
    if (offset + n > size) fail("upload larger than device buffer");
    std::memcpy(static_cast<uint8_t *>(ptr) + offset, host, n);
}
void Buf::download(void *host, size_t n, size_t offset) const {
    if (offset + n > size) fail("download larger than device buffer");
    std::memcpy(host, static_cast<uint8_t *>(ptr) + offset, n);
}
void Buf::copy_from(const Buf &src, size_t n, size_t dst_offset, size_t src_offset) const {
    std::memmove(static_cast<uint8_t *>(ptr) + dst_offset, static_cast<uint8_t *>(src.ptr) + src_offset, n);
}
void Buf::fill_zero() const { std::memset(ptr, 0, size); }

DeviceBuffer::DeviceBuffer(size_t size, const std::string &name) : size_(size) {
    if (g_fake_max_block && size > g_fake_max_block) fail("device buffer " + name + " is larger than one block");
    // page aligned, like real device memory
    if (::posix_memalign(&ptr_, 4096, size ? size : 1) != 0) fail("out of host memory");
    g_fake_live_bytes += size;
    ++g_fake_allocations;
}
DeviceBuffer::~DeviceBuffer() {
    if (ptr_) g_fake_live_bytes -= size_;
    std::free(ptr_);
}
DeviceBuffer::DeviceBuffer(DeviceBuffer &&o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
}
DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&o) noexcept {
    if (this != &o) {
        if (ptr_) g_fake_live_bytes -= size_;
        std::free(ptr_);
        ptr_ = o.ptr_;
        size_ = o.size_;
        o.ptr_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

size_t device_max_block() { return g_fake_max_block; }

void device_read_file(const Buf &dst, int fd, uint64_t offset, size_t n) {
    if (n > dst.size) fail("device_read_file: range larger than the device buffer");
    if (g_fake_fail_read_after >= 0 && g_fake_fail_read_after.fetch_sub(1) == 0) fail("injected read failure");
    if (int us = g_fake_read_delay_us) ::usleep(useconds_t(us));
    auto *d = static_cast<uint8_t *>(dst.ptr);
    for (size_t done = 0; done < n;) {
        ssize_t r = ::pread(fd, d + done, n - done, off_t(offset + done));
        if (r <= 0) fail("weight file read failed: errno " + std::to_string(errno));
        done += size_t(r);
    }
}

// TensorBank: the same logic as the real backends, with device_read_file as the file path.
void TensorBank::add(const std::string &name, const void *src, size_t size) {
    if (allocated_) fail("tensor bank " + name_ + " already materialized");
    size_t offset = (total_ + 255) / 256 * 256;
    pending_.push_back({name, offset, src, size});
    specs_.push_back(pending_.back());
    total_ = offset + size;
}
void TensorBank::add_file(const std::string &name, int fd, uint64_t file_offset, size_t size) {
    if (allocated_) fail("tensor bank " + name_ + " already materialized");
    size_t offset = (total_ + 255) / 256 * 256;
    pending_.push_back({name, offset, nullptr, size, fd, file_offset});
    specs_.push_back(pending_.back());
    total_ = offset + size;
}
void TensorBank::place_in(Arena &arena) {
    if (allocated_) fail("tensor bank " + name_ + " already materialized");
    arena_ = &arena;
}
void TensorBank::allocate() {
    if (allocated_) return;
    allocated_ = true;
    if (arena_) {
        for (auto &p : pending_) entries_[p.name] = arena_->alloc(p.size, 256);
        return;
    }
    storage_.emplace_back(total_, name_);
    Buf all = storage_.front().buf();
    for (auto &p : pending_) entries_[p.name] = all.view(p.offset, p.size);
}
void TensorBank::unload() {
    if (!arena_) fail("tensor bank " + name_ + " is not placed in an arena");
    entries_.clear();
    pending_ = specs_;
    allocated_ = false;
}

void TensorBank::fill() { materialize(); }
void TensorBank::materialize() {
    allocate();
    for (auto &p : pending_) {
        const Buf dst = entries_.at(p.name);
        if (p.src) dst.upload(p.src, p.size);
        else if (p.fd >= 0) device_read_file(dst, p.fd, p.file_offset, p.size);
    }
    pending_.clear();
}
Buf TensorBank::get(const std::string &name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) fail("tensor '" + name + "' not found in bank " + name_);
    return it->second;
}

}  // namespace axd
