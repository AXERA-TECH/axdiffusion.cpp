// Native backend of the NPU wrapper: runs on the chip itself through ax_engine / ax_sys (no AXCL host runtime).
// Same interface as npu.cpp. Device buffers are cached CMM mappings: a Buf pointer is the CPU virtual address,
// the physical address the engine needs is looked up from the allocation it belongs to.
#include "npu.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <thread>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#include <cstdio>
#include <cstring>

#include "ax_engine_api.h"
#include "ax_sys_api.h"
#include "arena.hpp"
#include "common.hpp"

namespace axd {

namespace {

void check(int rc, const std::string &what) {
    if (rc != 0) {
        char hex[32];
        snprintf(hex, sizeof(hex), "0x%x", unsigned(rc));
        fail(what + " failed: " + hex);
    }
}

constexpr size_t kCopyChunk = 16u << 20;
constexpr size_t kLine = 64;
// One CMM block stays below 4 GiB (older board libraries take 32-bit sizes).
constexpr size_t kMaxBlock = (size_t(4) << 30) - 4096;
constexpr size_t kBankChunk = size_t(2) << 30;

struct Block {
    uint64_t phys;
    size_t size;
};
std::shared_mutex g_blocks_mu;
std::map<uintptr_t, Block> g_blocks;  // virtual base -> block

uint64_t phys_of(const void *p, size_t n, const std::string &what) {
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    std::shared_lock<std::shared_mutex> lk(g_blocks_mu);
    auto it = g_blocks.upper_bound(a);
    if (it == g_blocks.begin()) fail(what + ": address is not a device buffer");
    --it;
    if (a + n > it->first + it->second.size) fail(what + ": range leaves its device buffer");
    return it->second.phys + (a - it->first);
}

// CPU access to memory the NPU also reads and writes: drop the cached lines before touching it (so partial lines
// are reloaded with what the NPU wrote), write the lines back after changing it.
void cpu_begin(void *p, size_t n) {
    if (!n) return;
    uintptr_t a = reinterpret_cast<uintptr_t>(p), b = (a + n + kLine - 1) / kLine * kLine;
    a = a / kLine * kLine;
    void *q = reinterpret_cast<void *>(a);
    AX_SYS_MinvalidateCache(phys_of(q, 1, "invalidate"), q, AX_U32(b - a));
}
void cpu_end_write(void *p, size_t n) {
    if (!n) return;
    uintptr_t a = reinterpret_cast<uintptr_t>(p), b = (a + n + kLine - 1) / kLine * kLine;
    a = a / kLine * kLine;
    void *q = reinterpret_cast<void *>(a);
    AX_SYS_MflushCache(phys_of(q, 1, "flush"), q, AX_U32(b - a));
}

void drop_cache(int fd, uint64_t offset, size_t n) { ::posix_fadvise(fd, off_t(offset), off_t(n), POSIX_FADV_DONTNEED); }

bool g_runtime_up = false;

}  // namespace

// ---------------------------------------------------------------- Runtime
Runtime::Runtime(int device) : device_(device) {
    if (device != 0) fail("NPU device index out of range");
    check(AX_SYS_Init(), "AX_SYS_Init");
    AX_ENGINE_NPU_ATTR_T attr;
    std::memset(&attr, 0, sizeof(attr));
    attr.eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE;
    check(AX_ENGINE_Init(&attr), "AX_ENGINE_Init");
    g_runtime_up = true;
}

void Runtime::bind_current_thread() {}
void Runtime::bind_thread() const {}

Runtime::~Runtime() {
    AX_ENGINE_Deinit();
    AX_SYS_Deinit();
    g_runtime_up = false;
}

void Runtime::cmm(size_t &used, size_t &total) const {
    used = total = 0;
    FILE *f = fopen("/proc/ax_proc/mem_cmm_info", "r");
    if (!f) return;
    char line[512];
    while (fgets(line, sizeof(line), f)) {
        const char *t = strstr(line, "total size=");
        const char *u = strstr(line, "used=");
        if (t && u) {
            total = size_t(strtoull(t + 11, nullptr, 10)) << 10;
            used = size_t(strtoull(u + 5, nullptr, 10)) << 10;
        }
    }
    fclose(f);
}

// ---------------------------------------------------------------- Buf
Buf Buf::view(size_t offset, size_t n) const {
    if (offset + n > size) fail("device buffer view out of range");
    return Buf(static_cast<uint8_t *>(ptr) + offset, n);
}

void Buf::upload(const void *host, size_t n, size_t offset) const {
    if (offset + n > size) fail("upload larger than device buffer");
    auto *d = static_cast<uint8_t *>(ptr) + offset;
    auto *s = static_cast<const uint8_t *>(host);
    for (size_t done = 0; done < n;) {
        size_t step = std::min(kCopyChunk, n - done);
        cpu_begin(d + done, step);
        std::memcpy(d + done, s + done, step);
        cpu_end_write(d + done, step);
        done += step;
    }
}

void Buf::download(void *host, size_t n, size_t offset) const {
    if (offset + n > size) fail("download larger than device buffer");
    auto *s = static_cast<uint8_t *>(ptr) + offset;
    auto *d = static_cast<uint8_t *>(host);
    for (size_t done = 0; done < n;) {
        size_t step = std::min(kCopyChunk, n - done);
        cpu_begin(s + done, step);
        std::memcpy(d + done, s + done, step);
        done += step;
    }
}

void Buf::copy_from(const Buf &src, size_t n, size_t dst_offset, size_t src_offset) const {
    if (dst_offset + n > size || src_offset + n > src.size) fail("device copy out of range");
    auto *d = static_cast<uint8_t *>(ptr) + dst_offset;
    auto *s = static_cast<uint8_t *>(src.ptr) + src_offset;
    for (size_t done = 0; done < n;) {
        size_t step = std::min(kCopyChunk, n - done);
        cpu_begin(s + done, step);
        cpu_begin(d + done, step);
        std::memmove(d + done, s + done, step);
        cpu_end_write(d + done, step);
        done += step;
    }
}

void Buf::fill_zero() const {
    auto *d = static_cast<uint8_t *>(ptr);
    for (size_t done = 0; done < size;) {
        size_t step = std::min(kCopyChunk, size - done);
        cpu_begin(d + done, step);
        std::memset(d + done, 0, step);
        cpu_end_write(d + done, step);
        done += step;
    }
}

// ---------------------------------------------------------------- DeviceBuffer
DeviceBuffer::DeviceBuffer(size_t size, const std::string &name) : size_(size) {
    const size_t bytes = (std::max<size_t>(size, 1) + 4095) / 4096 * 4096;
    if (bytes > kMaxBlock) fail("device buffer " + name + " is larger than one CMM block (" + std::to_string(size) + " B)");
    AX_U64 phys = 0;
    void *virt = nullptr;
    std::string token = name.substr(0, 30);
    check(AX_SYS_MemAllocCached(&phys, &virt, bytes, 0x1000, reinterpret_cast<const AX_S8 *>(token.c_str())),
          "AX_SYS_MemAllocCached(" + name + ", " + std::to_string(size) + " B)");
    ptr_ = virt;
    std::unique_lock<std::shared_mutex> lk(g_blocks_mu);
    g_blocks[reinterpret_cast<uintptr_t>(virt)] = {phys, bytes};
}

namespace {
void free_block(void *p) {
    if (!p) return;
    uint64_t phys = 0;
    {
        std::unique_lock<std::shared_mutex> lk(g_blocks_mu);
        auto it = g_blocks.find(reinterpret_cast<uintptr_t>(p));
        if (it == g_blocks.end()) return;
        phys = it->second.phys;
        g_blocks.erase(it);
    }
    if (g_runtime_up) AX_SYS_MemFree(phys, p);
}
}  // namespace

DeviceBuffer::~DeviceBuffer() { free_block(ptr_); }

DeviceBuffer::DeviceBuffer(DeviceBuffer &&o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
}

DeviceBuffer &DeviceBuffer::operator=(DeviceBuffer &&o) noexcept {
    if (this != &o) {
        free_block(ptr_);
        ptr_ = o.ptr_;
        size_ = o.size_;
        o.ptr_ = nullptr;
        o.size_ = 0;
    }
    return *this;
}

size_t device_max_block() { return kMaxBlock; }

void device_read_file(const Buf &dst, int fd, uint64_t offset, size_t n) {
    if (n > dst.size) fail("device_read_file: range larger than the device buffer");
    // read straight into the device mapping, then write the cache lines back for the NPU
    auto *d = static_cast<uint8_t *>(dst.ptr);
    for (size_t done = 0; done < n;) {
        ssize_t r = ::pread(fd, d + done, n - done, off_t(offset + done));
        if (r <= 0) fail("weight file read failed: errno " + std::to_string(errno));
        done += size_t(r);
    }
    drop_cache(fd, offset, n);
    cpu_end_write(d, n);
}

// ---------------------------------------------------------------- TensorBank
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

void TensorBank::allocate() {
    if (allocated_) return;
    allocated_ = true;
    if (arena_) {
        for (auto &p : pending_) entries_[p.name] = arena_->alloc(p.size, 256);
        return;
    }
    // several blocks of about kBankChunk; an entry never straddles two blocks
    size_t i = 0;
    while (i < pending_.size() || storage_.empty()) {
        const size_t base = i < pending_.size() ? pending_[i].offset : 0;
        size_t j = i, end = base;
        while (j < pending_.size() && (j == i || pending_[j].offset + pending_[j].size - base <= kBankChunk)) {
            end = pending_[j].offset + pending_[j].size;
            ++j;
        }
        storage_.emplace_back(end - base, name_);
        Buf all = storage_.back().buf();
        for (size_t k = i; k < j; ++k) entries_[pending_[k].name] = all.view(pending_[k].offset - base, pending_[k].size);
        i = j;
        if (pending_.empty()) break;
    }
}

void TensorBank::place_in(Arena &arena) {
    if (allocated_) fail("tensor bank " + name_ + " already materialized");
    arena_ = &arena;
}

void TensorBank::unload() {
    if (!arena_) fail("tensor bank " + name_ + " is not placed in an arena");
    entries_.clear();
    pending_ = specs_;
    allocated_ = false;
}

void TensorBank::fill() {
    if (!pending_.empty()) materialize_parallel({this}, 1);
}

void TensorBank::materialize() {
    if (allocated_ && pending_.empty()) return;
    materialize_parallel({this}, 1);
}

void materialize_parallel(const std::vector<TensorBank *> &banks, unsigned threads) {
    struct Job {
        Buf dst;
        const uint8_t *src;
        int fd;
        uint64_t file_offset;
        size_t n;
    };
    constexpr size_t kJob = 16u << 20;
    std::vector<Job> jobs;
    for (auto *b : banks) {
        b->allocate();
        for (auto &p : b->pending_) {
            if (!p.src && p.fd < 0) continue;
            const Buf dst = b->entries_.at(p.name);
            for (size_t o = 0; o < p.size; o += kJob) {
                size_t n = std::min(kJob, p.size - o);
                jobs.push_back({dst.view(o, n), p.src ? static_cast<const uint8_t *>(p.src) + o : nullptr, p.fd,
                                p.file_offset + o, n});
            }
        }
    }
    std::atomic<size_t> next{0};
    std::string error;
    std::mutex error_mu;
    auto worker = [&] {
        try {
            for (size_t i; (i = next++) < jobs.size();) {
                const Job &j = jobs[i];
                if (j.src) {
                    j.dst.upload(j.src, j.n);
                    continue;
                }
                // read straight into the device mapping
                auto *d = static_cast<uint8_t *>(j.dst.ptr);
                for (size_t done = 0; done < j.n;) {
                    ssize_t r = ::pread(j.fd, d + done, j.n - done, off_t(j.file_offset + done));
                    if (r <= 0) fail("weight file read failed: errno " + std::to_string(errno));
                    done += size_t(r);
                }
                drop_cache(j.fd, j.file_offset, j.n);
                cpu_end_write(d, j.n);
            }
        } catch (const std::exception &e) {
            std::lock_guard<std::mutex> lk(error_mu);
            if (error.empty()) error = e.what();
            next = jobs.size();
        }
    };
    std::vector<std::thread> pool;
    for (unsigned t = 0; t < std::max(1u, threads); ++t) pool.emplace_back(worker);
    for (auto &t : pool) t.join();
    if (!error.empty()) fail(error);
    for (auto *b : banks) b->pending_.clear();
}

Buf TensorBank::get(const std::string &name) const {
    auto it = entries_.find(name);
    if (it == entries_.end()) fail("tensor '" + name + "' not found in bank " + name_);
    return it->second;
}

// ---------------------------------------------------------------- Model
namespace {
struct NativeIO {
    std::vector<AX_ENGINE_IO_BUFFER_T> in, out;
    AX_ENGINE_IO_T io;
};
}  // namespace

Model::Model(const std::string &path) : path_(path) {
    struct stat st {};
    if (stat(path.c_str(), &st) != 0) fail("model file not found: " + path);
    const size_t bytes = size_t(st.st_size);
    if (bytes >= (size_t(4) << 30)) fail("model file is 4 GiB or larger: " + path);
    std::unique_ptr<uint8_t[]> host(new uint8_t[bytes]);
    const int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) fail("cannot open " + path);
    std::atomic<size_t> next{0};
    std::atomic<bool> bad{false};
    auto worker = [&] {
        for (size_t o; (o = next.fetch_add(kCopyChunk)) < bytes;) {
            const size_t end = std::min(bytes, o + kCopyChunk);
            for (size_t p = o; p < end;) {
                ssize_t r = ::pread(fd, host.get() + p, end - p, off_t(p));
                if (r <= 0) {
                    bad = true;
                    return;
                }
                p += size_t(r);
            }
            drop_cache(fd, o, end - o);
        }
    };
    std::vector<std::thread> pool;
    for (int t = 0; t < (bytes > (64u << 20) ? 4 : 1); ++t) pool.emplace_back(worker);
    for (auto &t : pool) t.join();
    ::close(fd);
    if (bad) fail("short read: " + path);
    AX_ENGINE_HANDLE handle = nullptr;
    check(AX_ENGINE_CreateHandle(&handle, host.get(), AX_U32(bytes)), "load " + path);
    model_id_ = reinterpret_cast<uint64_t>(handle);
    check(AX_ENGINE_CreateContext(handle), "CreateContext " + path);
    AX_ENGINE_IO_INFO_T *info = nullptr;
    check(AX_ENGINE_GetIOInfo(handle, &info), "GetIOInfo " + path);
    io_info_ = info;
    for (AX_U32 i = 0; i < info->nInputSize; ++i) inputs_.push_back({info->pInputs[i].pName, info->pInputs[i].nSize});
    for (AX_U32 i = 0; i < info->nOutputSize; ++i) outputs_.push_back({info->pOutputs[i].pName, info->pOutputs[i].nSize});
    auto *io = new NativeIO();
    io->in.resize(inputs_.size());
    io->out.resize(outputs_.size());
    io_ = io;
    for (auto &o : outputs_) default_outputs_.emplace(o.name, DeviceBuffer(o.size, o.name));
}

Model::~Model() {
    default_outputs_.clear();
    delete static_cast<NativeIO *>(io_);
    if (model_id_) AX_ENGINE_DestroyHandle(reinterpret_cast<AX_ENGINE_HANDLE>(model_id_));
}

bool Model::has_input(const std::string &name) const {
    for (auto &i : inputs_)
        if (i.name == name) return true;
    return false;
}

size_t Model::input_size(const std::string &name) const {
    for (auto &i : inputs_)
        if (i.name == name) return size_t(i.size);
    fail(path_ + ": unknown input '" + name + "'");
}

size_t Model::output_size(const std::string &name) const {
    for (auto &o : outputs_)
        if (o.name == name) return size_t(o.size);
    fail(path_ + ": unknown output '" + name + "'");
}

std::vector<std::string> Model::input_names() const {
    std::vector<std::string> v;
    for (auto &i : inputs_) v.push_back(i.name);
    return v;
}

std::vector<std::string> Model::output_names() const {
    std::vector<std::string> v;
    for (auto &o : outputs_) v.push_back(o.name);
    return v;
}

std::string Model::describe() const {
    std::string s = path_ + "\n  inputs:";
    for (auto &i : inputs_) s += " " + i.name + "(" + std::to_string(i.size) + ")";
    s += "\n  outputs:";
    for (auto &o : outputs_) s += " " + o.name + "(" + std::to_string(o.size) + ")";
    return s;
}

void Model::bind(const Bindings &inputs, const Bindings &outputs) {
    auto *io = static_cast<NativeIO *>(io_);
    for (size_t i = 0; i < inputs_.size(); ++i) {
        auto &in = inputs_[i];
        auto it = inputs.find(in.name);
        if (it == inputs.end() || !it->second) fail(path_ + ": input '" + in.name + "' is not bound");
        if (it->second.size < in.size)
            fail(path_ + ": input '" + in.name + "' needs " + std::to_string(in.size) + " B, got " +
                 std::to_string(it->second.size));
        AX_ENGINE_IO_BUFFER_T b;
        std::memset(&b, 0, sizeof(b));
        b.pVirAddr = it->second.ptr;
        b.phyAddr = phys_of(it->second.ptr, in.size, path_ + ": input " + in.name);
        b.nSize = AX_U32(in.size ? in.size : 1);
        io->in[i] = b;
    }
    for (size_t i = 0; i < outputs_.size(); ++i) {
        auto &out = outputs_[i];
        auto it = outputs.find(out.name);
        Buf bf = it != outputs.end() ? it->second : default_outputs_.at(out.name).buf();
        if (bf.size < out.size) fail(path_ + ": output '" + out.name + "' buffer too small");
        AX_ENGINE_IO_BUFFER_T b;
        std::memset(&b, 0, sizeof(b));
        b.pVirAddr = bf.ptr;
        b.phyAddr = phys_of(bf.ptr, out.size, path_ + ": output " + out.name);
        b.nSize = AX_U32(out.size);
        io->out[i] = b;
    }
    std::memset(&io->io, 0, sizeof(io->io));
    io->io.pInputs = io->in.data();
    io->io.nInputSize = AX_U32(io->in.size());
    io->io.pOutputs = io->out.data();
    io->io.nOutputSize = AX_U32(io->out.size());
}

void Model::run(const Bindings &inputs, const Bindings &outputs) {
    bind(inputs, outputs);
    check(AX_ENGINE_RunSync(reinterpret_cast<AX_ENGINE_HANDLE>(model_id_), &static_cast<NativeIO *>(io_)->io),
          "Execute " + path_);
}

// The native engine has no launch queue: a submitted launch simply runs before submit() returns.
void Model::submit(Stream &, const Bindings &inputs, const Bindings &outputs) { run(inputs, outputs); }

// ---------------------------------------------------------------- Stream
Stream::Stream() {}
Stream::~Stream() {}
void Stream::sync() {}

}  // namespace axd
