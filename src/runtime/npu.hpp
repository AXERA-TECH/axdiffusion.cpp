// Thin C++ wrapper over the AXCL runtime engine API.
//
// Design: every weight and activation lives in a device (CMM) buffer that is
// allocated once. A kernel launch only binds buffer addresses to the model's
// named inputs/outputs and executes; nothing is copied per launch.
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace axd {

// Process-wide runtime (axclInit / device / engine). Create exactly one.
class Runtime {
public:
    explicit Runtime(int device = 0);
    ~Runtime();
    Runtime(const Runtime &) = delete;
    Runtime &operator=(const Runtime &) = delete;
    // Used / total CMM bytes.
    void cmm(size_t &used, size_t &total) const;
    // AXCL contexts are per thread: call this in any thread (e.g. HTTP workers) before NPU calls.
    void bind_thread() const;
    // Same for helper threads that have no Runtime reference (uses the process-wide runtime's context).
    static void bind_current_thread();

private:
    int device_;
    void *ctx_ = nullptr;
};

// A device address range (non-owning view).
struct Buf {
    void *ptr = nullptr;
    size_t size = 0;
    Buf() = default;
    Buf(void *p, size_t n) : ptr(p), size(n) {}
    explicit operator bool() const { return ptr != nullptr; }
    Buf view(size_t offset, size_t n) const;
    void upload(const void *host, size_t n, size_t offset = 0) const;  // host -> device
    void download(void *host, size_t n, size_t offset = 0) const;      // device -> host
    void copy_from(const Buf &src, size_t n, size_t dst_offset = 0, size_t src_offset = 0) const;
    void fill_zero() const;
};

// An owned device allocation.
class DeviceBuffer {
public:
    DeviceBuffer() = default;
    DeviceBuffer(size_t size, const std::string &name);
    ~DeviceBuffer();
    DeviceBuffer(DeviceBuffer &&o) noexcept;
    DeviceBuffer &operator=(DeviceBuffer &&o) noexcept;
    DeviceBuffer(const DeviceBuffer &) = delete;
    DeviceBuffer &operator=(const DeviceBuffer &) = delete;
    Buf buf() const { return Buf(ptr_, size_); }
    operator Buf() const { return buf(); }
    size_t size() const { return size_; }

private:
    void *ptr_ = nullptr;
    size_t size_ = 0;
};

// Largest single device allocation the backend accepts, or 0 when there is no limit.
size_t device_max_block();
// Read a file range straight into device memory (the calling thread must be bound to the runtime).
void device_read_file(const Buf &dst, int fd, uint64_t offset, size_t n);

class Arena;

// Many named tensors packed (256-byte aligned) into one allocation.
class TensorBank {
public:
    explicit TensorBank(std::string name) : name_(std::move(name)) {}
    // Take the storage from `arena` instead of owning it (low-memory serving). The bank then lives until the
    // arena is rewound past it; call before allocate()/materialize().
    void place_in(Arena &arena);
    // Arena-placed banks only: forget the device ranges, because the arena is about to be rewound past them. The
    // next allocate()/materialize() places and fills the bank again, so its sources (open files, host memory)
    // must stay valid for as long as the bank may be reloaded.
    void unload();
    bool loaded() const { return allocated_ && pending_.empty(); }
    // Reserve space; data is copied when materialize() runs. `src` must stay valid until then.
    void add(const std::string &name, const void *src, size_t size);
    // Entry read from a file range (pread) when materialized; `fd` must stay open until then.
    void add_file(const std::string &name, int fd, uint64_t offset, size_t size);
    void materialize();  // allocate() + fill()
    void allocate();     // device storage only (call on the owning thread)
    void fill();         // copy the pending sources in
    Buf get(const std::string &name) const;
    bool has(const std::string &name) const { return entries_.count(name) != 0; }
    size_t bytes() const { return total_; }

private:
    struct Pending {
        std::string name;
        size_t offset;
        const void *src;
        size_t size;
        int fd = -1;
        uint64_t file_offset = 0;
    };
    friend void materialize_parallel(const std::vector<TensorBank *> &banks, unsigned threads);
    std::string name_;
    std::vector<Pending> pending_;
    std::vector<Pending> specs_;  // every entry ever added, to reload an arena-placed bank
    std::map<std::string, Buf> entries_;
    size_t total_ = 0;
    bool allocated_ = false;
    Arena *arena_ = nullptr;
    std::vector<DeviceBuffer> storage_;  // one block (AXCL) or several (native); unused when placed in an arena
};

// Allocate every bank, then copy all pending sources with `threads` workers (<= 64 MB per job). Weight files are
// read through their mappings, so several workers keep the disk queue busy (NVMe reads scale to ~4 streams).
void materialize_parallel(const std::vector<TensorBank *> &banks, unsigned threads = 6);

using Bindings = std::map<std::string, Buf>;

// An AXCL stream: launches submitted to it run in order; sync() waits for all of them (and reports their errors).
class Stream {
public:
    Stream();
    ~Stream();
    Stream(const Stream &) = delete;
    Stream &operator=(const Stream &) = delete;
    void sync();
    void *handle() const { return s_; }

private:
    void *s_ = nullptr;
};

// One compiled AXModel with a reusable IO object.
class Model {
public:
    explicit Model(const std::string &path);
    ~Model();
    Model(const Model &) = delete;
    Model &operator=(const Model &) = delete;

    // Bind every model input from `inputs` (extra names are ignored, missing
    // names are an error) and every output from `outputs` (missing outputs use
    // a private default buffer), then execute synchronously.
    void run(const Bindings &inputs, const Bindings &outputs = {});
    // Same binding rules, but only submits the launch to `stream` (the bindings are captured at submission, so
    // the next launch can be bound while this one runs). Buffers must stay valid until stream.sync().
    void submit(Stream &stream, const Bindings &inputs, const Bindings &outputs = {});
    bool has_input(const std::string &name) const;
    size_t input_size(const std::string &name) const;
    size_t output_size(const std::string &name) const;
    std::vector<std::string> input_names() const;
    std::vector<std::string> output_names() const;
    std::string describe() const;
    const std::string &path() const { return path_; }

private:
    void bind(const Bindings &inputs, const Bindings &outputs);
    struct IO {
        std::string name;
        uint64_t size;
    };
    std::string path_;
    uint64_t model_id_ = 0, context_id_ = 0;
    void *io_info_ = nullptr;
    void *io_ = nullptr;
    std::vector<IO> inputs_, outputs_;
    Buf default_output(const std::string &name, size_t size);
    std::map<std::string, DeviceBuffer> default_outputs_;
};

}  // namespace axd
