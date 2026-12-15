// Arena, layer streaming and arena-placed tensor banks, run against tests/fake_npu.cpp. No SDK or board needed.
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

#include "arena.hpp"
#include "common.hpp"
#include "layer_stream.hpp"
#include "npu.hpp"

namespace axd {
extern size_t g_fake_max_block;
extern std::atomic<size_t> g_fake_live_bytes, g_fake_allocations;
extern std::atomic<int> g_fake_read_delay_us, g_fake_fail_read_after;
}  // namespace axd

namespace {
int g_failures = 0;
#define CHECK(cond)                                                              \
    do {                                                                         \
        if (!(cond)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

template <typename F>
bool throws(F &&f, const char *needle = nullptr) {
    try {
        f();
    } catch (const axd::Error &e) {
        return !needle || std::strstr(e.what(), needle);
    }
    return false;
}

uint8_t pattern(int layer, size_t i) { return uint8_t((layer * 131 + i * 7 + (i >> 9)) & 0xFF); }

void test_arena() {
    using axd::Arena;
    axd::g_fake_max_block = 0;
    {
        Arena a("one", 1 << 20);
        CHECK(a.slabs() == 1 && a.capacity() == (1u << 20) && a.used() == 0);
        axd::Buf x = a.alloc(1000);
        axd::Buf y = a.alloc(10, 4096);
        CHECK(reinterpret_cast<uintptr_t>(y.ptr) - reinterpret_cast<uintptr_t>(x.ptr) == 4096);
        CHECK(a.used() == 4096 + 10);
        const auto m = a.mark();
        a.alloc(500000);
        CHECK(a.peak() >= 500000);
        a.reset_to(m);
        CHECK(a.used() == 4096 + 10);
        // the rewound range is handed out again at the same place
        axd::Buf z = a.alloc(16, 256);
        CHECK(reinterpret_cast<uintptr_t>(z.ptr) - reinterpret_cast<uintptr_t>(x.ptr) == 4096 + 256);
        a.reset_to(m);
        a.freeze_floor();
        a.alloc(100);
        a.reset();
        CHECK(a.used() == 4096 + 10);
        CHECK(throws([&] { a.reset_to(Arena::Mark{0}); }, "frozen floor"));
        CHECK(throws([&] { a.alloc(2 << 20); }, "is full"));
        CHECK(throws([&] { a.alloc(8, 3); }, "power of two"));
        CHECK(throws([&] { a.reset_to(Arena::Mark{0, 0}); }, "does not belong"));
    }
    CHECK(axd::g_fake_live_bytes == 0);
    {
        // the backend caps one block: several slabs, and an allocation never spans two of them
        axd::g_fake_max_block = 64 << 10;
        Arena a("multi", 200 << 10);
        CHECK(a.slabs() == 4 && a.capacity() == (200u << 10));
        axd::Buf p = a.alloc(40 << 10);
        axd::Buf q = a.alloc(40 << 10);  // does not fit behind p in slab 0
        std::memset(p.ptr, 1, p.size);
        std::memset(q.ptr, 2, q.size);
        CHECK(static_cast<uint8_t *>(p.ptr)[p.size - 1] == 1);
        axd::Buf r = a.alloc(20 << 10);  // first fit: back in slab 0
        CHECK(reinterpret_cast<uintptr_t>(r.ptr) > reinterpret_cast<uintptr_t>(p.ptr) &&
              reinterpret_cast<uintptr_t>(r.ptr) < reinterpret_cast<uintptr_t>(p.ptr) + (64u << 10));
        CHECK(throws([&] { a.alloc(65 << 10); }, "is full"));
        CHECK(a.largest_free() == (64u << 10));
        axd::g_fake_max_block = 0;
    }
    CHECK(axd::g_fake_live_bytes == 0);
}

struct TempFile {
    std::string path;
    int fd = -1;
    explicit TempFile(const std::vector<uint8_t> &data) {
        char name[] = "/tmp/axd_lowmem_XXXXXX";
        fd = ::mkstemp(name);
        path = name;
        if (fd < 0 || ::write(fd, data.data(), data.size()) != ssize_t(data.size())) std::abort();
    }
    ~TempFile() {
        ::close(fd);
        ::unlink(path.c_str());
    }
};

void test_streamer() {
    using axd::LayerStreamer;
    // 7 layers (odd, so slots alternate across passes) of different sizes; each layer is two file ranges placed
    // at different slot offsets, the second one larger than one read job.
    const int kLayers = 7;
    std::vector<uint8_t> file;
    std::vector<LayerStreamer::Layer> layers;
    std::vector<std::vector<uint8_t>> want(kLayers);
    for (int l = 0; l < kLayers; ++l) {
        const size_t a = 3000 + size_t(l) * 517, b = (17u << 20) + size_t(l) * 4099, gap = 8192;
        want[l].assign(a + gap + b, 0);
        LayerStreamer::Layer layer;
        file.resize(file.size() + 100, 0xEE);  // unrelated bytes between ranges
        layer.push_back({-1, file.size(), a, 0});
        for (size_t i = 0; i < a; ++i) file.push_back(want[l][i] = pattern(l, i));
        file.resize(file.size() + 33, 0xEE);
        layer.push_back({-1, file.size(), b, a + gap});
        for (size_t i = 0; i < b; ++i) file.push_back(want[l][a + gap + i] = pattern(l, a + i));
        layers.push_back(layer);
    }
    TempFile tf(file);
    for (auto &layer : layers)
        for (auto &r : layer) r.fd = tf.fd;

    axd::Arena arena("stream", 80u << 20);
    const size_t before = axd::g_fake_allocations.load();
    LayerStreamer s(arena, layers, 3);
    CHECK(s.layers() == kLayers);
    CHECK(arena.used() >= 2 * s.slot_bytes());
    auto check_layer = [&](int l, const axd::Buf &slot) {
        const auto &w = want[l];
        const auto *d = static_cast<const uint8_t *>(slot.ptr);
        const size_t a = layers[l][0].size, off = layers[l][1].slot_offset, b = layers[l][1].size;
        CHECK(std::memcmp(d, w.data(), a) == 0);
        CHECK(std::memcmp(d + off, w.data() + off, b) == 0);
    };

    // three passes, consumer slower than the disk and then faster than the disk
    for (int round = 0; round < 2; ++round) {
        axd::g_fake_read_delay_us = round ? 3000 : 0;
        s.start(3);
        for (int pass = 0; pass < 3; ++pass)
            for (int l = 0; l < kLayers; ++l) {
                axd::Buf slot = s.acquire(l);
                check_layer(l, slot);
                if (!round) ::usleep(2000);
                // the layer in use is never overwritten by the read-ahead
                check_layer(l, slot);
                s.release(l);
            }
        CHECK(throws([&] { s.acquire(0); }, "no pass in progress"));
        s.finish();
    }
    axd::g_fake_read_delay_us = 0;
    CHECK(s.layers_read() == uint64_t(2 * 3 * kLayers));
    CHECK(axd::g_fake_allocations == before);  // streaming allocates nothing

    // order and pairing are enforced
    s.start(1);
    CHECK(throws([&] { s.acquire(1); }, "in order"));
    (void)s.acquire(0);
    CHECK(throws([&] { s.acquire(1); }, "not released"));
    CHECK(throws([&] { s.release(3); }, "not held"));
    s.release(0);
    // stopping in the middle of a pass (reader blocked on a free slot) returns promptly
    (void)s.acquire(1);
    s.finish();

    // a failing read reaches the consumer instead of hanging it
    s.start(1);
    {
        axd::Buf slot = s.acquire(0);
        (void)slot;
        ::usleep(50000);  // layer 1 is read by now; layer 2 waits for slot 0
        axd::g_fake_fail_read_after = 0;
        s.release(0);
        (void)s.acquire(1);
        s.release(1);
        CHECK(throws([&] { s.acquire(2); }, "injected read failure"));
    }
    axd::g_fake_fail_read_after = -1;
    s.finish();

    // restart after an error works
    s.start(1);
    for (int l = 0; l < kLayers; ++l) {
        check_layer(l, s.acquire(l));
        s.release(l);
    }
    s.finish();
    CHECK(throws([&] { LayerStreamer bad(arena, {}); }, "at least one layer"));
}

void test_bank_in_arena() {
    std::vector<uint8_t> file(5000);
    for (size_t i = 0; i < file.size(); ++i) file[i] = pattern(3, i);
    TempFile tf(file);
    const std::vector<uint8_t> mem(700, 0x5A);
    axd::Arena arena("bank", 1 << 20);
    const auto m = arena.mark();
    const size_t before = axd::g_fake_allocations.load();
    {
        axd::TensorBank bank("phase");
        bank.add("mem", mem.data(), mem.size());
        bank.add_file("disk", tf.fd, 1000, 3000);
        bank.place_in(arena);
        bank.materialize();
        CHECK(axd::g_fake_allocations == before);  // nothing outside the arena
        CHECK(arena.used() >= 3700);
        std::vector<uint8_t> got(3000);
        bank.get("disk").download(got.data(), got.size());
        CHECK(std::memcmp(got.data(), file.data() + 1000, 3000) == 0);
        CHECK(bank.get("mem").size == 700 && static_cast<uint8_t *>(bank.get("mem").ptr)[699] == 0x5A);
        CHECK(reinterpret_cast<uintptr_t>(bank.get("disk").ptr) % 256 == 0);
        CHECK(throws([&] { bank.place_in(arena); }, "already materialized"));
    }
    arena.reset_to(m);  // the phase is gone, the memory is reusable at once
    CHECK(arena.used() == 0);

    // a bank that is dropped and loaded again each request
    axd::TensorBank bank("staged");
    bank.add("mem", mem.data(), mem.size());
    bank.add_file("disk", tf.fd, 0, 5000);
    CHECK(throws([&] { bank.unload(); }, "not placed in an arena"));
    bank.place_in(arena);
    for (int round = 0; round < 3; ++round) {
        CHECK(!bank.loaded());
        arena.alloc(size_t(round) * 1000 + 1);  // the bank lands somewhere else each time
        bank.materialize();
        CHECK(bank.loaded());
        std::vector<uint8_t> got(5000);
        bank.get("disk").download(got.data(), got.size());
        CHECK(got == file);
        CHECK(static_cast<uint8_t *>(bank.get("mem").ptr)[0] == 0x5A);
        std::memset(bank.get("disk").ptr, 0, 5000);  // whatever the next phase does with the memory
        bank.unload();
        CHECK(throws([&] { bank.get("disk"); }, "not found"));
        arena.reset_to(m);
    }
    CHECK(axd::g_fake_allocations == before);
}
}  // namespace

int main() {
    try {
        test_arena();
        test_streamer();
        test_bank_in_arena();
    } catch (const std::exception &e) {
        std::fprintf(stderr, "unexpected exception: %s\n", e.what());
        return 2;
    }
    if (g_failures) {
        std::fprintf(stderr, "%d check(s) failed\n", g_failures);
        return 1;
    }
    std::printf("lowmem tests passed\n");
    return 0;
}
