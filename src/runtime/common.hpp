// Small shared helpers: errors, timing, logging, BF16 conversion, a parallel-for.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace axd {

struct Error : std::runtime_error {
    using std::runtime_error::runtime_error;
};

[[noreturn]] inline void fail(const std::string &msg) { throw Error(msg); }

inline double now_s() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

extern bool g_verbose;

#define AXD_LOG(...)                                         \
    do {                                                    \
        if (::axd::g_verbose) {                              \
            std::fprintf(stderr, "[axdiffusion] " __VA_ARGS__);   \
            std::fputc('\n', stderr);                       \
        }                                                   \
    } while (0)

// BF16 <-> FP32 (round to nearest even, same as the reference implementation).
inline float bf16_to_f32(uint16_t v) {
    uint32_t bits = uint32_t(v) << 16;
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t f32_to_bf16(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    bits = bits + 0x7FFFu + ((bits >> 16) & 1u);
    return uint16_t(bits >> 16);
}

inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    uint32_t ax = x & 0x7FFFFFFFu;
    if (ax >= 0x47800000u) return uint16_t(sign | 0x7C00u);  // inf / overflow
    if (ax < 0x38800000u) {  // subnormal half
        if (ax < 0x33000000u) return uint16_t(sign);
        const uint32_t exp = ax >> 23;
        uint32_t mant = (ax & 0x7FFFFFu) | 0x800000u;
        const uint32_t shift = 126u - exp;
        uint32_t h = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u), halfway = 1u << (shift - 1u);
        if (rem > halfway || (rem == halfway && (h & 1u))) ++h;
        return uint16_t(sign | h);
    }
    const uint32_t exp = ((ax >> 23) - 112u) << 10;
    uint32_t mant = (ax >> 13) & 0x3FFu;
    const uint32_t rem = ax & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u))) ++mant;
    uint32_t h = exp + mant;
    if (h >= 0x7C00u) h = 0x7C00u;
    return uint16_t(sign | h);
}

inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, man = h & 0x3FFu, bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            exp = 127 - 15 + 1;
            while (!(man & 0x400u)) man <<= 1, --exp;
            bits = sign | (exp << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (man << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

// Run fn(begin, end) over [0, n) on up to `threads` workers.
inline void parallel_for(size_t n, const std::function<void(size_t, size_t)> &fn, unsigned threads = 0) {
    if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
    if (n < 2 || threads == 1) {
        fn(0, n);
        return;
    }
    threads = unsigned(std::min<size_t>(threads, n));
    std::vector<std::thread> pool;
    size_t chunk = (n + threads - 1) / threads;
    for (unsigned t = 0; t < threads; ++t) {
        size_t b = t * chunk, e = std::min(n, b + chunk);
        if (b >= e) break;
        pool.emplace_back(fn, b, e);
    }
    for (auto &th : pool) th.join();
}

}  // namespace axd
