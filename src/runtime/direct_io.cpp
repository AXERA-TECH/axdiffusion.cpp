#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "direct_io.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <map>
#include <mutex>
#include <string>
#include <utility>

#include "common.hpp"

namespace axd {

namespace {
constexpr size_t kAlign = 4096;

// One O_DIRECT descriptor per file, opened on first use and kept for the life of the process. -1: the file
// system has no direct IO.
int direct_fd(int fd) {
    struct stat st;
    if (::fstat(fd, &st) != 0) fail("weight file stat failed: errno " + std::to_string(errno));
    static std::mutex mu;
    static std::map<std::pair<dev_t, ino_t>, int> cache;
    std::lock_guard<std::mutex> lk(mu);
    auto key = std::make_pair(st.st_dev, st.st_ino);
    auto it = cache.find(key);
    if (it != cache.end()) return it->second;
    const std::string path = "/proc/self/fd/" + std::to_string(fd);
    int d = ::open(path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
    if (d < 0 && errno != EINVAL) fail("weight file direct open failed: errno " + std::to_string(errno));
    cache[key] = d;
    return d;
}

struct Bounce {
    uint8_t *p = nullptr;
    Bounce() {
        void *q = nullptr;
        if (::posix_memalign(&q, kAlign, kDirectChunk + kAlign) != 0) fail("out of host memory for the read buffer");
        p = static_cast<uint8_t *>(q);
    }
    ~Bounce() { std::free(p); }
};
}  // namespace

void read_file_direct(int fd, uint64_t offset, size_t n,
                      const std::function<void(const uint8_t *, size_t, size_t)> &sink) {
    thread_local Bounce bounce;
    const int dfd = direct_fd(fd);
    for (size_t done = 0; done < n;) {
        const uint64_t pos = offset + done;
        const uint64_t start = dfd >= 0 ? pos / kAlign * kAlign : pos;  // direct IO: aligned offset and length
        const size_t skip = size_t(pos - start);
        const size_t len = std::min(n - done, kDirectChunk - skip);
        const size_t want = dfd >= 0 ? (skip + len + kAlign - 1) / kAlign * kAlign : len;
        size_t got = 0;
        while (got < skip + len) {
            // the remaining request stays aligned: a short direct read ends on a block boundary or at the end
            // of the file
            ssize_t r = ::pread(dfd >= 0 ? dfd : fd, bounce.p + got, want - got, off_t(start + got));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0)
                fail("weight file read failed at offset " + std::to_string(start + got) + ": " +
                     (r == 0 ? std::string("unexpected end of file") : "errno " + std::to_string(errno)));
            got += size_t(r);
            if (dfd >= 0 && got % kAlign != 0 && got < skip + len) fail("weight file is shorter than its index says");
        }
        if (dfd < 0) ::posix_fadvise(fd, off_t(pos), off_t(len), POSIX_FADV_DONTNEED);
        sink(bounce.p + skip, done, len);
        done += len;
    }
}

}  // namespace axd
