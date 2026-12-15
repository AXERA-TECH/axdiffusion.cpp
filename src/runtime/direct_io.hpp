// Weight files are read with O_DIRECT: the data goes from the disk to a small aligned buffer and from there to
// device memory, without passing through (and evicting) the page cache. On NVMe this is about twice as fast as a
// buffered read, and a model that is larger than the host RAM does not thrash the cache while it loads.
// (Reading with O_DIRECT straight into device memory is not possible: the kernel refuses those mappings.)
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace axd {

constexpr size_t kDirectChunk = size_t(32) << 20;  // one read request; large requests keep an NVMe drive busy

// Reads [offset, offset + n) of the file behind `fd` and hands it to `sink(data, done, len)` in order: `len`
// bytes that belong at byte `done` of the range. File systems without direct IO (tmpfs) are read buffered.
void read_file_direct(int fd, uint64_t offset, size_t n,
                      const std::function<void(const uint8_t *data, size_t done, size_t len)> &sink);

}  // namespace axd
