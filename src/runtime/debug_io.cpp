#include "debug_io.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>

#include "common.hpp"
#include "json.hpp"

namespace axd {

std::string debug_dump_dir() {
    const char *p = std::getenv("AXD_DUMP_DIR");
    return p ? p : "";
}

std::string debug_load_path(const std::string &stage) {
    const std::string key = "AXD_LOAD_" + stage;
    const char *p = std::getenv(key.c_str());
    return p ? p : "";
}

void write_safetensors(const std::string &path, const std::vector<DumpTensor> &tensors) {
    const auto parent = std::filesystem::path(path).parent_path();
    if (!parent.empty()) std::filesystem::create_directories(parent);
    nlohmann::json header = nlohmann::json::object();
    uint64_t offset = 0;
    for (auto &t : tensors) {
        if (t.nbytes != 0 && !t.data) fail("dump tensor " + t.name + " has no data");
        header[t.name] = {{"dtype", t.dtype}, {"shape", t.shape}, {"data_offsets", {offset, offset + t.nbytes}}};
        offset += t.nbytes;
    }
    std::string h = header.dump();
    while (h.size() % 8) h.push_back(' ');
    const uint64_t n = h.size();
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) fail("cannot create dump " + path);
    f.write(reinterpret_cast<const char *>(&n), sizeof(n));
    f.write(h.data(), std::streamsize(h.size()));
    for (auto &t : tensors) f.write(static_cast<const char *>(t.data), std::streamsize(t.nbytes));
    if (!f) fail("cannot write dump " + path);
}

}  // namespace axd
