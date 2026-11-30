// Board-side tensor dumps and stage injection.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace axd {

struct DumpTensor {
    std::string name, dtype;  // safetensors dtype: BF16, F32, F16, I32, U32, U8, ...
    std::vector<int64_t> shape;
    const void *data = nullptr;
    size_t nbytes = 0;
};

// AXD_DUMP_DIR enables stage dumps.  AXD_LOAD_<stage> names a safetensors
// file whose matching stage tensor (or first tensor) replaces that stage's
// output.  Grouped reference files such as inputs.safetensors and
// final.safetensors can therefore be passed directly.
std::string debug_dump_dir();
std::string debug_load_path(const std::string &stage);
void write_safetensors(const std::string &path, const std::vector<DumpTensor> &tensors);

}  // namespace axd
