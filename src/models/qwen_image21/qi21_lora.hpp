// Dynamic online LoRA manager for Qwen-Image-2.1 DiT (32 blocks x 4 fused projections).
#pragma once

#include <array>
#include <list>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "npu.hpp"
#include "task.hpp"

namespace axd {
namespace qi21 {

// Kernel input names in block_ab order.
extern const char *const kQi21LoraInputs[8];

struct Qi21LoraSet {
    std::string key;
    int rank = 128;
    DeviceBuffer storage;
    std::vector<std::array<Buf, 8>> block_ab;  // [32][8]
    std::vector<bool> block_active;            // [32]
    size_t bytes = 0;
};

class Qi21LoraManager {
public:
    Qi21LoraManager(std::string lora_dir, int cache_size, std::vector<int> ranks);
    ~Qi21LoraManager();

    const Qi21LoraSet &get(const std::vector<LoraSpec> &specs);
    const std::vector<int> &ranks() const { return ranks_; }
    std::vector<std::string> available() const;

private:
    std::string resolve(const std::string &name) const;
    std::unique_ptr<Qi21LoraSet> build(const std::vector<LoraSpec> &specs, const std::string &key);

    std::string dir_;
    int cache_size_ = 4;
    std::vector<int> ranks_;
    std::list<std::unique_ptr<Qi21LoraSet>> cache_;

    struct ZeroRank {
        DeviceBuffer buf;
        std::array<Buf, 8> ab;
    };
    std::map<int, ZeroRank> zero_;
};

}  // namespace qi21
}  // namespace axd
