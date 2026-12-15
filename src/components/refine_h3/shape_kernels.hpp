// Kernels that are compiled for one exact tensor shape each and take their weights as runtime inputs: the right
// AXModel of a purpose is found by the shapes of the inputs of a call.
#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "model_dir.hpp"
#include "npu.hpp"

namespace axd {

class ShapeKernels {
public:
    struct In {
        const char *name;
        Buf buf;
        std::vector<int64_t> shape;
        bool optional = false;  // bound only when the chosen kernel has an input of this name (a workspace)
    };
    ShapeKernels(const ModelDir &dir, const std::vector<const char *> &purposes, const char *what);
    ~ShapeKernels();
    using Out = std::pair<const char *, Buf>;
    void call(const char *purpose, const std::vector<In> &in, const Buf &out, const char *out_name = "output",
              const char *tag = nullptr) {
        call(purpose, in, std::vector<Out>{{out_name, out}}, tag);
    }
    // tag: kernels of one purpose with identical shapes are told apart by a word in the manifest shape string
    void call(const char *purpose, const std::vector<In> &in, const std::vector<Out> &out, const char *tag = nullptr);

private:
    const ModelEntry *find(const char *purpose, const std::vector<In> &in, const char *tag) const;
    const ModelDir &dir_;
    std::vector<ModelEntry> entries_;
    std::map<std::string, std::unique_ptr<Model>> models_;
};

}  // namespace axd
