#include "shape_kernels.hpp"

#include "common.hpp"

namespace axd {

namespace {
std::string describe(const std::vector<ShapeKernels::In> &in) {
    std::string k;
    for (auto &i : in) {
        k += i.name;
        for (auto d : i.shape) k += "," + std::to_string(d);
        k += ";";
    }
    return k;
}
}  // namespace

ShapeKernels::ShapeKernels(const ModelDir &dir, const std::vector<const char *> &purposes, const char *what) : dir_(dir) {
    for (auto purpose : purposes)
        for (auto &e : dir_.entries(purpose)) entries_.push_back(e);
    if (entries_.empty()) fail(std::string("model directory has no kernels for ") + what);
}

ShapeKernels::~ShapeKernels() = default;

const ModelEntry *ShapeKernels::find(const char *purpose, const std::vector<In> &in, const char *tag) const {
    for (auto &e : entries_) {
        if (e.purpose != purpose) continue;
        if (tag && (" " + e.shape + " ").find(std::string(" ") + tag + " ") == std::string::npos) continue;
        bool ok = true;
        for (auto &i : in) {
            auto *s = e.input(i.name);
            if (!s ? !i.optional : *s != i.shape) {
                ok = false;
                break;
            }
        }
        if (ok) return &e;
    }
    return nullptr;
}

void ShapeKernels::call(const char *purpose, const std::vector<In> &in, const std::vector<Out> &out, const char *tag) {
    const ModelEntry *e = find(purpose, in, tag);
    if (!e) fail("no " + std::string(purpose) + " kernel" + (tag ? std::string(" (") + tag + ")" : "") + " for " + describe(in));
    auto &slot = models_[e->file];
    if (!slot) slot = std::make_unique<Model>(dir_.file("axmodels/" + e->file));
    Bindings b;
    for (auto &i : in) {
        if (!e->input(i.name)) continue;
        size_t n = 1;
        for (auto d : i.shape) n *= size_t(d);
        if (i.buf.size < n) fail(std::string(purpose) + ": input " + i.name + " is smaller than its shape");
        b[i.name] = i.buf;
    }
    Bindings o;
    for (auto &[name, buf] : out) o[name] = buf;
    slot->run(b, o);
}

}  // namespace axd
