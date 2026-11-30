#include "model_dir.hpp"

#include <sys/stat.h>

#include <cctype>
#include <fstream>

#include "common.hpp"
#include "json.hpp"

namespace axd {

namespace {
std::vector<int64_t> shape_of(const nlohmann::json &entry) {
    std::vector<int64_t> out;
    for (auto &d : entry.at(0)) out.push_back(d.get<int64_t>());
    return out;
}
}  // namespace

const std::vector<int64_t> *ModelEntry::input(const std::string &name) const {
    for (size_t i = 0; i < input_names.size() && i < inputs.size(); ++i)
        if (input_names[i] == name) return &inputs[i];
    return nullptr;
}

const std::vector<int64_t> *ModelEntry::output(const std::string &name) const {
    for (size_t i = 0; i < output_names.size() && i < outputs.size(); ++i)
        if (output_names[i] == name) return &outputs[i];
    return nullptr;
}

bool ModelDir::exists(const std::string &rel) const {
    struct stat st {};
    return stat(file(rel).c_str(), &st) == 0;
}

namespace {
std::string trim_trailing_slashes(std::string s) {
    while (s.size() > 1 && s.back() == '/') s.pop_back();
    return s;
}
}  // namespace

std::string ModelDir::file(const std::string &rel) const {
    if (rel.empty()) return root_;
    if (rel.front() == '/') return rel;
    // Longest component prefix wins, so nested names resolve deterministically.
    const std::string *best_base = nullptr;
    size_t best_len = 0;
    for (const auto &kv : components_) {
        const std::string &name = kv.first;
        if (rel.size() < name.size()) continue;
        if (rel.compare(0, name.size(), name) != 0) continue;
        if (rel.size() != name.size() && rel[name.size()] != '/') continue;
        if (name.size() > best_len) best_base = &kv.second, best_len = name.size();
    }
    if (best_base && !best_base->empty()) {
        std::string base = trim_trailing_slashes(*best_base);
        std::string rest = rel.size() > best_len ? rel.substr(best_len + 1) : std::string();
        std::string joined = rest.empty() ? base : base + "/" + rest;
        if (joined.front() == '/') return joined;
        return root_ + "/" + joined;
    }
    return root_ + "/" + rel;
}

ModelDir::ModelDir(const std::string &root) : root_(root) {
    std::ifstream f(root + "/axmodels/manifest.json");
    if (!f) fail("not an axdiffusion model directory (axmodels/manifest.json missing): " + root);
    auto j = nlohmann::json::parse(f);
    for (auto &m : j.at("models")) {
        ModelEntry e;
        e.purpose = m.at("purpose").get<std::string>();
        e.shape = m.at("shape").get<std::string>();
        e.file = m.at("file").get<std::string>();
        if (m.contains("signature")) {
            const auto &sig = m.at("signature");
            if (sig.contains("input_names")) e.input_names = sig.at("input_names").get<std::vector<std::string>>();
            if (sig.contains("output_names")) e.output_names = sig.at("output_names").get<std::vector<std::string>>();
            if (sig.contains("inputs"))
                for (auto &s : sig.at("inputs")) e.inputs.push_back(shape_of(s));
            if (sig.contains("outputs"))
                for (auto &s : sig.at("outputs")) e.outputs.push_back(shape_of(s));
        }
        models_.push_back(std::move(e));
    }
    std::ifstream d(root + "/axdiffusion.json");
    if (!d) fail("not an axdiffusion model directory (axdiffusion.json missing): " + root);
    auto desc = nlohmann::json::parse(d);
    arch_ = desc.at("arch").get<std::string>();
    if (desc.contains("components"))
        for (auto it = desc["components"].begin(); it != desc["components"].end(); ++it)
            if (it.value().is_string()) components_[it.key()] = it.value().get<std::string>();
}

std::string ModelDir::axmodel(const std::string &purpose, const std::string &shape_prefix) const {
    std::vector<const ModelEntry *> hits, narrowed;
    for (auto &m : models_)
        if (m.purpose == purpose) hits.push_back(&m);
    if (!shape_prefix.empty()) {
        for (auto *m : hits)
            if (m->shape.rfind(shape_prefix, 0) == 0) narrowed.push_back(m);
        if (!narrowed.empty()) hits = narrowed;
    }
    if (hits.size() != 1) fail("expected one AXModel for " + purpose + " / " + shape_prefix);
    return file("axmodels/" + hits[0]->file);
}

bool ModelDir::has_axmodel(const std::string &purpose, const std::string &shape_prefix) const {
    for (auto &m : models_)
        if (m.purpose == purpose && m.shape.rfind(shape_prefix, 0) == 0) return true;
    return false;
}

namespace {
// first integer after `tag` in `shape` (tag "" = first integer anywhere), or -1
int int_after(const std::string &shape, const std::string &tag) {
    size_t p = tag.empty() ? 0 : shape.find(tag);
    if (p == std::string::npos) return -1;
    p += tag.size();
    while (p < shape.size() && !std::isdigit(static_cast<unsigned char>(shape[p]))) ++p;
    if (p >= shape.size()) return -1;
    return std::stoi(shape.substr(p));
}
}  // namespace

std::map<int, std::string> ModelDir::tiers(const std::string &purpose, const std::string &tag) const {
    std::map<int, std::string> out;
    for (auto &m : models_) {
        if (m.purpose != purpose) continue;
        int n = int_after(m.shape, tag);
        if (n >= 0) out[n] = file("axmodels/" + m.file);
    }
    return out;
}

std::map<int, std::string> ModelDir::tier_shapes(const std::string &purpose, const std::string &tag) const {
    std::map<int, std::string> out;
    for (auto &m : models_) {
        if (m.purpose != purpose) continue;
        int n = int_after(m.shape, tag);
        if (n >= 0) out[n] = m.shape;
    }
    return out;
}

int ModelDir::shape_int(const std::string &shape, const std::string &key, int fallback) {
    if (shape.find(key) == std::string::npos) return fallback;
    int n = int_after(shape, key);
    return n >= 0 ? n : fallback;
}

std::vector<ModelEntry> ModelDir::entries(const std::string &purpose) const {
    std::vector<ModelEntry> out;
    for (auto &m : models_)
        if (m.purpose == purpose) out.push_back(m);
    return out;
}


}  // namespace axd
