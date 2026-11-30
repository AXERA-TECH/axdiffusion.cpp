// A model directory: its AXModel manifest (axmodels/manifest.json) and self description (axdiffusion.json).
#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

namespace axd {

// One manifest entry, including the compiled input/output signature when the
// exporter recorded it.  Keeping the whole entry (rather than a keyed map)
// matters when two kernels share the same padded/row value but differ in
// granule or in the shape of another runtime tensor.
struct ModelEntry {
    std::string purpose, shape, file;
    std::vector<std::string> input_names, output_names;
    std::vector<std::vector<int64_t>> inputs, outputs;
    // Shape of a named input/output, or nullptr.
    const std::vector<int64_t> *input(const std::string &name) const;
    const std::vector<int64_t> *output(const std::string &name) const;
};

class ModelDir {
public:
    explicit ModelDir(const std::string &root);
    // Architecture id from axdiffusion.json ("minimax-h3-image", ...).
    const std::string &arch() const { return arch_; }
    std::string axmodel(const std::string &purpose, const std::string &shape_prefix = "") const;
    bool has_axmodel(const std::string &purpose, const std::string &shape_prefix = "") const;
    // Every AXModel of a purpose keyed by the first integer after `tag` in its shape string
    // (e.g. tag "padded " -> padded sequence length, tag "" with "-row" shapes -> row count).
    std::map<int, std::string> tiers(const std::string &purpose, const std::string &tag) const;
    // The shape strings of the same entries (for per-kernel attributes such as "granule N").
    std::map<int, std::string> tier_shapes(const std::string &purpose, const std::string &tag) const;
    // All entries of a purpose, in manifest order.
    std::vector<ModelEntry> entries(const std::string &purpose) const;
    // First integer after `key` in a shape string, or `fallback`.
    static int shape_int(const std::string &shape, const std::string &key, int fallback);
    // Resolve a path inside the model directory.  Absolute paths are returned unchanged.  If `rel`
    // starts with a component name from axdiffusion.json (for example "text_encoder/" or "vit/") and
    // that component points elsewhere, the component prefix is substituted first.  This lets a model
    // directory reference shared text/vision weights outside itself without symlinks (exFAT-safe).
    std::string file(const std::string &rel) const;
    bool exists(const std::string &rel) const;
    const std::string &root() const { return root_; }

private:
    std::string root_, arch_;
    std::map<std::string, std::string> components_;
    std::vector<ModelEntry> models_;
};

}  // namespace axd
