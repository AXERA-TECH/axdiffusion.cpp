// MiniMax-H3 video API, modelled on the upstream OpenAI-style /v1/videos contract:
//   POST /v1/videos                  {task, prompt, conditions, target{short_edge,aspect_ratio,duration_seconds}, seed, steps}
//   GET  /v1/videos/{id}             status + progress (and file paths once finished)
//   GET  /v1/videos/{id}/content     the produced video file
//   GET  /v1/videos                  recent jobs
// Generation runs through the shared JobQueue, so video and image requests serialize on the single NPU worker.
// When ffmpeg is unavailable the delivered file is a Motion-JPEG AVI plus a PCM WAV.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>

#include "api.hpp"
#include "common.hpp"
#include "media_io.hpp"
#include "video_host.hpp"

namespace axd {

namespace {

constexpr int kVideoFps = 24;

std::mutex media_mu;
std::map<std::string, std::string> media_cache;  // job id -> primary media file path

std::string primary_extension(const char *path) {
    const std::string s = path ? path : "";
    auto dot = s.rfind('.');
    return dot == std::string::npos ? std::string() : s.substr(dot + 1);
}

std::string base_name(const std::string &path) { return std::filesystem::path(path).filename().string(); }

// Readable, time-sortable file stem: <task>_<YYYYmmdd-HHMMSS>_<WxH>_<N>s_seed<seed>, using the local time the
// job was submitted (e.g. txt2video_20261204-153012_1344x768_5s_seed11).  Caller holds the queue lock.
std::mutex stem_mu;
std::map<std::string, std::string> stem_cache;  // job id -> file stem, fixed the first time it is asked for

std::string video_file_stem(const Job &x) {
    std::lock_guard<std::mutex> lk(stem_mu);
    auto it = stem_cache.find(x.id);
    if (it != stem_cache.end()) return it->second;
    const std::time_t t = std::time_t(std::time(nullptr) - (now_s() - x.created));
    std::tm tm{};
#ifdef _WIN32
    localtime_s(&tm, &t);
#else
    localtime_r(&t, &tm);
#endif
    char ts[32];
    std::strftime(ts, sizeof(ts), "%Y%m%d-%H%M%S", &tm);
    const int frames = x.request.frames > 0 ? x.request.frames : 3 * kVideoFps;
    char buf[192];
    std::snprintf(buf, sizeof(buf), "%s_%s_%dx%d_%ds_seed%llu", task_name(x.request.task), ts, x.request.width,
                  x.request.height, int(std::lround(double(frames) / kVideoFps)), (unsigned long long)x.request.seed);
    return stem_cache[x.id] = buf;
}

std::string content_type_for(const std::string &path) {
    const std::string ext = primary_extension(path.c_str());
    if (ext == "mp4" || ext == "m4v") return "video/mp4";
    if (ext == "avi") return "video/x-msvideo";
    if (ext == "webm") return "video/webm";
    return "application/octet-stream";
}

// Accepts a data: URI, a base64 payload, or a filesystem path.
Image image_from_condition(const nlohmann::json &c, const std::string &out_dir) {
    std::string payload;
    for (const char *k : {"uri", "data", "image", "b64_json"})
        if (c.contains(k) && c[k].is_string() && !c[k].get<std::string>().empty()) {
            payload = c[k].get<std::string>();
            break;
        }
    if (payload.empty()) fail("image condition needs a uri/data/image string");
    if (payload.rfind("data:", 0) == 0) return decode_image(base64_decode(payload));
    if (payload.find("base64,") != std::string::npos && payload.size() > 128)
        return decode_image(base64_decode(payload));
    std::string p = payload;
    if (p.rfind("file://", 0) == 0) p = p.substr(7);
    if (!std::filesystem::exists(p) && !std::filesystem::exists(out_dir + "/" + p))
        return decode_image(base64_decode(payload));  // last resort: raw base64
    if (!std::filesystem::exists(p)) p = out_dir + "/" + p;
    return load_image(p);
}

// Map a duration to the model's aligned frame count.  The model aligns again; doing it here lets us
// choose the right preset in the response metadata.
int frames_for_duration(double seconds) {
    const int raw = int(std::llround(seconds * kVideoFps));
    return raw + ((5 - raw) % 17 + 17) % 17;
}

std::string status_name(JobState s) {
    switch (s) {
        case JobState::queued: return "queued";
        case JobState::running: return "in_progress";
        case JobState::done: return "completed";
        case JobState::failed: return "failed";
        case JobState::cancelled: return "cancelled";
    }
    return "unknown";
}

int progress_percent(const Job &j) {
    if (j.state == JobState::done) return 100;
    struct StageSpan {
        const char *stage;
        int begin, weight;
    };
    static const StageSpan one_pass[] = {
        {"text_encoder", 0, 3}, {"text_refiner", 0, 3}, {"keyframe", 3, 4}, {"reference", 3, 4},
        {"noise", 7, 0},        {"denoise", 7, 75},     {"vae", 82, 14},    {"audio_vae", 96, 2},
        {"done", 98, 2},
    };
    // two-stage presets: stage 1 takes about half of the time, the refiner about a quarter
    static const StageSpan two_stage[] = {
        {"text_encoder", 0, 3}, {"text_refiner", 0, 3}, {"keyframe", 3, 4}, {"noise", 7, 0},
        {"denoise", 7, 52},     {"bridge", 59, 4},      {"refine", 63, 25}, {"vae", 88, 8},
        {"audio_vae", 96, 2},   {"done", 98, 2},
    };
    const StageSpan *span = nullptr;
    auto find = [&](const auto &table) {
        for (const auto &s : table)
            if (j.stage == s.stage) {
                span = &s;
                break;
            }
    };
    if (j.two_stage)
        find(two_stage);
    else
        find(one_pass);
    if (!span) return 0;
    const double fraction = j.total > 0 ? std::max(0.0, std::min(1.0, double(j.step) / j.total)) : 0.0;
    return std::min(99, span->begin + int(span->weight * fraction));
}

nlohmann::json video_json(ServerContext &ctx, const std::shared_ptr<Job> &job, bool with_files) {
    nlohmann::json j = {{"id", ""}, {"object", "video"}, {"status", "queued"}, {"progress", 0}, {"created_at", 0}};
    std::string id, stem;
    ctx.queue.read(job, [&](Job &x) {
        id = x.id;
        const double now = now_s();
        const auto wall = [&](double t) { return int64_t(std::time(nullptr) - (now - t)); };
        const int frames = x.request.frames > 0 ? x.request.frames : frames_for_duration(3.0);
        const double seconds = std::round(100.0 * frames / kVideoFps) / 100.0;
        stem = video_file_stem(x);
        j = {{"id", x.id},
             {"object", "video"},
             {"model", ctx.model_name},
             {"status", status_name(x.state)},
             {"progress", progress_percent(x)},
             {"created_at", wall(x.created)},
             {"size", std::to_string(x.request.width) + "x" + std::to_string(x.request.height)},
             {"seconds", seconds},
             {"quality", "standard"},
             {"seed", x.request.seed}};
        if (x.started > 0) j["started_at"] = wall(x.started);
        if (x.finished > 0) j["completed_at"] = wall(x.finished);
        if (x.started > 0) {
            const double elapsed = (x.finished > 0 ? x.finished : now) - x.started;
            j["elapsed_seconds"] = std::round(1000.0 * elapsed) / 1000.0;
        }
        if (!x.stage.empty()) j["stage"] = x.stage;
        j["progress_detail"] = {{"step", x.step}, {"total", x.total}};
        if (!x.error.empty()) j["error"] = {{"message", x.error}, {"type", "generation_error"}};
    });
    if (with_files) {
        std::lock_guard<std::mutex> lk(media_mu);
        auto it = media_cache.find(id);
        if (it != media_cache.end()) {
            j["file_path"] = it->second;
            j["url"] = "/v1/videos/" + id + "/content";
        }
    }
    if (j.contains("status") && j["status"] == "completed") {
        j["url"] = "/v1/videos/" + id + "/content";
        std::lock_guard<std::mutex> lk(media_mu);
        auto it = media_cache.find(id);
        j["content_type"] = it == media_cache.end() ? preferred_video_content_type() : content_type_for(it->second);
        j["filename"] = it != media_cache.end() ? base_name(it->second)
                                                 : stem + (j["content_type"] == "video/mp4" ? ".mp4" : ".avi");
    }
    return j;
}

// Writes the media on first request and caches the primary file.  Safe without the queue lock: a finished
// job's Result is immutable and the shared_ptr keeps it alive past eviction.
std::string ensure_media(ServerContext &ctx, const std::shared_ptr<Job> &job) {
    {
        std::lock_guard<std::mutex> lk(media_mu);
        auto it = media_cache.find(job->id);
        if (it != media_cache.end()) return it->second;
    }
    bool done = false;
    std::string name;
    ctx.queue.read(job, [&](Job &x) {
        done = x.state == JobState::done;
        name = video_file_stem(x);
    });
    if (!done) fail("video is not ready");
    const Result &r = job->result;
    if (r.video.frames.empty()) fail("video result has no frames");
    std::filesystem::create_directories(ctx.out_dir);
    // Never overwrite an earlier file (a restarted server can repeat a name within the same second).
    std::string stem = ctx.out_dir + "/" + name;
    for (int k = 2; std::filesystem::exists(stem + ".mp4") || std::filesystem::exists(stem + ".avi"); ++k)
        stem = ctx.out_dir + "/" + name + "_" + std::to_string(k);
    auto mo = write_video_media(stem + ".mp4", r.video, r.audio);
    std::string primary = mo.files.empty() ? std::string() : mo.files.front();
    if (primary.empty()) fail("could not write video output");
    std::lock_guard<std::mutex> lk(media_mu);
    media_cache[job->id] = primary;
    return primary;
}

}  // namespace

void register_videos(httplib::Server &srv, ServerContext &ctx) {
    // POST /v1/videos
    srv.Post("/v1/videos", [&](const httplib::Request &http, httplib::Response &res) {
        try {
            auto b = nlohmann::json::parse(http.body);
            std::string task = b.value("task", std::string("txt2video"));
            Request r;
            if (task == "txt2video" || task == "t2va") {
                r.task = Task::txt2video;
            } else if (task == "img2video" || task == "fl2va") {
                r.task = Task::img2video;
            } else if (task == "ref2video" || task == "ref2va") {
                r.task = Task::ref2video;
            } else {
                return json_error(res, 400,
                                  "unsupported task " + task + " (use txt2video|img2video|ref2video|t2va|fl2va|ref2va)");
            }
            const auto info = ctx.model.info();
            if (std::find(info.tasks.begin(), info.tasks.end(), r.task) == info.tasks.end())
                return json_error(res, 400, std::string("the loaded model does not support ") + task_name(r.task));
            r.prompt = b.value("prompt", std::string());
            if (r.prompt.empty()) return json_error(res, 400, "prompt is required");
            r.seed = resolve_seed(b.value("seed", int64_t(-1)));
            r.steps = b.value("steps", 0);
            if (r.steps != 0 && r.steps != 4 && r.steps != 8)
                return json_error(res, 400, "steps must be 4 or 8");

            // target {short_edge, aspect_ratio, duration_seconds}.  Canvas math follows upstream adapt_shape_v1;
            // which canvases can actually run is decided by the model's presets (Sol decoder kernels).
            nlohmann::json target = b.value("target", nlohmann::json::object());
            const int short_edge = target.value("short_edge", 480);
            if (short_edge != 240 && short_edge != 360 && short_edge != 480 && short_edge != 768)
                return json_error(res, 400, "short_edge must be 240, 360, 480 or 768");
            std::string aspect = target.value("aspect_ratio", std::string("auto"));
            const auto &ratios = vhost::video_aspect_ratios();
            if (aspect != "auto" && std::find(ratios.begin(), ratios.end(), aspect) == ratios.end())
                return json_error(res, 400, "aspect_ratio must be auto, 21:9, 16:9, 4:3, 1:1, 3:4 or 9:16");
            double duration = target.value("duration_seconds", 3.0);
            if (duration != 3.0 && duration != 5.0 && duration != 15.0)
                return json_error(res, 400, "duration_seconds must be 3, 5 or 15");
            r.frames = frames_for_duration(duration);
            r.fps = float(kVideoFps);

            // conditions: img2video takes keyframes with frame_index 0 (first, the default) and/or -1 (last);
            // ref2video consumes all role=reference images in array order.
            std::vector<std::pair<int, Image>> keyframes;
            if (b.contains("conditions") && b["conditions"].is_array()) {
                for (auto &c : b["conditions"]) {
                    const std::string type = c.value("type", std::string("image"));
                    const std::string role = c.value(
                        "role", std::string(r.task == Task::ref2video ? "reference" : "keyframe"));
                    if (type != "image") continue;
                    // Keep the old img2video alias: either keyframe or reference
                    // used to denote its single first frame.  Ref2VA needs the
                    // explicit reference role.
                    if (r.task == Task::img2video && role != "keyframe" && role != "reference") continue;
                    if (r.task == Task::ref2video && role != "reference") continue;
                    if (r.task != Task::img2video && r.task != Task::ref2video) continue;
                    if (r.task == Task::img2video) {
                        const int fi = c.contains("frame_index") ? c["frame_index"].get<int>() : 0;
                        if (fi != 0 && fi != -1)
                            return json_error(res, 400, "img2video frame_index must be 0 (first frame) or -1 (last frame)");
                        for (auto &k : keyframes)
                            if (k.first == fi) return json_error(res, 400, "img2video got two keyframes for the same frame_index");
                        keyframes.emplace_back(fi, image_from_condition(c, ctx.out_dir));
                        continue;
                    }
                    r.images.push_back(image_from_condition(c, ctx.out_dir));
                }
            }
            std::sort(keyframes.begin(), keyframes.end(), [](auto &a, auto &b) { return a.first > b.first; });
            for (auto &k : keyframes) {
                r.keyframe_indices.push_back(k.first);
                r.images.push_back(std::move(k.second));
            }
            // Compatibility: input_reference may carry the first frame directly.
            if (r.images.empty() && b.contains("input_reference") && b["input_reference"].is_string()) {
                nlohmann::json c = {{"uri", b["input_reference"]}};
                r.images.push_back(image_from_condition(c, ctx.out_dir));
            }
            if (r.task == Task::img2video && r.images.empty())
                return json_error(res, 400, "img2video needs a first-frame (frame_index 0) or last-frame (frame_index -1) image in conditions");
            if (r.task == Task::ref2video && r.images.empty())
                return json_error(res, 400, "ref2video needs one to three reference images in conditions");
            if (r.task == Task::ref2video && r.images.size() > 3)
                return json_error(res, 400, "ref2video accepts at most three reference images");

            // auto: txt2video/ref2video use 16:9 (upstream task default); img2video at 768 follows the keyframe,
            // snapped to the closest listed ratio because decoder kernels exist only for those canvases.  The
            // 480/360/240 classes (ours, not upstream) are 16:9 only.
            if (aspect == "auto")
                aspect = r.task == Task::img2video && short_edge == 768
                             ? vhost::nearest_video_aspect(r.images[0].width, r.images[0].height)
                             : std::string("16:9");
            int aw = 0, ah = 0;
            vhost::parse_aspect_ratio(aspect, aw, ah);
            const auto canvas = vhost::video_canvas(short_edge, aw, ah);
            r.width = canvas[0];
            r.height = canvas[1];
            {
                bool ready = false;
                for (const auto &p : info.presets)
                    if (p.width == r.width && p.height == r.height && p.duration_seconds == duration && p.ready) ready = true;
                if (!ready)
                    return json_error(res, 400,
                                      "no decoder kernels for " + std::to_string(r.width) + "x" +
                                          std::to_string(r.height) + " " + std::to_string(int(duration)) +
                                          " s in this model directory (see GET /health presets)");
            }

            auto job = ctx.queue.submit(std::move(r));
            res.status = 202;
            res.set_content(video_json(ctx, job, false).dump(), "application/json");
        } catch (const std::exception &e) {
            json_error(res, 400, e.what());
        }
    });

    // GET /v1/videos
    srv.Get("/v1/videos", [&](const httplib::Request &, httplib::Response &res) {
        nlohmann::json data = nlohmann::json::array();
        for (auto &job : ctx.queue.recent()) data.push_back(video_json(ctx, job, true));
        res.set_content(nlohmann::json{{"object", "list"}, {"data", data}}.dump(), "application/json");
    });

    // GET /v1/videos/{id}
    srv.Get(R"(/v1/videos/([A-Za-z0-9_]+))", [&](const httplib::Request &http, httplib::Response &res) {
        auto job = ctx.queue.find(http.matches[1].str());
        if (!job) return json_error(res, 404, "video not found");
        res.set_content(video_json(ctx, job, true).dump(), "application/json");
    });

    // GET /v1/videos/{id}/content
    srv.Get(R"(/v1/videos/([A-Za-z0-9_]+)/content)", [&](const httplib::Request &http, httplib::Response &res) {
        auto job = ctx.queue.find(http.matches[1].str());
        if (!job) return json_error(res, 404, "video not found");
        try {
            const std::string path = ensure_media(ctx, job);
            std::ifstream f(path, std::ios::binary);
            if (!f) return json_error(res, 404, "video file missing");
            std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            res.set_header("Content-Disposition", "inline; filename=\"" + base_name(path) + "\"");
            res.set_content(bytes, content_type_for(path));
        } catch (const std::exception &e) {
            json_error(res, 409, e.what());
        }
    });
}

}  // namespace axd
