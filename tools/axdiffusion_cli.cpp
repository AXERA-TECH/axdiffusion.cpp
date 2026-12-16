// axdiffusion-cli: run one request (or N repeats) from the command line.
//   axdiffusion-cli --model DIR --prompt TEXT [--size N | WxH] [--seed N] [--out out.png]
//                   [--image REF]... [--lora-dir DIR] [--lora NAME[:SCALE]]... [--repeat N] [--steps N] [--refine N]
//                   [--blocks N] [--dump-dir DIR] [--quiet]
//   axdiffusion-cli --model DIR --task txt2video|img2video|ref2video --prompt TEXT
//                   [--image first.png|reference.png]... [--last-image last.png] [--resolution 240p|360p|480p|768p] [--aspect auto|21:9|16:9|4:3|1:1|3:4|9:16]
//                   [--duration 3|5|15] [--steps 4|8] [--seed N] [--out out.mp4]
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <string>

#include "common.hpp"
#include "json.hpp"
#include "media_io.hpp"
#include "model.hpp"
#include "video_host.hpp"

static void usage() {
    std::fprintf(stderr,
                 "usage: axdiffusion-cli --model DIR --prompt TEXT [--size N|WxH]\n"
                 "                       [--seed N] [--out PNG] [--image REF]... [--lora-dir DIR] [--lora NAME[:SCALE]]...\n"
                 "                       [--repeat N] [--steps N] [--blocks N] [--dump-dir DIR] [--quiet]\n"
                 "                       [--refine 1|2]   (two-pass: half-size image, then N steps at --size)\n"
                 "       axdiffusion-cli --model DIR --task txt2video|img2video|ref2video --prompt TEXT\n"
                 "                       [--image first.png|reference.png]... [--last-image last.png] [--resolution 240p|360p|480p|768p] [--aspect auto|21:9|16:9|4:3|1:1|3:4|9:16]\n"
                 "                       [--duration 3|5|15] [--steps 4|8] [--seed N] [--out out.mp4]\n"
                 "       common: [--device N]   (AXCL card index, default 0)\n"
                 "               [--memory low|resident]   (low: load weights per phase and stream DiT layers from disk)\n");
}

int main(int argc, char **argv) {
    std::string model_dir, out = "out.png", task, resolution, aspect = "auto";
    axd::Request req;
    axd::ModelOptions opt;
    int repeat = 1, aligned_frames = 0;
    double duration = 3.0;
    std::string last_image;  // img2video: pin the last frame (alone or after --image)
    bool out_set = false;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) {
                usage();
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--model") model_dir = next();
        else if (a == "--task") task = next();
        else if (a == "--prompt") req.prompt = next();
        else if (a == "--size") {  // N (square) or WxH
            const std::string v = next();
            const size_t x = v.find_first_of("xX");
            const std::string w = v.substr(0, x), h = x == std::string::npos ? w : v.substr(x + 1);
            auto digits = [](const std::string &t) { return !t.empty() && t.size() < 6 && t.find_first_not_of("0123456789") == std::string::npos; };
            if (!digits(w) || !digits(h)) { std::fprintf(stderr, "bad --size %s (use N or WxH)\n", v.c_str()); return 2; }
            req.width = std::stoi(w);
            req.height = std::stoi(h);
        }
        else if (a == "--width") req.width = std::stoi(next());
        else if (a == "--height") req.height = std::stoi(next());
        else if (a == "--seed") req.seed = std::stoull(next());
        else if (a == "--out") out = next(), out_set = true;
        else if (a == "--resolution") resolution = next();
        else if (a == "--aspect") aspect = next();
        else if (a == "--duration") duration = std::stod(next());
        else if (a == "--frames") aligned_frames = std::stoi(next());
        else if (a == "--repeat") repeat = std::stoi(next());
        else if (a == "--steps") req.steps = std::stoi(next());
        else if (a == "--refine") req.refine_steps = std::stoi(next());
        else if (a == "--blocks") req.blocks = std::stoi(next());
        else if (a == "--dump-dir") req.dump_dir = next();
        else if (a == "--quiet") axd::g_verbose = false;
        else if (a == "--lora-dir") opt.lora_dir = next();
        else if (a == "--device") opt.device = std::stoi(next());
        else if (a == "--memory") {
            const std::string v = next();
            if (v != "low" && v != "resident") { std::fprintf(stderr, "bad --memory %s (use low or resident)\n", v.c_str()); return 2; }
            opt.low_memory = v == "low";
        }
        else if (a == "--image") req.images.push_back(axd::load_image(next()));
        else if (a == "--last-image") last_image = next();
        else if (a == "--lora") {
            std::string v = next();
            auto c = v.rfind(':');
            axd::LoraSpec s;
            if (c != std::string::npos && c + 1 < v.size() && v.find('/', c) == std::string::npos) {
                s.name = v.substr(0, c);
                s.scale = std::stof(v.substr(c + 1));
            } else {
                s.name = v;
            }
            req.loras.push_back(s);
        } else {
            usage();
            return 2;
        }
    }
    if (model_dir.empty() || req.prompt.empty()) {
        usage();
        return 2;
    }
    if (task.empty()) {
        if (!req.images.empty()) req.task = axd::Task::edit;
    } else if (!axd::parse_task(task, req.task)) {
        std::fprintf(stderr, "unknown --task %s\n", task.c_str());
        return 2;
    }
    if (!last_image.empty()) {
        if (req.task != axd::Task::img2video) {
            std::fprintf(stderr, "error: --last-image needs --task img2video\n");
            return 2;
        }
        if (req.images.size() > 1) {
            std::fprintf(stderr, "error: img2video takes one --image (first frame) and one --last-image\n");
            return 2;
        }
        req.keyframe_indices = req.images.empty() ? std::vector<int>{-1} : std::vector<int>{0, -1};
        req.images.push_back(axd::load_image(last_image));
    }
    const bool video_task = req.task == axd::Task::txt2video || req.task == axd::Task::img2video ||
                            req.task == axd::Task::ref2video;
    if (video_task) {
        if (resolution.empty()) resolution = "480p";
        if (aspect == "landscape") aspect = "16:9";
        if (aspect == "portrait") aspect = "9:16";
        // Same rule as /v1/videos: auto is 16:9, except img2video at 768p follows the first frame.
        if (aspect == "auto")
            aspect = req.task == axd::Task::img2video && resolution == "768p" && !req.images.empty()
                         ? axd::vhost::nearest_video_aspect(req.images[0].width, req.images[0].height)
                         : std::string("16:9");
        const auto &ratios = axd::vhost::video_aspect_ratios();
        int aw = 0, ah = 0;
        if (std::find(ratios.begin(), ratios.end(), aspect) == ratios.end() ||
            !axd::vhost::parse_aspect_ratio(aspect, aw, ah)) {
            std::fprintf(stderr, "error: --aspect must be one of 21:9, 16:9, 4:3, 1:1, 3:4, 9:16\n");
            return 2;
        }
        int short_edge = 0, exact_w = 0, exact_h = 0;
        const size_t cross = resolution.find('x');
        auto number = [](const std::string &t) {
            return !t.empty() && t.size() < 6 && t.find_first_not_of("0123456789") == std::string::npos;
        };
        if (cross != std::string::npos && number(resolution.substr(0, cross)) && number(resolution.substr(cross + 1))) {
            exact_w = std::stoi(resolution.substr(0, cross));  // an explicit canvas, e.g. a stage 1 canvas
            exact_h = std::stoi(resolution.substr(cross + 1));
        } else if (resolution == "240p") short_edge = 240;
        else if (resolution == "360p") short_edge = 360;
        else if (resolution == "480p") short_edge = 480;
        else if (resolution == "768p") short_edge = 768;
        else {
            std::fprintf(stderr, "error: --resolution must be 240p, 360p, 480p, 768p or WxH\n");
            return 2;
        }
        const auto canvas = exact_w ? std::array<int, 2>{exact_w, exact_h} : axd::vhost::video_canvas(short_edge, aw, ah);
        req.width = canvas[0];
        req.height = canvas[1];
        if (aligned_frames > 0) req.frames = aligned_frames;
        else req.frames = int(std::llround(duration * 24.0));
        if (!out_set) out = "out.mp4";
    }
    if (!req.loras.empty() && opt.lora_dir.empty()) opt.lora_dir = ".";
    if (!req.dump_dir.empty() && !std::getenv("AXD_DUMP_DIR")) setenv("AXD_DUMP_DIR", req.dump_dir.c_str(), 1);
    try {
        auto model = axd::create_model(model_dir, opt);
        model->runtime().bind_thread();
        axd::Progress progress;
        progress.report = [](const std::string &stage, int step, int total) {
            if (axd::g_verbose && total) std::fprintf(stderr, "[axdiffusion] %s %d/%d\n", stage.c_str(), step, total);
        };
        for (int k = 0; k < repeat; ++k) {
            auto r = model->run(req, progress);
            std::string path = out;
            if (repeat > 1) {
                auto dot = out.rfind('.');
                path = out.substr(0, dot) + "_" + std::to_string(k) + (dot == std::string::npos ? "" : out.substr(dot));
            }
            double t0 = axd::now_s();
            nlohmann::json media;
            if (!r.video.frames.empty()) {
                auto mo = axd::write_video_media(path, r.video, r.audio);
                r.seconds["media"] = axd::now_s() - t0;
                media = {{"out", mo.files.front()}, {"files", mo.files}, {"container", mo.container},
                         {"transcoded", mo.transcoded}};
                if (!mo.note.empty()) media["note"] = mo.note;
                path = mo.files.front();
            } else if (!r.images.empty()) {
                if (!axd::write_png(path, r.images[0].rgb, r.images[0].width, r.images[0].height))
                    throw std::runtime_error("cannot write " + path);
                r.seconds["png"] = axd::now_s() - t0;
                media = {{"out", path}, {"files", {path}}, {"container", "png"}};
            }
            size_t used = 0, total = 0;
            model->runtime().cmm(used, total);
            nlohmann::json j = {{"run", k},          {"out", path},          {"seed", req.seed},
                                {"tokens", r.token_ids.size()}, {"truncated", r.truncated},
                                {"load_s", model->load_seconds()}, {"seconds", r.seconds},
                                {"metrics", r.metrics}, {"cmm_used_gib", used / 1073741824.0}};
            if (!media.is_null()) j["media"] = media;
            if (!req.dump_dir.empty()) j["ids"] = r.token_ids;
            std::printf("%s\n", j.dump().c_str());
            std::fflush(stdout);
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
