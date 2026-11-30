// Video/audio delivery helpers.  H.264+AAC MP4 uses an external ffmpeg when
// available; otherwise the caller still receives a usable AVI and WAV pair.
#pragma once

#include <string>
#include <vector>

#include "task.hpp"

namespace axd {

struct MediaOutput {
    std::string requested;       // path passed by the caller
    std::string container;       // "mp4", "avi+wav", ...
    std::vector<std::string> files;  // files actually written, primary first
    bool transcoded = false;     // true when ffmpeg produced the requested file
    std::string note;
};

// Writes a 16-bit PCM RIFF/WAVE file. samples are interleaved float32.
bool write_wav(const std::string &path, const Audio &audio);

// Writes a Motion-JPEG ("MJPG") AVI (video only). The companion WAV carries audio.
bool write_avi(const std::string &path, const Video &video);

// Primary entry point. If ffmpeg is available (or AXD_FFMPEG names one), write
// exactly `out_path` as H.264/AAC MP4. Otherwise write `<stem>.avi` plus
// `<stem>.wav` and return both paths. Set AXD_FFMPEG=none to force fallback.
MediaOutput write_video_media(const std::string &out_path, const Video &video, const Audio &audio);

// Content type the next write_video_media call is expected to produce. Muxing can still
// fall back to AVI if ffmpeg is present but fails; callers with a written path should
// classify that path instead.
std::string preferred_video_content_type();

}  // namespace axd
