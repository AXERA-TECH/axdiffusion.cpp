# HTTP API

`axdiffusion-server` 同时提供 OpenAI Images 与 A1111 (SD WebUI) 两套接口。所有 JSON 错误返回
`{"error": {"message": "...", "type": "invalid_request_error"}}`，HTTP 状态码 400/404。

## OpenAI Images

### `POST /v1/images/generations`

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `prompt` | string | 必填 | 提示词（上限由模型目录的档位决定，当前 512 token；超出部分截断，`info.truncated` 为真） |
| `model` | string | — | 可省略；`GET /v1/models` 返回的 id |
| `n` | int | 1 | 1–4 |
| `size` | string | `1024x1024` | 正方形尺寸，可用值见 `GET /health` 的 `sizes`（由模型目录里的 DiT 档位决定） |
| `response_format` | string | `b64_json` | `b64_json` 或 `url` |
| `seed` | int | 随机 | 扩展字段；`n` > 1 时依次 +1 |
| `steps` | int | 6 | 扩展字段，1–6 |
| `refine_steps` | int | 0 | 扩展字段，大图加速：`1` 或 `2`，见下文；`0` 为直接出图 |
| `loras` | array | `[]` | 扩展字段，`[{"name": "...", "scale": 1.0}]` |

响应：

```json
{
  "created": 1795240000,
  "data": [{"b64_json": "iVBORw0...", "revised_prompt": "..."}],
  "info": [{"seed": 42, "size": "1024x1024", "width": 1024, "height": 1024, "tokens": 51, "loras": [], "lora_build_s": 0.0,
            "seconds": {"text_encoder": 0.17, "dit": 5.56, "vae": 0.64, "total": 6.38}}]
}
```

`response_format: "url"` 时 `data[i].url` 指向 `GET /files/<name>.png`。

### `GET /v1/models`

返回 `{"object": "list", "data": [{"id": "minimax-h3-image", ...}]}`。

### `GET /v1/loras`

返回 `{"data": [{"name": "..."}]}`，即 `--lora-dir` 中可用的 LoRA。

## A1111 / SD WebUI

### `POST /sdapi/v1/txt2img`

| 字段 | 说明 |
|---|---|
| `prompt` | 提示词；可含 `<lora:NAME:SCALE>` |
| `width`, `height` | 需相等，可用值见 `GET /health` 的 `sizes` |
| `seed` | `-1` 为随机 |
| `batch_size`, `n_iter` | 乘积 ≤ 4 |
| `steps`, `cfg_scale`, `sampler_name`, `negative_prompt` | 接受但忽略 |
| `enable_hr`, `hr_scale`, `hr_second_pass_steps` | 大图加速：`width`×`height` 是第一遍的尺寸，输出为它的 2 倍（`hr_scale` 只接受 2）；`hr_second_pass_steps` 取 1（默认）或 2 |

响应：`{"images": ["<base64 PNG>", ...], "parameters": {...}, "info": "<JSON 字符串>"}`。

其它：`GET /sdapi/v1/sd-models`、`/sdapi/v1/loras`、`/sdapi/v1/options`、`/sdapi/v1/samplers`。

## 异步任务（网页与长任务使用）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/jobs` | 提交：`{task, prompt, width, height, seed, steps, refine_steps, loras, images:[base64]}`，返回 202 与任务对象 |
| GET | `/v1/jobs/{id}` | 状态 `queued/running/succeeded/failed/cancelled`、阶段 `stage`、进度 `progress.step/total`；成功后带 `images`（base64 PNG）与 `info` |
| GET | `/v1/jobs/{id}/events` | Server-Sent Events：每次进度变化一条 `progress`，结束时一条 `done` |
| DELETE | `/v1/jobs/{id}` | 取消：排队中的直接移除，运行中的在下一步停止 |

`task` 取值：`txt2img`、`edit`（带 `images` 时自动为 edit），以及视频任务（`txt2video` 等，视频模型提供时可用）。
同一时刻只有一个任务在 NPU 上执行，其余排队；同步接口（OpenAI、A1111）内部也走同一个队列。

## 视频接口（`/v1/videos`）

视频模型（`arch=minimax-h3-video`）提供与上游一致风格的异步视频接口。请求体字段：
`task`、`prompt`、`conditions`、`target{short_edge,aspect_ratio,duration_seconds}`、`seed`、`steps`。

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/v1/videos` | 提交视频任务，返回 202 与任务对象 |
| GET | `/v1/videos/{id}` | 状态 `queued/in_progress/completed/failed/cancelled`、`progress`（0–100）、`stage`、`progress_detail`、完成后 `url` 等 |
| GET | `/v1/videos/{id}/content` | 取视频文件；带 ffmpeg 时为 H.264+AAC MP4，否则为 Motion-JPEG AVI（音频另见同名 WAV） |
| GET | `/v1/videos` | 最近的视频任务，新→旧；包含排队、运行中和仍在服务端保留的已完成/失败任务 |

`task` 接受 `txt2video`/`t2va`（文生视频）、`img2video`/`fl2va`（首帧条件）与
`ref2video`/`ref2va`（1–3 张图片参考）。`img2video` 接受首帧（`frame_index: 0`，缺省值）、尾帧
（`frame_index: -1`）或两者都给（首尾帧，用于控制分镜），每个位置最多一张，与官方 FL2VA 的三种组合一致：

```json
{
  "task": "img2video",
  "prompt": "a cat walking on a sunny beach",
  "conditions": [{"type": "image", "role": "keyframe", "frame_index": 0,
                  "uri": "data:image/png;base64,<...>"}],
  "target": {"short_edge": 480, "aspect_ratio": "16:9", "duration_seconds": 3},
  "seed": 42,
  "steps": 4
}
```

首尾帧时在 `conditions` 里再加一项 `{"type": "image", "role": "keyframe", "frame_index": -1, "uri": "..."}`，
数组顺序不限。两张图都按目标画幅居中裁切；首尾帧比单首帧多一帧条件，序列更长，耗时略增。768p 5 秒的 21:9、16:9、9:16
三档加首尾帧会超出模型支持的最长序列，任务会失败并提示改用 3 秒、4:3/1:1/3:4 或 480p；其余档位均可用。`frame_index`
取 0、-1 以外的值返回 400。

`ref2video` 按 `conditions` 数组顺序读取 `role=reference` 的图片；`frame_index` 对参考图没有意义，会被忽略。
参考图数量必须是 1–3 张：

```json
{
  "task": "ref2video",
  "prompt": "the cat from the second reference jumps onto the table and sniffs the ramen",
  "conditions": [
    {"type": "image", "role": "reference", "uri": "data:image/png;base64,<...>"},
    {"type": "image", "role": "reference", "uri": "data:image/png;base64,<...>"}
  ],
  "target": {"short_edge": 480, "aspect_ratio": "16:9", "duration_seconds": 3},
  "seed": 42,
  "steps": 4
}
```

参考图不绑定目标画布：每张图保持比例缩放到模型目录 `axdiffusion.json` 的 `reference_short_edge`
（默认 768），再把宽高分别就近取 32 的倍数。首帧和参考图都按官方流程在像素空间切成 256 px 分块，
块间至少重叠 64 px，编码得到的 moments 在 latent 空间线性融合；因此预处理宽高只要是 32 的倍数即可，
不需要按画布维护专用编码 kernel。
`ref2video` 只由带该任务的独立 Ref2VA 模型目录提供，FL2VA 目录不会开放它。

- `conditions[].uri` 可以是 `data:` URI、纯 base64，或服务端可读的图片路径；也兼容顶层 `input_reference`。
- `target.short_edge` 为 `768`、`480`、`360` 或 `240`。`768` 与上游一致：`aspect_ratio` 可选 `21:9`、`16:9`、`4:3`、`1:1`、`3:4`、`9:16`，
  画布按短边 768、面积不超过 1344×768、宽高各自就近取 32 的倍数，依次为 1536×672、1344×768、1024×768、768×768、
  768×1024、768×1344。`480`、`360`、`240` 只有 `16:9`，分别是 864×480、640×352、416×256
  （240 按同一取整规则得到 256 高）。
- `aspect_ratio` 缺省或为 `auto` 时：文生视频、参考图生视频用 `16:9`；首帧生视频在 768 下取最接近首帧图比例的一档，
  再把首帧居中裁到该比例。
- `duration_seconds` 支持 `3`、`5` 与 `15`。`15` 只有 `short_edge: 768`、`16:9`（成片 1344×768），走两阶段流程，
  需要服务以 `--memory low` 启动且模型目录带 `refine/`；文生视频和首帧生视频可用。这样启动的服务收到 768、`16:9`、
  `5` 秒的请求时同样走两阶段（成片 1344×768、121 帧）；常驻服务对它用单阶段预设（124 帧）。所选画布和时长在模型目录里没有对应的视频解码 kernel 时，请求直接返回 400；
  可用组合见 `GET /health` 的 `presets`。
- `steps` 省略时为 4。

`progress` 是整个任务的单调总体进度，不会在阶段切换时归零；各阶段按权重大致估算为：文本编码 3%、首帧/参考图编码 4%、
去噪 75%、视频解码 14%、音频解码 2%、封装 2%。`stage` 仍是服务端内部阶段名（`text_encoder`、`text_refiner`、
`keyframe`/`reference`、`noise`、`denoise`、`vae`、`audio_vae`、`done`），`progress_detail.step/total` 是该阶段内部的步数，
例如去噪阶段的 `step: 2, total: 4`。

响应示例（完成后 `url` 指向 `/v1/videos/{id}/content`）：

```json
{"id": "job_000001_1a2b3c4d", "object": "video", "model": "MiniMax-H3-AX8860",
 "status": "completed", "progress": 100, "size": "864x480", "seconds": 3.04,
 "stage": "done", "progress_detail": {"step": 1, "total": 1},
 "content_type": "video/mp4", "filename": "txt2video_20261204-153012_864x480_3s_seed42.mp4",
 "seed": 42, "elapsed_seconds": 70.25,
 "url": "/v1/videos/job_000001_1a2b3c4d/content", "completed_at": 1760000000}
```

完成的 job 带 `filename`（服务端 `--out-dir` 里的文件名，格式 `<任务>_<提交时间>_<宽x高>_<时长>_seed<种子>`，
同名时追加 `_2`；`/content` 响应的 `Content-Disposition` 也用它）、`content_type`（`video/mp4`；没有可用 ffmpeg 或转封装失败时为 `video/x-msvideo`）、实际使用的
`seed`，以及从开始运行到完成的 `elapsed_seconds`（秒）。媒体文件在首次请求 `/content` 时才写出，因此这组字段
不包含首次转封装/写文件的等待时间；实际响应类型以 `/content` 的 `Content-Type` 为准。

`GET /health` 的视频模型额外返回 `presets`，只列模型目录中已就绪的档位；网页的预设下拉以它为准：

```json
{"arch": "minimax-h3-video", "tasks": ["ref2video"],
 "sizes": ["864x480", "1344x768"],
 "presets": [{"name": "480p/16:9/3s", "width": 864, "height": 480, "duration_seconds": 3, "ready": true},
             {"name": "480p/5s", "width": 864, "height": 480, "duration_seconds": 5, "ready": true},
             {"name": "768p/16:9/5s", "width": 1344, "height": 768, "duration_seconds": 5, "ready": true}]}
```

`sizes` 已去重；多时长共用同一尺寸时只出现一次。

## 大图加速（`refine_steps`）

可选的两遍出图，只用于文生图，默认关闭。服务先按一半宽高（取 32 的倍数）出一张完整的图，放大到目标尺寸后
编码回潜空间并加噪，再在目标尺寸上只跑最后 1 步或 2 步。

- 输出需不小于 300 万像素（例如 2048×1536）；更小的尺寸直接出图更合适，会返回错误。
- 构图与小图一致，细节比直接出图少一些。补 2 步细节更多、耗时更长，人像皮肤可能多出斑点。
- AX8860 上 2048×2048：直接出图 27.3 s，补 1 步 19.8 s，补 2 步 23.8 s；4096×4096：167.4 s、88.6 s、114.4 s。
- `GET /health` 的 `refine` 给出可用的步数与最小像素数：`{"steps": [1, 2], "min_pixels": 3145728}`；模型目录
  没有 VAE 编码 kernel 时 `steps` 为空。
- 任务阶段依次为 `text_encoder`、`denoise`、`base_vae`、`refine_encode`、`refine`、`vae`；结果 `info` 带
  `refine_steps`，`info.seconds` 里 `base_*` 是第一遍各阶段耗时，`total` 为两遍合计。

## 其它

- `GET /health`：`{"status", "model", "arch", "tasks", "sizes", "presets", "lora", "refine", "max_references", "load_s", "requests", "queued", "cmm_used_gib"}`
- `GET /files/<name>.png`：`response_format=url` 生成的图片
