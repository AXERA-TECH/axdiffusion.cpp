# axdiffusion.cpp

在 AXERA AX8860 NPU 上运行文生图模型的 C++ 推理程序。文本编码器、DiT、VAE 全部在 NPU 上执行；
所有权重启动时一次性常驻 NPU 内存，之后每张图只做计算。提供命令行工具、内置网页，以及兼容
**OpenAI Images API** 与 **A1111 (SD WebUI) API** 的 HTTP 服务，支持**动态 LoRA**。

当前支持的模型：**MiniMax-H3-Image**（文生图与编辑，6 步蒸馏，无 CFG）、**MiniMax-H3**（文生视频与首帧/首尾帧生视频，带音频，4 步）、
**MiniMax-H3-Ref2V**（1–3 张参考图生视频，带音频，4 步）。

![内置生图网页](docs/webui.jpg)

内置网页：896×1184，AX8860 上单张 6.8 秒。

## 性能（AX8860，4 核 NPU，常驻服务）

| 任务 | 单张耗时 | 其中 DiT | VAE 解码 |
|---|---|---|---|
| 文生图 512×512 | 2.7 s | 2.2 s | 0.36 s |
| 文生图 1024×1024 | 6.7 s | 5.9 s | 0.64 s |
| 文生图 1024×1024 + LoRA（已缓存） | 7.0 s | 6.2 s | 0.64 s |
| 文生图 2048×2048 | 27.4 s | 24.1 s | 3.1 s |
| 文生图 3840×2176 | 65.9 s | 60.0 s | 5.6 s |
| 文生图 4096×4096 | 167.4 s | 155.5 s | 11.5 s |
| 文生图 2048×2048，大图加速（补 1 步 / 2 步） | 19.8 s / 23.8 s | — | 3.1 s |
| 文生图 4096×4096，大图加速（补 1 步 / 2 步） | 88.6 s / 114.4 s | — | 11.6 s |
| 编辑 1024×1024，1 张参考图 | 21.3 s | 17.2 s | 0.64 s |
| 编辑 2048×2048，1 张参考图 | 45.2 s | 38.6 s | 3.2 s |

启动（全部权重载入 NPU 内存）约 23 s；常驻 NPU 内存约 31 GiB，使用编辑后约 34 GiB。

大图加速是可选项，默认关闭：先按一半宽高出图，放大后回到潜空间加噪，只在目标尺寸上跑最后 1 步或 2 步。
构图与小图一致，细节比直接出图少一些；补 2 步细节更多，人像皮肤可能多出斑点。输出不小于 300 万像素时可用。

## 准备模型

下载 AX8860 版模型文件 `AXERA-TECH/MiniMax-H3-Image-AX8860`（含编译好的 AXModel 与转换后的权重），
例如放在 `/data/MiniMax-H3-Image-AX8860`。模型遵循 MiniMax-H3-Image Community License，
使用前请阅读模型仓库中的 `LICENSE`。

## 编译

板端编译：

```bash
git clone https://github.com/AXERA-TECH/axdiffusion.cpp.git
cd axdiffusion.cpp
cmake -S . -B build
cmake --build build -j8
```

在 x86 主机上交叉编译（需要 Arm GNU 工具链 13.2 / 13.3 和板上 `/usr/local/axhelix` 的拷贝）：

```bash
cmake -S . -B build-aarch64 -DCMAKE_TOOLCHAIN_FILE=cmake/aarch64-toolchain.cmake \
      -DTOOLCHAIN_ROOT=/path/to/arm-gnu-toolchain -DAXCL_ROOT=/path/to/axhelix
cmake --build build-aarch64 -j
```

产物是 `axdiffusion-cli` 和 `axdiffusion-server`。环境准备、部署、选项和常见问题见 [编译指南](docs/build.md)。

## 命令行

```bash
./build/axdiffusion-cli --model /data/MiniMax-H3-Image-AX8860 \
    --prompt "A photograph of an orange tabby cat sitting on a wooden windowsill" \
    --size 1024 --seed 42 --out cat.png
```

| 选项 | 说明 |
|---|---|
| `--size N` / `--size WxH` | 输出尺寸，宽高为 32 的倍数、不小于 256，最大约 1670 万像素（如 4096×4096） |
| `--image FILE` | 参考图编辑，可重复指定，最多 3 张；参考图任意比例（1:1 到 3:1） |
| `--seed N` | 随机种子（与 PyTorch `torch.randn` 的 CPU 结果一致） |
| `--lora-dir DIR --lora NAME[:SCALE]` | 使用 LoRA，可重复指定多个 |
| `--refine 1` / `--refine 2` | 大图加速：一半尺寸出图后在 `--size` 上补 1 步或 2 步（输出不小于 300 万像素） |
| `--repeat N` | 同一进程连续出 N 张（看稳态耗时） |
| `--quiet` | 关闭进度日志 |

每张图输出一行 JSON，包含各阶段耗时。

## HTTP 服务

```bash
./build/axdiffusion-server --model /data/MiniMax-H3-Image-AX8860 --port 18500 \
    --lora-dir /data/loras --out-dir ./output
```

浏览器打开 `http://<板子地址>:18500/` 就是内置的生图网页。网页源文件是 `web/index.html`，编译时内嵌进程序。
想改网页又不想重新编译，启动时加 `--web-dir <目录>`：服务每次请求都从 `<目录>/index.html` 读取页面，
改完刷新浏览器即可生效，目录里的其他文件挂在 `/web/` 下。

| API | 路径 |
|---|---|
| OpenAI Images | `POST /v1/images/generations`，`GET /v1/models` |
| A1111 / SD WebUI | `POST /sdapi/v1/txt2img`，`GET /sdapi/v1/sd-models`、`/sdapi/v1/loras`、`/sdapi/v1/options`、`/sdapi/v1/samplers` |
| 网页 | `GET /`：内置生图页面（提示词、尺寸、大图加速、种子、LoRA 叠加、参考图、历史与下载） |
| 异步任务 | `POST /v1/jobs`、`GET /v1/jobs/{id}`（进度）、`GET /v1/jobs/{id}/events`（SSE）、`DELETE /v1/jobs/{id}`（取消） |
| 其它 | `GET /health`，`GET /v1/loras`，`GET /files/<name>.png` |

OpenAI 格式（`n` ≤ 4；`response_format` 为 `b64_json` 或 `url`）：

```bash
curl http://BOARD_IP:18500/v1/images/generations -H 'Content-Type: application/json' -d '{
  "model": "minimax-h3-image",
  "prompt": "a lighthouse on a cliff at sunset",
  "size": "1024x1024",
  "seed": 42,
  "loras": [{"name": "my_style_lora", "scale": 0.8}]
}'
```

A1111 格式（LoRA 写在提示词里）：

```bash
curl http://BOARD_IP:18500/sdapi/v1/txt2img -H 'Content-Type: application/json' -d '{
  "prompt": "a lighthouse on a cliff at sunset <lora:my_style_lora:0.8>",
  "width": 1024, "height": 1024, "seed": -1
}'
```

`steps`、`cfg_scale`、`sampler_name`、`negative_prompt` 会被忽略（模型为 6 步蒸馏、无 CFG）。
大图加速：OpenAI 格式和异步任务加 `"refine_steps": 1`（或 2）；A1111 格式用 `"enable_hr": true`
（`width`/`height` 为第一遍的尺寸，输出是它的 2 倍，`hr_second_pass_steps` 取 1 或 2）。
同一时刻只在 NPU 上生成一张图，并发请求排队；收到 SIGTERM/SIGINT 时等当前任务完成再退出。完整说明见 [docs/api.md](docs/api.md)，
Python 调用示例见 [examples/](examples/)。

## LoRA

- 把 `.safetensors` 格式的 LoRA 放进 `--lora-dir` 目录，按文件名（不含扩展名）引用。
- 支持 diffusers / PEFT（`lora_A`、`lora_B`）与 ComfyUI / kohya（`lora_down`、`lora_up`、`alpha`）两种格式，
  作用于 DiT 50 个块和 token refiner 的 qkv / out / fc1 / fc2。
- 多个 LoRA 可叠加（按 rank 拼接），每个请求可单独设置强度。
- 底模常驻不动，LoRA 在块 kernel 的低秩支路上执行；某个 LoRA 组合第一次使用时构建并缓存（约 5 s），
  之后切换只需重新绑定地址。
- 文件中出现不支持的层或格式（如 DoRA、LoKr、文本编码器 LoRA）时直接报错并列出，不会静默忽略。
- 文生图和参考图编辑的所有分辨率都支持 LoRA。块 kernel 有 rank 64 / 128 两档：按组合后最大的投影 rank 自动选最小够用的一档（128 档 DiT 约慢 8%）；超过 128 时自动用截断 SVD 压到 128（日志会给出保留的能量比例）。

## 参考图编辑

```bash
./build/axdiffusion-cli --model /data/MiniMax-H3-Image-AX8860 \
    --image cat.png --prompt "Make the cat black and add a red scarf" --size 1024 --out edit.png
```

- 1–3 张参考图（PNG / JPEG），比例 1:1 到 3:1；输出尺寸与文生图一样自由指定，最大 4096×4096。
- 编辑用的 kernel 在第一次编辑时加载（约 3 s）。每张参考图增加约 1 s 视觉编码和 3 s VAE 编码（1:1 时）。
- HTTP 接口里在请求中带 `images` 即为编辑，网页上直接上传参考图；见 [docs/api.md](docs/api.md)。

## 视频生成（MiniMax-H3）

加载视频模型目录后，同一套程序生成带立体声音频的视频（24 fps，音频 32 kHz）：文生视频、首帧生视频、
参考图生视频（1–3 张参考图）。文本编码器、视觉编码器、DiT、视频解码器、音频解码器全部在 NPU 上执行，
4 步采样。

768p 5 秒（1344×768，124 帧）在 AX8860（SDK V0.13.1）上的实测，进程启动后第一次请求：

| 任务 | 总耗时 | 去噪 4 步 | 视频解码 | NPU 内存峰值 |
|---|---|---|---|---|
| 文生视频 | **521 s** | 478 s | 42 s | 39.0 GiB |
| 首帧生视频 | **581 s** | 524 s | 44 s | 42.0 GiB |
| 参考图生视频（1 张 16:9 参考图） | **581 s** | 526 s | 43 s | 41.4 GiB |

768p 各画幅文生视频（进程启动后第一次请求，总耗时 / NPU 内存峰值）：

| 画幅 | 尺寸 | 3 秒（73 帧） | 5 秒（124 帧） |
|---|---|---|---|
| 21:9 | 1536×672 | 228 s / 35.9 GiB | 523 s / 39.2 GiB |
| 16:9 | 1344×768 | 229 s / 35.9 GiB | 521 s / 39.0 GiB |
| 4:3 | 1024×768 | 165 s / 34.6 GiB | 360 s / 37.3 GiB |
| 1:1 | 768×768 | 116 s / 33.5 GiB | 228 s / 35.3 GiB |
| 3:4 | 768×1024 | 164 s / 34.6 GiB | 360 s / 37.3 GiB |
| 9:16 | 768×1344 | 229 s / 35.9 GiB | 523 s / 39.2 GiB |

480p（864×480）：文生视频 3 秒 67 s、5 秒 126 s；首帧生视频 3 秒 73 s、5 秒 165 s（常驻进程内连续请求）。

360p、240p（只有 16:9，进程启动后第一次请求，总耗时）：

| 任务 | 360p（640×352） | 240p（416×256） |
|---|---|---|
| 文生视频 3 秒 / 5 秒 | 39 s / 59 s | 19 s / 33 s |
| 首帧生视频 3 秒 | 48 s | 27 s |
| 参考图生视频 3 秒（1 张参考图） | 57 s | 36 s |

NPU 内存峰值 30.8–33.6 GiB。这两档适合先试提示词和构图，画面细节明显少于 768p。
启动约 26 s。

内存占用：权重和中间结果都在 NPU 内存（CMM）里，系统内存占用很小。

| 任务 | 预设 | NPU 内存峰值 | 进程常驻内存峰值 |
|---|---|---|---|
| 加载完成、未出片 | — | 29.5 GiB | 0.25 GiB |
| 文生视频 | 480p 3 秒 / 5 秒 | 32.3 / 33.5 GiB | 0.44 / 0.57 GiB |
| 首帧生视频 | 480p 3 秒 / 5 秒 | 34.1 / 35.6 GiB | 0.49 / 0.64 GiB |
| 文生视频 | 768p 5 秒 | 39.0 GiB | 1.08 GiB |
| 首帧生视频 | 768p 5 秒 | 42.0 GiB | — |
| 参考图生视频（1 张） | 768p 5 秒 | 41.4 GiB | — |

768p 5 秒需要 NPU 内存不少于约 42 GiB；“—”为未单独采样，进程常驻内存一列用原生 ax_engine 后端测得。

### 低内存模式与两阶段预设

`--memory low`（命令行和服务都支持）让各阶段的权重用到时才载入 NPU 内存，DiT 逐层从磁盘读入，速度与常驻模式相当（AX8860 开发板，SDK V0.13.1）：

| 任务 | 预设 | 总耗时 | NPU 内存峰值 |
|---|---|---|---|
| 文生视频 | 5 秒 1344×768（121 帧，两阶段） | **140 s** | 8.4 GiB |
| 首帧生视频 | 5 秒 1344×768（两阶段） | **160 s** | 9.9 GiB |
| 文生视频 | 15 秒 1344×768（361 帧，两阶段） | **543 s** | 9.2 GiB |
| 首帧生视频 | 15 秒 1344×768（两阶段） | **557 s** | 10.7 GiB |

15 秒预设分两阶段：先在 672×384 上 4 步生成全片，潜空间放大 2 倍并转到精修模型（LTX-2.5）的潜空间，
在 1344×768 上精修 3 步（只精修画面，音频来自第一阶段），再由精修模型的视频解码器出片；首帧生视频时首帧在
1344×768 上编码并在精修中保持不变。它只在低内存模式下可用，常驻进程请求它会直接报错。
5 秒 1344×768 在低内存模式下走同样的两阶段流程（121 帧），精修从较低的噪声起步（sigma 0.725、0.421875、0，2 步），
保留第一阶段的主体和构图，比单阶段（常驻 521 s）快约 3.7 倍；常驻进程里这个尺寸仍用单阶段预设。
其余预设在低内存模式下仍是单阶段，耗时与常驻模式相当。
低内存模式需要模型目录里的 `dit_fp8/`（逐层读入的 DiT），两阶段预设还需要 `refine/`；
`export/add_two_stage.py` 把这两部分和对应 kernel、预设加进已有的模型目录。

```bash
./build/axdiffusion-cli --model models/MiniMax-H3-AX8860 --memory low --task txt2video \
    --prompt "A golden retriever runs along a sunny beach, waves rolling in, the camera follows at dog height" \
    --resolution 1344x768 --duration 15 --out beach_15s.mp4
# 5 秒两阶段：--duration 5
```

文生视频和首帧生视频用一个模型目录，参考图生视频使用另一套 DiT 权重，是另一个模型目录。两个目录各自完整，
结构与图像模型目录相同（`axdiffusion.json`、`axmodels/`、`config/`、`dit/`、`text_encoder/`、`vit/`、`vae/`）：

```
models/MiniMax-H3-AX8860/         文生视频、首帧生视频
models/MiniMax-H3-Ref2V-AX8860/   参考图生视频
```

```bash
# 文生视频
./build/axdiffusion-cli --model models/MiniMax-H3-AX8860 --task txt2video \
    --prompt "An aerial shot gliding over a frozen alpine lake at sunrise" \
    --resolution 768p --duration 5 --seed 42 --out lake.mp4

# 竖屏 9:16
./build/axdiffusion-cli --model models/MiniMax-H3-AX8860 --task txt2video \
    --prompt "Vertical phone video. A woman stands on a city street at night, smiling and waving at the camera" \
    --resolution 768p --aspect 9:16 --duration 3 --out street.mp4

# 首帧生视频
./build/axdiffusion-cli --model models/MiniMax-H3-AX8860 --task img2video --image first.png \
    --prompt "The camera slowly pushes in while steam rises from the bowl" \
    --resolution 768p --duration 5 --out dinner.mp4

# 首尾帧生视频（--last-image 指定尾帧；只给 --last-image 则只约束最后一帧）
./build/axdiffusion-cli --model models/MiniMax-H3-AX8860 --task img2video --image first.png --last-image last.png \
    --prompt "The camera pans from the doorway to the window as the sun sets" \
    --resolution 480p --duration 5 --out shot.mp4

# 参考图生视频（--image 可重复 1–3 次，顺序对应提示词里的 Picture 1、2、3）
./build/axdiffusion-cli --model models/MiniMax-H3-Ref2V-AX8860 --task ref2video --image ref.png \
    --prompt "The woman from the picture laughs and picks up noodles with chopsticks" \
    --resolution 768p --duration 5 --out ref.mp4
```

- 画幅：768p 支持 21:9、16:9、4:3、1:1、3:4、9:16（`--aspect`，默认 16:9），3 秒和 5 秒；480p、360p、240p 只有 16:9（`--resolution 480p|360p|240p`）。
- 服务模式下视频文件按 `<任务>_<提交时间>_<宽x高>_<时长>_seed<种子>` 命名写进 `--out-dir`，例如
  `txt2video_20261204-153012_1344x768_5s_seed11.mp4`，同名时追加 `_2`；`/v1/videos/{id}/content` 的
  `Content-Disposition` 和网页下载用的是同一个文件名。
  尺寸按短边 768、面积不超过 1344×768、宽高各取 32 的倍数，与官方一致。首帧生视频不指定画幅时取最接近首帧图的一档，
  首帧图居中裁到该画幅再缩放。
- 竖屏（3:4、9:16）用横向场景的提示词（如海边奔跑的跟拍）时，模型偶尔会把整个画面横着躺倒生成；提示词写明竖拍、
  人物站立等竖构图内容即可。
- 参考图保持比例，短边缩放到模型目录 `axdiffusion.json` 里的 `reference_short_edge`（默认 768），宽高各自就近取
  32 的倍数。首帧和参考图按官方流程用 256 px 分块（至少重叠 64 px）编码，尺寸不受限。
- 一个进程加载一个模型目录：`MiniMax-H3-AX8860` 提供 `txt2video`/`img2video`，`MiniMax-H3-Ref2V-AX8860` 提供
  `ref2video`。多张参考图会加长序列：480p 3 秒下 2 张参考图约 121 s；768p 下多张参考图会超出现有序列长度上限。
- 输出 H.264 + AAC 的 MP4 需要板子上装有 `ffmpeg`（例如 `apt install ffmpeg`，在 `PATH` 中即可）；没有时改写
  Motion-JPEG AVI 和 WAV。
- HTTP 服务加载视频模型后提供 `/v1/videos` 异步接口和视频生成网页，见 [docs/api.md](docs/api.md)。
- 模型目录由 `export/export_video_model.py` 生成（`--self-contained` 把文本编码器、视觉编码器和共用的 kernel 一并放进目录），
  参数说明见脚本开头的文档字符串。

## 当前限制

- 分辨率与提示词长度共同决定序列长度：文生图为“提示词 token + 宽/32 × 高/32”，上限 16896；
  编辑再加上参考图的 token，上限 20480。超出时报错并给出可用范围。
- NPU 上同一输入多次运行的结果在细节上可能有微小差异，不影响整体画面。
- 不含提示词扩写模型；需要扩写时请在外部完成后再传入。

## 代码结构

分层设计见 [docs/architecture.md](docs/architecture.md)。

```
src/runtime/                NPU 运行时封装（设备内存、权重常驻、按名字绑定 IO 地址）、safetensors 读取
src/tokenizer/              Qwen BPE 分词（读取 tokenizer.json）
src/models/minimax_h3_image/  文本编码器、DiT、VAE、LoRA、整体流程
tools/                      axdiffusion-cli、axdiffusion-server
third_party/                nlohmann/json、cpp-httplib、stb_image_write、llama.cpp unicode（见 LICENSES.md）
```

## 许可

代码采用 MIT 许可证（见 `LICENSE`）。模型权重另受其各自许可证约束。
