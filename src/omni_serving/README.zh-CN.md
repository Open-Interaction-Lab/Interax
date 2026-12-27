# omni_serving

[English](README.md) | 中文

Qwen3-ASR、Qwen3-TTS CustomVoice（基于 SGLang-Omni 0.1.9）和 VoxTurn 轮次判断模型的服务，单独运行在仓库根目录的 `.venv-omni`（Python 3.12，CUDA 13 依赖栈）里。前台 `src/interax_voice` 只通过网络协议访问它们，不 import 这里的任何代码。

- `pyproject.toml` / `uv.lock`：独立的 uv 项目，固定 `sglang-omni==0.1.9` 与 `qwen-tts==0.1.1`，依赖覆盖的原因写在文件注释里。
- `env.sh`：启动前 source，让 wheel 自带的 CUDA 13 生效（原因见下文"CUDA 13 运行环境排障"）。
- `asr.py`：ASR 启动入口，把实时转写的刷新间隔改为 `OMNI_ASR_DECODE_INTERVAL_MS`（默认 400ms，上游 2000ms）。
- `asr_sse.py`：ASR HTTP/SSE 适配器，在 8000 端口接收音频并推送增量结果，内部转发到仅监听 loopback 的 SGLang WebSocket（默认 8002）；依赖复用 GPU 环境已有的 FastAPI、Uvicorn、aiohttp 和 websockets，不增加 GPU 环境依赖。
- `voxturn_server.py`：VoxTurn 轮次判断服务（见下文"VoxTurn"）。
- `scripts/start-asr.sh`、`scripts/start-tts.sh`、`scripts/start-voxturn.sh`：分别启动单个 GPU 服务，首个参数为 GPU 编号；监听地址默认 `0.0.0.0`，可用 `OMNI_HOST` 覆盖。端口默认 8000 / 8006 / 8007，可用对应 `OMNI_*_PORT` 覆盖。绑定所有网卡时应通过防火墙限制来源。
- `configs/`：各服务的 pipeline 配置。
- `tests/omni_serving/speech_smoke.py`：协议冒烟测试，覆盖 TTS 流式、断连中止和 ASR 实时转写。

`tests/omni_serving` 要在 `.venv-omni` 里跑，见 [interax_voice/README.md](../interax_voice/README.zh-CN.md) 的"检查"。

## 安装与启动

安装脚本检查 Linux x86_64 和 NVIDIA 驱动版本（至少 580）。[单卡启动与延迟检查](../../docs/runtime.zh-CN.md#启动本地-gpu-模型)使用 `./scripts/model-services/start-gpu-single.sh 0` 同时启动 ASR 和 CustomVoice。加 `--with-voxturn` 可一并启动 VoxTurn。

环境安装、权重、远程节点配置、端口分配和健康检查见[运行指南](../../docs/runtime.zh-CN.md)。`scripts/install-gpu.sh` 只创建 `.venv-omni` 并准备 GPU 权重，不触碰 CPU `.venv`。三个服务脚本各自在前台运行对应服务；ASR 脚本同时启动本机 SGLang WebSocket 后端与 HTTP/SSE 适配器；底层环境配置由 `scripts/model-services/omni-serving/` 共用。

`OMNI_PYTHON` 指定服务解释器。`env.sh` 从该解释器获取 site-packages 路径，在对应环境下创建 `cuda-home`，设置 CUDA 工具链；具体兼容处理见下文“CUDA 13 运行环境排障”。

## TTS CustomVoice

在仓库根目录运行 `./scripts/install-gpu.sh tts` 下载固定版本的 CustomVoice 权重，再运行 `./scripts/start-tts.sh 1` 在 GPU 1 上启动服务。用 `OMNI_TTS_PORT` 设置端口，默认值为 8006。

启动器通过 `sglang_omni.cli serve` 加载 `configs/qwen3_tts_customvoice.yaml`。模型为 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice`，固定 Hugging Face 版本 `0c0e3051f131929182e2c023b9537f8b1c68adfe` 和 ModelScope 版本 `54dfa57e196341bfa4994c97ad1f0f874964eeab`。安装时设置 `MODEL_SOURCE=modelscope` 可选择 ModelScope。权重保存在 `.checkpoints/`，与其他模型并列。启动器通过 `--model-path` 传入已安装快照，安装后离线运行。

前台使用内置音色 `Vivian`。在根目录 `interax.toml` 中配置模型名称、`voice = "Vivian"` 和匹配的 `[tts].base_url`。请求中的 `instructions` 控制语气，语言跟随会话。

前台通过 `tts.max_new_tokens` 限制生成长度，默认 600。部署前请在目标 GPU 上验证启动、延迟和并发。

## VoxTurn

前台的判停和打断门默认用 VoxTurn（`AustinXiao/voxturn` v1，Qwen3-ASR-0.6B 加 LoRA，0.8B）；服务不可用时前台自动退回老方案。前台怎么切换见 `src/interax_voice/README.md` 的"方案切换"。

- **许可证**：权重是 **CC BY-NC 4.0**，只能用于非商用研究。商用时在根目录 `interax.toml` 的 `[turn]` 中将 `eot` / `barge_in` 设为 `smartturn` / `lexicon`，并关闭该服务。
- **下载**（一次）：权重和骨干 `Qwen/Qwen3-ASR-0.6B-hf` 都固定 revision，使用 `scripts/install-gpu.sh voxturn` 下载。服务运行时设了 `HF_HUB_OFFLINE=1`，不访问外网。
- **启动**：`./scripts/model-services/start-voxturn.sh <gpu>`（默认监听 `0.0.0.0:8007`）。启动时要捕获 12 组 CUDA graph，在 A800 上约 1 分钟，之后 `/health` 才返回 200。占用显存约 4.3 GB。
- **模型代码与信任边界**：`voxturn.py` 随权重放在 HF 快照里，服务从快照加载并执行它，不复制进本仓库。`voxturn_server.py` 里固定的 `MODEL_REVISION` 就是信任边界：升级 revision 前，先审阅新快照里的 `voxturn.py`。
- **接口**：
  - `GET /health`：模型、revision、提示词语言。
  - `POST /v1/turn`：`{"items": [{"audio": "<base64 PCM16 16 kHz 单声道>", "speaker": "user"|"agent", "text": "转写，可省略"}]}`，一次 1–4 个窗口。
    - 返回 `{"results": [...], "latency_ms": ...}`，每个窗口都答五题：`eot`（说完了没有）、`state4`（说完 / 没说完 / 附和 / 等一下）、`intent`（打断 / 附和，用于 `speaker="agent"` 时）、`invalid`（非语音）、`resume`（多久会接着说）。
    - 模型只看每个窗口的最后 8 s；服务端固定用中文提示词。
- **并发**：请求逐个计算（模型重放共用缓冲区的 CUDA graph），单个窗口在 A800 上约 15 ms。

```bash
curl -s 127.0.0.1:8007/health
```

## 日志

启动脚本把服务的 stdout 和 stderr 直接输出到终端；需要后台运行或保存日志时，由调用者自行使用 `nohup`、终端复用器或 shell 重定向。

## CUDA 13 运行环境排障

下面是宿主环境预装了 CUDA 12 时会遇到的问题，表里的路径是在 A800 + CUDA 12.4 + 580 驱动的环境里遇到的例子。

| 现象 | 原因 | 处理 |
| --- | --- | --- |
| `cuInit` 返回 803，torch 报驱动过旧（12040） | `LD_LIBRARY_PATH` 里有 CUDA 12 的 forward-compat libcuda（例如 `/usr/local/cuda-12.4/compat` 里的 550 版），盖住了 580 驱动 | `env.sh` 清空 `LD_LIBRARY_PATH` |
| TTS vocoder 报 `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED` | `LD_LIBRARY_PATH` 里有 CUDA 12 的 cuDNN（例如 `/usr/local/cudnn/lib`），优先于 wheel 自带的 cuDNN 9.24 | 同上 |
| flashinfer JIT 报 `nvcc fatal: Unknown option '--compress-mode=size'` | `CUDA_HOME` 指向 CUDA 12 工具链（例如 `/usr/local/cuda` 是 12.4） | `CUDA_HOME` 改用 wheel 自带的 CUDA 13 |
| `CUDA compiler and CUDA toolkit headers are incompatible`，或 ptxas 报 `Unsupported .version 9.4` | sglang 拉入 nvcc、nvvm 13.4，而 torch cu130 的 runtime 头是 13.0 | `override-dependencies` 把 `nvidia-cuda-nvcc`、`nvidia-cuda-crt`、`nvidia-nvvm` 固定为 13.0.88 |
| 链接报 `cannot find -lcudart` | wheel 只有 `lib/libcudart.so.13`，没有 `lib64/` 和不带版本号的 `.so` | `env.sh` 在 `.venv-omni/cuda-home` 下建一个符号链接组成的 `CUDA_HOME` |
| `uv lock` 找不到 `cuda-tile==1.6.0rc5` | 这个 rc 版本只发布了下载桩 | 覆盖为 `cuda-tile==1.6.0` |
| `uv lock` 不接受 `flash-attn-4` | 该包只有 beta 版本 | 在依赖里直接列出 `flash-attn-4>=4.0.0b18` |
| import `qwen_tts` 报 `check_model_inputs() missing ... 'func'` | qwen-tts 依赖 transformers 4.57，环境里是 5.19 | 由 SGLang-Omni 运行时的 compat shim 修补，不要单独 import；依赖解析时覆盖它对 transformers 和 CPU 版 onnxruntime 的固定版本 |

## 实测（2026-10-26，A800，1.7B 模型，刷新间隔 400ms，单路请求）

- TTS 性能随 GPU 和请求负载而变，部署前请在目标硬件实测。
- ASR：中间结果约每 400ms 一次，首个中间结果在送入音频后 0.22s 出现（冷启动后第一次为 0.87s）。中间结果按整段替换，对已识别的字会修正。commit 后 35–164ms 拿到最终结果。干净的 TTS 合成句 CER 为 0。
- 不要固定 TTS 的 `seed`：某个固定 seed 偶尔会生成一段约 5 秒的乱码前缀（实测 seed=42 时，一句 20 字的话合成了 9s 音频），并且每次请求都会复现。

## ASR 自动识别语言

HTTP/SSE 转接层保留未指定或 JSON 空值形式的 `language`，由模型自动识别语音语言。显式语言先验仍原样传递。更新代码后需重启运行中的转接进程，并使用实际音频验证，旧版可能在创建会话成功后才于转写阶段报错。
