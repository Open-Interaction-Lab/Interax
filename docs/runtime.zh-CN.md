# 运行与部署

[English](runtime.md) | 中文

本指南适用于本地或私有网络部署。

## 安装框架

以下命令均在仓库根目录运行。两种部署方式都需要 Linux x86_64、Python 3.12、uv 0.11.7～0.14.x 和 Node.js 22.18 及以上版本（含 npm）。运行 `install-cpu.sh` 前，请从 [Node.js 官方下载页](https://nodejs.org/en/download)或版本管理器安装 Node.js。

| 部署方式 | 系统依赖 |
| --- | --- |
| CPU 主机复用已有模型服务 | `curl`、`ffmpeg`、`ldconfig` 和 `libsndfile` |
| 本机 GPU 模型服务 | CPU 路线的全部依赖，另需 `sox`、`g++` 和提供 `nvidia-smi` 的 NVIDIA 驱动 |

在 Debian 或 Ubuntu 上，可用以下命令安装系统软件包。完整安装脚本检测到 `nvidia-smi` 后会自动准备 GPU 服务。

```bash
sudo apt-get install curl ffmpeg libc-bin libsndfile1
sudo apt-get install sox g++  # 仅本机 GPU 需要
```

### 轻量安装

以下模式使用 Python 3.12 和上文的 uv 版本范围，并保留已有的 `interax.toml`。切换模式会执行 `uv sync --locked`，可能移除其他模式安装的可选依赖。

- `./scripts/install.sh --profile backend` 只安装 A2A 扩展，首次运行会复制 [backend-a2a.toml](../config/presets/backend-a2a.toml)。设置 `DEEPSEEK_API_KEY` 后，按 [A2A 示例](../src/a2a_adapters/README.zh-CN.md#快速开始)启动和调用。此模式无需 Node.js 或 GPU。
- `./scripts/install.sh --profile voice-api` 安装 Voice 和 A2A 扩展，构建浏览器前端，跳过 VoiceMem、GPU 安装和 ASR 探测。默认使用[百炼预设](../config/presets/voice-api-bailian.toml)。如需 [OpenAI Live](../config/presets/voice-api-openai-live.toml)，先运行 `python3 scripts/configure.py --preset openai-live --no-memory`。设置下表中的环境变量后，运行 `./scripts/start-interax.sh`。
- 如需保留 CPU 安装脚本的 ASR 探测和开发依赖，生成预设时加 `--no-memory`，再执行 `./scripts/install-cpu.sh --skip-memory`。安装参数只跳过记忆依赖和权重下载，不修改运行配置。

## 生成 interax.toml

安装前在仓库根目录运行一次[配置脚本](../scripts/configure.py)。脚本只需 Python 3.10 及以上版本和标准库。三套预设的 Work 和 VoiceMem 都使用 DeepSeek。请先在服务端环境中设置 `DEEPSEEK_API_KEY` 和相应路线的额外变量，让安装和启动进程都能读取。

| 预设 | Voice 服务 | 额外环境变量 | 框架安装脚本 |
| --- | --- | --- | --- |
| `cloud-bailian` | DeepSeek、Paraformer Realtime v2、CosyVoice v3 Flash（`longanyang` 音色），CPU 上使用 SmartTurn 断句和词表打断 | `DASHSCOPE_API_KEY` | `./scripts/install-cpu.sh` |
| `openai-live` | GPT-Live 原生语音和转写，使用 Responses 委托任务，无需外部 ASR | `OPENAI_API_KEY` | `./scripts/install-cpu.sh` |
| `local-gpu` | DeepSeek 搭配本机 Qwen ASR、Qwen3-TTS CustomVoice（`Vivian` 音色）和 VoxTurn | 无 | `./scripts/install.sh` |

```bash
python3 scripts/configure.py --preset cloud-bailian
```

- 添加 `--live-lecture` 启用内置的 CS1501 课程和动画，再按[应用安装步骤](#启动-live-lecture)操作。搭配 OpenAI Live 时，课程旁白会单独请求 OpenAI TTS（`gpt-4o-mini-tts`，音色 `alloy`）。请确认模型权限和费用。
- 生成的配置让 Voice 仅监听 `127.0.0.1`。只在受保护的网络中使用 `--host 0.0.0.0`。[完整模板](../interax.example.toml)仍默认监听所有网卡。两者都开启记忆和录音，录音保留 31 天。用 `--no-memory` 或 `--no-recording` 分别关闭，后者还会设置 `allow_client_override = false`，禁止客户端重新开启录音。可用 `[recording].retention_days` 调整保留天数。对话历史单独存放在 `data/conversations`。
- 用 `--deepseek-key-env`、`--bailian-key-env` 或 `--openai-key-env` 自定义环境变量名。不要把密钥值放进命令行。不要提交本地配置、备份、权重或录音。
- 默认写到当前目录的 `interax.toml`。如用 `--output` 另选路径，请在安装和启动前把 `INTERAX_CONFIG` 设为该文件的绝对路径。脚本默认拒绝覆盖文件。使用 `--force` 时，脚本会先将原文件备份为 `<output>.bak.YYYYMMDD-HHMMSS`，再替换文件。新文件和备份权限均为 `0600`。自定义路径及备份请放在版本控制范围外。
- 生成时自动调用当前环境中可用的 Work 和 Voice 解析器。安装后如需强制调用两者，可执行 `.venv/bin/python scripts/configure.py --preset cloud-bailian --validate --output /tmp/interax-check.toml`，换成所选参数和未占用的路径。校验仅针对生成的配置，不会请求模型服务。

### 复用已有模型服务

1. 选择上面的 CPU 预设生成配置。自定义服务也可将 `interax.example.toml` 复制为新的 `interax.toml`，再完整替换对应的供应方区块。
2. 使用外部 ASR 时，配置 [ASR 协议和端点](#验证-asr-协议)、`[tts]` 端点及启用时的 `[turn].voxturn_url`。本地或 OpenAI 兼容 ASR 安装检查请求 `[asr].health_url`，省略时请求 ASR `/health`。如需 bearer token，在安装进程中设置 `INF_API_KEY`。百炼 ASR 使用 WebSocket 协议探测，优先使用非空的 `[asr].api_key`，否则读取 `[asr].api_key_env` 指定的环境变量（默认 `DASHSCOPE_API_KEY`）。百炼模型和完整配置见语音模型指南。

   [百炼流式语音](voice-models.zh-CN.md#配置百炼流式-asr-和-tts)

3. 运行 CPU 安装脚本。

   ```bash
   ./scripts/install-cpu.sh
   ```

脚本同步 Python 依赖、构建 Voice 前端、准备 VoiceMem 权重，并验证 ASR 连通性。本地健康端点需返回 HTTP 200，百炼需通过鉴权和任务创建探测。OpenAI Live 设置 `use_external_asr = false` 时跳过检查。检查不评估识别效果，延迟和稳定性见[百炼实测与超时设置](voice-models.zh-CN.md#配置百炼流式-asr-和-tts)。

### 安装框架和本机 GPU 模型服务

生成 `local-gpu` 配置后运行完整安装脚本，然后[启动模型服务](#启动本地-gpu-模型)。

```bash
./scripts/install.sh
```

安装脚本同步 Python 依赖、构建 Voice 前端，并在缺少 `interax.toml` 时从模板创建。检测到 NVIDIA 工具时还会准备 ASR、TTS CustomVoice 和 VoxTurn，默认将权重缓存到 `.checkpoints/`。

## 配置共享 TOML

`interax.toml` 已被 Git 忽略。Work 和 Voice 各自读取并严格校验所属区块。

| TOML 区块 | 使用方 | 用途 |
|---|---|---|
| `[providers.*]`、`[agents.*]`、`[capabilities]` | Work 运行时和 A2A 适配器 | 模型供应方、Agent 和后台能力 |
| `[server]` | Voice 运行时 | 浏览器前端监听地址和端口 |
| `[asr]`、`[tts]`、`[llm]` | Voice 运行时 | 实时识别、语音合成和对话模型 |
| `[a2a.agents.*]` | Voice 运行时 | 后台 A2A 地址及可选令牌环境变量 |
| `[turn]` | Voice 运行时 | VAD、轮次结束、打断和 VoxTurn 地址 |
| `[intent]` | Voice 运行时 | 根据对话意图让后台 Agent 提前准备结果，默认关闭。启用时配置 `model`，并在 `api_key_env` 指定的环境变量（默认 `DEEPSEEK_API_KEY`）中设置密钥。 |
| `[search]`、`[memory]`、`[conversation]`、`[recording]`、`[log]` | Voice 运行时 | 可选语音能力和本地数据保留 |
| `[lecture]` | Live Lecture 示例 | 讲述、材料读取器和应用行为 |

模板使用本机模型端口，ASR 为 8000，TTS 为 8006，VoxTurn 为 8007。使用远端服务时，在 `interax.toml` 中填写可访问的私有端点。

生成的配置通过 `api_key_env` 读取服务端环境变量。已有供应方区块中的非空 `api_key` 仍优先生效。`INTERAX_CONFIG` 指定共享配置，`INTERAX_VOICE_CONFIG` 单独指定 Voice 配置，`INTERAX_VOICE_<SECTION>_<FIELD>` 覆盖 Voice 字段。请将密钥留在本地。

用 `[llm].provider` 和 `[llm].model` 选择一个前端模型，模板默认使用 DeepSeek。两种模型的配置示例见 [Voice 模型指南](voice-models.zh-CN.md)。GPT-Live 直接处理普通语音对话，通过选定的 A2A Agent 委托后台任务。

## 启动框架服务和浏览器

如果 Voice 使用独立的 ASR 服务，等端点可访问后运行[协议检查](#验证-asr-协议)。之后在两个终端分别启动框架服务和 Work 浏览器。

```bash
./scripts/start-interax.sh
./scripts/start-demo.sh
```

`start-interax.sh` 启动 Work 后台、A2A Adapter 和 Voice 前端。Work 浏览器默认使用 8080 端口，Voice 客户端端口由 `[server]` 配置，默认值为 8081。浏览器会把请求代理到 8765 端口上的 Work 后台。启动脚本通过 `127.0.0.1` 检查 Voice 是否就绪，因此 `[server].host` 或 `INTERAX_VOICE_HOST` 只支持 `127.0.0.1` 和 `0.0.0.0`。

## 启动本地 GPU 模型

完整安装脚本会准备全部三项服务。如需单独安装，运行 `./scripts/install-gpu.sh all`，或将 `all` 换成 `asr`、`tts` 或 `voxturn`。VoxTurn 权重采用 CC BY-NC 4.0 许可。商用时请在 `[turn]` 中选择 `eot = "smartturn"` 和 `barge_in = "lexicon"`，跳过 VoxTurn。

安装脚本会检查 Linux x86_64 主机的 NVIDIA 驱动版本，CUDA 13 需要 580 或更高版本。设置 `MODEL_SOURCE=modelscope` 可从 ModelScope 下载 Qwen 权重。VoxTurn 权重仍从 Hugging Face 下载。

单卡运行 `./scripts/model-services/start-gpu-single.sh 0`，启动静态显存比例为 0.3 的 ASR 和 TTS CustomVoice。在 `[turn]` 中设置 `eot = "smartturn"` 和 `barge_in = "lexicon"`，或在显存和许可允许时加 `--with-voxturn`。服务启动后，运行 `.venv/bin/python scripts/model-services/bench-latency.py --config interax.toml`，检查服务健康状态、ASR 会话建立耗时和 TTS 首包延迟。

分别在三个终端启动服务。GPU 编号 0、1、2 仅为示例，请按可用显存调整。如果一张卡的显存足以同时运行三个服务，三个命令都可使用 0。

```bash
./scripts/start-asr.sh 0
./scripts/start-tts.sh 1
./scripts/start-voxturn.sh 2
```

ASR 在 8000 端口提供 HTTP/SSE 服务，内部推理 WebSocket 仅监听 loopback 的 8002 端口。TTS CustomVoice 使用 8006 端口，VoxTurn 使用 8007 端口。GPU 脚本会将缺失或不完整的固定版本权重下载到 `.checkpoints/`，并打印下载来源和目标路径。启动 Voice 前，应在 `interax.toml` 配置对应端点。

若服务部署在多台机器上，按 `scripts/model-services/` 中说明设置主机和端口环境变量，并将前端配置为可访问的服务地址。通过私有网络、防火墙或带认证的反向代理保护服务。

## 启动 Live Lecture

在完整仓库中生成配置时加上 `--live-lecture`。框架与应用共用 8765、8766、8080 和 8081 端口。切换前用 Ctrl-C 停止两个框架启动脚本，保留已启动的模型服务。

本机 GPU 路线可用以下命令一起安装框架和应用。

```bash
./examples/live-lecture/scripts/install.sh
```

示例脚本会调用框架安装脚本，检测到 `nvidia-smi` 时还会准备本机 GPU 模型服务。两套 CPU 预设都先运行 `./scripts/install-cpu.sh`，再直接安装应用包并构建前端。

```bash
uv pip install --python .venv/bin/python --no-deps -e ./examples/live-lecture
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci && npm run build)
```

重跑 `install-cpu.sh` 时，依赖同步可能移除已安装的 Live Lecture 包。再次启动示例前，重跑上面的两条命令。

检查根目录 `interax.toml` 中的 `[lecture]` 和 `[a2a.agents.interax]`。按需[启动本地模型](#启动本地-gpu-模型)和[检查外部 ASR](#验证-asr-协议)，然后启动 Live Lecture。

```bash
./examples/live-lecture/scripts/start.sh
```

访问 `http://127.0.0.1:8080` 打开 Demo，访问 `http://127.0.0.1:8081` 使用 Voice。Live Lecture A2A 后端只使用应用 Skill 目录，并且只公布 `live-lecture`。语音前端使用共享配置中的模型端点。

## 检查就绪并关闭服务

检查 Work 和 Voice 的健康路由、A2A Agent Card、模型和端口日志。按 Ctrl-C 停止组合启动器并清理子进程。

为 `data/` 中的对话、录音和记忆设置访问控制和保留策略。本地模型 API 对公网开放前需启用认证和传输加密。

## 可复现安装与包导入

锁定依赖的安装命令、`interax_work` 命名空间和发行包内的资源见 [README](../README.zh-CN.md#可复现安装与包导入)。

## 验证 ASR 协议

`qwen_realtime` 提供方需要实时会话 API，包括创建会话、上传音频、提交、事件流和删除会话。`url` 填写完整的会话端点。

```toml
[asr]
provider = "qwen_realtime"
url = "http://127.0.0.1:8000/v1/realtime/sessions"
health_url = "http://127.0.0.1:8000/health"
language = "auto"
```

使用分段转写服务时，将整个 `[asr]` 配置段替换为以下内容。`base_url` 包含 `/v1`，`model` 选择已部署的模型。`language` 可填默认的 ISO 语言代码。Voice 建立连接时优先使用会话语言。

```toml
[asr]
provider = "openai"
base_url = "http://127.0.0.1:8000/v1"
model = "Qwen/Qwen3-ASR-1.7B"
# language = "zh"
health_url = "http://127.0.0.1:8000/health"
# api_key_env = "ASR_API_KEY"
```

等 ASR 服务可访问后，在启动框架前运行协议检查。

```bash
.venv/bin/python -m interax_voice --config interax.toml --check-asr
```

检查会创建并删除实时会话，或向 `/audio/transcriptions` 提交一段静音 WAV。端点缺失或响应格式不兼容时，命令以非零状态退出。百炼探测通过 WebSocket 验证鉴权和任务创建，随后关闭连接。

配置 ASR 健康检查地址后，Voice 启动和 `/health` 也会验证协议。省略百炼 `health_url` 时，请使用专用 `--check-asr` 命令验证。

分段转写在每个 VAD 片段结束后返回最终文本，实时转写还支持中间结果。Qwen 实时服务通过服务端环境变量 `INF_API_KEY` 鉴权，OpenAI 兼容服务通过 `api_key_env` 指定密钥环境变量。

如果 ASR 服务的 `/health` 返回 200，而 `/v1/realtime/sessions` 返回 404，请检查服务接口。如果服务只提供 `/v1/audio/transcriptions`，使用上面的 `openai` 配置。
