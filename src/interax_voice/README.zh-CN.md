# Interax Voice

[English](README.md) | 中文

Interax Voice 将浏览器麦克风连接到流式语音识别、语言模型、语音合成与 A2A Agent 后端，支持抢话打断、轮次检测、搜索、任务页面、对话保存、Jobs、记忆、会话录制与延迟查看。

## 安装与启动

先准备[系统依赖](../../docs/runtime.zh-CN.md#安装框架)，再在仓库根目录运行以下命令。

```bash
[ -e interax.toml ] || cp interax.example.toml interax.toml
```

先编辑 `interax.toml`，配置可访问的 ASR、TTS 和 VoxTurn 地址及服务凭据。安装脚本会立即检查 ASR，确认服务可用后再运行以下命令。

```bash
./scripts/install-cpu.sh
./scripts/framework/start-cpu.sh
```

CPU 安装器会创建语音环境、构建浏览器、准备 `.checkpoints/huggingface` 下的记忆权重，并检查配置的 ASR 健康端点。模型服务可以部署在其他机器。本地 GPU 启动脚本见[模型服务](../omni_serving/README.zh-CN.md)和[运行指南](../../docs/runtime.zh-CN.md)。

命令行支持 `--config`、`--host`、`--port` 与 `--log-dir`。

```bash
.venv/bin/python -m interax_voice --config interax.toml
```

打开配置的语音服务地址并允许麦克风访问。浏览器麦克风权限需要 HTTPS 或本机回环地址。

## 配置

复制根目录 `interax.example.toml`，字段说明见模板注释。环境变量覆盖格式为 `INTERAX_VOICE_<SECTION>_<FIELD>`。`[a2a.agents]` 登记后端 Agent，默认指向本机 8766 端口。服务 API 密钥可通过配置指定的环境变量提供。

VoxTurn 提供远程轮次检测和打断门，流水线也支持 SmartTurn 与词法规则。连接设置可选择检测方案和参数。延迟面板显示识别、推理、合成、工具和任务委托耗时。

## 模型服务


接入 OpenAI 兼容 LLM 时，指定服务地址、模型和凭据环境变量。

```toml
[llm]
provider = "openai"
base_url = "https://api.openai.com/v1"
model = "gpt-4.1"
api_key_env = "OPENAI_API_KEY"
```

### 配置 GPT-Live

GPT-Live 使用 Live WebSocket 协议，持续传送音频和转写，并在需要后台任务时发出客户端委托事件。InteraX 将委托交给已配置的 A2A Agent，再通过 Live commentary 通道把任务结果送回会话。OpenAI Project API key 由 Voice 服务端持有。

```toml
[llm]
provider = "openai_live"
base_url = "https://api.openai.com/v1"
model = "gpt-live-1.1"
voice = "marin"
backend_agent = "interax"
api_key = "你的 OpenAI API key"

[a2a.agents.interax]
url = "http://127.0.0.1:8766"
```

已有部署必须使用旧模型时，可以将 `model` 设为 `gpt-live-1`。OpenAI 计划于 2027-06-01 停止该模型服务，新会话应使用 `gpt-live-1.1`。浏览器仍通过 InteraX WebSocket 以 16 kHz 输入音频、24 kHz 播放音频。GPT-Live 自行管理语音轮次。默认配置 `[llm].use_external_asr = true` 会把音频并行发给配置的 ASR 生成字幕，由本地 VAD 分段。设为 `use_external_asr = false` 后才使用 GPT-Live 原生输入转写。后台任务仍由服务端执行。详见 [GPT-Live 模型](https://developers.openai.com/api/docs/models/gpt-live-1)、[接入指南](https://developers.openai.com/api/docs/guides/live)和[委托与工具](https://developers.openai.com/api/docs/guides/live-delegation)。

`scripts/start-asr.sh` 通过 HTTP/SSE 提供 Qwen 实时识别服务。仓库自带的 ASR 和 TTS 启动脚本使用以下配置。

```toml
[asr]
provider = "qwen_realtime"
url = "http://127.0.0.1:8000/v1/realtime/sessions"
health_url = "http://127.0.0.1:8000/health"
language = "auto"

[tts]
provider = "qwen3_tts"
base_url = "http://127.0.0.1:8006"
model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
voice = "Vivian"
```

以下示例适用于另行部署的 OpenAI 兼容服务。ASR 必须提供 `/v1/audio/transcriptions`。请替换服务地址和模型名，启动前[验证 ASR 协议](../../docs/runtime.zh-CN.md#验证-asr-协议)。

```toml
[asr]
provider = "openai"
base_url = "https://asr.example.com/v1"
model = "Qwen/Qwen3-ASR-1.7B"
# language = "zh"
health_url = "https://asr.example.com/health"

[tts]
provider = "openai"
base_url = "https://tts.example.com/v1"
model = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"
voice = "Vivian"
health_url = "https://tts.example.com/health"
```

以下配置等价于省略这三个配置段。

```toml
[asr]
provider = "qwen_realtime"

[tts]
provider = "qwen3_tts"

[llm]
provider = "deepseek"
api_key_env = "DEEPSEEK_API_KEY"
```

服务配置类和工厂位于 `services.py`。注册新服务时，补充配置校验与流式接口测试。

provider 配置和 GPT-Live 音频路径见 [Voice 模型配置指南](../../docs/voice-models.zh-CN.md)。

## 模块

| 模块 | 职责 |
| --- | --- |
| `server.py`、`pipeline.py` | HTTP/WebSocket 生命周期与 Pipecat 装配 |
| `application.py` | 按会话接入应用功能 |
| `services.py`、`stt.py`、`tts.py` | 服务配置与流式音频 |
| `turn.py`、`voxturn.py` | 判停与打断 |
| `backend/` | A2A 客户端、时间线、HTML 产物、模型工具与 RTVI 桥接 |
| `conversations.py` | 对话记录与恢复 |
| `jobs/` | 后台工作备忘录与提醒 |
| `harness/` | 提示装配、上下文、回复处理与评测 |
| `recording.py` | 会话录制与复盘 |
| `web/` | 框架浏览器与 AudioWorklet |

## 应用接入

`VoiceApplication` 提供提示词、工具定义、扩展标识与 `create_session` 回调。回调接收 `VoiceSession`，返回 `SessionExtension`，其中可配置处理器、任务判定、附件与引用回调，以及生命周期钩子。每条连接创建独立应用状态。

将应用、附加路由和浏览器资源传给 `server.create_app()`。配置子类可以通过 `load_config(config_type=...)` 和命令行入口接入。

[Live Lecture](../../examples/live-lecture/README.zh-CN.md) 展示了这些扩展点，独立维护配置、讲述器、PDF 读取、Skill、A2A 产物发布和浏览器。

## 对话与记忆

对话记录保存轮次、委托、Jobs 以及按应用名称隔离的 `application_state`。历史讲课状态在加载时迁移。保存采用原子文件替换，并串行处理记录器更新。

[VoiceMem](../voice_mem/README.zh-CN.md) 负责召回与后台事实提取。通过 `[memory]` 启用，需要安装记忆依赖并配置提取模型凭据。可选的情绪和说话人识别使用 CPU ONNX 权重。

## 主动准备

独立的主动准备见 [Voice Intent](../voice_intent/README.zh-CN.md)。该模块观察对话、管理自己的 A2A 任务，并将可复用成果汇报给主模型。

## 录制与诊断

录制内容可包括麦克风音频、转写、模型请求和计时事件。保存周期与目录在 `interax.toml` 中配置，用 `.venv/bin/python -m interax_voice.recording <directory>` 查看录制时间线。部署前应检查录制配置，因为保存的会话包含对话数据。

浏览器展示任务状态和可渲染 HTML 产物。后端桥接按 `htmlKey` 去重 HTML 内容。动作标签显示在语音回复旁，Jobs 和历史任务记录随对话恢复。

## 验证

```bash
.venv/bin/ruff check src/interax_voice src/voice_mem src/omni_serving tests/voice tests/voice_mem tests/omni_serving examples/live-lecture
.venv/bin/pyright -p config/pyright-voice.json
.venv/bin/pytest -q -m 'not integration and not voice_live' tests/voice tests/voice_mem tests/omni_serving examples/live-lecture/tests
(cd src/interax_voice/web && npm ci && npm run typecheck && npm test && npm run build)
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci && npm run typecheck && npm test && npm run build)
```

这组命令检查 Python 代码和类型、CPU 可运行的语音与应用测试，以及两个浏览器构建。真实音频测试使用 `INTERAX_VOICE_E2E_URL`。GPU 启动脚本需要在兼容的 GPU 机器上验证运行。

## 语音语言与语气

浏览器建连时发送 `language=en` 或 `language=zh`，默认使用英文。需要切换语言时，先开启新对话，再在连接前点击顶栏按钮。应用可通过 `VoiceSession.conversation_language` 读取会话语言。

Voice 将选定的会话语言传给外部 ASR。Qwen 实时识别接收 `English` 或 `Chinese`，兼容 OpenAI 的转写服务使用 `en` 或 `zh`，百炼接收对应的语言提示。客户端单独创建 ASR 服务时，如果没有传入会话语言，服务才会使用 `[asr].language` 或默认的自动识别设置。

Qwen 和百炼实时 TTS 按会话语言发送 `English` 或 `Chinese`。默认百炼预设使用 CosyVoice inference，在 `run-task` 中通过 `language_hints` 发送单个会话语言提示（`["en"]` 或 `["zh"]`）。Sambert 等其他 inference 模型省略此字段。

TTS 启动脚本和示例配置统一使用 `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` 与内置音色 `Vivian`，默认端点保持 `http://127.0.0.1:8006`。使用远程模型服务时，在根目录被 Git 忽略的 `interax.toml` 中修改 `[tts].base_url`。

Qwen TTS 支持可选配置 `[tts].instructions`。默认要求自然、平静的个人助理语气，使用中性表达，保持语速、音高和音量稳定，并自然停顿。每次合成都携带相同指令和说话人，语言跟随当前会话。设置空字符串可关闭语气指令。指令用于引导表达，无法保证每次生成的韵律完全一致。
