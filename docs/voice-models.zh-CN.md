# 配置 Voice 前端模型

[English](voice-models.md) | 中文

本文说明如何配置 InteraX Voice 前端模型及 ASR/TTS，涵盖本地服务和百炼流式语音。你需要先安装框架，并能编辑根目录的 `interax.toml`。

## 支持的模型

| Provider | 支持的模型 ID | 协议 | 后台委托 |
| --- | --- | --- | --- |
| `deepseek` | `deepseek-flash` 及配置端点支持的其他 DeepSeek 对话模型 | Chat Completions | InteraX 工具和 A2A |
| `openai_live` | `gpt-live-1.1`、`gpt-live-1` | OpenAI Live WebSocket | Live 客户端委托到 InteraX A2A |

OpenAI 计划于 2027-06-01 停止 `gpt-live-1`。新部署应使用 `gpt-live-1.1`。

## 选择文本模型

DeepSeek 文本模型运行在现有级联流水线中。InteraX 从浏览器采集音频，调用已配置的 ASR，向所选 LLM 提交转写，再把生成文本交给已配置的 TTS。供应方凭据和 A2A 连接由服务端管理。

在 `[llm]` 中配置 DeepSeek：

```toml
[llm]
provider = "deepseek"
base_url = "https://api.deepseek.com"
model = "deepseek-flash"
api_key_env = "DEEPSEEK_API_KEY"
```

在 Voice 服务端设置环境变量 `DEEPSEEK_API_KEY`。已有配置中的非空 `api_key` 仍优先生效。ASR 和 TTS 在各自配置区块中选择。`[llm]` 只选择一个前端模型。

## 选择音频双工模型

GPT-Live 使用 OpenAI Live 协议，通过 Responses 委派发起结构化 A2A 工具调用。

[`openai-live` 预设](runtime.zh-CN.md#生成-interaxtoml)通过 `use_external_asr = false` 使用原生转写。要让外部 ASR 提供字幕，请保留 `[a2a.agents.interax]`，配置 `[asr]`，用以下内容替换 `[llm]`，并在服务端设置 `OPENAI_API_KEY`。

```toml
[llm]
provider = "openai_live"
base_url = "https://api.openai.com/v1"
model = "gpt-live-1.1"
voice = "marin"
backend_agent = "interax"
delegation_model = "gpt-6-luna"
use_external_asr = true
api_key_env = "OPENAI_API_KEY"
```

Live 会话将推理和工具选择交给 `delegation_model`，默认使用 `gpt-6-luna`。
该模型使用同一个 OpenAI 地址和凭证，模型调用单独计费。
它读取已注册的工具和 Agent Card 能力，将用户目标和约束整理为简洁的 `send_message` 请求。
新任务选择已公布的 Skill，后续补充或修改使用返回的 `context_id` 或 `task_id` 续接。
演示文稿请求须保留页数，并明确各页独立成页。
用户表述含糊或尚未说完时，先澄清必要信息，再执行。

A2A 任务正文包含整理后的请求，对话历史保留在前端推理上下文中。
结构化的 `send_message`、`get_task` 和 `cancel_task` 调用复用会话拥有的后台接口。
工具结果通过原始函数 `call_id` 返回，所有工具返回最终结果后，Responses 继续生成回复。
专门服务于单一 Skill 的部署可设置 `backend_skill = "live-slides"`，固定使用该已公布的 Skill。

GPT-Live 使用专门的会话提示词，说明后台能力和原生委托方式。
DeepSeek 沿用已有提示词、工具调用、串行 ASR/LLM/TTS 流水线及 Demo 显示方式。

两种模型都向 `BackendTaskProcessor` 注册同一套 A2A 工具，并通过会话拥有的 `BackendInterface` 提交任务、查询状态、取消任务和接收产物。
`[llm].provider = "openai_live"` 启用 Responses 委派以及 Live 专属的字幕和显示处理。
DeepSeek 通过 Chat Completions 适配器进入公共工具和后台流程。

`use_external_asr` 默认为 `true`。
在 `[asr]` 中选择 Demo 字幕使用的识别模型。
麦克风音频并行发送给 GPT-Live 和已配置的 ASR。
本地 VAD 对识别分支分段，并为新一轮对话建立独立的用户和助手字幕行。
ASR 结果晚于回复文字到达时，填入对应的用户字幕位置。
GPT-Live 处理自身的语音回复。
Demo 收到回复文字片段后立即显示，再合并聚合字幕。
设置 `use_external_asr = false` 后，用户字幕使用 GPT-Live 内置转写。
普通模型回复使用 GPT-Live 生成的音频，应用扩展仍可调用 `[tts]`。

OpenAI 计划于 2027-06-01 停止 `gpt-live-1`，并建议新会话使用 `gpt-live-1.1`。只有在停服日期前需要旧模型的部署才应配置 `model = "gpt-live-1"`。详见 [GPT-Live 模型](https://developers.openai.com/api/docs/models/gpt-live-1)、[接入指南](https://developers.openai.com/api/docs/guides/live)和[委托与工具](https://developers.openai.com/api/docs/guides/live-delegation)。

## 接入其他双工模型

音频双工 provider 应继承 `AudioDuplexLLMConfig`，并构建 Pipecat `LLMService`。该服务负责接收音频、执行其协议规定的轮次管理并输出音频帧。共享会话流水线会识别这一模型类别，使用 provider 自身的轮次处理，同时保留公共浏览器传输、工具、A2A 后台、录制、记忆和应用扩展。provider 配置应声明 endpoint、模型 ID、凭据来源、音频格式和专属会话参数。

文本双工服务可通过 adapter 输出流式文本。确认支持框架取消和工具调用后，即可接入现有 ASR/LLM/TTS 流水线。需要其他协议时，provider 可实现类型明确的 adapter，再选择对应流水线类别。新增 provider 时应在 `[llm].provider` 添加名称，避免根据凭据或可用模型推断。

## 验证模型选择

启动 InteraX 后检查 Voice 健康状态和日志。
GPT-Live 在 `use_external_asr = true` 时检查已配置的 ASR。
其他音频双工配置会跳过未使用的 ASR 和 TTS 健康检查。
应用扩展若使用 TTS，应另行检查其端点。
确认 provider 会话使用配置的模型 ID，并检查浏览器是否收到音频、转写、打断、函数调用和 A2A Task 事件。

## 配置百炼流式 ASR 和 TTS

[百炼轻量预设](../config/presets/voice-api-bailian.toml) 组合使用 Paraformer、CosyVoice、SmartTurn 和词表打断，关闭 VoiceMem，无需本机 VoxTurn 服务。详见[轻量安装](runtime.zh-CN.md#轻量安装)。

InteraX 已接入阿里云百炼 API，支持流式 ASR 和 TTS。
示例默认使用本地 Qwen ASR 和 Qwen3-TTS 服务。
在文本模型级联流水线中，可以用根目录示例中的备选配置完整替换 `[asr]` 和 `[tts]` 区块。
两个区块各自选择供应方。
百炼适配器在服务端建立 WebSocket 连接，浏览器继续通过框架传输音频。


在服务端设置环境变量 `DASHSCOPE_API_KEY`，也可在两个语音区块中分别用 `api_key_env` 指定其他变量名。
各区块仍优先使用非空的 `api_key`。两个来源都没有密钥时，创建服务和 ASR 自检会报错。

`url` 是以 `/api-ws/v1/realtime` 或 `/api-ws/v1/inference` 结尾的 WebSocket 地址。
HTTP OpenAI 兼容地址和 `/api/v1` 地址用于其他协议。
省略 `url` 时使用北京地域的公共 DashScope 端点。
使用专属 API Host 时，将 `url` 配置为 `wss://<API Host>/api-ws/v1/inference` 或 `wss://<API Host>/api-ws/v1/realtime`。
端点地域应与密钥和模型权限匹配。


| 服务 | `protocol` | 模型系列 | 输入和输出 |
| --- | --- | --- | --- |
| ASR | `realtime` | `qwen3-asr-flash-realtime` 及兼容快照 | 16 kHz PCM，本地 VAD 提交，返回中间及最终转写 |
| ASR | `inference` | `fun-asr-realtime`、`paraformer-realtime-v2`、`qwen-audio-3.1-asr-flash-streaming`、`qwen-audio-3.0-asr-flash-streaming` | 连续 PCM，模型断句，返回中间及最终转写 |
| TTS | `realtime` | `qwen3-tts-flash-realtime` 及兼容快照 | 分段文本及流式 PCM，例如 `Cherry` 音色 |
| TTS | `inference` | `cosyvoice-v3.5-plus`、`cosyvoice-v3.5-flash`、`cosyvoice-v3-plus`、`cosyvoice-v3-flash`、`cosyvoice-v2` | 分段文本及流式 PCM，需选择模型支持的音色 |
| TTS | `inference` | `qwen-audio-3.1-tts-plus`、`qwen-audio-3.1-tts-flash` 及 3.0 版本 | 分段文本及流式 PCM，音色需匹配模型版本 |
| TTS | `inference` | `sambert-*-v1` | 每次请求提交完整文本段，返回流式 PCM，通过模型 ID 选择音色 |

模型 ID 可配置，便于选择兼容的日期快照。
可用模型取决于 API Host 的地域和权限。
请根据供应方目录匹配模型、协议、音色及采样率。
Inference ASR 支持 8 或 16 kHz PCM，`paraformer-realtime-8k-v2`、`fun-asr-flash-8k-realtime` 等模型需使用 8 kHz。
Realtime ASR 使用 16 kHz。
适配器会将浏览器音频重采样到配置的采样率。
Voice 向百炼 ASR 传递会话语言。单独调用适配器、没有会话语言时，若 `language` 留空，realtime 会省略语言提示，inference 会同时提示 `zh` 和 `en`。
Qwen Realtime TTS 的 `language` 使用 `Chinese`、`English` 或 `Auto` 等名称，默认跟随当前锁定的会话语言。

云端推荐组合为 **`paraformer-realtime-v2` ASR** 和 **`cosyvoice-v3-flash` TTS**，音色使用 `longanyang`，两者均配置 `protocol = "inference"`。
这两个模型分别是当前账号对比中成功请求延迟最低的 ASR 和 TTS。
CosyVoice Flash 首包音频约需 2.8～3.7 秒。
Paraformer 在对比中一次返回了准确的最终转写，另一次超时。
后续框架往返测试返回 `NO_INPUT_AUDIO_ERROR`，未产生最终转写。
使用固定音频经框架重试后，约 72.4 秒返回了准确转写。
发送记录确认框架按 100 ms 分片上传完整音频，随后提交 `finish-task`。
真实调用中，ASR 延迟和可靠性仍有待解决。

[`cloud-bailian` 预设](runtime.zh-CN.md#生成-interaxtoml)已选用这套组合。手动配置时，从配置模板复制推荐的 `[asr]` 和 `[tts]` 注释区块，去掉注释前缀，完整替换 `interax.toml` 中的对应区块。
如果没有本地 VoxTurn 服务，还需在 `[turn]` 中设置 `eot = "smartturn"` 和 `barge_in = "lexicon"`。请在安装前设置对应的环境变量。
推荐 ASR 使用 16000 Hz，TTS 使用 24000 Hz。
示例采用 ASR `timeout = 120` 和 TTS `timeout = 60`，以容纳实测中的云端等待时间。
[配置模板](../interax.example.toml)

Qwen Realtime ASR 和 TTS 作为备选，使用 `protocol = "realtime"`，模型分别为 `qwen3-asr-flash-realtime` 和 `qwen3-tts-flash-realtime`，TTS 音色为 `Cherry`。
Inference TTS 还可选择 `qwen-audio-3.1-tts-plus` 或 `qwen-audio-3.1-tts-flash`，配合 `longanhuan_v3.1` 音色。
CosyVoice 3.5 Plus 和 Flash 需要为所选模型创建的复刻或设计音色。
CosyVoice 3.0 支持 `longanyang`。
[流式 TTS 模型](https://help.aliyun.com/zh/model-studio/qwen-tts-realtime) · [Qwen Audio 音色](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-voice-list)

表格列出适配器协议覆盖的模型系列。
真实调用已验证 Paraformer v2 和 Qwen3 Realtime 能返回转写，CosyVoice v3 Flash/Plus、Qwen3 Realtime、Qwen Audio 3.1 Plus/Flash 和 Sambert Zhichu 能返回 PCM 音频。
其余列出的版本通过模拟协议测试或共用已支持的协议。
CosyVoice 3.5 需要账号创建兼容音色后再做真实验证。

TTS 为每个聚合后的句子建立可取消的连接，并将 PCM 重采样到流水线输出采样率。
`sample_rate` 表示供应方音频的采样率，可配置值为 8000、16000、22050、24000、44100 和 48000，具体以模型限制为准。
CosyVoice `inference` 模型会在 `run-task` 中随锁定的会话语言发送单值 `language_hints`（`["en"]` 或 `["zh"]`）；Sambert 等其余 inference 模型省略该字段，语种由模型和文本决定。

每个客户端会话独立持有 ASR 连接。
Inference ASR 空闲时定期发送静音，Paraformer v2、Fun-ASR 和 Qwen Audio 还会启用服务端心跳。
会话结束时先完成远端任务再关闭连接。
`timeout` 以秒为单位，限制连接建立时间、ASR 结束等待时间和 TTS 事件间隔。
TTS 播放上下文为云端连接和首包音频预留等待时间。
用户打断时，框架取消当前合成请求并关闭连接。


配置 ASR 后，运行 `python -m interax_voice --config interax.toml --check-asr`，验证鉴权及任务创建，随后关闭探测连接。
探测验证鉴权和任务创建。
启动 Voice 后，可验证实际识别、合成和打断。
省略 `health_url` 时，通用 `/health` 端点将云端语音标为未检查，因此 ASR 验证应使用上述专用探测命令。

通用 `provider = "openai"` ASR 会按 VAD 分段提交 HTTP 转写请求，通用 OpenAI TTS 需要返回流式 24 kHz PCM。
根目录示例提供了这两种服务的完整备选区块。


供应方协议参考包含事件格式及模型设置。
[Qwen ASR Realtime](https://help.aliyun.com/zh/model-studio/qwen-asr-realtime-client-events) · [流式 ASR](https://help.aliyun.com/zh/model-studio/real-time-speech-recognition) · [Qwen TTS Realtime](https://help.aliyun.com/zh/model-studio/qwen-tts-realtime-client-events) · [CosyVoice](https://help.aliyun.com/zh/model-studio/cosyvoice-client-events) · [Qwen Audio TTS](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-client-events)
