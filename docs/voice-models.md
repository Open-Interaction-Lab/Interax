# Configure a Voice frontend model

English | [中文](voice-models.zh-CN.md)

This guide covers the InteraX Voice frontend model and its ASR/TTS providers, including local services and Bailian streaming speech. It assumes the framework is installed and that you can edit the root `interax.toml`.

## Supported models

| Provider | Supported model IDs | Protocol | Backend delegation |
| --- | --- | --- | --- |
| `deepseek` | `deepseek-flash` and other configured DeepSeek chat models | Chat Completions | InteraX tools and A2A |
| `openai_live` | `gpt-live-1.1`, `gpt-live-1` | OpenAI Live WebSocket | Responses function tools to InteraX A2A |

OpenAI schedules `gpt-live-1` for shutdown on 2027-06-01. New deployments should use `gpt-live-1.1`.

## Select a text model

DeepSeek uses a text model behind the existing cascade pipeline. InteraX captures browser audio, runs configured ASR, sends the transcript to the selected LLM, then sends generated text to configured TTS. The server keeps provider credentials and A2A connections.

Configure DeepSeek under `[llm]`:

```toml
[llm]
provider = "deepseek"
base_url = "https://api.deepseek.com"
model = "deepseek-flash"
api_key_env = "DEEPSEEK_API_KEY"
```

Export `DEEPSEEK_API_KEY` on the Voice server. An existing nonempty `api_key` takes precedence. The ASR and TTS sections select their own providers. The `[llm]` section selects exactly one frontend model.

## Select an audio-duplex model

GPT-Live uses OpenAI's Live protocol with Responses delegation for structured A2A tool calls.

The [`openai-live` preset](runtime.md#generate-interaxtoml) sets `use_external_asr = false` for native transcripts. To use external captions instead, keep `[a2a.agents.interax]`, configure `[asr]` and replace `[llm]` with the following block. Export `OPENAI_API_KEY` on the server.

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

The Live session delegates reasoning and tool selection to `delegation_model`, which defaults to `gpt-6-luna`. This model uses the same OpenAI endpoint and credential, with separate model usage charges. It receives the registered tools and Agent Card capabilities. It resolves the user's goal and constraints into a concise `send_message` request, selects an advertised Skill for new work, and uses returned `context_id` or `task_id` values for follow-ups. A presentation request must retain its slide count and separate pages. Ambiguous or unfinished requests require clarification before execution.

A2A task text contains the resolved request. Conversation history remains frontend reasoning context. Structured `send_message`, `get_task`, and `cancel_task` calls use the existing session-owned backend interface. Tool results return under their original function `call_id`, and Responses continues after all requested tools have returned final results. Set optional `backend_skill = "live-slides"` only when a deployment should consistently use that advertised Skill.

GPT-Live uses a dedicated conversation prompt describing backend capabilities and native delegation. DeepSeek keeps its existing prompt, tool calls, serial ASR/LLM/TTS pipeline, and Demo display behavior.

Both providers register the same A2A tools with `BackendTaskProcessor` and use the session-owned `BackendInterface` for task submission, status, cancellation, and artifacts. Responses delegation and the Live caption/display handling are enabled by `[llm].provider = "openai_live"`. DeepSeek uses its Chat Completions adapter to enter the shared tool and backend flow.

`use_external_asr = true` is the default. Configure `[asr]` to choose the recognizer used for Demo captions. Microphone audio streams in parallel to GPT-Live and the configured ASR. Local VAD segments the recognition branch, and GPT-Live handles its own spoken responses. VAD boundaries establish separate user and assistant transcript rows, including when ASR arrives after response text. The Demo displays each response text delta immediately, then reconciles aggregated captions. Set `use_external_asr = false` to use GPT-Live's native input transcripts. Ordinary model speech uses GPT-Live audio, and application extensions can still use `[tts]`.

OpenAI schedules `gpt-live-1` for shutdown on 2027-06-01 and recommends `gpt-live-1.1` for new sessions. Set `model = "gpt-live-1"` only when a deployment needs that model before shutdown. [GPT-Live model](https://developers.openai.com/api/docs/models/gpt-live-1) · [Getting started](https://developers.openai.com/api/docs/guides/live) · [Delegation and tools](https://developers.openai.com/api/docs/guides/live-delegation)

## Add another duplex provider

Audio-duplex providers subclass `AudioDuplexLLMConfig` and build a Pipecat `LLMService` that consumes input audio, manages its documented turn protocol, and emits output audio frames. The shared session pipeline detects that provider category, uses the provider's turn handling, and retains the common browser transport, tools, A2A backend, recordings, memory, and application extensions. Provider configuration must describe its endpoint, model ID, credential source, audio formats, and provider-specific session options.

A text-duplex service can use the existing ASR/LLM/TTS pipeline when its adapter emits streaming text and supports the framework's cancellation and tool-call behavior. A provider requiring a different protocol can implement a typed adapter and select the corresponding pipeline category. Add a new `[llm].provider` value instead of inferring a provider from credentials or model availability.

## Verify the selection

Start InteraX and inspect Voice health and logs. GPT-Live checks the configured ASR when `use_external_asr = true`. Other audio-duplex configurations skip unused ASR and TTS health checks. Check TTS separately when an application extension uses it. Confirm that the configured model ID appears in the provider session and that the browser receives audio, transcript, interruption, function-call, and A2A task events.

## Configure Bailian streaming ASR and TTS

The [lightweight Bailian preset](../config/presets/voice-api-bailian.toml) pairs Paraformer and CosyVoice with SmartTurn and lexical interruption. It disables VoiceMem and needs no local VoxTurn service. See [lightweight installation](runtime.md#lightweight-installation).

InteraX integrates the Alibaba Cloud Bailian API for streaming ASR and TTS. The default example uses local Qwen ASR and Qwen3-TTS services. For a text-model cascade, replace the entire `[asr]` and `[tts]` sections with the alternatives in the root example. Each section selects its own provider. Cloud speech uses server-side WebSockets and keeps the browser audio protocol.

Export `DASHSCOPE_API_KEY` on the server. Each speech section can name another variable with `api_key_env`. A nonempty `api_key` in that section still takes precedence. Both service creation and the ASR probe fail if neither source supplies a key.

`url` is the WebSocket endpoint, ending in `/api-ws/v1/realtime` or `/api-ws/v1/inference`. The HTTP OpenAI-compatible address and `/api/v1` address serve other protocols. Omit `url` to select the public Beijing DashScope endpoint, or set `url` to `wss://<API Host>/api-ws/v1/inference` or `wss://<API Host>/api-ws/v1/realtime` for your dedicated API Host. The endpoint region must match your key and model permissions.

| Service | `protocol` | Model families | Input and output |
| --- | --- | --- | --- |
| ASR | `realtime` | `qwen3-asr-flash-realtime` and compatible snapshots | 16 kHz PCM, local VAD commits, interim and final transcripts |
| ASR | `inference` | `fun-asr-realtime`, `paraformer-realtime-v2`, `qwen-audio-3.1-asr-flash-streaming`, `qwen-audio-3.0-asr-flash-streaming` | Continuous PCM, model sentence boundaries, interim and final transcripts |
| TTS | `realtime` | `qwen3-tts-flash-realtime` and compatible snapshots | Text segments and streamed PCM, e.g. voice `Cherry` |
| TTS | `inference` | `cosyvoice-v3.5-plus`, `cosyvoice-v3.5-flash`, `cosyvoice-v3-plus`, `cosyvoice-v3-flash`, `cosyvoice-v2` | Text segments and streamed PCM, select a compatible voice |
| TTS | `inference` | `qwen-audio-3.1-tts-plus`, `qwen-audio-3.1-tts-flash`, 3.0 equivalents | Text segments and streamed PCM, model-version-specific voice |
| TTS | `inference` | `sambert-*-v1` | Complete text segment per request, streamed PCM, voice selected by model ID |

Model IDs remain configurable so compatible dated snapshots can be selected. Availability depends on the region and permissions of the API Host. Match the model, protocol, voice and sample rate using the provider catalog. Inference ASR supports 8 or 16 kHz PCM, with 8 kHz required for models such as `paraformer-realtime-8k-v2` and `fun-asr-flash-8k-realtime`. Realtime ASR uses 16 kHz. The adapter resamples browser audio to the configured rate. Voice passes the session language to Bailian ASR. When using the adapter without a session language, leaving `language` unset omits the realtime hint and sends both `zh` and `en` for inference. Qwen Realtime TTS `language` uses names such as `Chinese`, `English` or `Auto`, and follows the locked session language by default.

The recommended cloud pair is **`paraformer-realtime-v2` ASR** and **`cosyvoice-v3-flash` TTS with `longanyang`**, both using `protocol = "inference"`. These were the lowest-latency successful ASR and TTS choices in the account comparison. CosyVoice Flash delivered first audio in about 2.8–3.7 seconds. Paraformer produced an accurate final transcript in one comparison run but timed out in another. A subsequent framework round-trip returned `NO_INPUT_AUDIO_ERROR` without a final transcript. A fixed-audio retry through the framework returned the exact transcript in about 72.4 seconds, with complete 100 ms audio uploads followed by `finish-task`. ASR latency and reliability remain unresolved in live checks.

The [`cloud-bailian` preset](runtime.md#generate-interaxtoml) selects this pair. For manual configuration, copy the recommended commented `[asr]` and `[tts]` blocks from the configuration template, remove their comment prefixes, and replace the corresponding sections in `interax.toml`. Without a local VoxTurn service, also set `eot = "smartturn"` and `barge_in = "lexicon"` in `[turn]`. Set the named environment variable before installation. Use 16000 Hz for this ASR and 24000 Hz for this TTS. The examples use ASR `timeout = 120` and TTS `timeout = 60` to accommodate observed cloud delays. [Configuration template](../interax.example.toml)

Qwen Realtime ASR and TTS are alternatives using `protocol = "realtime"`, with model IDs `qwen3-asr-flash-realtime` and `qwen3-tts-flash-realtime`, and TTS voice `Cherry`. Inference TTS alternatives include `qwen-audio-3.1-tts-plus` and `qwen-audio-3.1-tts-flash` with voice `longanhuan_v3.1`. CosyVoice 3.5 Plus and Flash require a cloned or designed voice created for the selected model. CosyVoice 3.0 supports `longanyang`. [Streaming TTS models](https://help.aliyun.com/zh/model-studio/qwen-tts-realtime) · [Qwen Audio voices](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-voice-list)

The table lists the model families handled by the adapters' protocols. Live checks have produced transcripts with Paraformer v2 and Qwen3 Realtime, and PCM audio with CosyVoice v3 Flash/Plus, Qwen3 Realtime, Qwen Audio 3.1 Plus/Flash and Sambert Zhichu. Other listed variants have mocked protocol coverage or share a supported protocol. CosyVoice 3.5 requires an account-created compatible voice before live validation.

TTS streams each aggregated sentence over a separate cancellable connection and resamples PCM to the pipeline output rate. `sample_rate` describes provider audio. Supported configuration values are 8000, 16000, 22050, 24000, 44100 and 48000, subject to the selected model's limits. For CosyVoice `inference` models, Voice sends the locked session language as a single `language_hints` entry (`["en"]` or `["zh"]`) in `run-task`; other inference models such as Sambert omit that field and follow the model and text. ASR connections belong to individual client sessions. Idle inference ASR sends periodic silence and enables provider heartbeat for Paraformer v2, Fun-ASR and Qwen Audio, and session end finishes the remote task before closing the socket. Connection setup, ASR finalization and TTS event gaps use `timeout` in seconds. The TTS playback context allows for cloud connection and first-audio latency. Interruption cancels the active request and closes its socket.

After configuring ASR, run `python -m interax_voice --config interax.toml --check-asr` to verify authentication and task creation, then close the probe connection. The probe checks authentication and task creation. Start Voice normally to verify actual recognition, synthesis and interruption. With no `health_url`, the general `/health` endpoint marks cloud speech unchecked, so use the explicit probe for ASR validation. Generic `provider = "openai"` ASR uses one HTTP transcription per VAD segment. Generic OpenAI TTS requires streaming 24 kHz PCM. The root example includes complete alternatives for both.

The protocol references describe the provider events and supported model settings. [Qwen ASR Realtime](https://help.aliyun.com/zh/model-studio/qwen-asr-realtime-client-events) · [Streaming ASR](https://help.aliyun.com/zh/model-studio/real-time-speech-recognition) · [Qwen TTS Realtime](https://help.aliyun.com/zh/model-studio/qwen-tts-realtime-client-events) · [CosyVoice](https://help.aliyun.com/zh/model-studio/cosyvoice-client-events) · [Qwen Audio TTS](https://help.aliyun.com/zh/model-studio/qwen-audio-tts-client-events)
