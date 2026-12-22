# Interax Voice

English | [中文](README.zh-CN.md)

Interax Voice connects a browser microphone to streaming ASR, an LLM, TTS, and an A2A agent backend. It supports interruption, turn detection, search, task pages, saved conversations, Jobs, memory, recording, and latency inspection.

## Install and start

Follow the [system prerequisites](../../docs/runtime.md#install-the-framework). Run these commands from the repository root.

```bash
[ -e interax.toml ] || cp interax.example.toml interax.toml
```

Edit `interax.toml` to set reachable ASR, TTS and VoxTurn endpoints and provider credentials. Confirm that ASR is running before starting the installer, which checks it during setup.

```bash
./scripts/install-cpu.sh
./scripts/framework/start-cpu.sh
```

The CPU installer creates the voice environment, builds the browser, prepares memory checkpoints under `.checkpoints/huggingface`, and checks the configured ASR health endpoint. Model services may run on another machine. Local GPU launchers are documented in [model services](../omni_serving/README.md) and [runtime guide](../../docs/runtime.md).

The CLI accepts `--config`, `--host`, `--port`, and `--log-dir`.

```bash
.venv/bin/python -m interax_voice --config interax.toml
```

Open the configured voice server in a browser with microphone access. HTTPS or a loopback origin is required by browser microphone permissions.

## Configuration

Copy the root `interax.example.toml` and use its field comments as the configuration reference. Environment overrides follow `INTERAX_VOICE_<SECTION>_<FIELD>`. The backend agent registry lives under `[a2a.agents]` and defaults to a local adapter at port 8766. Provider API keys may be supplied through the configured environment variable.

VoxTurn provides remote turn detection and the interruption gate. The pipeline also supports SmartTurn and lexical rules. Connection settings expose detector choices and parameters. The latency panel reports ASR, inference, TTS, tool calls, and task delegation timings.

## Model providers


An OpenAI-compatible LLM uses an explicit base URL, model, and credential environment variable.

```toml
[llm]
provider = "openai"
base_url = "https://api.openai.com/v1"
model = "gpt-4.1"
api_key_env = "OPENAI_API_KEY"
```

### Configure GPT-Live

GPT-Live uses the Live WebSocket protocol. It streams audio and transcripts, and emits a client-delegation event when backend work is needed. Interax sends that work through the configured A2A agent, then returns task results through the Live commentary channel. Configure the OpenAI project key on the frontend service.

```toml
[llm]
provider = "openai_live"
base_url = "https://api.openai.com/v1"
model = "gpt-live-1.1"
voice = "marin"
backend_agent = "interax"
api_key = "your-openai-api-key"

[a2a.agents.interax]
url = "http://127.0.0.1:8766"
```

Use `gpt-live-1` when an existing deployment requires it. OpenAI schedules that model for shutdown on 2027-06-01. The frontend keeps using Interax WebSocket audio at 16 kHz input and 24 kHz playback. GPT-Live manages spoken turns. By default, `[llm].use_external_asr = true` also sends audio to the configured ASR for captions, with local VAD segmenting that stream. Set `use_external_asr = false` to use GPT-Live’s native input transcripts. Backend tasks run on the server. [GPT-Live model](https://developers.openai.com/api/docs/models/gpt-live-1) · [Getting started](https://developers.openai.com/api/docs/guides/live) · [Delegation and tools](https://developers.openai.com/api/docs/guides/live-delegation)

`scripts/start-asr.sh` serves Qwen realtime ASR over HTTP/SSE. Use these settings with the local ASR and TTS launchers.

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

Use this example for separately deployed OpenAI-compatible services. ASR must implement `/v1/audio/transcriptions`. Replace the endpoints and model names, then [verify the ASR protocol](../../docs/runtime.md#verify-the-asr-protocol).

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

These settings select the defaults used when the three sections are omitted.

```toml
[asr]
provider = "qwen_realtime"

[tts]
provider = "qwen3_tts"

[llm]
provider = "deepseek"
api_key_env = "DEEPSEEK_API_KEY"
```

Provider configuration classes and factories live in `services.py`. Add configuration validation and streaming-service tests when registering another provider.

See the [Voice model configuration guide](../../docs/voice-models.md) for provider setup and the GPT-Live audio path.

## Modules

| Module | Purpose |
| --- | --- |
| `server.py`, `pipeline.py` | HTTP/WebSocket lifecycle and Pipecat assembly |
| `application.py` | Per-session application contributions |
| `services.py`, `stt.py`, `tts.py` | Provider configuration and streaming audio |
| `turn.py`, `voxturn.py` | Turn completion and interruption |
| `backend/` | A2A client, timeline, HTML artifacts, model tools, RTVI bridge |
| `conversations.py` | Conversation records and resumption |
| `jobs/` | Background work notes and reminders |
| `harness/` | Prompt assembly, context, reply processing, evaluations |
| `recording.py` | Session capture and replay |
| `web/` | Framework browser and AudioWorklet |

## Application integration

`VoiceApplication` contributes a prompt, tool schemas, extension identifiers, and a `create_session` callback. The callback receives `VoiceSession` and returns a `SessionExtension` with processors, task predicates, attachment/reference callbacks, and lifecycle hooks. Each connection receives fresh application state.

Pass the application, extra routers, and browser assets to `server.create_app()`. A configuration subclass may be passed through `load_config(config_type=...)` and the CLI entry point.

[Live Lecture](../../examples/live-lecture/README.md) demonstrates these extension points with its own configuration, narration, PDF reader, Skill, A2A artifact publisher, and browser.

## Conversations and memory

Conversation records store turns, delegations, Jobs, and namespaced `application_state`. Historical lecture state is migrated on load. Saves use atomic file replacement and serialize recorder updates.

[VoiceMem](../voice_mem/README.md) handles recall and background fact extraction. Memory is enabled through `[memory]` and requires the memory dependencies and an extraction-model credential. Optional emotion and speaker identification use CPU ONNX checkpoints.

## Background preparation

See [Voice Intent](../voice_intent/README.md) for independent preparation that observes dialogue, manages its own A2A tasks, and reports reusable results to the main model.

## Recording and diagnostics

Recording can include microphone audio, transcripts, model requests, and timing events. Configure retention and storage in `interax.toml`, and inspect the timeline with `.venv/bin/python -m interax_voice.recording <directory>`. Review recording settings before deployment because saved sessions contain conversation data.

The browser displays task status and renderable HTML artifacts. The backend bridge deduplicates HTML bodies by `htmlKey`. Action tags appear beside spoken replies. Jobs and historical task records are restored with saved conversations.

## Verify

```bash
.venv/bin/ruff check src/interax_voice src/voice_mem src/omni_serving tests/voice tests/voice_mem tests/omni_serving examples/live-lecture
.venv/bin/pyright -p config/pyright-voice.json
.venv/bin/pytest -q -m 'not integration and not voice_live' tests/voice tests/voice_mem tests/omni_serving examples/live-lecture/tests
(cd src/interax_voice/web && npm ci && npm run typecheck && npm test && npm run build)
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci && npm run typecheck && npm test && npm run build)
```

This checks Python code and types, CPU-safe voice/application tests, and both browser builds. Live audio tests use `INTERAX_VOICE_E2E_URL`. GPU launchers are validated on GPU-capable machines.

## Speech language and delivery

The browser sends `language=en` or `language=zh` when connecting. English is the default. To switch languages, start a new conversation and use the header button before connecting. Applications can read `VoiceSession.conversation_language`.

ASR defaults to automatic detection independently of the reply language. Qwen realtime sends a null hint. Update older GPU adapters that turn null into the string `"None"` before using this default. OpenAI and Bailian realtime omit the language hint. Bailian inference requests both Chinese and English. To restrict recognition, set `[asr].language` explicitly.

Qwen and Bailian realtime TTS send `English` or `Chinese` for the session. The default Bailian CosyVoice inference preset sends the session language as a single `language_hints` entry (`["en"]` or `["zh"]`) in `run-task`. Other inference models such as Sambert omit this field.

The TTS launcher and example config use `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` with built-in `Vivian`. The default endpoint remains `http://127.0.0.1:8006`. For a remote model server, change `[tts].base_url` in the git-ignored root `interax.toml`.

Qwen TTS accepts optional `[tts].instructions`. Its default requests calm, natural personal-assistant delivery with a neutral conversational tone, steady pace, consistent pitch and volume, and gentle pauses. Each request includes the same instructions and speaker while its language follows the session. An empty string disables style instructions. Instructions guide delivery and do not guarantee identical prosody on every generation.
