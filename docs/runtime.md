# Runtime and Deployment

English | [中文](runtime.zh-CN.md)

This guide covers local and private-network deployments.

## Install the framework

Run these commands from the repository root. Both routes use Linux x86_64, Python 3.12, uv 0.11.7 through 0.14.x and Node.js 22.18+ with npm. Install Node.js from the [official Linux downloads](https://nodejs.org/en/download) or a version manager before running `install-cpu.sh`.

| Deployment | System requirements |
| --- | --- |
| CPU with existing model services | `curl`, `ffmpeg`, `ldconfig` and `libsndfile` |
| Local GPU models | CPU requirements plus `sox`, `g++` and an NVIDIA driver with `nvidia-smi` |

On Debian or Ubuntu, install the system packages below. The full installer starts GPU setup when it finds `nvidia-smi`.

```bash
sudo apt-get install curl ffmpeg libc-bin libsndfile1
sudo apt-get install sox g++  # Local GPU only
```

### Lightweight installation

The following profiles use Python 3.12 and the same uv range. Both preserve an existing `interax.toml`. Switching profiles runs `uv sync --locked` and can remove extras installed by another profile.

- `./scripts/install.sh --profile backend` installs only the A2A extra and copies [backend-a2a.toml](../config/presets/backend-a2a.toml) on first use. Set `DEEPSEEK_API_KEY` and follow the [A2A examples](../src/a2a_adapters/README.md#quick-start). This profile needs neither Node.js nor a GPU.
- `./scripts/install.sh --profile voice-api` installs the Voice and A2A extras and builds the browser. It skips VoiceMem, GPU setup and the ASR probe. It defaults to [Bailian](../config/presets/voice-api-bailian.toml). For [OpenAI Live](../config/presets/voice-api-openai-live.toml), generate the config first with `python3 scripts/configure.py --preset openai-live --no-memory`. Set the provider variables listed below and run `./scripts/start-interax.sh`.
- For the CPU installer with ASR checks and development dependencies, generate a preset with `--no-memory` and run `./scripts/install-cpu.sh --skip-memory`. The flag skips memory dependencies and downloads. It leaves the runtime configuration unchanged.

## Generate interax.toml

Run one command from the root before installation. The [generator](../scripts/configure.py) works with Python 3.10+ and the standard library. Choose one preset. All three use DeepSeek for Work and VoiceMem, so export `DEEPSEEK_API_KEY` in the server environment. Set any additional variable there before installation and make it available to each launcher.

| Preset | Voice services | Additional variable | Installer |
| --- | --- | --- | --- |
| `cloud-bailian` | DeepSeek, Paraformer Realtime v2 and CosyVoice v3 Flash with `longanyang`, CPU SmartTurn and lexical interruption | `DASHSCOPE_API_KEY` | `./scripts/install-cpu.sh` |
| `openai-live` | GPT-Live with native transcripts and Responses delegation, no external ASR | `OPENAI_API_KEY` | `./scripts/install-cpu.sh` |
| `local-gpu` | DeepSeek with local Qwen ASR, Qwen3-TTS CustomVoice (`Vivian`) and VoxTurn | None | `./scripts/install.sh` |

```bash
python3 scripts/configure.py --preset cloud-bailian
```

- Add `--live-lecture` for the bundled CS1501 course and clips. Follow [application installation](#run-live-lecture) for that target. With OpenAI Live, scripted narration uses a separate OpenAI TTS request (`gpt-4o-mini-tts`, voice `alloy`). Check model access and usage charges.
- The generator binds Voice to `127.0.0.1`. Use `--host 0.0.0.0` only on a protected network. The [full reference template](../interax.example.toml) still binds to all interfaces. Both enable memory and recording with 31 days of recording retention. Use `--no-memory` or `--no-recording` to disable either. The latter also sets `allow_client_override = false`. Adjust `[recording].retention_days` for a different retention period. Conversation history under `data/conversations` is separate.
- To customize environment variable names, pass `--deepseek-key-env`, `--bailian-key-env` or `--openai-key-env`. Never put key values on the command line. Keep local configs, backups, weights and recordings out of Git.
- The default output is `interax.toml` in the current directory. For another path use `--output` and set `INTERAX_CONFIG` to the absolute path for installation and launch. Existing files are protected. `--force` backs up the original as `<output>.bak.YYYYMMDD-HHMMSS` before replacement. Both files have mode `0600`. Keep custom paths and backups outside version control.
- Generation automatically uses available Work and Voice parsers. To require both after installation, use `.venv/bin/python scripts/configure.py --preset cloud-bailian --validate --output /tmp/interax-check.toml` with an unused path and your chosen flags. This checks the generated settings without contacting providers.

### Use existing model services

1. Generate a CPU preset above. For custom services, you can instead copy `interax.example.toml` to a new `interax.toml` and replace entire provider sections.
2. For external ASR, configure the [ASR protocol and endpoint](#verify-the-asr-protocol), the `[tts]` endpoint, and `[turn].voxturn_url` if you use VoxTurn. For local or OpenAI-compatible ASR, the installer checks `[asr].health_url` or falls back to `/health` at the service origin. Set `INF_API_KEY` in the installer environment if that check requires a bearer token. Bailian ASR uses a WebSocket protocol probe and reads `[asr].api_key_env` (default `DASHSCOPE_API_KEY`) unless a nonempty `[asr].api_key` is set. Complete cloud examples and supported models are in the speech guide. [Bailian streaming speech](voice-models.md#configure-bailian-streaming-asr-and-tts)
3. Run the CPU installer.

   ```bash
   ./scripts/install-cpu.sh
   ```

The installer syncs Python dependencies, builds the Voice browser, prepares VoiceMem checkpoints, and verifies ASR connectivity. Local health endpoints must return HTTP 200. Bailian must pass authentication and task creation. The installer skips this check for OpenAI Live with `use_external_asr = false`. The check does not measure speech quality. [Bailian measurements and timeouts](voice-models.md#configure-bailian-streaming-asr-and-tts) cover the observed variability in recognition.

### Install with local GPU model services

After generating the `local-gpu` preset, run the full installer and then [start the model servers](#run-local-gpu-models).

```bash
./scripts/install.sh
```

The installer syncs Python dependencies, builds the Voice browser, and creates `interax.toml` from the template if it is missing. On hosts with NVIDIA tooling, it also prepares ASR, TTS CustomVoice, and VoxTurn. The default checkpoint cache is `.checkpoints/`.

## Configure the shared TOML

Git ignores `interax.toml`. Work and Voice read their own sections and reject unknown keys in those sections.

| TOML section | Consumer | Purpose |
|---|---|---|
| `[providers.*]`, `[agents.*]`, `[capabilities]` | Work runtime and A2A adapter | Model providers, agents, and backend capabilities |
| `[server]` | Voice runtime | Browser frontend bind host and port |
| `[asr]`, `[tts]`, `[llm]` | Voice runtime | Realtime recognition, speech synthesis, and conversation model |
| `[a2a.agents.*]` | Voice runtime | Backend A2A endpoint and optional token environment variable |
| `[turn]` | Voice runtime | VAD, turn completion, barge-in, and VoxTurn endpoint |
| `[intent]` | Voice runtime | Ask backend agents to prepare results based on conversation intent. Disabled by default. To enable it, configure `model` and set the key in the environment variable named by `api_key_env` (default `DEEPSEEK_API_KEY`). |
| `[search]`, `[memory]`, `[conversation]`, `[recording]`, `[log]` | Voice runtime | Optional voice features and local data retention |
| `[lecture]` | Live Lecture example | Narration, material reader, and application behavior |

The template uses the local model launcher ports: ASR on 8000, TTS on 8006, and VoxTurn on 8007. For remote services, set reachable private endpoints in `interax.toml`.

The generated file references server-side environment variables through `api_key_env`. A nonempty `api_key` in an existing provider section still takes precedence. `INTERAX_CONFIG` selects the shared config, `INTERAX_VOICE_CONFIG` selects the Voice config, and `INTERAX_VOICE_<SECTION>_<FIELD>` overrides a Voice setting. Keep credentials local.

Set one frontend model with `[llm].provider` and `[llm].model`. The template selects DeepSeek. The [Voice model guide](voice-models.md) has complete examples for DeepSeek and GPT-Live. GPT-Live handles ordinary speech directly and delegates backend tasks through the selected A2A agent.

## Start framework services and browser

If Voice uses a separate ASR service, run the [protocol check](#verify-the-asr-protocol) once it is reachable. Then run the framework services and the Work browser in separate terminals.

```bash
./scripts/start-interax.sh
./scripts/start-demo.sh
```

`start-interax.sh` starts the Work backend, A2A adapter, and Voice frontend. The Work browser listens on port 8080 and the Voice client uses the `[server]` port, which defaults to 8081. The browser proxies requests to the Work backend on port 8765. Use `127.0.0.1` or `0.0.0.0` for `[server].host` or `INTERAX_VOICE_HOST`. The launcher checks Voice readiness on `127.0.0.1`.

## Run local GPU models

The full installer prepares all three services. To prepare them separately, use `./scripts/install-gpu.sh all` or replace `all` with `asr`, `tts` or `voxturn`. VoxTurn weights are licensed CC BY-NC 4.0. For commercial use, select `eot = "smartturn"` and `barge_in = "lexicon"` under `[turn]` and omit VoxTurn.

The installer checks for NVIDIA driver 580 or newer on Linux x86_64 for CUDA 13. Set `MODEL_SOURCE=modelscope` to download Qwen checkpoints from ModelScope. VoxTurn still uses Hugging Face.

For one GPU, run `./scripts/model-services/start-gpu-single.sh 0` to start ASR with a 0.3 static memory fraction and TTS CustomVoice. Set `eot = "smartturn"` and `barge_in = "lexicon"` under `[turn]` or add `--with-voxturn` if memory and licensing permit. After startup, run `.venv/bin/python scripts/model-services/bench-latency.py --config interax.toml` to check service health, ASR session setup and time to first TTS audio.

Start each service in a separate terminal. GPU IDs 0, 1 and 2 are examples. Use 0 for all three if one GPU has enough free memory to run them together.

```bash
./scripts/start-asr.sh 0
./scripts/start-tts.sh 1
./scripts/start-voxturn.sh 2
```

ASR exposes HTTP/SSE on port 8000 and its internal inference WebSocket on loopback port 8002. TTS CustomVoice uses port 8006. VoxTurn uses port 8007. GPU scripts download missing or incomplete pinned checkpoints into `.checkpoints/` and print the selected source and target path. Configure matching endpoint URLs in `interax.toml` before starting the Voice frontend.

For services on separate machines, set host and port environment variables documented in `scripts/model-services/` and configure the frontend with the reachable service URL. Protect network access with private networking, firewall rules, or an authenticated reverse proxy.

## Run Live Lecture

Use the full repository. Add `--live-lecture` when generating the config. Stop both framework launchers with Ctrl-C before switching. The app and framework share ports 8765, 8766, 8080 and 8081. Leave the model servers running.

For local GPU deployment, install the framework and application together.

```bash
./examples/live-lecture/scripts/install.sh
```

The application installer calls the full framework installer, including local GPU model setup when `nvidia-smi` is available. For either CPU preset, run `./scripts/install-cpu.sh` first, then install the application package and build its browser directly.

```bash
uv pip install --python .venv/bin/python --no-deps -e ./examples/live-lecture
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci && npm run build)
```

Rerunning `install-cpu.sh` can remove the installed Live Lecture package during dependency sync. Rerun the two commands above before restarting the example.

Check `[lecture]` and `[a2a.agents.interax]` in the root `interax.toml`. Start any required [local models](#run-local-gpu-models) and [check external ASR](#verify-the-asr-protocol) before starting Live Lecture.

```bash
./examples/live-lecture/scripts/start.sh
```

Open the Demo at `http://127.0.0.1:8080` and Voice at `http://127.0.0.1:8081`. The Live Lecture A2A backend uses its application Skill directory and advertises only `live-lecture`. Its voice frontend uses the same shared model endpoints.

## Check readiness and stop services

Check the Work and Voice health routes, the A2A Agent Card, and logs for model health and port conflicts. Press Ctrl-C to stop a combined launcher and its child processes.

Set access and retention policies for conversations, recordings, and memory under `data/`. Enable authentication and transport security before exposing local model APIs publicly.

## Reproducible installation and package imports

See the [README](../README.md#reproducible-installation-and-package-imports) for locked installation commands, the `interax_work` namespace, and the resources included in the distribution.

## Verify the ASR protocol

The `qwen_realtime` provider requires the realtime session API, including session creation, audio upload, commit, event streaming, and deletion. Its `url` is the complete session endpoint.

```toml
[asr]
provider = "qwen_realtime"
url = "http://127.0.0.1:8000/v1/realtime/sessions"
health_url = "http://127.0.0.1:8000/health"
language = "auto"
```

For a segment transcription server, replace the entire `[asr]` section with the following configuration. `base_url` includes `/v1`, `model` selects the deployed model, and `language` is an optional fallback ISO code. Voice uses the session language when connecting.

```toml
[asr]
provider = "openai"
base_url = "http://127.0.0.1:8000/v1"
model = "Qwen/Qwen3-ASR-1.7B"
# language = "zh"
health_url = "http://127.0.0.1:8000/health"
# api_key_env = "ASR_API_KEY"
```

Once the ASR service is reachable, run the protocol check before starting the framework.

```bash
.venv/bin/python -m interax_voice --config interax.toml --check-asr
```

The check creates and deletes a realtime session, or submits a short silent WAV to `/audio/transcriptions`. A missing endpoint or incompatible response produces a nonzero exit status. For Bailian, it authenticates and creates a task over WebSocket, then closes the connection. When an ASR health URL is configured, Voice startup and `/health` also verify the configured protocol. Use the explicit `--check-asr` command when Bailian has no `health_url`. Segment transcription returns a final transcript after each VAD segment. Realtime transcription additionally supports interim results. Qwen realtime authentication uses the server-side `INF_API_KEY` environment variable. OpenAI-compatible authentication uses `api_key_env`.

If the ASR service's `/health` returns 200 and `/v1/realtime/sessions` returns 404, check which API the service exposes. If it provides only `/v1/audio/transcriptions`, use the `openai` configuration above.
