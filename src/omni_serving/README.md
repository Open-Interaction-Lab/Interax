# Model services

English | [中文](README.zh-CN.md)

This package provides Qwen3-ASR, Qwen3-TTS CustomVoice, and VoxTurn servers. The GPU environment is isolated in the repository's `.venv-omni`. The voice frontend connects to these services over HTTP, SSE, and audio streams.

## Install and start

The installer checks for Linux x86_64 and NVIDIA driver 580 or newer. For [single-GPU setup and latency checks](../../docs/runtime.md#run-local-gpu-models), use `./scripts/model-services/start-gpu-single.sh 0`. This starts ASR and CustomVoice together. Add `--with-voxturn` to include VoxTurn.

Use a compatible NVIDIA GPU host and run from the repository root.

```bash
./scripts/install-gpu.sh all
./scripts/start-asr.sh 0
./scripts/start-tts.sh 0
./scripts/start-voxturn.sh 0
```

Run each service in its own terminal. Individual launchers check for checkpoints and invoke the installer when needed. Checkpoints use `.checkpoints/huggingface`, configurable with `HF_HOME`. Download and startup steps are logged to the terminal.

The services bind to `OMNI_HOST`, defaulting to `0.0.0.0`. Default ports are 8000 for ASR, 8006 for TTS, and 8007 for VoxTurn. Configure the matching `OMNI_*_PORT` variables to override them.

## Source and runtime

`pyproject.toml` and `uv.lock` pin the independent serving stack, including SGLang-Omni 0.1.9 and qwen-tts 0.1.1. `scripts/model-services/omni-serving/env.sh` prepares the wheel-provided CUDA libraries. `configs/` contains pipeline definitions.

`asr.py` configures decoding frequency through `OMNI_ASR_DECODE_INTERVAL_MS`, default 400 ms. `asr_sse.py` exposes session/audio/commit/SSE operations and forwards to the loopback WebSocket service, default port 8002.

`voxturn_server.py` serves turn-completion inference. Review checkpoint licenses when choosing deployment models, including VoxTurn's noncommercial terms.

## TTS CustomVoice

Run `./scripts/install-gpu.sh tts` from the repository root to download the pinned CustomVoice checkpoint. Run `./scripts/start-tts.sh 1` to start the server on GPU 1. Set `OMNI_TTS_PORT` to override the default port of 8006.

The launcher runs `sglang_omni.cli serve` with `configs/qwen3_tts_customvoice.yaml`. It uses `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` pinned to Hugging Face revision `0c0e3051f131929182e2c023b9537f8b1c68adfe`, or ModelScope revision `54dfa57e196341bfa4994c97ad1f0f874964eeab`. Set `MODEL_SOURCE=modelscope` when installing to select ModelScope. Checkpoints remain under `.checkpoints/`, beside other models. The launcher passes the installed snapshot through `--model-path` and runs offline after installation.

The frontend uses the built-in speaker `Vivian`. Configure the model name, `voice = "Vivian"`, and the matching `[tts].base_url` in the root `interax.toml`. Request-level `instructions` control delivery, and language follows the conversation.

The frontend bounds generation with `tts.max_new_tokens`, default 600. Measure startup, latency and concurrency on the target GPU before deployment.

## VoxTurn deployment

The frontend uses VoxTurn (`AustinXiao/voxturn` v1, based on Qwen3-ASR-0.6B with LoRA) for end-of-turn and interruption decisions by default. When the service is unavailable, the frontend falls back to the previous method. Configuration is described in the [Voice frontend guide](../interax_voice/README.md).

VoxTurn weights are licensed CC BY-NC 4.0 and are restricted to non-commercial research. For commercial deployments, set `[turn].eot` and `[turn].barge_in` to `smartturn` and `lexicon` and disable VoxTurn. Install the pinned model and backbone once with `./scripts/install-gpu.sh voxturn`. Runtime sets `HF_HUB_OFFLINE=1`. The first startup captures 12 CUDA graphs and can take about one minute on an A800 before `/health` returns 200. It uses about 4.3 GB of GPU memory.

The service loads and executes `voxturn.py` from the pinned Hugging Face snapshot. Review that file before changing `MODEL_REVISION` in `voxturn_server.py`.

| Endpoint | Contract |
| --- | --- |
| `GET /health` | Model, revision, and prompt language |
| `POST /v1/turn` | Accepts 1–4 windows containing base64 mono 16 kHz PCM16 audio, `speaker` (`user` or `agent`), and optional transcript text |

The turn response includes `results` and `latency_ms`. Each window predicts end of turn (`eot`), four-way state (`state4`), interruption or backchannel intent (`intent` for agent speech), invalid/non-speech input (`invalid`), and expected resumption time (`resume`). The model considers only the last eight seconds of each window and the service uses Chinese prompts. Requests run serially because inference replays CUDA graphs over a shared buffer. A single window takes about 15 ms on an A800.

## Runtime logs and CUDA compatibility

Launchers print service stdout and stderr to the terminal. Use a process supervisor, terminal multiplexer, or shell redirection when background execution or saved logs are needed.

The isolated serving environment includes CUDA 13 wheels. `env.sh` prepares `CUDA_HOME` from the selected `OMNI_PYTHON` environment and clears conflicting host CUDA libraries. This avoids incompatibilities with a host CUDA 12 installation, including driver-library precedence, cuDNN loading, compiler/toolkit version mismatches, and missing unversioned `libcudart` links. Dependency overrides in the serving project also pin CUDA compiler packages to 13.0.88 and use released versions where upstream pre-release packages cannot be resolved.

## Runtime observations

Measurements from an A800 with a 1.7B model, 400 ms ASR update interval, and one request are hardware-specific. ASR interim results arrive about every 400 ms, with the first update around 0.22 seconds after audio submission after warmup. Interim text replaces the prior transcript and can revise recognized words. Final results arrived 35–164 ms after commit in the measured runs. Speech generated from clean TTS sentences had zero character error rate. TTS latency depends on GPU and concurrency, so measure it on the deployment hardware.

Do not set a fixed TTS `seed`. A measured seed produced a repeatable five-second garbled prefix and expanded a 20-character utterance to nine seconds.

## Verify

```bash
python -m pytest tests/omni_serving
```

The speech smoke client under `tests/omni_serving/` exercises streaming synthesis, disconnect handling, and realtime transcription against running services. GPU runtime checks require the GPU environment and model weights. See the [voice frontend](../interax_voice/README.md) for client configuration.

## ASR language detection

The HTTP/SSE adapter preserves a missing or JSON null `language` as an unset hint, allowing automatic language detection. Explicit language hints remain unchanged. Restart the running adapter after updating this code. Validate with actual audio because older adapters can accept session creation and fail only when transcription starts.
