---
name: interax-deploy
description: Configure, install, check and start the Interax framework Demo or Live Lecture with cloud speech, OpenAI Live or local NVIDIA speech services.
---

# Deploy Interax

Respond in the user's language. Work from the repository root. Read [runtime requirements](../../../docs/runtime.md) and the [model guide](../../../docs/voice-models.md) for the chosen route.

## Inspect quietly

Check `uname -sm`, `python3 --version`, `uv --version`, `node --version`, `npm --version`, and availability of `curl`, `ffmpeg`, `ldconfig -p | grep libsndfile`, `sox` and `g++`. If present, use `nvidia-smi --query-gpu=index,name,memory.free --format=csv`. Check for existing `interax.toml`, environment overrides and occupied ports. Report only actionable gaps. The generator needs Python 3.10+. The installers target Linux x86_64, Python 3.12, uv 0.11.7 through 0.14.x and Node.js 22.18+ with npm. Local GPU serving requires NVIDIA driver 580 or newer.

Inspect variable names and presence only. Never dump the environment, print keys, echo config contents, or use shell tracing.

```bash
python3 - <<'PY'
import os
keys = {"DEEPSEEK_API_KEY", "DASHSCOPE_API_KEY", "OPENAI_API_KEY"}
keys.update(k for k in os.environ if k.endswith("_API_KEY"))
for name in sorted(keys):
    print(name, "set" if os.environ.get(name) else "missing")
PY
```

## Confirm three choices together

1. Framework Demo or Live Lecture with the bundled C++ course?
2. Recommend `cloud-bailian` on CPU (DeepSeek plus DashScope), or `local-gpu` with sufficient NVIDIA memory (local speech and VoxTurn, still DeepSeek for text). Offer `openai-live` for native speech and transcripts on CPU. Mention the VoxTurn non-commercial weights restriction and any relevant cloud latency or billing constraints.
3. Confirm Voice binding and privacy. Default to `127.0.0.1`. Use `0.0.0.0` only for requested, protected network access. Recording (31 days) and memory default on. Confirm each separately. Conversation history is stored separately.

Use choices already supplied. All routes need `DEEPSEEK_API_KEY` for Work. Bailian also needs `DASHSCOPE_API_KEY`, OpenAI Live needs `OPENAI_API_KEY`. Ask the user to obtain missing keys from the provider console and export them privately in the environment running installation and services. Recheck presence there. Never request keys in chat, put values in command arguments, or commit them.

## Configure and install

Run `python3 scripts/configure.py --preset cloud-bailian` with the selected preset. Append `--live-lecture`, `--host 0.0.0.0`, `--no-recording` or `--no-memory` as agreed. For custom variable names see `--help`. Preserve existing settings. If a file exists, reuse it or offer a separate `--output` for review. Obtain explicit consent before `--force` and report the backup path. Check that overrides select the intended file.

- **CPU** — Run `./scripts/install-cpu.sh`. For Live Lecture then run both commands below, including after a fresh CPU sync.

  ```bash
  uv pip install --python .venv/bin/python --no-deps -e ./examples/live-lecture
  (cd examples/live-lecture/src/interax_live_lecture/web && npm ci && npm run build)
  ```

- **Local GPU** — Run `./scripts/install.sh` for the framework or `./examples/live-lecture/scripts/install.sh` for the application (includes the framework). Start `./scripts/start-asr.sh 0`, `./scripts/start-tts.sh 1` and `./scripts/start-voxturn.sh 2` in separate terminals. Adjust indices to available memory. Wait for ports 8000, 8006 and 8007.

## Verify and start

For external ASR, run `.venv/bin/python -m interax_voice --config interax.toml --check-asr`. Resolve failures before startup. Skip this for native OpenAI Live transcripts. The Bailian probe checks authentication and task creation only.

The deployments share ports 8765, 8766, 8080 and 8081. Stop the previous deployment with Ctrl-C before switching. Keep local model servers running. Do not terminate unrelated processes.

- **Framework** — Start `./scripts/start-interax.sh`, then `./scripts/start-demo.sh` in a second terminal.
- **Live Lecture** — Start only `./examples/live-lecture/scripts/start.sh`.

Check Work at `http://127.0.0.1:8765/health`, the Agent Card at `http://127.0.0.1:8766/.well-known/agent-card.json` and Voice at `http://127.0.0.1:8081/health`. Verify the selected catalog (only `live-lecture` for the app) and both browser pages. Give the exact commands, Demo URL `http://127.0.0.1:8080`, Voice URL `http://127.0.0.1:8081`, stop instructions and any unverified steps. Distinguish service readiness from an actual spoken exchange.
