# Live Lecture

English | [中文](README.zh-CN.md)

Live Lecture is a standalone real-time teaching application built on the Interax framework. It keeps its application Skill, voice frontend, browser demo wiring, and guidance files under this directory; the backend loads only `live-lecture` as its application Skill.

## Architecture and ports

`examples/live-lecture/scripts/start.sh` launches four coordinated processes on top of the shared root `interax.toml`:

| Service | Entrypoint | Default address | Health / probe |
|---|---|---|---|
| Work backend | `python -m interax_work.harness` | `http://127.0.0.1:8765` | `GET /health` |
| A2A backend | `python -m interax_live_lecture.backend` | `http://127.0.0.1:8766` | `GET /.well-known/agent-card.json` |
| Voice server & UI | `python -m interax_live_lecture` | `http://127.0.0.1:8081` | `GET /` |
| Browser Demo workbench | `scripts/framework/start-demo.sh` | `http://127.0.0.1:8080` | `GET /` |

When using local GPU speech models instead of cloud endpoints, run ASR (`8000`), TTS (`8006`), and VoxTurn (`8007`) separately before starting Live Lecture.

## Prerequisites

- Linux x86_64, Python 3.12, uv 0.11.7 through 0.14.x, Node.js 22.18+ with npm, `curl`, `ffmpeg`, `ldconfig` and `libsndfile`.
- An LLM provider configured in the root `interax.toml` (for example DeepSeek or OpenAI-compatible endpoints) and corresponding API keys exported in the environment.
- The installer also sets up local GPU models when it finds `nvidia-smi`. This requires NVIDIA driver 580 or newer, `sox` and `g++`. See [system packages](../../docs/runtime.md#install-the-framework).

## Step 1: Install

Clone the repository and run the application installer from the repository root:

```bash
./examples/live-lecture/scripts/install.sh
```

What the installer does:

1. Runs `scripts/install.sh` to create `.venv`, install framework dependencies, and initialize `interax.toml` from [interax.example.toml](../../interax.example.toml) without overwriting an existing config.
2. Installs the `examples/live-lecture` package editable into `.venv`.
3. Runs `npm ci && npm run build` in `examples/live-lecture/src/interax_live_lecture/web/` to build the browser assets served by the Voice server.

To install manually with the CI lockfile and existing model services, run these commands from the repository root. They preserve any existing configuration.

```bash
python -m pip install uv==0.11.7
uv sync --locked --python 3.12 --extra dev --extra voice --extra a2a --extra lecture --extra voice-mem --extra voice-mem-audio
uv lock --check
[ -e interax.toml ] || cp interax.example.toml interax.toml
uv pip install --python .venv/bin/python --no-deps -e examples/live-lecture
(cd examples/live-lecture/src/interax_live_lecture/web && npm ci && npm run build)
```

## Step 2: Configure `interax.toml`

All runtime settings live in the git-ignored root `interax.toml` (template: [interax.example.toml](../../interax.example.toml)). Supply secrets through environment variables (for example `DEEPSEEK_API_KEY`, `OPENAI_API_KEY`, or `INTERAX_TOKEN`) or local ignored config—never commit secrets.

Key sections for Live Lecture:

1. **Models & speech (`[providers.*]`, `[llm]`, `[asr]`, `[tts]`, `[turn]`)**:
   - Point `[providers.deepseek]` / `[llm]` at your LLM endpoint and key env var.
   - Choose either local GPU services (`qwen_realtime` ASR + `qwen3_tts` TTS + `voxturn`) or cloud speech providers (Alibaba Cloud Bailian or OpenAI-compatible endpoints). See the [voice models guide](../../docs/voice-models.md).
   - Run this check before starting if you use external ASR. Skip it for OpenAI Live with `use_external_asr = false`.

     ```bash
     .venv/bin/python -m interax_voice --config interax.toml --check-asr
     ```

2. **Server and A2A agent (`[server]`, `[a2a.agents.interax]`)**:

   ```toml
   [server]
   host = "0.0.0.0"
   port = 8081

   [a2a.agents.interax]
   url = "http://127.0.0.1:8766"
   # token_env = "INTERAX_TOKEN"
   ```

   If backend authentication is enabled, export `INTERAX_TOKEN` to both A2A and Voice and uncomment `token_env` above. The Agent Card is public, so readiness can pass even when delegation would return HTTP 401.

3. **Lecture options (`[lecture]`)**:

   ```toml
   [lecture]
   narration = true
   duck = true
   rejoin = "held"
   reader = ""
   material_chars = 12000
   clips = "examples/live-lecture/skills/live-lecture/clips"
   # Only cs1501 clips are bundled. Supply your own clips for a custom course like discrete-math.
   courses = [
     { id = "cs1501", title = "C++ Programming" },
     { id = "discrete-math", title = "Discrete Mathematics" },
   ]
   ```

   - `narration`: enables synchronized step-by-step narration and lecture tools (`lecture_control`, `lecture_answer`, `lecture_board`, `lecture_delete_pages`).
   - `duck`: lowers playback volume when the learner starts speaking while turn detection decides whether to interrupt.
   - With `rejoin = "held"`, the learner asks to continue after a reconnect. With `rejoin = "playing"`, an uninterrupted lesson resumes automatically. Both settings preserve explicit pauses, unanswered quizzes and pending requests for permission to continue.
   - `reader`: optional Unix socket path for extracting text from uploaded PDF handouts (UTF-8 `.txt` and `.md` up to 15 MB work without a reader).
   - `courses` / `clips`: optional pre-made step animation catalogue (see [Course material](#course-material)).

4. **Background preparation (`[intent]`)**:

   Voice Intent defaults to `enabled = false`. Enable it to prepare follow-up boards or upcoming lessons in parallel using the bundled guides ([preparation guide](guidance/lecture-preparation.md) and [handoff guide](guidance/lecture-handoff.md)):

   ```toml
   [intent]
   enabled = true

   [intent.agent_guidance.interax]
   preparation = ["examples/live-lecture/guidance/lecture-preparation.md"]
   handoff = ["examples/live-lecture/guidance/lecture-handoff.md"]
   ```

   For a lesson requested now, the tutor asks once for any missing age, grade, or prior knowledge. While waiting, Intent can prepare one private example page. A partial answer is enough to start the full lesson, even when Intent is disabled.

   The tutor starts speaking when the first page and its matching script are ready. Later pages can still be in progress. If the tutor cannot confirm a submission, it tells the learner and avoids sending a duplicate request. A private example cannot play on its own.

   The intent model reads `DEEPSEEK_API_KEY` by default (configurable via `[intent].api_key_env`, `base_url`, and `model`).

## Step 3: Deploy and start

1. If using local GPU model services, start them in separate terminals or `tmux` panes:

   ```bash
   ./scripts/start-asr.sh 0
   ./scripts/start-tts.sh 1
   ./scripts/start-voxturn.sh 2
   ```

2. Start Live Lecture:

   ```bash
   ./examples/live-lecture/scripts/start.sh
   ```

   The launcher checks that target ports are free, waits until all four services pass their readiness checks, and prints the ready URLs. Press `Ctrl-C` to stop all four processes cleanly.

### Deployment environment overrides

Override hosts, ports, config paths, or auth tokens without editing `start.sh`:

| Variable | Default | Purpose |
|---|---|---|
| `INTERAX_CONFIG` | `<repo>/interax.toml` | Backend TOML config path |
| `INTERAX_VOICE_CONFIG` | `$INTERAX_CONFIG` | Optional separate Voice TOML config path |
| `INTERAX_HOST` | `127.0.0.1` | Bind host for Work and A2A backends |
| `INTERAX_PORT` | `8765` | Work backend port |
| `INTERAX_A2A_PUBLIC_URL` | *(derived from config)* | Public A2A URL advertised in the Agent Card |
| `INTERAX_VOICE_HOST` | *(from `[server].host`)* | Bind host for the Voice server |
| `INTERAX_VOICE_PORT` | *(from `[server].port`, default `8081`)* | Port for the Voice server & UI |
| `INTERAX_DEMO_HOST` | `127.0.0.1` | Bind host for the browser Demo |
| `INTERAX_DEMO_PORT` | `8080` | Port for the browser Demo |
| `INTERAX_WORKSPACES` | `examples/live-lecture/workspaces` | Directory for agent task workspaces |
| `INTERAX_TOKEN` | *(unset)* | Backend bearer token. Also set `[a2a.agents.interax].token_env` in Voice. |
| `INTERAX_PYTHON` | `.venv/bin/python` | Python executable used by the launcher |

The launcher supports only `127.0.0.1` and `0.0.0.0` for `INTERAX_VOICE_HOST` (or `[server].host`) and `INTERAX_DEMO_HOST`. Readiness probes and the Demo upload proxy use `127.0.0.1`.

To bind the A2A backend on a custom port, set `[a2a.agents.interax].url` in `interax.toml` (for example `http://127.0.0.1:28766`); `start.sh` reads that port automatically. For browser microphone access over non-localhost addresses, expose the Voice server behind HTTPS or a trusted origin.

## Classroom capabilities

A lesson can use one of five themes or a custom palette and typography. Try “Teach linear regression with a dark studio theme and a timeline of the main steps.” The planner can mix host-rendered layouts with interactive canvas pages. [See lesson themes and layouts](skills/live-lecture/README.md#page-types-and-layout-fields).

- **Synchronized board and voice**: slides, formulas, step diagrams (`plot`, `flow`, `forces`, `circuit`, `lens`, `light`, `code`, `scene`, `quiz`), and spoken narration progress step by step. See the [Live Lecture Skill guide](skills/live-lecture/README.md) and [voice browser guide](src/interax_live_lecture/web/README.md).
- **Natural interruptions and navigation**: interrupt at any time to ask questions, pause/resume, repeat a page, jump by page number or title words, or delete slides (“Delete slides 3 and 5” / “Delete this slide”; at least one slide always remains).
- **Multi-deck switching**: when multiple decks or prepared interludes are on the board, switch between them by voice (“go back to the original lesson”, “switch to deck 2”) or click the deck tabs / **Teach this page** in the browser.
- **Background preparation and pause offers**: when `[intent].enabled = true`, the assistant can prepare opening examples, explicitly scheduled lessons, or short board supplements in the background, hand them off quickly via `get_task`, and gently offer ready supplements during quiet pauses. The top-right status strip stays collapsed by default and shows human-readable progress when expanded.
- **Handout upload**: upload UTF-8 `.txt`, `.md` (up to 15 MB), or PDF (when `[lecture].reader` is set) directly from the Voice UI or Demo workbench.

## Course material

A lecture can draw on ready-made step animations stored under `skills/live-lecture/clips/`. Each clip has an HTML file, an entry in `index.json` (id, `course`, title, description, aliases, and per-step captions/narration), and an optional `.jpg` thumbnail. The repository ships 63 C++ clips in Chinese and English; clips for other courses stay on the deployment host as generated artifacts.

- Configure `[lecture].clips` and `[lecture].courses` in `interax.toml` to enable the left-edge course rail.
- In Chinese sessions, the planner can reuse matching clips from selected courses or adapt up to two pages per lecture. English clips are available for browsing and preview. The planner generates new pages for English lessons.

## Verify

Follow the [browser setup instructions](../../tests/README.md#run) to enable Chromium layout checks and browser tests. Without an available isolated browser, the runtime still performs static validation but cannot check the rendered geometry.

Run CPU-safe verification from the repository root:

```bash
.venv/bin/python -m pytest examples/live-lecture/tests -m 'not integration and not voice_live'
node --test examples/live-lecture/tests/demo_lecture.test.mjs
(cd examples/live-lecture/src/interax_live_lecture/web && npm run typecheck && npm test && npm run build)
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
.venv/bin/python -m ruff check examples/live-lecture/
.venv/bin/python -m pyright --project config/pyright-voice.json --pythonpath .venv/bin/python
```

## Related documentation

- [Live Lecture Skill](skills/live-lecture/README.md): slide layouts, LaTeX formula rendering, planner records, and worker smoke checks.
- [Live Lecture voice browser](src/interax_live_lecture/web/README.md): browser UI controls, RTVI events, and handout upload formats.
- [Live Lecture demo](demo/README.md): shared workbench integration.
- [Voice models](../../docs/voice-models.md) and [runtime guide](../../docs/runtime.md): speech model endpoints and framework operations.

Note on package imports: the `interax-openai` distribution exposes `interax_work` (for example `from interax_work import Agent` and `python -m interax_work.harness`), while upstream `openai-agents` retains the `agents` namespace. Live Lecture is delivered as a full-repository source example and shares the root configuration and environment.

The selected conversation language applies to the tutor, playback instructions and Voice Intent. English sessions automatically load the [English preparation guide](guidance/lecture-preparation.en.md) and [English handoff guide](guidance/lecture-handoff.en.md) for the bundled paths above. Uploaded materials and page sources retain their original text.
