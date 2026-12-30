<h1 align="center">Interax</h1>

<p align="center">
  Build real-time apps where users can speak to an agent and watch it create interactive HTML, boards and files.
</p>

<p align="center">
  <a href="https://interax.sii.edu.cn/welcome"><img src="https://img.shields.io/badge/Live_Demo-1685F8?style=for-the-badge&amp;logo=webrtc&amp;logoColor=white" alt="Live Demo"></a>&nbsp;
  <a href="https://open-interaction-lab.github.io/blog/interax/"><img src="https://img.shields.io/badge/Blog-F28C28?style=for-the-badge&amp;logo=rss&amp;logoColor=white" alt="Blog"></a>&nbsp;
  <a href="docs/README.md"><img src="https://img.shields.io/badge/Documentation-159A80?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="Documentation"></a>&nbsp;
  <a href="docs/pull-requests.md"><img src="https://img.shields.io/badge/PR_Guide-24292F?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="PR Guide"></a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Language-English-1685F8?style=flat" alt="English (current)">&nbsp;
  <a href="README.zh-CN.md"><img src="https://img.shields.io/badge/Language-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-6E7781?style=flat" alt="简体中文"></a>
</p>

**Voice** handles conversation and interruptions. **Work** executes tasks over A2A and streams progress and results. The **Browser SDK** connects your own UI to Work. [Live Lecture](examples/live-lecture/) shows how these pieces fit together.

## Agent-Native quick start

Open this repository in your coding agent and paste one prompt.

**Deploy Interax or Live Lecture**

```text
Read .agents/skills/interax-deploy/SKILL.md. Inspect my environment, help me choose the Demo or Live Lecture, models and privacy settings, then configure, install, check and start it. Give me the URLs.
```

**Build a real-time app on Interax**

```text
Read .agents/skills/interax-build-app/SKILL.md. Ask me about the first user interaction and what the agent should deliver. Build and test that path using the smallest suitable Interax extension.
```

## Manual quick start

For the CPU Demo, check [system requirements](docs/runtime.md#install-the-framework), install Node.js 22.18+ with npm and a supported uv version (0.11.7 through 0.14.x), and export `DEEPSEEK_API_KEY` and `DASHSCOPE_API_KEY` in the server environment. From the repository root, configure, install and start Voice in three steps.

```bash
python3 scripts/configure.py --preset cloud-bailian
./scripts/install-cpu.sh
./scripts/start-interax.sh
```

Open Voice at `http://127.0.0.1:8081`. For the Work Demo, run `./scripts/start-demo.sh` in another terminal and open `http://127.0.0.1:8080`.

The generated config binds Voice to localhost and enables recording (31 days) and memory. Add `--no-recording` or `--no-memory` to step one to opt out. See [all presets and GPU setup](docs/runtime.md#generate-interaxtoml) for `openai-live` and `local-gpu`, and [speech models](docs/voice-models.md#configure-bailian-streaming-asr-and-tts) for Bailian latency and timeouts.

For [Live Lecture](docs/runtime.md#run-live-lecture), add `--live-lecture` and follow the app installation steps. Stop the framework launchers before switching. Both use ports 8765, 8766, 8080 and 8081.

For a smaller installation, use `./scripts/install.sh --profile backend` for [Work and A2A](src/a2a_adapters/README.md#quick-start) without Node.js, or `./scripts/install.sh --profile voice-api` for [cloud speech without VoiceMem](docs/runtime.md#lightweight-installation). The default `full` profile also prepares [local GPU services](docs/runtime.md#run-local-gpu-models) when it finds `nvidia-smi`.

## Components and supported models

- **Interax Work** (`src/interax_work/`, `src/a2a_adapters/`): plans and executes delegated tasks over A2A, streaming progress, files, and interactive HTML.
- **Interax Voice** (`src/interax_voice/`): browser-based speech interface connecting interchangeable ASR, TTS, LLM, memory, and turn-detection services.
- **Browser SDK** (`src/interax_sdk/`): connects custom web clients to the Work HTTP API.
- **Skills and examples** (`skills/`, `examples/`, `demo/`): the framework-level interactive `live-slides` Skill, the generic Work Demo, and the standalone [Live Lecture](examples/live-lecture/README.md) application.

| Layer | Supported models and services |
| --- | --- |
| Conversation LLM | DeepSeek (`deepseek-flash`), OpenAI Live (`gpt-live-1.1`, `gpt-live-1`) |
| Cloud speech | Alibaba Cloud Bailian (`paraformer-realtime-v2`, `cosyvoice-v3-flash`, Qwen Realtime), OpenAI-compatible speech APIs |
| Local GPU speech | Qwen3-ASR (`qwen_realtime`), [Qwen3-TTS CustomVoice](src/omni_serving/README.md#tts-customvoice) (`Vivian`), VoxTurn turn detection (`src/omni_serving/`) |

See the [architecture and development guides](docs/README.md), [Voice model guide](docs/voice-models.md), and [configuration template](interax.example.toml) for full options.

## Repository layout

| Path | Purpose |
| --- | --- |
| `src/` | Framework runtime, voice frontend, model-serving adapters, and browser SDK |
| `skills/` | The framework-level interactive `live-slides` Skill |
| `examples/` | Standalone applications extending the framework (`live-lecture`) |
| `demo/` | Generic browser demo for Interax Work |
| `scripts/` | Config preset generator, installers, model-service and startup launchers |
| `tests/` | Framework installation, API, contract, and runtime tests |
| `licenses/` | Framework license guidance and third-party notices |
| `docs/` | Architecture, data flow, extension guides, model reference, and PR workflow |

## Tests

After a [locked installation](#reproducible-installation-and-package-imports), [prepare the browser tests](tests/README.md#run) and run the offline checks from the repository root.

```bash
.venv/bin/python -m pytest -m 'not integration and not voice_live'
node --test tests/sdk.test.mjs examples/live-lecture/tests/demo_lecture.test.mjs
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
```

## Reproducible installation and package imports

Use Python 3.12 with the committed lockfile. A minimal `uv sync --locked --extra dev` can remove optional dependencies and the example package.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv self update 0.14.0
uv sync --locked --python 3.12 --extra dev --extra voice --extra a2a --extra lecture --extra voice-mem --extra voice-mem-audio
uv lock --check
```

Import `from interax_work import Agent` or run `python -m interax_work.harness`. The `interax-openai` distribution bundles the SDK, built-in Skills and upstream notices under `interax_work`. Upstream `openai-agents` keeps `agents`. Install Live Lecture from the full repository.

## License

[MIT](LICENSE) covers the framework and documentation. [Third-party terms](licenses/README.md) apply to bundled code, models and media.

## Citation

If you use Interax in your work or find it helpful, please consider citing the project.

```bibtex
@misc{interax,
    title = {Interax: An open-source agent harness for real-time interaction},
    url = {https://github.com/Open-Interaction-Lab/Interax},
    author = {Zixuan Jiang and Wenming Tu and Ruiyang Xu and Haohui Xie and
              Tianrui Wang and Zhifei Xie and Zhaoyang Ye and Lanxue Zhang and
              Bokai Xu and Tianyu Xie and Shaolei Zhang and
              Zilong Zheng and Ziyang Ma and Xie Chen},
    year = {2026}
}
```
