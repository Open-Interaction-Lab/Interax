# Framework source

English | [中文](README.zh-CN.md)

Interax uses a `src` layout. Python packages are `interax_work`, `a2a_adapters`, `interax_voice`, `voice_intent`, `voice_mem`, and the bundled `voicemem` dependency.

- `interax_work/` provides persistent agents, planning and concurrent execution, STATUS, Renderboard, configuration, Skill loading, and the HTTP Harness.
- `a2a_adapters/` provides optional A2A protocol access to the backend.
- `interax_voice/` provides the realtime voice pipeline, browser transport, search, and A2A delegation. Install the `voice` extra.
- `voice_intent/` prepares potential tasks in the background during a conversation.
- `voice_mem/` provides long-term recall and fact extraction. Install the `voice-mem` extra. The bundled dependency and local patches are documented in `voice_mem/vendor/VENDOR.md`.
- `omni_serving/` runs ASR, TTS, and VoxTurn model services in the separate `.venv-omni` environment.
- `interax_sdk/` contains the browser SDK distributed with the backend.

Live Lecture application source, browser, Skill, and launchers are under `examples/live-lecture/`.
