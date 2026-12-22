# Licensing

English | [中文](README.zh-CN.md)

The Interax framework source and documentation are licensed under the MIT License in the repository-root `LICENSE`. That license does not replace the separate terms that apply to bundled third-party code, dependencies, models, checkpoints, or media.

## Bundled source

- `openai-agents-python.LICENSE` covers the OpenAI Agents SDK-derived runtime under `src/interax_work/`. Its notice is packaged with the runtime and must remain with redistributed copies.
- `voicemem.LICENSE` covers vendored VoiceMem source. Provenance and local modifications are recorded in `src/voice_mem/vendor/VENDOR.md`.

The repository's `pyproject.toml` identifies direct Python dependencies. Each dependency retains its own license. Source distributions and wheels must preserve the relevant notices.

## Models and media

Check each model card and downloaded checkpoint license before deployment. Model licenses can restrict commercial use even when the framework code is MIT-licensed. The VoxTurn v1 weights are CC BY-NC 4.0 and are not licensed for commercial use. Use the SmartTurn/lexicon configuration instead when commercial use is required. Converted SenseVoice and 3D-Speaker checkpoints have separate provenance; verify their original model terms before redistribution.

Do not assume that model-generated or user-provided media inherits the framework license.

## Contributions

By submitting a contribution, the contributor agrees that the contribution is distributed under the repository's MIT License, subject to retained third-party notices and any separately stated terms. Do not submit code or assets without the right to license them under these terms.
