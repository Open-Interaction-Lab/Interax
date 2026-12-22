# Coding Agent Guide

English | [中文](coding-agents.zh-CN.md)

This guide is the fast path for a coding agent entering the repository. It identifies authoritative source areas, extension boundaries, and required validation. The concise mandatory repository rules are in root [`AGENTS.md`](../AGENTS.md) and [`CLAUDE.md`](../CLAUDE.md). It does not replace the detailed [architecture](architecture.md) or [extension guide](extensions.md).

## Establish repository context

1. Read the root `README.md`, `pyproject.toml`, and the relevant subsystem README.
2. Read `interax.example.toml` for shared configuration and `.gitignore` for generated or secret files.
3. Locate implementation and tests together before editing. `tests/voice/` covers the framework frontend; `examples/live-lecture/tests/` covers its application.
4. Check `git status --short` before changes and preserve unrelated user edits.

The root `AGENTS.md` is not the architecture specification. Use the current source code and `docs/` as the project contract when instructions conflict with repository history.

## Choose the owning layer

| Change | Source of truth | Tests |
|---|---|---|
| Agent execution or tools | `src/interax_work/` | matching `tests/` modules |
| A2A task handling or projection | `src/a2a_adapters/` | `tests/test_a2a_adapter.py` and related adapter tests |
| Voice provider or pipeline | `src/interax_voice/` | `tests/voice/` |
| Browser SDK | `src/interax_sdk/` | `src/interax_sdk` Node tests and Demo tests |
| Local model server | `src/omni_serving/` | `tests/omni_serving/`; GPU hardware tests require a GPU host |
| Voice memory | `src/voice_mem/` | `tests/voice_mem/` |
| Application behavior | `examples/<name>/` | that example's tests |
| User-facing config or startup | `interax.example.toml`, `scripts/`, example scripts | config, shell, launcher, and runtime tests |

Do not add application-specific concepts to generic pipeline code. Do not broaden a Skill catalog to fix an application deployment. Prefer an explicit extension callback or package boundary already present in the architecture.

## Preserve runtime contracts

- Treat each browser connection as an isolated session. Make shared state explicit and synchronized.
- Keep API keys on the server. Read secrets from named environment variables and do not log values.
- Keep the shared TOML namespaced by top-level section. Update each parser's section filter and strict model when adding a section.
- Keep A2A artifacts deterministic, revision-aware, and stable by ID.
- Propagate provider and tool errors. Do not convert a failed operation into an empty success.
- Pin revisions for local GPU model services. VoiceMem fetches E5, SenseVoice and 3D-Speaker by repository name without a pinned revision. `uv.lock` pins Python packages only. Cache checkpoints under `.checkpoints/` and report download progress.
- Preserve application Skill isolation and verify the actual Agent Card, not only CLI arguments.
- Keep root skills separate from `examples/<application>/skills/`.

## Run focused checks

For Python edits, follow the code quality rules in `AGENTS.md` and run Ruff. Use `code-review-style-guide` if installed locally.

Use the repository environment if present. A typical focused sequence is:

```bash
.venv/bin/pytest -q tests/test_a2a_adapter.py
.venv/bin/ruff check src/a2a_adapters tests/test_a2a_adapter.py
.venv/bin/pyright
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
```

Use [Lychee](https://github.com/lycheeverse/lychee) to check relative Markdown links and anchors offline.

```bash
git ls-files -z '*.md' | xargs -0 lychee --offline --include-fragments
```

Choose tests for the edited subsystem. Run the full CPU-safe suite for cross-cutting changes. Do not run GPU integration suites on CPU-only hardware; retain the skip or hardware requirement in the report. For browser changes run the relevant Node tests, type check, and production build.

## Update documentation and finish

Update the English and Chinese documentation pair when a public interface, configuration key, launch path, or extension procedure changes. Check relative links and anchors. Run the Chinese writing checker on changed Chinese Markdown if installed. Otherwise, compare the translation with the English version manually. Review the diff for secret values, generated files, stale references, and unrelated modifications. Report commands that were not runnable and why.
