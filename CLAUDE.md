# Instructions for Claude Code

Follow the repository-wide instructions in [`AGENTS.md`](AGENTS.md). This file adds no separate architecture or style rules.

For setup and launch, follow [interax-deploy](.agents/skills/interax-deploy/SKILL.md). For a new application or runtime Skill, follow [interax-build-app](.agents/skills/interax-build-app/SKILL.md).

Before changing code:

1. Read the relevant area in `docs/` and inspect the implementation plus its tests.
2. Keep framework code in `src/`, generic tests in `tests/`, and application behavior in `examples/`.
3. For Python edits, follow the code quality rules in `AGENTS.md` and run Ruff. Use `code-review-style-guide` if installed locally.

During implementation, preserve the shared `interax.toml` contract, application Skill isolation, stable A2A semantics, and server-side secret handling. Add focused regression tests for behavior changes. Do not check in generated bundles, `dist/`, caches, model checkpoints, user data, or credentials.

Before handing off, run the relevant tests, lint/type checks, and script syntax checks. Update paired English/Chinese docs when public behavior changes. Check relative links and anchors using the [coding agent guide](docs/coding-agents.md#run-focused-checks). Use the Chinese writing checker if available. Otherwise, review the translation manually. Report commands that could not run and the environmental reason.
