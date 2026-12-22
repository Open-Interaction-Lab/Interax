# Framework Skills

English | [中文](README.zh-CN.md)

This directory contains the reusable Skills shipped with Interax. Application-specific Skills belong under `examples/<application>/skills/` and are not exposed by the framework's default backend.

| Skill | Purpose |
| --- | --- |
| [`live-slides`](live-slides/README.md) | Build and revise slide decks and presentation pages. |
| [`animation`](animation/README.md) | Create browser-based animated explanations. |
| [`mini-game`](mini-game/README.md) | Build small interactive browser games. |

Live Lecture is an independent application at [`examples/live-lecture/`](../examples/live-lecture/README.md); its backend loads only that application's Skill.

## Skill Structure

Each framework Skill provides `SKILL.md`, machine-readable contracts, visual templates, and any required materials. See the [extension guide](../docs/extensions.md) before adding or changing a Skill.
