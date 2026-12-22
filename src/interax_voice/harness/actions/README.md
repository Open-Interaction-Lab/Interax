# Voice action prompts

English | [中文](README.zh-CN.md)

- `understanding/` defines startup and multi-turn confirmation.
- `execution/` defines requirement updates, revisions, progress, and resource prompts.
- `completion/` defines completion and restart prompts.

`../prompt/total_prompt.py` assembles the exported constants. `ACTION_TAGS` defines the supported action tags. See the Voice Jobs reference for their semantics and tool interaction.
