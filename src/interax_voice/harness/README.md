# Voice conversation Harness

English | [中文](README.zh-CN.md)

This package assembles conversation instructions and parses action tags.

- `prompt/total_prompt.py` builds the system prompt and backend-work instructions.
- `actions/` defines understanding, execution, completion, and restart prompts.
- `character_task/` defines `CHARACTER_TASK_PROMPT`.
- `action_tags.py` extracts streaming action tags before TTS and emits UI events.

`ActionTagProcessor` uses `ACTION_TAGS` and configurable control prefixes. Missing tags receive the `<answer>` display fallback. Leaked tool markers and their JSON are removed. Tag parsing starts again for the next response.

The UI receives `action_tag` messages. Tags are excluded from TTS, model context, and conversation records. Body text continues as `LLMTextFrame` and reaches the UI through RTVI output events. Initialization tags can represent several jobs in one response, while other tags are accepted only at its beginning.

Run `python -m pytest tests/voice/test_action_tags.py` to verify streaming parsing and filtering.
