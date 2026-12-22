# Voice system prompt

English | [中文](README.zh-CN.md)

`total_prompt.py` assembles the system prompt. The pipeline selects search instructions from the registered tools and appends `VoiceApplication.prompt`. Set `VoiceApplication.character_prompt` to replace the provider's default persona, including for GPT-Live.

The pipeline selects the prompt language when the session connects. English sessions use `VoiceApplication.prompt_en` and `character_prompt_en` when supplied. Applications without these overrides keep their original instructions. Direct calls to `build_system_prompt()` default to Chinese.

The assembly order is persona, base conversation rules, action prompts, tag rules, A2A tools, HTML UI, job and optional search tools, application instructions, shared language continuity rules, and the final output-order prompt.

- `../character_task/character_task_harness.py` defines `CHARACTER_TASK_PROMPT`.
- `original_prompt.py` defines `BASE_PROMPT`.
- `../actions/` defines action-stage prompts.
- `total_prompt.py` defines tag rules and assembles the prompt.
- `backend.py` defines `A2A_PROMPT` and the developer-level `PROCESS_PROMPT` used when scheduling work notices.
- `ui.py` defines `HTML_UI_PROMPT`.
- `tools.py` defines `JOBS_PROMPT` and optional `SEARCH_PROMPT`.
- `output_order.py` defines `OUTPUT_ORDER_PROMPT`, always appended last.

Agent capabilities, artifacts, notifications, and tool schemas supply dynamic context. Live Lecture instructions are maintained in the application package.

## Chinese and English conversations

Standard, audio-duplex and GPT-Live sessions receive the selected language in the system
instruction at connection time. Replies, clarifications, errors and progress reports use
that language for the whole session. A request for an English presentation in a Chinese
conversation changes only the presentation. Preserve the original language when editing
an artifact unless the user requests translation.
