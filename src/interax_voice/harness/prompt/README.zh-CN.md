# 语音提示词

[English](README.md) | 中文

`total_prompt.py` 负责组装系统提示词。`pipeline.py` 根据已注册的搜索工具选择搜索指令，并附加 `VoiceApplication.prompt`。设置 `VoiceApplication.character_prompt` 可替换模型提供方的默认人设，GPT-Live 也支持。

建连时，管线按会话语言选择提示词。英文会话优先使用应用提供的 `VoiceApplication.prompt_en` 和 `character_prompt_en`，未提供时保留应用原有指令。直接调用 `build_system_prompt()` 默认使用中文。

## 文件与组装顺序

| 顺序 | 文件 | 常量与职责 |
| --- | --- | --- |
| 1 | `../character_task/character_task_harness.py` | `CHARACTER_TASK_PROMPT`：人设 |
| 2 | `original_prompt.py` | `BASE_PROMPT`：委托与事实播报 |
| 3 | `../actions/` | 理解、执行、结束与重开提示常量 |
| 4 | `total_prompt.py` | `TAG_PROMPT`：标签格式；`ACTION_TAGS`：标签清单 |
| 5 | `backend.py` | `A2A_PROMPT`：后台工具与身份引用 |
| 6 | `ui.py` | `HTML_UI_PROMPT`：默认网页布局与 Job 卡片说明 |
| 7 | `tools.py` | `JOBS_PROMPT` 与可选的 `SEARCH_PROMPT` |
| 8 | `output_order.py` | `OUTPUT_ORDER_PROMPT`：输出顺序，置于末尾 |

`backend.py` 同时提供 `PROCESS_PROMPT`，由 Processor 在调度待办时作为 developer 消息注入。动态 Agent 能力、产物和通知由后台接入模块提供；工具参数与描述由对应的工具 schema 提供。

修改步骤见[二次开发指南](../../../../docs/extensions.zh-CN.md)，动作和工具事件见[运行数据流](../../../../docs/data-flow.zh-CN.md)。

## 中英文对话

普通对话、音频双工和 GPT-Live 在建连时通过系统指令接收会话语言。
本次会话的回复、澄清、报错和进度汇报都使用该语言。
例如，在中文会话中要求制作英文 PPT 时，仅该份 PPT 使用英文。
编辑已有成果时保留原语言，除非用户要求翻译。
