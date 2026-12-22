# 对话 Harness

[English](README.md) | 中文

Interax Voice 的对话提示词与动作标签。

- [prompt/](prompt/README.zh-CN.md)：`total_prompt.py` 的 `build_system_prompt()` 统一组装完整系统提示词；后台待办处理指令也在此目录维护。
- [actions/](actions/README.zh-CN.md)：理解、执行、完成三个动作阶段的提示词。
- [character_task/](character_task/README.zh-CN.md)：温暖、高效的人设提示词 `CHARACTER_TASK_PROMPT`。
- `action_tags.py`：在 TTS 之前流式提取回复开头的动作标签并发出展示事件。

## 标签处理

`ActionTagProcessor` 在 TTS 前缓冲流式文本，以 `ACTION_TAGS` 识别标签，以 `CONTROL_PREFIXES` 识别泄漏的工具调用标记。缺少标签时使用 `<answer>` 展示兜底；控制标记及后续 JSON 被截掉，下一条回复重新开始。

标签通过 `action_tag` 消息交给 UI，不进入 TTS、模型上下文或对话记录。正文作为 `LLMTextFrame` 继续下传，由 RTVI `onBotOutput` 更新 UI。`INITIALIZATION_TAGS` 允许同一回复中分别识别多个工作的初始化标签，其他标签只接受开头的一次。

新增提示词和工具的步骤见[二次开发指南](../../../docs/extensions.zh-CN.md)。运行 `python -m pytest tests/voice/test_action_tags.py` 检查逐字符解析、标签过滤和初始化标签组合。
