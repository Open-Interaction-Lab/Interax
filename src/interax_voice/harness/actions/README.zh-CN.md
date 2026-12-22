# 动作提示词

[English](README.md) | 中文

- [understanding/](understanding/README.zh-CN.md)：`startup`、`multi_turn_confirmation`。
- [execution/](execution/README.zh-CN.md)：追加要求、修改回退、进度和资源相关常量。
- [completion/](completion/README.zh-CN.md)：`complete_job`、`restart_job`。

`../prompt/total_prompt.py` 导入这些常量并组装系统提示词。标签清单由 `ACTION_TAGS` 维护；动作语义与工具配合见[运行数据流](../../../../docs/data-flow.zh-CN.md)。
