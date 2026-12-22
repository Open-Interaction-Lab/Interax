# 理解阶段提示词

[English](README.md) | 中文

`understanding_action.py` 导出 `startup` 和 `multi_turn_confirmation`，由 `harness/prompt/total_prompt.py` 引入。独立[澄清评测](../../../eval/README.zh-CN.md)复用其中的 ask、defer、proceed、answer 决策指引。

动作语义与工具配合见[运行数据流](../../../../../docs/data-flow.zh-CN.md)。
