# Sandbox 记忆管理

[English](README.md) | 中文

- `interface.py`、`manager.py`：记忆接口与流程管理。
- `storage.py`：记忆文件存储和选择。
- `rollouts.py`：运行记录整理。
- `phase_one.py`、`phase_two.py`：分阶段提取与整合。
- `prompts.py`：加载、组合提示模板。
- [prompts/](prompts/README.zh-CN.md)：记忆提取、整合和读取的 Markdown 资源。
- `__init__.py`：包入口。

这些模块管理 Sandbox 记忆，持久 Session 的 STATUS 和版本由 Interax Work 状态层维护。
