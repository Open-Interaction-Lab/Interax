# 协议测试支持

[English](README.md) | 中文

本目录保留迁移运行时的可控模型和隔离环境测试适配。
正式项目测试位于 [tests/](../../../tests/README.zh-CN.md)。

- `model.py`：ScriptedModel、预期模型回合、消息/工具调用构造与消费检查。
- `sandbox.py`：Sandbox 测试适配和辅助对象。
- `__init__.py`：公开测试支持入口。

协议测试通过受控回合精确验证调度与生命周期。Demo 行为验收使用真实 DeepSeek。
