# 模型适配层

[English](README.md) | 中文

实现模型 Provider、Responses 与 Chat Completions 请求、流解析和重试处理。

- `interface.py`：模型协议。
- `openai_provider.py`、`multi_provider.py`、`default_models.py`：Provider 选择与默认模型。
- `openai_responses.py`、`openai_chatcompletions.py`、`chatcmpl_*.py`：API 请求及转换。
- `_*.py`：内部客户端、运行状态、追踪、重试与兼容组件。
