# Sandbox 挂载条目

[English](README.md) | 中文

- `base.py`：挂载配置的基础对象和接口。
- `patterns.py`：路径模式与挂载范围处理。
- `_redaction.py`：挂载数据中的敏感字段处理。
- [providers/](providers/README.zh-CN.md)：具体远程存储 Provider 适配。
- `__init__.py`：挂载入口导出。

挂载授权和资源生命周期分别由 Sandbox 策略与会话层管理。
