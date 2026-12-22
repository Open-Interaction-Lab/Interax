# 运行时公共辅助实现

[English](README.md) | 中文

本目录服务于迁移的 Agent / Runner 和工具协议，以下划线开头的文件提供内部实现。

- `_types.py`、`_transforms.py`、`_json.py`：类型、数据转换与 JSON 处理。
- `_approvals.py`：工具审批辅助逻辑。
- `_asyncio_tasks.py`、`_coro.py`：异步任务及协程管理。
- `_tool_errors.py`、`_error_tracing.py`：工具异常与错误追踪。
- `_custom_data.py`、`_pretty_print.py`：自定义数据与展示。
- `__init__.py`：包入口。

业务扩展优先使用 Agent、工具与 Workflow 的公开接口；这些文件随上游迁移基线维护。
