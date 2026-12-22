# Runtime utilities

English | [中文](README.zh-CN.md)

Internal support for agents, Runner, and tool protocols is implemented here.

- `_types.py`, `_transforms.py`, and `_json.py` handle types, conversions, and JSON.
- `_approvals.py` supports tool approval state.
- `_asyncio_tasks.py` and `_coro.py` manage asynchronous tasks and coroutines.
- `_tool_errors.py` and `_error_tracing.py` handle tool errors and tracing.
- `_custom_data.py` and `_pretty_print.py` handle custom data and display.
- `__init__.py` exports package entry points.

Application extensions can use the public Agent, tool, and Workflow interfaces.
