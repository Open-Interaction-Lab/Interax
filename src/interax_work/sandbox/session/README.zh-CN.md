# Sandbox 会话与生命周期

[English](README.md) | 中文

本目录将清单和能力落实到实际后端，管理连接、挂载、快照与归档。

- `base_sandbox_session.py`、`sandbox_session.py`、`sandbox_client.py`：会话基础与客户端。
- `manager.py`、`sandbox_session_state.py`、`events.py`：会话管理、状态与事件。
- `manifest_application.py`、`manifest_ops.py`：应用清单与条目操作。
- `mount_lifecycle.py`、`snapshot_lifecycle.py`：挂载和快照生命周期。
- `archive_ops.py`、`archive_extraction.py`、`tar_workspace.py`：归档传输与展开。
- `workspace_payloads.py`、`bounded_read.py`：工作区载荷与有界读取。
- `pty_types.py`、`pty_output.py`、`sinks.py`：终端类型、输出与消费端。
- `runtime_helpers.py`、`dependencies.py`、`utils.py`、`__init__.py`：运行辅助与包入口。

Interax Work HTTP Session 的队列与持久历史在 interax_work/harness 中实现。
