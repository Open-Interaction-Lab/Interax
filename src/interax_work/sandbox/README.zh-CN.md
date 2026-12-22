# Sandbox 运行时

[English](README.md) | 中文

这里保留迁移 Agent 的隔离执行基础，供 SandboxAgent 和宿主集成使用。
Interax Work Session 的文件权限和工作区管理位于上层 workspace.py / session.py。

- `sandbox_agent.py`、`runtime.py`、`runtime_agent_preparation.py`：Agent 与执行环境装配。
- `config.py`、`types.py`、`errors.py`：配置、数据类型和异常。
- `manifest.py`、`manifest_render.py`、`materialization.py`：清单、呈现和资源实体化。
- `files.py`、`workspace_paths.py`、`apply_patch.py`：文件、路径与补丁。
- `snapshot.py`、`snapshot_defaults.py`、`runtime_session_manager.py`：快照与运行会话。
- `remote_mount_policy.py`、`_mount_security.py`：远程挂载策略和校验。
- [capabilities/](capabilities/README.zh-CN.md)：文件、shell、记忆等宿主能力。
- [entries/](entries/README.zh-CN.md)：资源项、挂载清单与 Provider 适配。
- [instructions/](instructions/README.zh-CN.md)：Sandbox 系统提示资源。
- [memory/](memory/README.zh-CN.md)：记忆提取、整合和持久化。
- [sandboxes/](sandboxes/README.zh-CN.md)：Docker / Unix 本地后端。
- [session/](session/README.zh-CN.md)：会话、挂载、归档和快照生命周期。
- [util/](util/README.zh-CN.md)：I/O、归档、重试等辅助实现。
- `__init__.py`、`py.typed`：公开导出与类型声明标记。

各子目录解释本层职责。修改运行时组件时保留其原有许可证与版权声明。
