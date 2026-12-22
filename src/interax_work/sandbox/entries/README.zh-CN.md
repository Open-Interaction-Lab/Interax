# Sandbox 资源项

[English](README.md) | 中文

本目录定义放入 Sandbox 清单的资源条目。

- `base.py`：资源项基础契约。
- `artifacts.py`：产物资源项与声明。
- [mounts/](mounts/README.zh-CN.md)：文件系统挂载条目、模式与远程存储适配。
- `__init__.py`：资源项导出。

Agent 清单在运行准备阶段解析这些条目，再由会话层执行实体化与挂载。
