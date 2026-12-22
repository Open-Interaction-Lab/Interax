# Sandbox 后端实现

[English](README.md) | 中文

- `docker.py`：Docker 隔离后端。
- `docker_removal.py`、`_docker_removal_worker.py`：容器删除与后台清理。
- `unix_local.py`：Unix 本地执行后端。
- `_unix_local_files.py`、`_unix_local_file_ops.py`：本地文件读写辅助。
- `__init__.py`：后端导出。

选择后端时由宿主配置进程权限、挂载、依赖与清理策略。
Unix 本地后端采用宿主实际的操作系统权限。
