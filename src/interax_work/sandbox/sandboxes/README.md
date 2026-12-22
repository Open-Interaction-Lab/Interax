# Sandbox backends

English | [中文](README.zh-CN.md)

- `docker.py` implements Docker isolation.
- `docker_removal.py` and `_docker_removal_worker.py` remove containers and perform background cleanup.
- `unix_local.py` implements Unix-local execution.
- `_unix_local_files.py` and `_unix_local_file_ops.py` implement local file operations.
- `__init__.py` exports backends.

The host configures process permissions, mounts, dependencies, and cleanup. Unix-local execution uses the host's operating-system permissions.
