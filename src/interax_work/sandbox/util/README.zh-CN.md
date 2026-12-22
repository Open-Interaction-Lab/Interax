# Sandbox 辅助实现

[English](README.md) | 中文

- `blocking_io.py`、`iterator_io.py`：阻塞 I/O 和迭代流适配。
- `tar_utils.py`、`checksums.py`：归档和校验。
- `retry.py`：重试支持。
- `parse_utils.py`、`deep_merge.py`：解析与配置合并。
- `token_truncation.py`：按 token 预算裁剪上下文。
- `github.py`：GitHub 相关辅助。
- `__init__.py`：包入口。

供 Sandbox 内部调用，具体宿主能力的权限与生命周期由上层实现负责。
