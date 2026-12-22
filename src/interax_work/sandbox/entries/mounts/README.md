# Sandbox mount entries

English | [中文](README.zh-CN.md)

- `base.py` defines mount configuration and interfaces.
- `patterns.py` handles path patterns and mount scope.
- `_redaction.py` handles sensitive mount fields.
- `providers/` contains remote storage adapters.
- `__init__.py` exports mount entry points.

Sandbox policy authorizes mounts, and the session layer manages their lifecycle.
