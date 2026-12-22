# Sandbox resource entries

English | [中文](README.zh-CN.md)

This package defines resources included in a sandbox manifest.

- `base.py` defines the entry contract.
- `artifacts.py` defines artifact entries.
- `mounts/` defines filesystem mounts, patterns, and remote storage adapters.
- `__init__.py` exports entries.

Agent preparation parses entries. The session layer materializes and mounts their resources.
