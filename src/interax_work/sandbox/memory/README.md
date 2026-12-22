# Sandbox memory

English | [中文](README.zh-CN.md)

- `interface.py` and `manager.py` define memory operations and orchestration.
- `storage.py` stores and selects memory files.
- `rollouts.py` prepares execution histories.
- `phase_one.py` and `phase_two.py` extract and consolidate memories.
- `prompts.py` loads prompt templates from `prompts/`.
- `__init__.py` exports the package API.

Persistent Work session STATUS and revisions are managed by the Work state layer.
