# Sandbox capabilities

English | [中文](README.zh-CN.md)

Capability objects expose host-authorized operations to SandboxAgent.

- `capability.py` and `capabilities.py` define individual and combined capabilities.
- `filesystem.py` and `shell.py` provide filesystem and command execution.
- `skills.py` supplies Skill resources.
- `memory.py` and `compaction.py` provide memory and context compaction.
- `tools/` adapts these capabilities into model tools.

The host selects capabilities. Each implementation validates tool inputs and execution permissions.
