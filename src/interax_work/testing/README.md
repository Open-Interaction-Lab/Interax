# Runtime testing support

English | [中文](README.zh-CN.md)

Controlled model turns and sandbox fixtures support deterministic protocol tests. Project tests live under the root `tests/` directory.

- `model.py` provides `ScriptedModel`, expected turns, message and tool-call builders, and consumption assertions.
- `sandbox.py` provides sandbox test adapters.
- `__init__.py` exports the testing API.

Controlled models verify scheduling and lifecycle contracts. Live application acceptance tests require a configured model provider.
