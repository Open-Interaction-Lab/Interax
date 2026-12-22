# Agent runtime and Harness

English | [中文](README.zh-CN.md)

This package implements Interax Work agents, durable planning and execution, STATUS, Renderboard, capabilities, and configuration. Runtime code derived from the OpenAI Agents SDK retains its license notice in `licenses/`.

## Modules

- `agent.py`, `run.py`, and `models/` implement agent execution and Chat Completions / Responses adapters.
- `streaming.py`, `workspace.py`, `plans.py`, `renderboard.py`, and `session.py` implement scheduling, dependencies, workspaces, rendering, and persistence.
- `task_agents.py` implements CodingAgent and QuickAgent. `delegation.py` handles nested agents, declared output files, read-only observation, and cancellation.
- `status.py` and `status_view.py` write and parse atomic STATUS projections.
- `skills.py`, `skill_runtime.py`, and `config.py` load Skill contracts, lifecycle hooks, and model settings.
- `applications.py`, `capabilities.py`, and `browser_computer.py` assemble applications and optional tools. Chat Completions exposes browser function tools, while Responses uses `ComputerTool`.
- `interactions.py` and `workflows.py` implement structured calls and trusted Python workflows. Workflows may customize planning records with `record_normalizer` and `record_schema`, disable filename inference with `request_names_files=False`, and validate completed plans with `final_plan_validator`.
- `edits.py` implements exact-text patches for files and Item revisions.
- `components.py` and `component_runtime.js` implement isolated component frames and event forwarding, including `pageId` and replay of the latest host event after reload.
- `harness/` provides HTTP sessions, queues, history, discovery, and quick requests.
- `tools_extra.py` and `web_tools.py` adapt research, weather, Remotion, and DeepSeek Search / Fetch tools.
- `mcp/`, `memory/`, `sandbox/`, `tracing/`, `util/`, and `run_internal/` support the runtime.

The package's public API is exported from `__init__.py`. The Work developer guide explains application assembly and scheduling.
