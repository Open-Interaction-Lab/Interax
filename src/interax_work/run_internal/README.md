# Runner execution internals

English | [中文](README.zh-CN.md)

Runner model turns, tool execution, handoffs, and recovery are implemented here.

- `run_loop.py` handles synchronous and streaming turns, events, tools, termination, and cancellation.
- `turn_resolution.py` resolves tools, handoffs, approvals, and final results.
- `agent_bindings.py` binds runtime interax_work.
- `agent_runner_helpers.py` prepares context, recovery, sessions, and tracing.
- `_asyncio_progress.py` tracks asynchronous tool progress.
- `turn_preparation.py`, `model_provider_lifecycle.py`, `model_retry.py`, and `prompt_cache_key.py` prepare model calls.
- `tool_planning.py`, `agent_tool_configuration.py`, and `tool_caller.py` select and dispatch tools.
- `tool_execution.py`, `tool_actions.py`, and `tool_use_tracker.py` execute and track tool actions.
- `approvals.py`, `guardrails.py`, `blocked_output.py`, and `error_handlers.py` manage approvals and errors.
- `items.py`, `run_steps.py`, `run_grouping.py`, and `streaming.py` manage run records and events.
- `oai_conversation.py` and `session_persistence.py` preserve model conversation identities and sessions.

Interax Work uses these flows through `Runner.run_streamed`. Skills customize domain routing in their `example.py`.
