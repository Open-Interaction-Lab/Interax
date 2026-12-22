# Runner 内部执行

[English](README.md) | 中文

这里实现迁移 Runner 的模型回合、工具与交接解析，以及恢复辅助逻辑。

- `run_loop.py`：同步/流式模型回合、流事件、工具执行、结束与取消流程。
- `turn_resolution.py`：解析模型输出，处理工具、handoff、审批与最终结果。
- `agent_bindings.py`：运行时 Agent 的绑定。
- `agent_runner_helpers.py`：上下文、恢复、会话与追踪设置辅助函数。
- `_asyncio_progress.py`：异步工具任务进度与等待状态支持。
- `turn_preparation.py`、`model_provider_lifecycle.py`、`model_retry.py`、`prompt_cache_key.py`：准备模型输入、Provider 生命周期、重试与缓存标识。
- `tool_planning.py`、`agent_tool_configuration.py`、`tool_caller.py`：选择可用工具、构造工具调用并分派执行。
- `tool_execution.py`、`tool_actions.py`、`tool_use_tracker.py`：执行工具动作，跟踪工具使用与结果。
- `approvals.py`、`guardrails.py`、`blocked_output.py`、`error_handlers.py`：审批、安全检查、受阻输出与异常处理。
- `items.py`、`run_steps.py`、`run_grouping.py`、`streaming.py`：运行条目、步骤、分组及流式事件管理。
- `oai_conversation.py`、`session_persistence.py`：模型会话标识和 Runner 会话持久化。
- `__init__.py`：内部包入口。

Interax Work 通过 Runner.run_streamed 复用这些流程。领域路由在 Skill 的 example.py 扩展。
