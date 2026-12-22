# 工作备忘录与提醒

[English](README.md) | 中文

本目录实现 Job 存储、模型工具和 UI 投影。事件和会话恢复流程见[运行数据流](../../../docs/data-flow.zh-CN.md)。

## 文件与接口

| 文件 | 职责 |
| --- | --- |
| `store.py` | `Job` 数据、输入校验、`JobStore` 记录、提醒身份与处理确认 |
| `ui.py` | `job_view(job)`：聊天流卡片的公共字段投影 |
| `tools.py` | Pipecat `FunctionSchema`、`JobTools` 工具回调 |
| `../model_work.py` | `LocalWork` 参考块与 `ModelNotice` 待办 |

`JobStore(jobs=(), save=None, on_change=None, clock=...)` 接收已有记录、异步保存方法和可注入时钟。时钟返回带时区的 UTC datetime。

| 方法或回调 | 接口说明 |
| --- | --- |
| `get(job_id)`、`summaries(archived=True)` | 返回独立数据；默认简表包含归档记录 |
| `await create(**fields)`、`await update(job_id, **fields)` | 在同一把锁内先保存，再更新可读状态 |
| `save(jobs)` | 接收完整的 `list[Job]` 副本 |
| `on_change(job)` | 保存成功后收到变更 Job 的独立副本，用于发布 UI 更新 |
| `local_work()` | 返回未归档参考摘要与到期提醒 |
| `await acknowledge(identities)` | 消费指定提醒身份，忽略已失效身份 |

## 模型工具

`tools.py` 注册 `create_job(title, goal, status?, notes?, references?, remind_in_seconds?)`、`update_job(job_id, ...)` 和 `get_job(job_id?)`。`JobTools.handle` 分派调用，`JobTools.close()` 等待已受理的操作完成。

工具列表中的目标和备注分别预览前 1000 字，`truncated` 表示需要读取完整记录。单条查询返回完整目标、备注和引用。`remind_in_seconds` 校验范围为 0–31536000 秒。输入模型拒绝修改程序生成的 ID、时间戳和提醒身份；字段更新语义见[二次开发指南](../../../docs/extensions.zh-CN.md)。

工具使用提示位于 `harness/prompt/tools.py`，由 `build_system_prompt()` 组装。

## 会话装配

`pipeline.py` 注册工具，将 `local_work()`、`acknowledge()` 分别接到 `BackendTaskProcessor.local_work`、`acknowledge_local`，并将 `on_change` 接到 RTVI `job_updated` 发送方法。

`ConversationRecorder.save_jobs()` 与对话记录共用保存锁，写入 conversation 文件的 `jobs` 字段；恢复时加载已有记录。`ui.py` 的 `job_view()` 供实时事件与历史详情 HTTP 响应共用，恢复流程见[运行数据流](../../../docs/data-flow.zh-CN.md)。

## 检查

```bash
python -m pytest tests/voice/test_jobs.py tests/voice/test_interaction.py tests/voice/test_conversations.py
```

覆盖输入校验、持久化、提醒调度、独立引用维护、UI 发布和恢复。
