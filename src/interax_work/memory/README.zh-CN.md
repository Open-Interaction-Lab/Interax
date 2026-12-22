# 会话记忆

[English](README.md) | 中文

提供 Agent 会话存储接口及多种持久化后端。

- `session.py`：Session 协议。
- `sqlite_session.py`：SQLite 持久化实现。
- `openai_conversations_session.py`、`openai_responses_compaction_session.py`：OpenAI 会话后端。
- `session_settings.py`、`util.py`：会话参数和辅助逻辑。
