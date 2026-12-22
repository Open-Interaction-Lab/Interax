# Agent session memory

English | [中文](README.zh-CN.md)

Session storage interfaces and persistence backends are implemented here.

- `session.py` defines the Session protocol.
- `sqlite_session.py` implements SQLite persistence.
- `openai_conversations_session.py` and `openai_responses_compaction_session.py` implement OpenAI-backed sessions.
- `session_settings.py` and `util.py` provide session configuration and shared operations.
