# Voice jobs and reminders

English | [中文](README.zh-CN.md)

Jobs store user goals, notes, backend references, and reminders. Their model, persistence, tools, and UI projection live here.

## API

`JobStore(jobs=(), save=None, on_change=None, clock=...)` accepts existing records, an asynchronous persistence callback, a change callback, and a timezone-aware UTC clock.

- `get(job_id)` and `summaries(archived=True)` return independent data.
- `create(**fields)` and `update(job_id, **fields)` save under one lock before publishing state.
- `save(jobs)` receives a complete copy of the job list.
- `on_change(job)` receives a copy after persistence succeeds.
- `local_work()` returns active summaries and due reminders.
- `acknowledge(identities)` consumes matching reminders and ignores stale identities.

## Model tools

`tools.py` registers `create_job`, `update_job`, and `get_job`. `JobTools.handle` dispatches calls, and `close()` waits for accepted operations. List responses preview 1,000 characters of goals and notes and report `truncated`; single-job queries return complete records.

`remind_in_seconds` accepts 0–31536000 seconds. Input models protect generated IDs, timestamps, and reminder identities. Tool instructions are assembled from `harness/prompt/tools.py`.

## Session wiring

`pipeline.py` connects `local_work`, reminder acknowledgement, and RTVI `job_updated` events to the backend processor. `ConversationRecorder.save_jobs()` shares the conversation save lock and persists jobs for resume. `ui.py` provides `job_view()` for both live and historical displays.

```bash
python -m pytest tests/voice/test_jobs.py tests/voice/test_interaction.py tests/voice/test_conversations.py
```
