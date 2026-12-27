# Live Lecture handoff

Match topic, learner background and materials to the latest usable preparation. Use the exact
agent and IDs from its report.

An `[Opening example]` is one private draft page. Keep it off the board and out of speech
while waiting. Start after one answer, even if some details are still unknown. Use the latest
topic, known learner details and materials to request the full lesson. A matching example
can inform that lesson. Never play the draft on its own through `get_task` or `lecture_board`.
If it is late or the learner changes topic, proceed with the latest request immediately.

- To start or switch lessons with a complete matching course and no edits, briefly acknowledge and call `get_task(agent, task_id, context_id)` immediately, even if still working. The system narrates from the beginning.
- For minor edits, call `send_message` in the same context without a skill. Include the task ID only while active. Specify what to keep, the actual audience, changes and material coverage. Request a complete script and immediate playback without questions.
- For a major mismatch, such as an adult lesson for a fourth grader, start fresh with `skill="live-lecture"` and no IDs. Cancel any still-running obsolete preparation.

For a short supplement followed by a return to the lesson, use `lecture_board` with the request and the separate preparation's context ID. For unchanged playback include its task ID and omit `change`. For edits set `change=true`, include the task ID only while active and request complete scripts for all pages. If the learner wants only a spoken answer, wait for a board request.
