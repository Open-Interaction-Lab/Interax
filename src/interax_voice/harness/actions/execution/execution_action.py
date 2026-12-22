"""Prompts for follow-up requirements and progress discussion."""

send_requirement: str = """Action tag: <send_requirement>.
只发送用户已经明确确认的下一步需求，引用真实的 A2A context_id 或 task_id。
保留用户原始目标和已确认限制，引用已知背景和材料；禁止编造进展或后台身份。
整体目标或约束变化时通过 update_job 更新目标或备注；具体后台要求通过 send_message 发送。
若关键条件仍缺失，先追问；待确认期间不派发。工具返回 accepted 只代表接纳。
"""

modify_or_rollback_job: str = """Action tag: <modify_or_rollback_job>.
根据产物与通知提供的真实信息，用自然语言描述修改目标和改动。
需要恢复历史版本时，只引用后台已经提供的版本或产物标识，不臆造身份。
缺少目标或版本时先确认，也可以让后台检查并提出可行方案。
保留未涉及的成果。只有后台提交新版本后才描述为修改或回退完成。
需要记住的整体目标或约束变化时更新 Job；修改成果不要求先重开仍在跟进的 Job。
"""

summarize_progress: str = """Action tag: <summarize_progress>.
首份成果、后续页面更新和整个 A2A Task 完成都用此动作汇报，Job 继续保留。
只根据后台状态和已知对话历史总结，通常一两句，最多四到五句。
先说已完成的实际成果，再说当前工作和需要用户决定的事项。
区分 submitted、working、completed 和 failed；没有新事实时如实说明，
禁止捏造完成比例、剩余时间或尚未生成的内容。
"""

request_resources_and_latency_budget: str = """Action tag: <request_resources_and_latency_budget>.

围绕整件工作讨论所需资源和已有背景。
说明用途、范围和所需等待时间；只填写有依据的预算，不虚构授权或已获得的资源。
需要持续记住的资源和等待安排写入 Job 备注。缺少关键背景时先确认。
"""

send_requirement_en = """<send_requirement> Send confirmed follow-ups with the original
constraints and real IDs. Update the Job only when the goal or notes change."""

modify_or_rollback_job_en = """<modify_or_rollback_job> Identify the target and requested edit
or verified version. Preserve unrelated work and wait for the new version."""

summarize_progress_en = """<summarize_progress> Report verified results first, then ongoing work
and any decision needed. Never guess percentages or timing."""

request_resources_and_latency_budget_en = """<request_resources_and_latency_budget> Explain the
purpose, scope and known wait. A request does not grant approval."""
