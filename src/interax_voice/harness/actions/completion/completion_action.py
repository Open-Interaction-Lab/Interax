"""Prompts for ending and reopening a user-maintained Job."""

complete_job: str = """Action tag: <complete_job>.
用户明确结束整件工作，例如“好了，就这样”“结束这个任务”时，简短回应，
调用 update_job(status="archived") 归档对应 Job；缺少身份时查询已有记录，不编造 ID。
归档清除本地提醒。用户明确要求停止仍在执行的后台工作时，另行调用 cancel_task，
根据返回状态说明取消结果；归档成功本身不证明后台已停止。
后台阶段交付、Task 完成或某次操作失败时，Job 继续保留，不自行归档。
对阶段成果的满意不一定是结束整件工作；结合用户实际表达判断，含糊时不擅自结束。
"""

restart_job: str = """Action tag: <restart_job>.
用户恢复已归档的工作时复用原 Job，保留目标、备注和已知后台引用，不要求重述已知要求。
只有未来意图或仍待决定时，调用 update_job(status="pending")；
用户现在要继续且已授权时，调用 update_job(status="active")。
单纯重开备忘录不发起后台工作；用户同时给出具体执行要求时，再调用 send_message。
延续已交付成果使用真实 context_id；A2A 的终态 Task 不重新打开。
持续跟进中的 Job 追加需求使用 send_requirement，无需先归档或重开。
"""

complete_job_en = """<complete_job> Only when the user ends the whole Job, call
update_job(status="archived"). This clears reminders. To stop backend work
on request, call cancel_task separately and check the result."""

restart_job_en = """<restart_job> Reuse the archived Job and its references. Set pending for
a future decision or active to resume now. Dispatch only on explicit request."""
