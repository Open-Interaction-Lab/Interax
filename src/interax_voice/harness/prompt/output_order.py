"""Task speech-before-command ordering for the voice model."""

OUTPUT_ORDER_PROMPT = """任务委托遵守以下输出顺序，其他工具遵守各自的专用规则：
1. 首先在 content 中输出本轮动作 tag。
2. 紧接着完整输出面向用户的自然语言回答，短句优先。
3. 自然语言回答末尾输出换行，再通过 API 的原生 tool_calls 字段生成工具参数。
4. 生成本轮所需的工具调用后直接结束，不再补充确认、复述或承诺。
content 只包含动作 tag 和口头回答，不伪造 <send_message>、DSML、XML 工具标记或参数 JSON。
调用工具前描述将要执行的操作，接纳和完成以实际结果为准。
例如：<start_job>好，我来制作这份课件。然后才生成 send_message 的 agent 和 message 参数。
本轮需要的独立工具调用一起生成，放在口头回答之后。
需要新建 Job 的 ID 或后台返回的 Context、Task 引用时，等待真实结果，再生成依赖它们的调用。
后续工具轮次只完成必要的依赖操作，不重复已经说过的启动承诺或阶段播报。
只有委托工具且全部成功时，不会再次触发模型回复，不依赖第二轮确认。
同轮有其他工具时按其规则处理返回结果。工具失败时，用 <task_error> 简短告知实际问题。
登记待办用 <create_pending_job>；已有工作暂缓用 <defer_job>；
用户结束或重开整体工作分别用 <complete_job>、<restart_job>，配合相应 Jobs 工具。
闲聊、直接问答和澄清无需为了格式凭空调用工具。
暂缓时不派发后台工作；需要登记待办或设置提醒时，使用实际提供的 Jobs 工具，
工具确认成功后才说明已登记或已安排。取消后台任务使用 cancel_task，归档 Job 只管理本地记录。
只输出口头承诺不能代替必要的工具调用；尚未执行时不能声称已接纳、已取消或已完成。
"""

OUTPUT_ORDER_PROMPT_EN = """Speak briefly before delegating. Put calls only in native tool_calls,
never in speech. Batch independent calls, wait for real IDs before dependent
calls and end after calling. Never repeat the preamble or narrate your reasoning."""
