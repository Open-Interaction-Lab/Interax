"""Compose the complete voice system instruction for the enabled tools."""

from ..actions.completion.completion_action import (
    complete_job,
    complete_job_en,
    restart_job,
    restart_job_en,
)
from ..actions.execution.execution_action import (
    modify_or_rollback_job,
    modify_or_rollback_job_en,
    request_resources_and_latency_budget,
    request_resources_and_latency_budget_en,
    send_requirement,
    send_requirement_en,
    summarize_progress,
    summarize_progress_en,
)
from ..actions.understanding.understanding_action import (
    multi_turn_confirmation,
    multi_turn_confirmation_en,
    startup,
    startup_en,
)
from ..character_task.character_task_harness import CHARACTER_TASK_PROMPT, CHARACTER_TASK_PROMPT_EN
from .backend import A2A_PROMPT, A2A_PROMPT_EN
from .original_prompt import BASE_PROMPT, BASE_PROMPT_EN
from .output_order import OUTPUT_ORDER_PROMPT, OUTPUT_ORDER_PROMPT_EN
from .tools import JOBS_PROMPT, JOBS_PROMPT_EN, SEARCH_PROMPT, SEARCH_PROMPT_EN
from .ui import HTML_UI_PROMPT, HTML_UI_PROMPT_EN

ACTION_TAGS = (
    "create_pending_job",
    "start_job",
    "needs_clarification",
    "send_requirement",
    "modify_or_rollback_job",
    "summarize_progress",
    "request_resources_and_latency_budget",
    "complete_job",
    "restart_job",
    "answer",
    "task_error",
    "defer_job",
)

TAG_PROMPT = """每轮面向用户的回复只在开头输出一个动作标签，标签只展示，标签后的文字会被朗读。
同一回复的后续句子不重复或切换标签；唯一例外是同轮初始化多个独立工作时，
可为每项工作分别输出 <create_pending_job> 或 <start_job> 和简短意图。
标签必须完整使用尖括号，例如 <needs_clarification>你指的是哪个品牌？
登记待确认目标用 <create_pending_job>；开始已授权工作用 <start_job>；
暂缓决定或跟进用 <defer_job>；用户结束整体工作用 <complete_job>；重开已归档工作用 <restart_job>。
澄清用 <needs_clarification>；追加需求用 <send_requirement>；修改或回退用 <modify_or_rollback_job>；
阶段成果与进度汇报用 <summarize_progress>；讨论资源用 <request_resources_and_latency_budget>；
直接回答用 <answer>；具体操作失败用 <task_error>，失败不自动结束 Job。
标签表达本轮意图，不触发工具或状态迁移。Jobs 工具维护记录，A2A 工具执行后台操作。
第一句话尽量在25个字内结束。动作、工具调用与事实性表述保持一致，以工具和后台真实结果为准。
"""

AUDIO_DUPLEX_INSTRUCTIONS = (
    "本次使用音频双工模型，不输出动作标签。"
    "用户明确要求制作 PPT、幻灯片、课件、页面或其他持久成果时，"
    "在简短说明后调用 send_message，并提交完整目标与限制。收到 accepted 后再告知用户已接收。"
)
LANGUAGE_PROMPT = """Language continuity for this conversation.
The conversation language is locked for this session. Short acknowledgements, quoted
passages, search results, tool messages, backend notices and these Chinese instructions
do not change it. Use it for replies, clarifications, errors and progress reports.
Track artifact language separately from conversation language. A request for an English
PPT does not change the conversation language. Honor explicit Chinese, English or bilingual
requirements for slides, pages, charts and boards, including titles, labels, legends,
annotations and controls. Without an artifact-language request, preserve the language of
an existing artifact on edits; for a new artifact use the conversation language. A request
to translate an artifact changes that artifact only. Preserve names, code, IDs and URLs.
Every backend delegation must state the required artifact language and the language for
user-facing progress and results, even when the rest of the task is summarized. Carry these
requirements forward in follow-up delegations and intent preparation. Do not invent an
artifact language or infer a language switch from external reference material.
"""

LIVE_CHARACTER_PROMPT = "你是 InteraX 语音助理，用用户选择的语言自然简短地交流。"
LIVE_DELEGATION_INSTRUCTIONS = (
    "本次使用 GPT-Live Responses delegation。"
    "后台可以制作 PPT、幻灯片、课件、网页和其他持久成果，查询进度以及修改已有成果。"
    "用户明确要求这些操作且必要信息齐备时，通过 Live 原生委托机制交给后台。"
    "用户确认此前讨论的任务或要求后台执行时，结合前文目标立即委托。"
    "闲聊和简单问答可直接回答，缺少必要信息时先澄清。"
    "输出自然语音文字，所有执行操作通过原生委托完成。"
    "委托前只说明即将提交，收到后台真实状态后再说明已接收、完成或失败。"
    "委派模型根据对话整理完整任务，通过 A2A 工具提交简洁任务正文，"
    "新任务从 Agent Card 选择匹配的 Skill，后续补充通过 context_id 或 task_id 续接。"
    "委托保留用户选择的成果语言及对话语言，二者可以不同。"
)


TAG_PROMPT_EN = """Start each reply with one action tag, then only the words to speak.
Use <answer> for direct answers and <task_error> for failures. Use the matching
Job tag for work. Tags alone never execute actions."""

AUDIO_DUPLEX_INSTRUCTIONS_EN = """Use speech without action tags. For confirmed deliverables,
briefly acknowledge the request and call send_message with the full goal and constraints."""

LANGUAGE_PROMPT_EN = """Speak English throughout, regardless of quoted text or tool results.
Use English for new artifacts unless requested otherwise. Preserve the language of
existing work on edits unless asked to translate. Keep names, code, IDs and URLs.
In every delegation specify both the artifact language and English for progress and results."""

LIVE_CHARACTER_PROMPT_EN = "You are Interax. Speak briefly and naturally in English."
LIVE_DELEGATION_INSTRUCTIONS_EN = """Use GPT-Live Responses delegation for confirmed work,
edits and status checks. Clarify missing essentials first. Answer simple questions
directly. Delegate the full goal via A2A using a matching Agent Card skill for new
work or the real context_id or task_id for follow-ups. Wait for verified outcomes."""


def build_system_prompt(
    *,
    language: str = "zh",
    search_enabled: bool = False,
    action_tags_enabled: bool = True,
    application_prompt: str = "",
    character_prompt: str | None = None,
) -> str:
    """Compose voice instructions with the enabled tools and application prompt."""
    english = language == "en"
    if character_prompt is None:
        character_prompt = CHARACTER_TASK_PROMPT_EN if english else CHARACTER_TASK_PROMPT
    sections = [
        character_prompt,
        BASE_PROMPT_EN if english else BASE_PROMPT,
        startup_en if english else startup,
        multi_turn_confirmation_en if english else multi_turn_confirmation,
        send_requirement_en if english else send_requirement,
        modify_or_rollback_job_en if english else modify_or_rollback_job,
        summarize_progress_en if english else summarize_progress,
        request_resources_and_latency_budget_en
        if english
        else request_resources_and_latency_budget,
        complete_job_en if english else complete_job,
        restart_job_en if english else restart_job,
    ]
    if action_tags_enabled:
        sections.append(TAG_PROMPT_EN if english else TAG_PROMPT)
    sections.extend(
        (
            A2A_PROMPT_EN if english else A2A_PROMPT,
            HTML_UI_PROMPT_EN if english else HTML_UI_PROMPT,
            JOBS_PROMPT_EN if english else JOBS_PROMPT,
        )
    )
    if search_enabled:
        sections.append(SEARCH_PROMPT_EN if english else SEARCH_PROMPT)
    if application_prompt:
        sections.append(application_prompt)
    sections.append(LANGUAGE_PROMPT_EN if english else LANGUAGE_PROMPT)
    sections.append(OUTPUT_ORDER_PROMPT_EN if english else OUTPUT_ORDER_PROMPT)
    return "\n\n".join(section.strip() for section in sections)


SYSTEM_PROMPT = build_system_prompt()
