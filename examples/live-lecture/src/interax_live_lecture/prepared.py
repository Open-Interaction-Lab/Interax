import json
import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

from voice_intent.prompt import PREPARATION_REPORT_PREFIX, PREPARATION_REPORT_PREFIX_EN

TITLE_CHARS = 18
EXCERPT_CHARS = 90
NOTE_REPORTS = 3

_SUBJECT = re.compile(r"^([^\n，。；：,:【《「]{1,18}?)(?:插播)?补充课件(?=已完成|已就绪)")
_BRACKET_SUBJECT = re.compile(r"^【([^】\n]{1,24}?)】")
_BRACKET_SUFFIX = re.compile(r"(?:[\s·:：-]*(?:简短补充|插播补充|补充课件|补充))+$")
_QUOTED_TITLE = re.compile(
    r"《([^》\n]+)》|「([^」\n]+)」"
    r'|\b(?:slides?|deck|lesson|page|supplement|title):?\s+[“"]([^”"\n]+)[”"]',
    re.IGNORECASE,
)
_HARD_UNUSABLE = re.compile(
    r"整份[^，。；\n]*不可用|目前[^，。；\n]*不可用|暂(?:时)?不可用|没有可用|无可用"
    r"|没有生成任何页面"
    r"|(?:整份|该)?(?:课件|任务|黑板)(?:尚?未(?:完成|就绪)|不可用|(?:生成)?失败|已?取消)"
    r"|任务状态[^，。；\n]*(?:失败|取消|不可用|拒绝)"
    r"|(?<!未)已(?:取消|失败|拒绝)|取消"
    r"|\b(?:no|zero|0) (?:(?:usable|available|ready) (?:pages?|slides?)"
    r"|(?:pages?|slides?) (?:(?:is|are) )?(?:ready|available|completed?))\b",
    re.IGNORECASE,
)
_PAGE = r"(?:first (?:page|slide)|(?:page|slide)\s+\d+)"
_READY_PAGE = re.compile(rf"\b{_PAGE}\s+(?:is\s+)?(?:ready|available|completed?)\b", re.I)
_ENGLISH_NEGATIVE = re.compile(
    r"\b(?:(?:not|isn['’]t|aren['’]t) (?:yet )?(?:ready|available|completed?)"
    r"|rejected|failed|cancelled|canceled|unavailable)\b",
    re.I,
)
_UNUSABLE = re.compile(
    r"失败|不可用|未(?:完成|就绪)|还在(?:生成|准备)"
    r"|\b(?:still (?:generating|preparing)|in progress|pending|incomplete)\b",
    re.I,
)
_READY = re.compile(
    r"(?<!未)已(?:完成|就绪|交付)|可独立使用|(?<!不)可用|\b(?:completed|ready)\b",
    re.IGNORECASE,
)
_PUNCTUATION = re.compile(r"[\s，。！？、；：,.!;:~…]+")
_FILLER = r"[嗯额呃哦啊哎]*"
_ASSENT = r"好的?|可以|行|要"
_PARTICLE = r"[吧啊呀哈呢]*"
_ACCEPT = re.compile(
    rf"{_FILLER}(?:(?:(?:{_ASSENT}){_PARTICLE})?"
    rf"(?:讲一下|讲讲|放黑板上(?:讲一下)?|放上来|上黑板|看看)"
    rf"|(?:{_ASSENT})(?:{_PARTICLE}(?:{_ASSENT}))?|嗯+){_PARTICLE}"
)
_RESUME = re.compile(
    rf"{_FILLER}(?:{_ASSENT})?(?:继续|接着|往下)"
    r"(?:讲|说)?(?:原来(?:的课)?|主课)?[吧啊呀哈]*"
)
_DECLINE_PREFIX = re.compile(
    rf"^{_FILLER}(?:{_PUNCTUATION.pattern})?"
    rf"(?:(?:先?不用了|不需要了|算了)(?:{_PUNCTUATION.pattern})?"
    rf"|(?:先?不用|不需要|不要){_PUNCTUATION.pattern})"
)
_DECLINE = re.compile(
    rf"{_FILLER}(?:先?不用(?:了|放(?:黑板上)?)?|算了|不要|不需要|先不放(?:黑板上)?){_PARTICLE}"
)


@dataclass(kw_only=True)
class PreparedReport:
    report_id: str
    agent: str
    context_id: str
    task_id: str
    text: str
    requested_skill: str = ""
    title: str = ""
    order: int = 0


def parse_prepared_report(message: object) -> PreparedReport | None:
    """Read a preparation report from the dialogue context."""
    if not isinstance(message, dict) or message.get("role") != "user":
        return None
    content = message.get("content")
    if not isinstance(content, str) or not content.startswith(
        (PREPARATION_REPORT_PREFIX, PREPARATION_REPORT_PREFIX_EN)
    ):
        return None
    try:
        payload = json.loads(content.split("\n", 1)[1])
    except (ValueError, RecursionError):
        return None
    if not isinstance(payload, dict):
        return None
    agent, context_id, task_id, text = (
        payload.get(key)
        for key in (
            "agent",
            "context_id",
            "task_id",
            "text",
        )
    )
    if not (
        isinstance(agent, str)
        and agent.strip()
        and isinstance(context_id, str)
        and context_id.strip()
        and isinstance(task_id, str)
        and task_id.strip()
        and isinstance(text, str)
        and text.strip()
    ):
        return None
    stripped = text.strip()
    topic = _SUBJECT.match(stripped)
    bracket = _BRACKET_SUBJECT.match(stripped)
    quoted = _QUOTED_TITLE.search(text)
    heading = ""
    if topic:
        heading = topic[1]
    elif bracket:
        cleaned = _BRACKET_SUFFIX.sub("", bracket[1]).strip()
        if cleaned and cleaned not in {"简短补充", "插播补充", "补充课件", "补充"}:
            heading = cleaned.replace("/", "和")
    if not heading and quoted:
        heading = next(group for group in quoted.groups() if group is not None)
    title = re.split(r"[：:]", heading, maxsplit=1)[0].strip()[:TITLE_CHARS]
    report_id, requested_skill = payload.get("report_id"), payload.get("requested_skill")
    return PreparedReport(
        report_id=report_id if isinstance(report_id, str) else "",
        agent=agent,
        context_id=context_id,
        task_id=task_id,
        text=text,
        requested_skill=requested_skill if isinstance(requested_skill, str) else "",
        title=title,
    )


def is_usable_prepared_report(report: PreparedReport) -> bool:
    """Reject unavailable work even if it was reported by preparation."""
    status_text = _QUOTED_TITLE.sub(" ", report.text)
    if _HARD_UNUSABLE.search(status_text):
        return False
    has_ready_page = False
    has_unavailable_page = False
    for clause in re.split(r"[.!?;,。！？；，\n]+|\b(?:but|and|while)\b", status_text, flags=re.I):
        if _ENGLISH_NEGATIVE.search(clause):
            if not re.search(rf"\b{_PAGE}\b", clause, re.I):
                return False
            has_unavailable_page = True
        elif _READY_PAGE.search(clause):
            has_ready_page = True
    if has_ready_page or has_unavailable_page:
        return has_ready_page
    return _UNUSABLE.search(status_text) is None or _READY.search(status_text) is not None


def format_prepared_note(
    reports: Iterable[PreparedReport],
    *,
    active_lecture: bool,
    invited: PreparedReport | None = None,
    language: str = "zh",
) -> str | None:
    """Format usable preparations in the order supplied by playback."""
    fallback = "Supplement" if language == "en" else "补充板书"
    entries: list[str] = []
    for report in reports:
        label = f"[{report.title or fallback}]" if active_lecture else f"agent={report.agent}"
        excerpt = " ".join(report.text.split())[:EXCERPT_CHARS]
        entries.append(
            f"- {label} context_id={report.context_id} task_id={report.task_id} {excerpt}"
        )
        if len(entries) == NOTE_REPORTS:
            break
    if not entries:
        return None
    if language == "en":
        instruction = (
            "To show or explain a prepared page, call lecture_board with its exact context_id "
            "and task_id. Omit change to reuse it as is."
            if active_lecture
            else "To reuse a deck, call get_task with the listed agent, context_id and task_id."
        )
        if invited is not None:
            instruction += (
                f" Just offered context_id={invited.context_id} task_id={invited.task_id}."
            )
        return "\n".join(["Available preparations:", *entries, instruction])
    if active_lecture:
        instruction = (
            "学习者要求上板、看图解或讲其中一份时，调用 lecture_board 必须原样传入对应的 "
            "context_id 和 task_id。原样插播时省略 change 或传 false。"
            "禁止省略这两个 ID 让后台重画。"
        )
        if invited is not None:
            instruction += (
                f"\n系统刚向学习者提议了这份板书：context_id={invited.context_id} "
                f"task_id={invited.task_id}。"
            )
    else:
        instruction = (
            "需要开讲且无需大改时，调用 get_task 并原样传入对应的 agent、context_id 和 task_id。"
        )
    return "\n".join(["可接手的后台准备：", *entries, instruction])


def format_prepared_offer(report: PreparedReport, *, language: str = "zh") -> str:
    if language == "en":
        return (
            f"I've prepared notes on {report.title or 'what we just discussed'}. "
            "Shall I show them and walk you through them?"
        )
    return f"刚才聊的{report.title or '这部分'}我整理好板书了，要不要放黑板上讲一下？"


def prepared_offer_response(text: str) -> Literal["accept", "resume", "decline"] | None:
    """Recognize only replies that identify a single action on the invitation."""
    if "?" in text or "？" in text:
        return None
    bare = _PUNCTUATION.sub("", text).casefold()
    if re.fullmatch(
        r"(?:yes|yeah|sure|ok(?:ay)?|show(?:me|it)|goahead|putitontheboard)(?:please)?", bare
    ):
        return "accept"
    if re.fullmatch(r"(?:no(?:thanks|thankyou)?|notnow)", bare):
        return "decline"
    if re.fullmatch(r"(?:nothanks)?(?:resume|continue|goon)(?:the(?:main)?lecture)?", bare):
        return "resume"
    resume = _PUNCTUATION.sub("", _DECLINE_PREFIX.sub("", text.strip()))
    if _RESUME.fullmatch(resume):
        return "resume"
    if _DECLINE.fullmatch(bare):
        return "decline"
    if _ACCEPT.fullmatch(bare):
        return "accept"
    return None
