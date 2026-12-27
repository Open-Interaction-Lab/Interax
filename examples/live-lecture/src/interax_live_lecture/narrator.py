"""Speak a backend's narration step by step, in time with the pages it belongs to.

The backend writes the lecture; this processor only decides when each step is said. A step goes
straight to the TTS, without a model round. The learner can interrupt at any time: the narration
stops, the conversation model answers, and the learner decides when to continue.
"""

import asyncio
import difflib
import itertools
import json
import re
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from inspect import Parameter, signature
from typing import Any, cast

from loguru import logger
from openai.types.chat import ChatCompletionDeveloperMessageParam
from pipecat.adapters.llm.schemas.function_schema import FunctionSchema
from pipecat.frames.frames import (
    BotStartedSpeakingFrame,
    BotStoppedSpeakingFrame,
    CancelFrame,
    ControlFrame,
    EagerEndOfTurnCancelFrame,
    EndFrame,
    Frame,
    FunctionCallCancelFrame,
    FunctionCallResultFrame,
    FunctionCallResultProperties,
    FunctionCallsStartedFrame,
    InterruptionFrame,
    LLMContextFrame,
    LLMFullResponseEndFrame,
    LLMFullResponseStartFrame,
    LLMMessagesAppendFrame,
    LLMTextFrame,
    StartFrame,
    TTSAudioRawFrame,
    TTSSpeakFrame,
    TTSStartedFrame,
    UserStartedSpeakingFrame,
    UserStoppedSpeakingFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    AssistantTurnStoppedMessage,
    LLMUserAggregator,
    UserTurnMessageAddedMessage,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.processors.frameworks.rtvi import RTVIClientMessageFrame, RTVIServerMessageFrame
from pipecat.services.llm_service import FunctionCallParams, LLMService

from interax_live_lecture.material import (
    DESIGN_OPENS,
    THEME_CLOSES,
    THEME_OPENS,
    designed,
    enclosed,
    listed,
    themed,
)
from interax_live_lecture.narration import Narration, NarrationUpdated
from interax_live_lecture.opening import START_LESSON
from interax_live_lecture.page_commands import (
    DELETE_PAGES,
    DELETE_PAGES_EN,
    ENGLISH_NUMERAL,
    PAGE_NUMERAL,
    page_number,
)
from interax_live_lecture.prepared import (
    PreparedReport,
    format_prepared_note,
    format_prepared_offer,
    is_usable_prepared_report,
    parse_prepared_report,
    prepared_offer_response,
)
from interax_live_lecture.prompt import OPENING_QUESTIONS
from interax_live_lecture.themes import (
    ThemeName,
    normalize_theme,
    parse_art_direction,
    resolve_theme,
)
from interax_voice.application import SessionDelegate
from interax_voice.backend.events import Subscription
from interax_voice.backend.protocol import TERMINAL
from interax_voice.backend.state import REQUIRES_PROCESSING
from interax_voice.harness.action_tags import CLOSING_TAGS, TAGS
from interax_voice.live import LLMResponsePendingFrame

MODEL_REPLY_TEXT = "live_lecture_model_reply"

# A breath between two steps of one page, and a longer one when the page turns.
STEP_GAP_S = 0.25
PAGE_GAP_S = 0.7
# How long the room must be quiet after the learner and the model have spoken.
RESUME_QUIET_S = 1.2
# A step's end is known here before the learner has heard it: its audio is sent a little ahead
# of playback and the page buffers some more. An interruption this soon after it cut the step.
HEARD_LAG_S = 1.0
# The slowest the hosted voice read, in seconds a character, punctuation counted.
# Over 24 sentences on the test site it took 0.19 to 0.25; a step that is cut is taken up after
# the sentences that had been heard by this measure, so a slow reading repeats a sentence and
# a fast one never loses one.
SLOWEST_S_PER_CHAR = 0.28
_SENTENCE = re.compile(r"[^。！？!?；;]+[。！？!?；;]*[”’」』）)]*")
# After the model's own "let me start", the lecture begins on the next breath.
HANDOVER_QUIET_S = 0.3
# After the learner's turn ends, how long to wait for the model to begin its reply.
REPLY_WAIT_S = 2.5
# Leave a gap for the assistant transcript and the learner's next turn after playback.
REPLY_SETTLE_S = 2.0
# After a delegation, how long to wait for its pages before going on with the earlier lecture.
FOLLOW_UP_WAIT_S = 10.0
DELETE_PAGE_WAIT_S = 2.0
DELETE_MAX_WAIT_S = 45.0
MAX_PREPARED_CONTEXTS = 128
# A step handed to the TTS that never comes back as audio is given up after this long.
STEP_TIMEOUT_S = 45.0
# A step that has made no sound this long after it was handed over is said again, once: the
# synthesis lost it. Ordinary synthesis starts sounding within a second or three.
NO_SOUND_S = 10.0
# The page is told about a step when its audio starts; without that signal, after this long.
CUE_WAIT_S = 2.5

# The option a learner tapped and the page it was tapped on: {"option", "htmlId", "pageId"}.
# A page that names no page is taken as the question the lecture is on.
CHOICE_MESSAGE = "lecture-choice"
CONTROL_MESSAGE = "lecture-control"
# The page hands over the text of a file the learner uploaded: {"name", "text"}.
MATERIAL_MESSAGE = "lecture-material"
# The page's message with the courses the learner loaded: {"courses": [id, ...]}.
COURSES_MESSAGE = "lecture-courses"
# The page's message with the page the learner turned to while the narration stands on
# another, or None once they are with the narration again: {"page": title, "htmlId", "pageId"}.
# A page known by its title alone is found by that title.
VIEW_MESSAGE = "lecture-view"
# How much of a material is taken, and how much of its opening the model is shown.
MATERIAL_CHARS, MATERIAL_OPENING = 16000, 160
MATERIAL_PREVIEW_CHARS = 3000
STEP_PREVIEW_CHARS = 200
# The recogniser hears a paper's English name as whatever Chinese sounds like it
# (wav2vec 2.0 came out as "Wolf 二 Beck 二"), and the model, not knowing what the learner could
# mean, made up another paper and had it taught. Given the names of what is loaded, it can tell.
COURSES_PROMPT = (
    "学习者加载了课程素材，里面有这些主题：{names}。"
    "语音识别常把英文名和术语听成读音相近的字。学习者说的名字和其中某一个读音相近时，"
    "他指的就是那一个：转交讲课时写素材里的正确名字，不要照着听错的字去猜别的东西。"
    "拿不准指哪一个就先问一句。不要主动念这份清单。"
)
# How much of the names a session's context has room for.
COURSE_NAMES_CHARS = 6000
MATERIAL_PROMPT = (
    "学习者刚上传了一份材料《{name}》，约 {chars} 字，开头是：「{opening}」。"
    "先用半句话告诉他收到了：提到这份材料只用它的名字或开头写明的标题，"
    "不要添加材料里没有写的说法（哪个学期、哪个版本、难不难）。"
    "接着只问一个问题，不要问他要不要按这份材料讲（他上传就是要听）："
    "开头已经写明年级的，不再问年级，只问他对这个主题学过多少；"
    "没有写明的，用一句话问他上几年级、对这个主题学过多少。对话里已经知道的不问。"
    "这一轮只说这一两句话，不调用任何工具，也不登记 Job。"
    "你写的每个字都会朗读给学习者听：不要解释规则、工具和你接下来的安排，不要写括号里的说明。"
    "他答复以后，不管年级和基础有没有说全，都不再追问，直接调用 send_message 委托讲课："
    "message 里写他的要求、年级和基础（缺失的省略），并写明按上传的材料讲，"
    "用会话语言说明已问过学习者，直接开讲，无需再问。"
    "不要复述材料内容，系统会把材料全文附在后面交给后台。"
)
ACTIONS = ("pause", "resume", "next", "previous", "repeat", "goto", "show", "switch", "stop")
UNPLAYABLE_TASK_STATES = REQUIRES_PROCESSING - {"completed"}
LATE_TASK_LIMIT = 128
# Said before the step that follows an interruption, so the lecture is heard to resume. They
# follow the system's own answer, so none of them answers anybody ("好，……").
BRIDGES = ("我们接着刚才的讲。", "回到刚才的地方。", "接着往下讲。")
# Said when a lecture was asked for and nothing has been heard since: the pages take a moment.
WAIT_LINES = ("好，我准备一下，马上开始。", "稍等，我把黑板准备好。")
WAIT_LINE_AFTER_S = 2.5
# Said when the learner asked for more on the board and the model called for it
# without a word. Measured on the test site, the lecture otherwise stood silent for eleven
# seconds before going on, which a learner takes for the request having been lost.
ON_ITS_WAY_LINE = "好，我在黑板上补上，稍等一下。"
# The model said it would start and the first page is still being made: said once, this long
# after its words ended, so that the lecture does not open with a silence.
BOARD_LINE = "我先把黑板写好。"
BOARD_LINE_AFTER_S = 5.0
# The voice is turned down the moment the learner is heard, while it is still being decided
# whether they are interrupting. Not interrupted, it comes back this long after they stop.
UNDUCK_AFTER_S = 3.0
# And no new step is begun from their first sound until this long after their last, unless it
# is settled sooner (a turn of theirs ends, or the lecture is interrupted).
HEARD_SETTLE_S = 3.0
# What the system says itself when the learner steers the lecture aloud. The model's own words
# on that round are dropped, so the learner hears one short, predictable confirmation.
PAUSE_LINE = "好，先停在这儿，想继续就说一声。"
RESUME_QUESTION = "需要我接着讲吗？"
REDRAW_QUESTION = "这部分板书刚才没取到，要我重新给你画吗？"
STOP_LINE = "好，这节课先到这里。"
LAST_PAGE_LINE = "后面没有了，这节课就讲到这里。"
LEADS = {
    "resume": "那我们接着讲。",
    "next": "好，看下一页。",
    "previous": "行，回到上一页。",
    "repeat": "没问题，这一页再讲一遍。",
}
# Said instead of the lead for "next" when points of the page had not been reached: the pages
# after it may build on them, and the learner should know something was passed over.
SKIP_LEAD = "好，这一页剩下的先跳过，看下一页。"
# Said before the page the learner asked to go straight to.
GOTO_LEAD = "好，直接看《{title}》这一页。"
# Said when the learner asked to see a page and read it alone: the page is turned to, not told.
SHOW_LINE = "好，翻到《{title}》这一页了，你先看，想听就说一声。"
# How far from the page in view a spoken request moves the lecture.
VIEW_STEPS = {"repeat": 0, "next": 1, "previous": -1}
# A page named by its place beside the one in front of the learner. Asked for
# the number, the real model counted "下一页" from the last page told and was one page off.
BESIDE = {"nextpage": 1, "previouspage": -1, "下一页": 1, "上一页": -1}
# A learner names the closing or the opening page by its place more often than by its title.
LAST_PAGE_WORDS = ("summary", "recap", "conclusion", "总结", "小结", "回顾", "最后", "结尾", "末尾")
LAST_PAGE_POSITION = re.compile(r"(?:the)?lastpage|(?:最后|结尾|末尾|最?末)(?:的?那?(?:一|1)?页)?")
FIRST_PAGE_WORDS = ("firstpage", "beginning", "cover", "开头", "第一页", "封面", "最开始")
PAGE_NUMBER = re.compile(
    rf"(?:(?:page|slide)?(?P<english>{ENGLISH_NUMERAL})(?:page|slide)?)|(?:第?(?P<ordinal>{PAGE_NUMERAL})页|(?P<digits>\d+))"
)
# How alike a spoken page name and a title must be to count as that page; the
# learner says a title from memory, the model writes it down, so it is rarely exact.
TITLE_MATCH = 0.5
# Around pages the learner asked for in the middle of the lecture: said when they are not ready
# in time and the lecture goes on meanwhile, when they then arrive, and when the lecture comes
# back from them to where it was.
MEANWHILE_LINE = "这一页还要一点时间，我们先接着讲。"
ARRIVED_LINE = "你刚才要的内容准备好了，我们先看这一页。"
RETURN_LINE = "好，回到刚才的地方，我们接着讲。"
SWITCH_RESUME_LEAD = "好，切到《{title}》，我们接着讲。"
SWITCH_REPLAY_LEAD = "好，切到《{title}》，从头再讲一遍。"
# Said when the last step has been said, so that the silence after it is not a question; a
# shorter one closes whatever is added after that. And said when the lecture is waiting for
# a page that is still being made.
END_LINE = "这节课就讲到这里。想再听哪一页，或者还有问题，直接说。"
MORE_LINE = "这部分讲完了，还有问题直接说。"
STALL_LINE = "下一页还在准备，稍等一下。"
# Said by the system once a request for the board has ended, from what the
# pages then show and not from what the model said it would do. On the test site a learner
# asked three times for a page to be redrawn, each time the answer went on a new page and
# the old one came back unchanged, and nothing told them so.
NOT_CHANGED_LINE = "刚才那一页本身没有改动，你要的内容放在了新的一页。"
NOTHING_CHANGED_LINE = "这一页没有改成。你再说一下具体想改成什么样。"
NOTHING_ADDED_LINE = "这次没能在黑板上补出来。你换个说法，再说一下想看什么。"
OUTCOME_NOTE = (
    "系统核对了刚才那次黑板请求的结果：{outcome}。回答学习者时以这个结果为准，不要说成已经做好。"
)
STALL_LINE_AFTER_S = 4.0
# Said once when a question has gone unanswered for a while: the learner may not know how.
NUDGE_LINE = "可以点一个选项，也可以直接说选哪个；想跳过就说跳过。"
NUDGE_AFTER_S = 20.0
# After steering, how soon the lecture goes on, and how soon a confirmation is said.
CONTROL_GAP_S = 0.5
LINE_AFTER_S = 0.4
# The model's words on a round that called a lecture tool are dropped this long after the
# call returned: by then the call is settled, and no synthesis has produced a sound yet.
FLUSH_AFTER_S = 0.15

CONTROL_TOOL = FunctionSchema(
    name="lecture_control",
    description=(
        "Steer the lecture the system is narrating, when the learner asks for it: pause, "
        "resume, next (skip the rest of this page), previous (go back one page), repeat "
        "(say this page again), goto (go straight to the page named in `page`, forwards or "
        "back, and tell it), show (turn to the page named in `page` and say nothing about "
        "it: the learner wants to read it alone, and the lecture waits there, paused), "
        "switch (switch narration to another deck already on the board, named in `deck` by "
        "number from 1 or title words, or omit `deck` to return to the main/previous deck), "
        "or stop "
        "(end the lecture for good, only when the learner says they are done with it; being "
        "told to be quiet is pause)."
    ),
    properties={
        "action": {"type": "string", "enum": list(ACTIONS)},
        "page": {
            "type": "string",
            "description": "For goto and show: the page's number counted from 1, or words from "
            "its title as the learner said them (summary, pointers). "
            "For show also next page or previous page.",
        },
        "deck": {
            "type": "string",
            "description": "For switch: the deck's number counted from 1 (e.g. 1, 2), words from "
            "its title, or the original lesson. Omit to return to the main or previous deck.",
        },
    },
    required=["action"],
)
ANSWER_TOOL = FunctionSchema(
    name="lecture_answer",
    description=(
        "Record the choice the learner said aloud for the multiple-choice question the lecture "
        "is waiting on. The system says whether it is right; do not judge it yourself."
    ),
    properties={
        "option": {"type": "integer", "description": "Zero-based index of the chosen option."}
    },
    required=["option"],
)
BOARD_TOOL = FunctionSchema(
    name="lecture_board",
    description=(
        "Put what the learner asks for on the board of the lecture being narrated, when words "
        "alone will not do: a worked example, another example, a diagram, a page explained in "
        "more detail, or a page changed. The system hands the request to the lecture backend "
        "together with the place the lecture has reached, and narrates the new pages itself "
        "as soon as they are ready. When a preparation report matches the requested material, "
        "copy both context_id and task_id verbatim from the report. Never paste the report in "
        "request and omit the identifiers, which starts new work."
    ),
    properties={
        "request": {
            "type": "string",
            "description": "What the learner wants, complete enough to act on without the "
            "conversation.",
        },
        "change": {
            "type": "boolean",
            "description": "True when an existing page is to be changed, false or omitted when "
            "pages are to be added.",
        },
        "context_id": {
            "type": "string",
            "description": "For matching prepared material, copy context_id verbatim from its "
            "report and provide task_id as well.",
        },
        "task_id": {
            "type": "string",
            "description": "For matching prepared material, copy task_id verbatim from its report "
            "and provide context_id as well. Omit change or pass false to play it as prepared. "
            "An edit to a terminal Task uses its context_id alone.",
        },
    },
    required=["request"],
)
DELETE_TOOL = FunctionSchema(
    name="lecture_delete_pages",
    description=(
        "Remove pages and their narration from the displayed lecture, only at the learner's "
        "explicit request. Use the page numbers as shown before deletion. For 'this page' use 0. "
        "Ask if the requested pages are unclear."
    ),
    properties={
        "pages": {
            "type": "array",
            "items": {"type": "integer", "minimum": 0},
            "minItems": 1,
            "description": "One-based slide numbers, or [0] to delete the page in view.",
        },
    },
    required=["pages"],
)
CLARIFY_TOOL = FunctionSchema(
    name="lecture_clarify",
    description=(
        "Ask one spoken question before a lesson. Use only for missing learner details, "
        "before the learner has answered once and only if they did not ask to start directly. "
        "The system speaks the question, so call silently."
    ),
    properties={
        "topic": {
            "type": "string",
            "description": "The lesson topic. Keep the same wording until starting or changing it.",
        },
        "missing": {
            "type": "string",
            "enum": ["grade", "background", "both"],
            "description": "Which details the learner has not already supplied.",
        },
        "prepare": {
            "type": "boolean",
            "description": "False if the learner asked to skip background preparation.",
        },
    },
    required=["topic", "missing", "prepare"],
)

LECTURE_TOOLS = [CONTROL_TOOL, ANSWER_TOOL, BOARD_TOOL, DELETE_TOOL, CLARIFY_TOOL]
DELEGATING = {"send_message", "get_task", BOARD_TOOL.name, DELETE_TOOL.name}
# The model saying it will put something on the board. Said without the call, nothing happens.
PROMISE = re.compile(
    r"黑板上?[^。！？]{0,12}(?:补|加|添|写|画|列|改)"
    r"|(?:补|加)上?[一两几]页"
    r"|(?:补|加|出)[一两几]道(?:例题|题)"
    r"|画[一个张幅][^。！？]{0,6}图"
    # What a model said on the test site with nothing behind it. Asked to teach
    # on an example the page did not have, it answered that it would go through the example;
    # asked to wait, that it would call when done; and of a picture that was not there, that it
    # had been drawn. Each is checked like a promise: said without a call, the model is asked
    # to look at the page and either make the call or take it back.
    r"|(?:在|用|拿|按)(?:这个|一个|具体的?)?(?:例子|例题|图)上?[^。！？]{0,8}(?:讲|走|看|算|推)"
    r"|做好了?[^。！？]{0,6}(?:叫|喊|告诉)你"
    r"|(?:图|例子|例题|这一页|那一页)[^。！？]{0,6}(?:画|改|加|补|做)(?:出来|好|上)了"
    r"|(?:我(?:就|会|先|现在|马上|这就)?|先|现在|马上|这就)[^。！？；，,]{0,12}"
    r"(?:删掉|删除)(?:[^。！？；，,]{0,16}页|(?=[。！？！!]|$))"
    r"|^(?:好[，,]?)?(?:删掉|删除)[^。！？；，,]{0,16}页[。！!]?$"
    r"|(?:我(?:现在|这就|马上|先)?|现在|这就|马上)把它(?:删掉|删除)"
    r"|(?:我(?:就|会|先|现在|马上|这就)?|先|再|现在|马上|这就)把"
    r"(?:这|那|剩下的?|当前|第)[^。！？；，,]{0,10}页(?:改成|换成|重新做)"
    r"|(?:跳到|翻到|切到|回到)[^。！？]{0,12}(?:页|部分)"
    r"|(?:^|[，,。！!])\s*(?:我)?(?:现在|这就|马上)(?:就)?办[。！!]?$"
)
WITHHOLDING_COMMITMENT = re.compile(
    r"[？?]|不能|可不可以|行不行|行吗|好吗|可以吗|(?:请|先|等|你)确认"
    r"|做不到|没法|无法|不(?:会|打算|准备)"
)
# The model telling the learner that it stops telling. On the test site it
# answered "我不讲了，你慢慢看" to a learner who had asked three times not to be told, called
# nothing, and the lecture went on a moment later. Said without the call, it is done here.
LEAVING_OFF = re.compile(
    r"我(?:先|就|这就)?不再?(?:讲|念|说)(?:了|话)|我先停"
    # Told to take their time, the learner is being waited for: the real model answered
    # "让我想一想" with "好，你慢慢想" five times out of five and paused nothing.
    r"|你(?:先|就|可以)?慢慢(?:想|看)|(?:想|看)(?:清楚|好|完)了?再(?:说|叫我|喊我|告诉我)"
)
# A turn that is nothing but one of these is carried out at once, without a model round.
# What is left of the learner's words after punctuation, openers and closing particles are
# taken away must be the command and nothing else: "等一下，为什么……" is a question.
_COMMANDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "pause",
        re.compile(
            r"先?(?:暂停|停一下|停一停|停下来?|停)(?:一下|一会儿?)?"
            # On the test site a learner who had twice asked not to be told a
            # page said "我都说了，你不要讲了". The model took it for a complaint, apologised,
            # and the lecture went on. Being told not to speak is a pause, however it is put.
            r"|(?:我?(?:都|刚才?|已经)?(?:说过?了?|跟你说过?了?))?"
            r"你?(?:先|就)?(?:不要|别)再?(?:讲|说|念)(?:话|下去)?"
            # Asked to wait with nothing after it, the lecture waits: gone on after a
            # moment, it talks over a learner who is thinking or has left the desk.
            r"|你?先?等(?:一下|一等|等|下|会儿?|一会儿?|我一下|我一会儿?)|稍等(?:一下|片刻)?|慢着"
            r"|(?:你?先?)?(?:让|容)?我(?:先|再|自己)*(?:想|看)(?:想|看|一下|一想|一看|一会儿?)"
        ),
    ),
    ("resume", re.compile(r"(?:可以)?(?:继续|接着|往下)(?:讲|说)?")),
    (
        "next",
        re.compile(
            r"(?:这一?页(?:我)?(?:会|懂|明白|知道)了)?(?:看|讲|到|去|翻到|跳到)?下一页"
            r"|跳过(?:这一?页)?"
        ),
    ),
    ("previous", re.compile(r"(?:回到?|返回|翻回|看|讲)?上一页")),
    ("repeat", re.compile(r"(?:这一?页)?(?:再讲|重讲|再说|重新讲)(?:一遍|一次)?(?:这一?页)?")),
)
_PUNCTUATION = re.compile(r"[\s，。！？、；：,.!?;:~…]+")
_HESITATION = r"[嗯额呃哦啊哎]"
_OPENERS = re.compile(rf"^(?:{_HESITATION}|那个?|好了|好的|好|行了?|可以了|老师|请|麻烦)+")
_CLOSERS = re.compile(r"(?:吧|啊|呀|哈|了|谢谢)+$")
_SWITCH_PREFIX = (
    rf"(?:{_HESITATION}|那?(?:好吧|好的|好了|好|行吧|行了|行|可以了|可以))*"
    r"(?:(?:这(?:个|部分|一块|一页|份)?|插播)?(?:我?(?:听|看)?(?:懂|明白|清楚|会)了"
    r"|(?:先)?(?:不用|别|不)(?:再)?(?:讲|看|听)(?:了)?))*"
    r"(?:咱们|我们|你)?(?:先)?"
)
_SWITCH_TAIL = r"(?:(?:继续|接着|往下)(?:讲|说)?)?(?:吧|啊|呀|哈|了|谢谢)*"
_SWITCH_BACK_COMMAND = re.compile(
    rf"{_SWITCH_PREFIX}"
    r"(?:(?:回到?|返回|切回|转回|退回|换回|回去(?:讲|看)?)"
    r"(?:原来(?:的课)?|原课|主课|刚才(?:的课|那节课|那堂课|那个课件)|上(?:一个|一份)课件)"
    rf"{_SWITCH_TAIL}"
    r"|(?:继续|接着|往下)(?:讲|说)?(?:原来(?:的课)?|原课|主课)(?:吧|啊|呀|哈|了|谢谢)*)"
)
_SWITCH_DECK_NUMBER = re.compile(
    rf"{_SWITCH_PREFIX}"
    r"(?:回到?|返回|切回?|切换(?:到|回)?|换到?|转到?|跳到?|去|看|讲)"
    rf"(?:第?(?P<ordinal>{PAGE_NUMERAL})(?:个|份|号)?(?:课件|课|ppt|PPT|标签|页签)"
    r"|(?P<digits>0?\d+)(?:号)?(?:课件|课|ppt|PPT)?)"
    rf"{_SWITCH_TAIL}",
    re.IGNORECASE,
)
_DECK_NUMBER = re.compile(
    rf"(?:第?(?P<ordinal>{PAGE_NUMERAL})(?:个|份|号)?(?:课件|课|ppt|PPT|标签|页签)?"
    r"|(?P<digits>0?\d+)(?:号)?(?:课件|课|ppt|PPT)?)",
    re.IGNORECASE,
)
_MAIN_DECK_WORDS = ("原来的课", "原课", "主课")
_PREVIOUS_DECK_WORDS = (
    "刚才的课",
    "刚才那节课",
    "刚才那堂课",
    "刚才那个课件",
    "上一个课件",
    "上一份课件",
)


# Said to a lecture that waits, these say that the learner is ready for it again. They are
# matched before the openers are taken away, of which "好了" is one.
_BACK = re.compile(rf"{_HESITATION}*我?(?:好了|可以了|行了|回来了|看完了|看好了|想好了)")
_RESUME_YES = re.compile(rf"{_HESITATION}*(?:好的?|可以|行|接着来)(?:吧|啊|呀)?")
_RESUME_COMMAND = re.compile(
    rf"(?:{_HESITATION}|那?(?:好吧|好的|好了|好|行吧|行了|行|可以了|可以))*"
    r"(?:请|麻烦)?你?(?:继续|接着|往下)(?:讲|说)?"
    r"(?:(?:这|那)(?:堂|节)课|原来的课|课程)?(?:吧|啊|呀|哈|了|谢谢)*"
)


def spoken_switch_deck(text: str) -> str | None:
    """Deck target when a learner's whole turn asks to switch decks, or None."""
    if "?" in text or "？" in text:
        return None
    bare = _PUNCTUATION.sub("", text)
    if _SWITCH_BACK_COMMAND.fullmatch(bare):
        return ""
    matched = _SWITCH_DECK_NUMBER.fullmatch(bare)
    if matched is not None:
        raw = matched["ordinal"] or matched["digits"]
        number = page_number(raw.lstrip("0") or "0") if raw else None
        if number is not None and number >= 1:
            return str(number)
    return None


_ENGLISH_COMMANDS = {
    "pause": r"pause|stop|hold on|stop talking|wait a second",
    "resume": (
        r"(?:(?:yes|sure|ok(?:ay)?),? (?:please )?)?"
        r"(?:(?:resume|continue)(?: (?:the|our) (?:lesson|lecture))?|go on|keep going)"
    ),
    "next": r"(?:(?:go|jump) to (?:the )?)?next(?: page| slide)?|skip(?: this (?:page|slide))?",
    "previous": r"(?:(?:go|jump) to (?:the )?)?previous(?: page| slide)?|(?:go )?back",
    "repeat": r"repeat(?: that| this page)?|explain(?: it| that)? again",
    "stop": r"(?:stop|end) (?:the )?(?:lecture|lesson)",
}
_ENGLISH_PAGE = re.compile(
    r"(?P<verb>go to|jump to|show(?: me)?|delete|remove) (?:the )?"
    rf"(?:(?:page|slide) (?P<number>{ENGLISH_NUMERAL})"
    rf"|(?P<ordinal>{ENGLISH_NUMERAL}) (?:page|slide)"
    r"|(?P<title>summary|recap|conclusion|last page|first page|next page|previous page))"
)


def _english_command(text: str) -> str:
    return (
        " ".join(text.strip(" .!,。！，").casefold().split())
        .removeprefix("please ")
        .removesuffix(" please")
    )


def spoken_command(text: str) -> str | None:
    """The lecture command a learner's whole turn amounts to, or None when it says more."""
    if "?" in text or "？" in text:
        return None
    bare = _PUNCTUATION.sub("", text)
    english = _english_command(text)
    for action, pattern in _ENGLISH_COMMANDS.items():
        if re.fullmatch(pattern, english):
            return action
    if target := _ENGLISH_PAGE.fullmatch(english):
        if target["verb"] in {"delete", "remove"}:
            return "delete" if target["title"] is None else None
        return "show" if target["verb"].startswith("show") else "goto"
    if _BACK.fullmatch(bare) or _RESUME_COMMAND.fullmatch(bare):
        return "resume"
    else:
        core = _CLOSERS.sub("", _OPENERS.sub("", bare))
        return next((action for action, said in _COMMANDS if said.fullmatch(core)), None)


# Tags by which the model itself says that this reply hands work to the backend. With one of
# them and no delegation in the turn, something was announced and not done, however worded.
HANDING_OVER = {"<send_requirement>", "<modify_or_rollback_job>", "<start_job>"}
# The model that talks with the learner cannot look at the pages. It is given
# the courseware in words once the pages are all there and whenever they change, and before
# each of the learner's turns where the lecture stands. Without them it told a learner who asked
# about page two that it could not tell what was on it.
COURSEWARE_NOTE = (
    "这堂课的课件现在一共 {count} 页，下面是每一页的源码（页码.《标题》：页面记录）。"
    "页面就是照这份记录画出来的：其中 say 是配的讲稿，其余字段是页面上显示的文字、公式、代码和图；"
    "scene 是右侧示意图，boxes 是图里的方框，每个要点的改动写在要点自己的字段里。\n{pages}\n"
    "学习者问某一页有什么、讲的是什么、图上画了什么时，按这里的内容回答，不要念字段名。"
    "学习者要听其中某一部分、要从某一部分开始讲，或者要翻到某一页时，调用 lecture_control，"
    "action 用 goto，page 填页码，系统会翻到那一页照讲稿讲下去；"
    "他只是要看那一页、说了不要讲时，action 用 show，系统只翻页不讲；"
    "不要自己口头把那一页讲一遍，也不要重新委托讲课。"
    "说话以这份源码为准。还没有调用工具时，不要说“好，这就在例子上讲”“已经画好了”这类话；"
    "调用 lecture_board 之后，新内容出现在源码里之前只能说正在做，不能说做好了。"
    "学习者说页面上没有他要的东西（“你没给我画例子”“这不是一张图”）时，先对照他正在看的那一页的源码："
    "确实没有，就直接承认，并调用 lecture_board 去补或去改，不要辩解，也不要把没有的东西说成有。"
    "scene 的 boxes 是并排摆的方框；scene 的 graph 才是顶点和边连成的图，nodes 是顶点，edges 是边，"
    "label 是边上的权重。学习者要的是图、树这类由边连接的结构，而页面上只有 boxes 时，"
    "在 request 里写明：把这一页的示意图改成用 graph 画的图，列出每个顶点和每条边的方向与权重。"
    "boxes、graph、scene 这些是源码里的字段名，只写在 request 里，"
    "对学习者说话时说“方框”“图”“示意图”。"
)
COURSEWARE_CHANGED_NOTE = (
    "课件有改动，现在一共 {count} 页，页码和标题是：{titles}。"
    "这份页码和标题列表为准。下面是新增或改过的页的源码：\n{pages}\n"
    "学习者要的改动如果在这些源码里看不到，就如实说还没有改成，再调用 lecture_board 说清楚要什么，"
    "不要说已经改好了。"
)
POSITION_NOTE = (
    "学习者现在看到的是课件第 {number} 页《{title}》（共 {count} 页），"
    "这一页的讲解共 {total} 步，已经讲了 {done} 步{held}。这一页的源码：{shows}"
)
# Said of the narrated page in the note above when the learner turned to another by hand.
AWAY_NOTE = "，这是学习者自己翻到的，讲课还停在第 {number} 页《{title}》"
# A page record ran from 100 to 1100 characters in a nine-page lecture on the
# test site; only a page of code or one with a drawn figure comes near this.
PAGE_SOURCE_CHARS = 6000
# The model saying that the lecture begins. On the test site it once answered
# a request to be taught with these words and no call: nothing had been handed over, no page
# ever came, and the learner was left waiting for a lecture that was not being made.
START_PROMISE = re.compile(
    r"开讲|开始讲|这就讲|马上讲|准备[^。！？]{0,6}课|黑板[^。！？]{0,4}写好"
    r"|\b(?:let['’]s|we['’]ll|I['’]ll) (?:begin|start)\b",
    re.I,
)
COURSE_PROMISE = re.compile(r"开始(?:做|制作|准备)[^。！？；，,]{0,24}(?:课件|讲课)")
KEEP_START_PROMPT = (
    "你刚才对学习者说要开讲或制作课件，但这一轮没有调用工具，课还不会开始。"
    "按接手指南，有可直接沿用的成果就调用 get_task；否则调用 send_message，"
    "message 把主题和学习者的情况写完整；"
    "调用时这一轮不要再说话。如果确实还不能开讲，用一句话告诉学习者还差什么。"
)
KEEP_PROMISE_PROMPT = (
    "你刚才说要处理课件，或说内容已经在黑板上，但这一轮没有调用任何讲课工具。"
    "根据学习者的要求选择操作：明确要删指定页时调用 lecture_delete_pages；"
    "要整份换成新主题时调用 send_message，省略 context_id 和 task_id；"
    "要翻页时调用 lecture_control 的 goto；要补充或改页时调用 lecture_board，request 写完整。"
    "调用时这一轮不要再说话。"
    "如果确实已经在上面，或者不需要动黑板，整条回复只写 <answer>。"
)


def _turn(step: dict[str, Any]) -> int:
    """Which of the Task's requests wrote this step: 0 is the lecture, later ones follow-ups."""
    turn = step.get("turn", 0)
    # A number that crossed JSON may arrive as a float.
    if isinstance(turn, bool) or not isinstance(turn, (int, float)) or turn <= 0:
        return 0
    return int(turn)


def _step_slot(step: dict[str, Any]) -> tuple[int, str, str, int]:
    """Identify one step's position within a single backend request."""
    return (
        _turn(step),
        str(step.get("requestId") or ""),
        str(step["pageId"]),
        int(step["step"]),
    )


@dataclass
class NarrationStepEndFrame(ControlFrame):
    """Follows a step's speech through the TTS and the output: it arrives once that is out."""

    step_id: str = ""


@dataclass
class _Track:
    """One Task's narration and how much of it has been said."""

    key: tuple[str, str]
    context_id: str | None = None
    prepared_through: int = -1
    html_id: str = ""
    version: int = 0
    html_pages: tuple[str, ...] | None = None
    steps: list[dict[str, Any]] = field(default_factory=list)
    spoken: set[str] = field(default_factory=set)
    complete: bool = False
    keep_script_on_failure: bool = False
    # The learner went on to another lecture: nothing more of this one is said.
    left: bool = False
    # What the model is told of each page, by page id: the record the page was drawn from,
    # or what it shows in words when the page carries no record.
    shows: dict[str, str] = field(default_factory=dict)
    titles: dict[str, str] = field(default_factory=dict)
    # How many sentences of a step had been heard when it was cut, by step id.
    # A step said again from its first word each time the learner spoke was heard three times
    # over on the test site, in a voice that reads no sentence the same way twice.
    heard: dict[str, int] = field(default_factory=dict)

    def left_of(self, step: dict[str, Any]) -> tuple[str, int]:
        """What of a step is still to be said, and how many of its sentences that leaves out.
        A question is always asked whole."""
        parts = _SENTENCE.findall(step["text"])
        if step.get("choice") or len(parts) < 2:
            return step["text"], 0
        heard = min(self.heard.get(step["id"], 0), len(parts) - 1)
        return "".join(parts[heard:]), heard

    def next(self, after: str | None = None) -> dict[str, Any] | None:
        """The first step not yet said, passing over the step ``after`` that is being said.

        Steps written for the Task's latest request go first: the learner asked for them
        after the lecture had begun.
        """
        if self.left:
            return None
        pending = [s for s in self.steps if s["id"] not in self.spoken and s["id"] != after]
        if not pending:
            return None
        newest = max(_turn(s) for s in pending)
        if newest <= self.prepared_through:
            # Prepared requests were never heard. Teach their pages in board order.
            place = {page: index for index, page in enumerate(self.page_order())}
            return min(pending, key=lambda s: (place.get(s["pageId"], len(place)), s["step"]))
        return next(s for s in pending if _turn(s) == newest)

    def question(self, step_id: str) -> dict[str, Any] | None:
        return next((s for s in self.steps if s["id"] == step_id and s.get("choice")), None)

    def reach(self) -> int:
        """The latest request any of the steps was written for."""
        return max((_turn(step) for step in self.steps), default=0)

    def page_order(self) -> Sequence[str]:
        if self.html_pages is not None:
            return self.html_pages
        return list(self.titles) or self.pages()

    def pages(self) -> list[str]:
        return list(dict.fromkeys(step["pageId"] for step in self.steps))


# On the test site a learner asked for a page's picture to be made a real graph;
# the page came back with its words rewritten, saying the picture had changed, and with no
# picture at all. Comparing the whole record called that a change. A request about a picture
# is held to the picture.
PICTURE_WORDS = re.compile(
    r"图|画|示意|动画|演示|diagram|draw|illustrat|picture|animation|demo", re.I
)
PICTURE_FIELDS = (
    "scene",
    "figure",
    "demo",
    "plot",
    "flow",
    "forces",
    "circuit",
    "lens",
    "light",
)


def picture_of(source: str) -> str:
    """The part of a page's record that is its picture; the whole record if it is not JSON."""
    try:
        record = json.loads(source)
    except json.JSONDecodeError:
        return source
    if isinstance(record, dict):
        kept = {name: record[name] for name in PICTURE_FIELDS if name in record}
        return json.dumps(kept, sort_keys=True, ensure_ascii=False)
    else:
        return source


@dataclass
class _Asked:
    """A request for the board, with how the board stood when it was made."""

    key: tuple[str, str]
    resume_from_pause: bool
    reach: int
    change: bool
    page: str
    title: str
    source: str
    pages: frozenset[str]
    steps: int
    # The request was for the page's picture: then it is the picture that must differ.
    about_picture: bool = False
    # The backend has been seen at work on it: only then does being complete mean it ended.
    working: bool = False


@dataclass
class _PageDeletion:
    agent: str
    context_id: str
    html_id: str
    page_ids: frozenset[str]
    notify_at: float | None
    task_id: str | None = None
    request_id: str | None = None


def invalid_board_identifier(arguments: Mapping[str, Any]) -> str | None:
    for name in ("context_id", "task_id"):
        if name in arguments:
            value = arguments[name]
            if not isinstance(value, str) or not value.strip():
                return name
    return None


def unconfirmed_board_result(result: Mapping[str, Any], language: str = "zh") -> dict[str, Any]:
    return {
        **result,
        "message": "Board update unconfirmed. Keep the question and progress. Do not retry."
        if language == "en"
        else "暂时没有收到补板回执。保留原题和讲课进度，请勿自动重试。",
    }


@dataclass
class _Deck:
    number: int
    agent: str
    context_id: str | None
    html_id: str
    title: str
    tracks: list[_Track]


@dataclass(kw_only=True)
class _Interlude:
    call_id: str
    context_id: str | None
    task_id: str | None
    resume_track: _Track
    resume_page: str
    agent: str
    was_held: bool
    question: tuple[_Track, str] | None
    control_sequence: int
    from_prepared_offer: bool = False
    replaced_interlude: bool = False
    tracks: dict[tuple[str, str], _Track] = field(default_factory=dict)
    pending: dict[tuple[str, str], NarrationUpdated] = field(default_factory=dict)
    followup_calls: set[str] = field(default_factory=set)
    followup_tasks: dict[str, str] = field(default_factory=dict)
    in_order: bool = False
    received: bool = False
    state: str | None = None
    accepted: bool = False
    started: bool = False

    def matches_context(self, agent: str, context_id: str | None) -> bool:
        return self.agent == agent and context_id is not None and self.context_id == context_id

    def matches_task(self, key: tuple[str, str], context_id: str | None) -> bool:
        return (
            self.agent == key[0]
            and (self.task_id is None or self.task_id == key[1])
            and (self.context_id is None or self.context_id == context_id)
            and (key[0], context_id) != (self.resume_track.key[0], self.resume_track.context_id)
        )


@dataclass(kw_only=True)
class _PreparedContext:
    origin_epoch: int
    tasks: dict[str, PreparedReport] = field(default_factory=dict)
    consumed_tasks: set[str] = field(default_factory=set)
    # The dialogue may replay an earlier revision after a later live report.
    seen_reports: set[tuple[str, str, str, str]] = field(default_factory=set)
    offered: bool = False
    declined: bool = False
    live: bool = False


@dataclass
class _BoardCall:
    sequence: int
    at: float
    agent: str | None


@dataclass
class _Speech:
    """What is with the TTS right now: a step, or the verdict on a learner's choice."""

    track: _Track
    step: dict[str, Any]
    identity: str
    pushed_at: float
    verdict: dict[str, Any] | None = None
    cued: bool = False
    # The learner asked for this step in words: a page, a page again, or more on the board.
    asked: bool = False
    # When its first word sounded: infinity while that is still to come, None when it cannot
    # be told from the words before it. Then the characters said before the step's own
    # words, and how many of the step's sentences were left out as heard before.
    began: float | None = None
    lead_chars: int = 0
    skipped: int = 0


_LINES = {
    "zh": {
        "pause": PAUSE_LINE,
        "start_failed": "这次没能开讲，请再试一次。",
        "start_unknown": "开课请求尚未确认，我先不重复提交。",
        "resume_question": RESUME_QUESTION,
        "redraw_question": REDRAW_QUESTION,
        "stop": STOP_LINE,
        "last_page": LAST_PAGE_LINE,
        "skip": SKIP_LEAD,
        "goto": GOTO_LEAD,
        "show": SHOW_LINE,
        "meanwhile": MEANWHILE_LINE,
        "arrived": ARRIVED_LINE,
        "return": RETURN_LINE,
        "switch_resume": SWITCH_RESUME_LEAD,
        "switch_replay": SWITCH_REPLAY_LEAD,
        "end": END_LINE,
        "more": MORE_LINE,
        "stall": STALL_LINE,
        "not_changed": NOT_CHANGED_LINE,
        "nothing_changed": NOTHING_CHANGED_LINE,
        "nothing_added": NOTHING_ADDED_LINE,
        "nudge": NUDGE_LINE,
        "on_its_way": ON_ITS_WAY_LINE,
        "board": BOARD_LINE,
        "material_prompt": MATERIAL_PROMPT,
        "courseware_note": COURSEWARE_NOTE,
        "courseware_changed_note": COURSEWARE_CHANGED_NOTE,
        "position_note": POSITION_NOTE,
        "away_note": AWAY_NOTE,
        "outcome_note": OUTCOME_NOTE,
        "keep_start_prompt": KEEP_START_PROMPT,
        "keep_promise_prompt": KEEP_PROMISE_PROMPT,
        "delete_error": "后台未能处理这次删页。",
        "delete_missing": "请指定要删除的页码。",
        "not_synced": "当前课件页还未同步。",
        "not_editable": "当前没有可编辑的课件。",
        "order_pending": "当前课件页序还未同步。",
        "confirm_delete": "请确认要删除的课件页码。",
        "keep_one": "课件至少要保留一页。",
        "deleting": "这次删页仍在处理中。",
        "previous_delete": "上一次删页仍在处理中。",
        "queued": "删页还在队列里处理，删完我会告诉你。",
        "unconfirmed": "还没确认删页结果，请看课件。",
        "last_pending": "完整课件仍在生成，最后一页还没就绪。",
        "board_error": "后台未能处理这次补板。",
        "interlude_unavailable": "当前无法插播预备内容。",
        "interlude_error": "后台未能处理这次预备插播。",
        "decline": "好，先不放黑板，要接着讲随时叫我。",
        "right": "答对了。",
        "wrong": "不是这个。",
        "supplement": "刚才聊的补充内容",
        **LEADS,
    },
    "en": {
        "pause": "Let's pause here. Tell me when you're ready to continue.",
        "start_failed": "I couldn't start the lesson. Please try again.",
        "start_unknown": "The lesson request is still unconfirmed. I won't send it again.",
        "resume_question": "Shall I continue?",
        "redraw_question": "I couldn't retrieve those notes. Shall I draw them again?",
        "stop": "Let's stop here for today.",
        "last_page": "That's the last page. We'll finish here.",
        "skip": "Let's skip the rest of this page and move on.",
        "goto": "Let's go straight to {title}.",
        "show": "Here's {title}. Take a look and tell me when you'd like to hear more.",
        "meanwhile": "That page needs a little more time. Let's keep going.",
        "arrived": "The page you asked for is ready. Let's look at it now.",
        "return": "Let's pick up where we left off.",
        "switch_resume": "Let's switch to {title} and continue.",
        "switch_replay": "Let's start {title} from the beginning.",
        "end": "That wraps up the lecture. You can ask a question or revisit any page.",
        "more": "That's it for this section. Any questions?",
        "stall": "I'm still preparing the next page. One moment.",
        "not_changed": (
            "The original page hasn't changed. I put the new material on a separate page."
        ),
        "nothing_changed": "I couldn't change that page. What would you like me to change?",
        "nothing_added": "I couldn't add that to the board. Could you rephrase your request?",
        "nudge": "Tap an option, say your choice, or say skip.",
        "on_its_way": "I'm adding that to the board now.",
        "board": "Let me get the board ready.",
        "material_prompt": (
            "The learner uploaded {name} ({chars} characters). It starts with: {opening}. "
            "Briefly acknowledge the upload without inventing details. Ask once for any "
            "missing grade and prior knowledge. Do not call tools this turn. After their "
            "reply, call send_message in English to teach from the upload. Include known "
            "details, say to start directly without further questions, and omit the "
            "material itself. It is attached automatically."
        ),
        "courseware_note": (
            "There are {count} pages. Page sources follow. The say fields are narration, "
            "scene describes the diagram. Use these sources when answering, without "
            "reading field names. Use lecture_control goto to narrate a page, show to "
            "display it silently. Use lecture_board for missing content or changes. Only "
            "claim a change once the source shows it. Use graph for connected vertices and "
            "edges, boxes for separate blocks.\n{pages}"
        ),
        "courseware_changed_note": (
            "Updated deck of {count} pages: {titles}. Verify changes against the new "
            "sources below before claiming success. Use lecture_board for missing "
            "changes.\n{pages}"
        ),
        "position_note": (
            "The learner sees page {number} of {count}, {title}. Narrated {done} of "
            "{total} steps{held}. Source: {shows}"
        ),
        "away_note": (
            ". The learner navigated independently. Narration remains on page {number}, {title}"
        ),
        "outcome_note": (
            "The board request was checked: {outcome}. Report this outcome accurately."
        ),
        "keep_start_prompt": (
            "You promised to start but called no tool. Silently call get_task for usable "
            "prepared work or send_message with the topic and learner profile. If blocked, "
            "explain what is missing."
        ),
        "keep_promise_prompt": (
            "You announced a board action but called no tool. Silently call "
            "lecture_delete_pages, lecture_control, lecture_board or send_message for a "
            "new topic as appropriate. Reply only <answer> if no action is needed."
        ),
        "delete_error": "I couldn't delete that page.",
        "delete_missing": "Which page should I delete?",
        "not_synced": "The pages haven't synced yet.",
        "not_editable": "There's no editable deck right now.",
        "order_pending": "The page order hasn't synced yet.",
        "confirm_delete": "Please check the page number to delete.",
        "keep_one": "The deck needs at least one page.",
        "deleting": "That deletion is still in progress.",
        "previous_delete": "The previous deletion is still in progress.",
        "queued": "The deletion is queued. I'll let you know when it's done.",
        "unconfirmed": "I can't confirm the deletion yet. Please check the deck.",
        "last_pending": "The last page isn't ready yet.",
        "board_error": "I couldn't update the board.",
        "interlude_unavailable": "The prepared material isn't available right now.",
        "interlude_error": "I couldn't play the prepared material.",
        "decline": "I'll leave it off the board. Tell me when you're ready to continue.",
        "right": "That's right.",
        "wrong": "Not this one.",
        "supplement": "The topic we just discussed",
        "resume": "Let's continue.",
        "next": "Let's look at the next page.",
        "previous": "Let's go back one page.",
        "repeat": "Let's go over this page again.",
    },
}


class LectureNarrator(FrameProcessor):
    """Narrate lecture steps through ``tts`` and tell the page which step is being said.

    Place it after the output transport: there it sees the learner's speech, the model's
    replies and each step's end marker in the order the audio left. ``emit`` sends one RTVI
    server message; ``user_aggregator`` takes the context notes about a pending question.
    """

    def __init__(
        self,
        *,
        narration: Narration,
        conversation_language: str = "zh",
        tts: FrameProcessor,
        user_aggregator: FrameProcessor,
        emit: Callable[[dict[str, Any]], Awaitable[None]],
        llm: LLMService[Any] | None = None,
        delegate: SessionDelegate | Callable[[FunctionCallParams], Awaitable[None]] | None = None,
        context_of: Callable[[tuple[str, str]], str | None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        duck: bool = True,
        lectures: Callable[[str], bool] | None = None,
        said: Mapping[tuple[str, str], Sequence[str]] | None = None,
        held: bool = True,
        playback_wait: Sequence[str] = (),
        remember: Callable[[dict[tuple[str, str], list[str]]], Awaitable[None]] | None = None,
        courses: Sequence[str] = (),
        course_names: Mapping[str, Sequence[str]] | None = None,
        course_titles: Mapping[str, str] | None = None,
        notify_context_state: Callable[[str, str], None] | None = None,
        observe_output: Callable[[str], None] | None = None,
        set_session_context: Callable[[str, str | None], None] | None = None,
        **kwargs: Any,
    ):
        """``delegate`` runs an A2A tool call against the backend and ``context_of``
        gives a Task's Context; with both, the learner can ask for more on the board."""
        super().__init__(**kwargs)
        self._language = "en" if conversation_language.startswith("en") else "zh"
        self._lines = _LINES[self._language]
        self._narration, self._tts, self._user_aggregator = narration, tts, user_aggregator
        self._llm = llm
        self._emit, self._clock = emit, clock
        self._delegate, self._context_of = delegate, context_of
        self._delegate_accepts_metadata = False
        if delegate is not None:
            self._delegate_accepts_metadata = any(
                param.kind == Parameter.VAR_KEYWORD
                or (
                    param.name == "metadata"
                    and param.kind in {Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY}
                )
                for param in signature(delegate).parameters.values()
            )
        self._notify_context_state = notify_context_state
        self._busy_contexts: set[tuple[str, str]] = set()
        self._observe_output = observe_output
        self._set_session_context = set_session_context
        self._retrying_start = False
        self._opening_task: tuple[str, str] | None = None
        self.opening_topic: str | None = None
        self.opening_reply = ""
        self.opening_retry = False
        # A file the learner uploaded, as (name, text), until a delegation has carried it.
        self._material: tuple[str, str] | None = None
        # The active main lecture's resolved visual identity, shared with Voice Intent preparation.
        self._course_theme: ThemeName | None = None
        self._course_art_direction: dict[str, Any] | None = None
        self._course_theme_version: int = -1
        self._course_theme_deck: tuple[str, str | None, str] | None = None
        # The courses the deployment offers, and those of them the learner loaded.
        self._courses: tuple[str, ...] = tuple(courses)
        self._loaded: tuple[str, ...] = ()
        self._course_names: Mapping[str, Sequence[str]] = course_names or {}
        self._course_titles: Mapping[str, str] = course_titles or {}
        # Whether the page has been told to play quietly, and when to tell it otherwise.
        self._duck, self._ducked, self._unduck_at = duck, False, float("inf")
        # Whether an agent can answer a delegation with a lecture, and the agent last delegated
        # to. A wait for anything else is not this processor's to fill with talk of a board.
        self._lectures: Callable[[str], bool] | None = lectures
        self._asked_of: str | None = ""
        # The learner is making a sound right now; and until when that is still being weighed.
        self._heard, self._heard_until = False, 0.0
        # The step whose end arrived last, and when: (track, step id, time).
        self._just_said: tuple[_Track, dict[str, Any], float] | None = None
        self._tracks: dict[tuple[str, str], _Track] = {}
        self._active_tracks: dict[tuple[str, str], _Track] = {}
        self._interlude: _Interlude | None = None
        self._abandoned_calls: dict[str, tuple[str, str]] = {}
        self._abandoned_tasks: dict[tuple[str, str], None] = {}
        self._formal_calls: dict[str, tuple[int, int]] = {}
        self._formal_call_order = itertools.count(1)
        self._confirmed_formal_order = 0
        self._last_stop_sequence = 0
        self._formal_selection = bool(said)
        self._formal_updates: dict[tuple[str, str], NarrationUpdated] = {}
        self._main_context: tuple[str, str] | None = None
        self._previous_deck: tuple[str, str] | None = None
        self._lecture_epoch = 0
        self._prepared: dict[tuple[str, str], _PreparedContext] = {}
        self._live_prepared_contexts: set[tuple[str, str]] = set()
        self._prepared_seq = 0
        self._prepared_invited: tuple[str, str] | None = None
        self._prepared_invited_was_resume = False
        self._redraw_invited = False
        self._pending_redraw_prompt = False
        # A conversation that is continued (the page was reloaded, the line
        # dropped, the learner hung up and came back) finds its lecture again: what had been
        # said of each Task counts as said, and nothing more is said until the learner asks.
        # Without this the pages stayed on screen with no lecture behind them, so "turn to
        # page 15" failed and "go on from that part" made the whole lecture again.
        self._resumed = {key: set(ids) for key, ids in (said or {}).items()}
        self._remember = remember
        # The page titles last given to the model as the lecture's contents.
        self._outlined: tuple[str, ...] = ()
        # The page ids of the board in the order it shows them, as last published.
        self._board_order: list[str] = []
        # A selected page anchors playback until the learner asks for new material.
        self._in_order = False
        self._order_from: str | None = None
        self._stopped = False
        self._subscription: Subscription[NarrationUpdated] | None = None
        self._tick: asyncio.Task | None = None
        self._speech: _Speech | None = None
        # The step after the one being said, already with the TTS so that it follows at once.
        self._ahead: _Speech | None = None
        self._awaiting: tuple[_Track, dict[str, Any]] | None = None
        self._suspended_question: tuple[_Track, str] | None = None
        self._position: tuple[_Track, str] | None = None
        # The page the learner turned to, while it is not the narrated one: its title, and
        # its (htmlId, pageId) when the page named it.
        self._view: str | None = None
        self._view_id: tuple[str, str] | None = None
        self._asked: _Asked | None = None
        self._deletion: _PageDeletion | None = None
        self._deleted_pages: dict[tuple[str, str], set[str]] = {}
        # Some gateways cut every long connection after a few minutes. The page
        # then reconnects by itself, and a lecture that stopped until asked would stop each time.
        self._rejoin_held = bool(playback_wait) or held
        self._hold = bool(self._resumed) and self._rejoin_held
        self._restored_question = tuple(playback_wait[1:]) if len(playback_wait) == 4 else ()
        self._quiz_paused = playback_wait[:1] == ["paused"]
        self._control_sequence = 0
        self._offer_resume = False
        self._resume_invited = playback_wait[:1] == ["consent"]
        self._consent_pending = self._resume_invited or playback_wait[:1] == ["interrupted"]
        self._reply_asks_question = False
        self._bot_speaking = self._user_speaking = False
        self._waiting_for_first_output = False
        self._pending_replies: set[int] = set()
        self._output_replies: deque[int] = deque()
        # A choice tapped while something was still being said; taken when that is over.
        self._queued_option: int | None = None
        # A verdict to say once the model's words on that round have been dropped.
        self._due: tuple[_Track, dict[str, Any], str, dict[str, Any]] | None = None
        # A confirmation to say on its own, and words that open the next step.
        self._line: str | None = None
        self._line_at = 0.0
        self._line_context: tuple[str, str] | None = None
        self._lead: str | None = None
        # A lecture tool was called: what the model said on that round is not to be heard.
        self._flush = False
        self._flush_at = 0.0
        self._calls: set[str] = set()
        self._mixed_control_calls: set[str] = set()
        self._await_reply = False
        self._reply_deadline = 0.0
        self._not_before = 0.0
        self._expect_until = 0.0
        self._interjected = False
        # Which Task and which of its requests the last step said belonged to.
        self._thread: tuple[tuple[str, str], int] | None = None
        # More was asked for on the board and has not been said yet; and whether the lecture
        # went on without it.
        self._asked_for_more = self._went_on = False
        # The step told next is one the learner asked for in words: the page shows it, also
        # to a learner who had turned to another page.
        self._on_request = False
        # The lecture has been closed once already; and since when it has had nothing to say
        # while more is still being made.
        self._ended_before = False
        self._stalled_at: float | None = None
        # When to remind the learner that the question on the page is waiting for them.
        self._nudge_at: float | None = None
        # When the output last started or stopped sounding, and the steps already said twice
        # because the first time made no sound.
        self._sound_at = 0.0
        self._resaid: set[str] = set()
        self._model_reply_parts: list[str] | None = None
        self._assistant_model_reply: ContextVar[str] = ContextVar(
            "assistant_model_reply", default=""
        )
        self._reply_unchecked = False
        self._delegated = False
        # A tool was called on this learner turn: what the model said was not said idly.
        self._acted = False
        # The intent tags of the model's replies in this learner turn.
        self._tags: set[str] = set()
        self._bridges = itertools.cycle(
            ("Let’s continue.", "Back to where we were.", "Let’s pick up here.")
            if self._language == "en"
            else BRIDGES
        )
        self._wait_lines = itertools.cycle(
            ("I’ll get the lesson ready.", "One moment while I set up the board.")
            if self._language == "en"
            else WAIT_LINES
        )
        # A delegation was made and the learner has heard nothing since their turn ended.
        self._delegated_at: float | None = None
        self._board_call_sequence = 0
        self._pending_board_calls: dict[str, _BoardCall] = {}
        self._accepted_board_call: _BoardCall | None = None
        self._bot_spoke = False
        self._state = "idle"
        self._shown = "idle"
        # Whether pages are still being written and how many are there, as the page was told.
        self._written: tuple[bool, int] | None = None
        self._closed = False
        if isinstance(user_aggregator, LLMUserAggregator):
            self.sync_prepared_messages(user_aggregator.messages)

    # ---- what other processors may ask ----

    def owns(self, key: tuple[str, str]) -> bool:
        """Whether playback owns this Task, including while its first script is pending."""
        status = self._task_state(key)
        if self._stopped or key in self._abandoned_tasks or status in UNPLAYABLE_TASK_STATES:
            return False
        track = self._tracks.get(key)
        if track is not None:
            return not track.left and (
                bool(track.html_id) or (status != "completed" and not track.complete)
            )
        if key in self._resumed:
            return True
        interlude = self._interlude
        if interlude is not None and interlude.accepted and interlude.agent == key[0]:
            received = (
                interlude.state
                if key[1] == interlude.task_id
                else (interlude.followup_tasks.get(key[1]))
            )
            if received is not None or key[1] == interlude.task_id:
                return (status or received) not in REQUIRES_PROCESSING
        return self._asked is not None and self._asked.key == key and status != "completed"

    def owns_context(self, agent: str, context_id: str) -> bool:
        """Whether the narrator still needs this Context for lecture playback."""
        return (agent, context_id) in self._busy_contexts

    def _set_track_active(self, track: _Track, active: bool) -> None:
        track.left = not active
        if active:
            self._active_tracks[track.key] = track
        else:
            self._active_tracks.pop(track.key, None)

    def _sync_context_state(self) -> None:
        occupied: set[tuple[str, str]] = set()
        if not self._stopped:
            occupied.update(
                (track.key[0], track.context_id)
                for track in self._active_tracks.values()
                if track.context_id is not None and not self.finished(track.key)
            )
            interlude = self._interlude
            if interlude is not None:
                if interlude.resume_track.context_id is not None:
                    occupied.add((interlude.resume_track.key[0], interlude.resume_track.context_id))
                if interlude.context_id is not None:
                    occupied.add((interlude.agent, interlude.context_id))
        changed = occupied ^ self._busy_contexts
        self._busy_contexts = occupied
        if self._notify_context_state is not None:
            for agent, context_id in sorted(changed):
                self._notify_context_state(agent, context_id)

    def _task_state(self, key: tuple[str, str]) -> str | None:
        return self._narration.backend.task_state(*key) if self._narration is not None else None

    async def flush_task_events(self) -> None:
        """Wait for backend artifacts to reach playback before reporting tool results."""
        if self._narration is not None:
            await self._narration.flush()
        if self._subscription is not None:
            await self._subscription.flush()

    def finished(self, key: tuple[str, str]) -> bool:
        track = self._tracks.get(key)
        if track is None or self._stopped:
            return True
        busy = any(s is not None and s.track is track for s in (self._speech, self._ahead))
        busy = busy or (self._due is not None and self._due[0] is track)
        waiting = (self._awaiting is not None and self._awaiting[0] is track) or (
            self._suspended_question is not None and self._suspended_question[0] is track
        )
        over = track.complete or track.left
        return over and track.next() is None and not busy and not waiting

    @property
    def active(self) -> bool:
        """Whether there is narration left to say or a question left to answer."""
        return (
            self._speech is not None
            or self._due is not None
            or self._awaiting is not None
            or (
                not self._stopped
                and any(track.next() is not None for track in self._active_tracks.values())
            )
        )

    # ---- narration arriving ----

    async def _on_narration(self, update: NarrationUpdated) -> None:
        if update.data is None:
            logger.warning("Narration could not be read: {}", update.error)
            return
        key = (update.agent, update.task_id)
        context_id = update.context_id or (self._context_of(key) if self._context_of else None)
        context = (update.agent, context_id)
        track = self._tracks.get(key)
        status = self._task_state(key)
        deletion = self._deletion
        confirms_deletion = (
            deletion is not None
            and (deletion.task_id is None or deletion.task_id == update.task_id)
            and (deletion.agent, deletion.context_id) == context
            and deletion.html_id == update.data.get("htmlId")
            and deletion.page_ids.issubset(update.data.get("deletedPageIds", ()))
        )
        if key in self._abandoned_tasks:
            if status in REQUIRES_PROCESSING and track is not None:
                self._abandoned_tasks.pop(key, None)
            return
        if status in UNPLAYABLE_TASK_STATES:
            if confirms_deletion and deletion is not None:
                board = (update.agent, deletion.html_id)
                known = self._deleted_pages.setdefault(board, set())
                known.update(update.data["deletedPageIds"])
                await self._remove_deleted_pages(board, known, context_id, update.task_id)
                await self._save_said()
                await self._publish_courseware(outline=True)
            return
        interlude = self._interlude
        if (
            interlude is not None
            and not interlude.received
            and interlude.matches_task(key, context_id)
        ):
            interlude.pending[key] = update
            if len(interlude.pending) > LATE_TASK_LIMIT:
                del interlude.pending[next(iter(interlude.pending))]
            if interlude.task_id is not None and interlude.context_id is None:
                interlude.context_id = context_id
                self._sync_context_state()
            return
        in_interlude = interlude is not None and interlude.matches_context(*context)
        if (
            in_interlude
            and interlude is not None
            and (
                not interlude.accepted
                or (
                    update.task_id != interlude.task_id
                    and update.task_id not in interlude.followup_tasks
                )
            )
        ):
            if (
                interlude.accepted
                and confirms_deletion
                and deletion is not None
                and deletion.request_id is not None
            ):
                interlude.followup_tasks[key[1]] = status or ""
            else:
                if interlude.followup_calls or self._formal_calls:
                    interlude.pending[key] = update
                    if len(interlude.pending) > LATE_TASK_LIMIT:
                        del interlude.pending[next(iter(interlude.pending))]
                return
        is_main = self._main_context is not None and context == self._main_context
        if (
            track is None
            and key not in self._resumed
            and not ((is_main and not self._stopped) or in_interlude)
        ):
            if self._formal_calls:
                self._formal_updates[key] = update
                if len(self._formal_updates) > LATE_TASK_LIMIT:
                    del self._formal_updates[next(iter(self._formal_updates))]
                return
            if self._formal_selection or self._stopped or context in self._abandoned_calls.values():
                return

        html_id = str(update.data.get("htmlId", ""))
        deleted_ids = update.data.get("deletedPageIds", [])
        board = (update.agent, html_id)
        known = self._deleted_pages.get(board, set())
        new_deletions = not known.issuperset(deleted_ids)
        known_context = (track.context_id or context_id) if track is not None else context_id
        self._consume_prepared_task(update.agent, known_context, update.task_id)
        if track is None:
            taken_up = self._resumed.pop(key, None)
            track = self._tracks[key] = _Track(key, context_id=context_id)
            deletion_only = new_deletions and not update.data["steps"]
            active = not deletion_only or not any(
                other.left and (other.key[0], other.html_id) == board
                for other in self._tracks.values()
            )
            self._set_track_active(track, active)
            if taken_up is not None:
                track.spoken = taken_up
                # A later get_task for the restored deck is a refresh, not a new lesson.
                if context_id is not None and self._main_context is None:
                    self._main_context = (update.agent, context_id)
                if self._hold:
                    await self._set_state("paused")
            elif not (is_main or in_interlude or deletion_only) and (
                update.data["steps"] or not deleted_ids
            ):
                self._main_context = (update.agent, context_id) if context_id is not None else None
                self._reset_lecture_context()
                self._clear_prepared_invitation()
                self._redraw_invited = self._pending_redraw_prompt = False
                await self._leave_other_lectures(key)
                self._hold = self._offer_resume = self._resume_invited = False
                self._stopped = self._in_order = False
                self._order_from = None
        elif track.context_id is None:
            track.context_id = context_id
        if in_interlude and interlude is not None and interlude.accepted and not track.left:
            interlude.tracks[key] = track
        had, reached = bool(track.steps), track.reach()
        previous_steps = track.steps
        # Legacy incremental board replies can carry narration alone. An opening
        # always needs its HTML, as do current publishers' version-bound steps.
        if (
            is_main
            and key != self._opening_task
            and "pageDigests" not in update.data
            and any(other.steps for other in self._active_tracks.values())
        ):
            new_steps = list(update.data["steps"])
        else:
            new_steps = update.playable_steps()
        spoken_slots = {_step_slot(step) for step in previous_steps if step["id"] in track.spoken}
        if spoken_slots:
            for step in new_steps:
                if _step_slot(step) in spoken_slots:
                    track.spoken.add(step["id"])
        for active_speech in (self._speech, self._ahead):
            if active_speech is None or active_speech.track is not track:
                continue
            slot = _step_slot(active_speech.step)
            for step in new_steps:
                if _step_slot(step) == slot and step["id"] != active_speech.step["id"]:
                    active_speech.step = step
                    break
        track.html_id = html_id
        track.prepared_through = max(track.prepared_through, update.prepared_through)
        track.version = int(update.data.get("htmlVersion", 0))
        track.html_pages = update.html_pages
        track.steps = new_steps
        track.complete = bool(update.data.get("complete"))
        if new_deletions:
            known.update(deleted_ids)
            self._deleted_pages[board] = known
        track.shows = {
            str(page["pageId"]): str(page.get("source") or page.get("shows", ""))[
                :PAGE_SOURCE_CHARS
            ]
            for page in update.data.get("pages", [])
            if isinstance(page, dict) and "pageId" in page
        }
        track.titles = {
            str(page["pageId"]): str(page.get("title", ""))
            for page in update.data.get("pages", [])
            if isinstance(page, dict) and "pageId" in page
        }
        if not track.left and not in_interlude:
            deck = self._deck_tracks(track)
            if len(deck) == 1 or all(other.version for other in deck):
                current = max(deck, key=lambda other: other.version)
                self._board_order = [page for page in current.page_order() if page not in known]
            self._record_course_theme(
                update.data,
                deck_key=(track.key[0], track.context_id, track.html_id),
                version=track.version,
                deck_max_version=max((other.version for other in deck), default=0),
            )
        if not in_interlude and self._in_order and self._order_from in self._board_order:
            before = self._board_order[: self._board_order.index(self._order_from)]
            track.spoken.update(step["id"] for step in track.steps if step["pageId"] in before)
        if known:
            await self._remove_deleted_pages(board, known, context_id, update.task_id)
            if new_deletions:
                await self._save_said()
        else:
            await self._refresh_question(track)
        if self._restored_question and self._restored_question[:2] == key:
            if question := track.question(self._restored_question[2]):
                self._restored_question = ()
                self._hold = self._quiz_paused
                self._awaiting = (track, question)
                await self._cue_step(track, question, asked=False)
                await self._ask(question)
                await self._set_state("paused" if self._hold else "waiting")
        self._sync_context_state()
        await self._check_what_was_asked(track)
        if not track.left and track.steps and (not had or track.reach() > reached):
            # The pages a delegation was waited for have arrived.
            self._expect_until = 0.0
        await self._publish_courseware(outline=track.complete and not track.left)

    def _is_writing_courseware(self) -> bool:
        return any(
            not track.complete and self._task_state(track.key) not in TERMINAL
            for track in self._active_tracks.values()
        )

    async def _publish_courseware(self, *, outline: bool) -> None:
        pages = self._pages()
        # A lecture is listened to while its later pages are still being made,
        # so the page says that more is coming rather than leaving the learner to guess
        # whether the pages in front of them are the whole lecture.
        written = (self._is_writing_courseware(), len(pages))
        if written != self._written:
            self._written = written
            await self._emit(
                {"type": "lecture_writing", "writing": written[0], "pages": written[1]}
            )
        if not outline:
            return
        english = self._language == "en"
        titles = [
            f"{number}. {title}" if english else f"{number}.《{title}》"
            for number, (_, _, title) in enumerate(pages, 1)
        ]
        listed = tuple(
            f"{title}{': ' if english else '：'}{shown.shows.get(page, '')}"
            for title, (shown, page, _) in zip(titles, pages, strict=True)
        )
        if listed != self._outlined:
            # Told once the pages are all there. A follow-up that adds or changes pages is told
            # as those pages only: the whole courseware again each time would crowd the context.
            if self._outlined:
                note = self._lines["courseware_changed_note"].format(
                    count=len(listed),
                    titles=(", " if english else "，").join(titles),
                    pages="\n".join(line for line in listed if line not in self._outlined),
                )
            else:
                note = self._lines["courseware_note"].format(
                    count=len(listed), pages="\n".join(listed)
                )
            self._outlined = listed
            await self._user_aggregator.queue_frame(
                LLMMessagesAppendFrame(messages=[{"role": "developer", "content": note}])
            )

    async def _remove_deleted_pages(
        self,
        board: tuple[str, str],
        deleted: set[str],
        context_id: str | None,
        task_id: str,
    ) -> None:
        def removed(track: _Track, page_id: str) -> bool:
            return (track.key[0], track.html_id) == board and page_id in deleted

        for track in self._tracks.values():
            if (track.key[0], track.html_id) != board:
                continue
            for page_id in deleted:
                track.titles.pop(page_id, None)
                track.shows.pop(page_id, None)
            stale = {step["id"] for step in track.steps if step["pageId"] in deleted}
            if stale:
                track.steps = [step for step in track.steps if step["id"] not in stale]
                track.spoken.difference_update(stale)
                for identity in stale:
                    track.heard.pop(identity, None)

        if self._position is not None and removed(*self._position):
            self._position = None
        if (
            self._view_id is not None
            and self._view_id[0] == board[1]
            and self._view_id[1] in deleted
        ):
            self._view = self._view_id = None
        if self._just_said is not None and removed(
            self._just_said[0], self._just_said[1]["pageId"]
        ):
            self._just_said = None
        if self._due is not None and removed(self._due[0], self._due[1]["pageId"]):
            self._due = None
        for track in self._tracks.values():
            if (track.key[0], track.html_id) == board:
                await self._refresh_question(track)
        if self._speech is not None and removed(self._speech.track, self._speech.step["pageId"]):
            await self._interrupt()
            self._on_request = False
            self._queued_option = None
        pending = self._deletion
        if (
            pending is not None
            and (pending.agent, pending.html_id) == board
            and pending.context_id == context_id
            and pending.page_ids <= deleted
            and (pending.task_id is None or pending.task_id == task_id)
        ):
            self._deletion = None
            self._deletion_notice(
                pending,
                (
                    "Deleted one page."
                    if len(pending.page_ids) == 1
                    else f"Deleted {len(pending.page_ids)} pages."
                )
                if self._language == "en"
                else f"已删除 {len(pending.page_ids)} 页。",
                self._clock(),
            )

    def _deletion_notice(self, pending: _PageDeletion, line: str, now: float) -> None:
        self._line, self._line_at = line, now
        self._line_context = (pending.agent, pending.context_id)

    def _discard_deletion(self) -> None:
        self._deletion = None
        if self._line_context is not None:
            self._line = self._line_context = None

    @property
    def _waiting_for_deletion(self) -> bool:
        return self._deletion is not None and self._deletion.notify_at is not None

    async def _refresh_question(self, track: _Track) -> None:
        if self._suspended_question is not None:
            suspended_track, step_id = self._suspended_question
            if suspended_track is track and track.question(step_id) is None:
                self._suspended_question = None
            elif (
                suspended_track is not track
                and (track.key[0], track.html_id)
                == (suspended_track.key[0], suspended_track.html_id)
                and (suspended_step := suspended_track.question(step_id)) is not None
                and any(step["pageId"] == suspended_step["pageId"] for step in track.steps)
                and track.question(step_id) is None
            ):
                suspended_track.spoken.add(step_id)
                self._suspended_question = None
        if self._awaiting is not None and self._awaiting[0] is track:
            step_id = self._awaiting[1]["id"]
            step = track.question(step_id)
            if step is not None:
                if self._awaiting[1] != step:
                    self._awaiting = (track, step)
                return
            self._awaiting = self._queued_option = self._nudge_at = None
            await self._set_state("paused" if self._hold else "playing")

    async def _check_what_was_asked(self, track: _Track) -> None:
        """Once a request for the board has ended, say what came of it if that is not what
        was asked: a page that was to be changed and is as it was, or nothing new at all."""
        asked = self._asked
        if asked is None or asked.key != track.key:
            return
        status = (
            self._narration.backend.task_state(*asked.key) if self._narration is not None else None
        )
        if status is not None:
            if status != "completed":
                return
        elif not track.complete:
            asked.working = True
            return
        elif not asked.working:
            return
        self._asked = None
        added = (track.shows.keys() | set(track.pages())) - asked.pages
        now_shown = track.shows.get(asked.page, "")
        changed = (
            picture_of(now_shown) != picture_of(asked.source)
            if asked.about_picture
            else now_shown != asked.source
        )
        named = f"《{asked.title}》这一页" if asked.title else "那一页"
        if asked.change and not changed and added:
            line, outcome = (
                self._lines["not_changed"],
                f"{named}的源码没有变化，新内容加在了别的页上",
            )
        elif asked.change and not changed:
            line, outcome = self._lines["nothing_changed"], f"{named}的源码没有变化，也没有新增页面"
        elif not asked.change and not added and not changed and len(track.steps) <= asked.steps:
            line, outcome = self._lines["nothing_added"], "黑板上没有新增任何内容"
        else:
            return
        self._asked_for_more = self._went_on = False
        logger.info(f"Board request came to nothing asked for: {outcome}")
        self._line, self._line_at, self._line_context = line, self._clock(), None
        await self._user_aggregator.queue_frame(
            LLMMessagesAppendFrame(
                messages=[
                    {
                        "role": "developer",
                        "content": self._lines["outcome_note"].format(
                            outcome=line if self._language == "en" else outcome
                        ),
                    }
                ]
            )
        )

    def _decks(self) -> list[_Deck]:
        """All narrated decks on the board, in first-seen tab order (1-based)."""
        grouped: dict[tuple[str, str], list[_Track]] = {}
        for track in self._tracks.values():
            if (
                not track.html_id
                or not track.steps
                or self._task_state(track.key) in UNPLAYABLE_TASK_STATES
            ):
                continue
            grouped.setdefault((track.key[0], track.html_id), []).append(track)
        decks: list[_Deck] = []
        for number, ((agent, html_id), tracks) in enumerate(grouped.items(), 1):
            newest = max(tracks, key=lambda item: item.version)
            order = newest.page_order()
            first_page = order[0] if order else newest.steps[0]["pageId"]
            title = newest.titles.get(first_page) or next(
                (str(s.get("pageTitle", "")) for s in newest.steps if s["pageId"] == first_page),
                f"Deck {number}" if self._language == "en" else f"课件 {number}",
            )
            context_id = next(
                (item.context_id for item in reversed(tracks) if item.context_id is not None),
                None,
            )
            decks.append(_Deck(number, agent, context_id, html_id, title, tracks))
        return decks

    def _current_deck_key(self) -> tuple[str, str] | None:
        interlude = self._interlude
        if interlude is not None and interlude.started and interlude.tracks:
            track = max(reversed(interlude.tracks.values()), key=lambda item: item.version)
            if track.html_id:
                return (track.key[0], track.html_id)
        if self._position is not None and self._position[0].html_id:
            return (self._position[0].key[0], self._position[0].html_id)
        if self._active_tracks:
            track = next(reversed(self._active_tracks.values()))
            if track.html_id:
                return (track.key[0], track.html_id)
        return None

    def _deck_named(self, name: Any) -> _Deck | None:
        decks = self._decks()
        if not decks:
            return None
        wanted = "".join(str(name or "").split()).casefold().strip("《》“”\"'。，")
        current_key = self._current_deck_key()
        interlude = self._interlude
        if not wanted or any(word in wanted for word in (*_MAIN_DECK_WORDS, *_PREVIOUS_DECK_WORDS)):
            if interlude is not None and interlude.started and interlude.resume_track.html_id:
                key = (interlude.resume_track.key[0], interlude.resume_track.html_id)
                if match := next((d for d in decks if (d.agent, d.html_id) == key), None):
                    return match
            if self._previous_deck is not None and self._previous_deck != current_key:
                if match := next(
                    (d for d in decks if (d.agent, d.html_id) == self._previous_deck),
                    None,
                ):
                    return match
            if any(word in wanted for word in _MAIN_DECK_WORDS):
                return decks[0]
            return None
        matched = _DECK_NUMBER.fullmatch(wanted)
        if matched is not None:
            raw = matched["ordinal"] or matched["digits"]
            number = page_number(raw.lstrip("0") or "0") if raw else None
            if number is not None and 1 <= number <= len(decks):
                return decks[number - 1]
        folded = [(deck, "".join(deck.title.split()).casefold()) for deck in decks]
        for deck, title in folded:
            if wanted == title:
                return deck
        for deck, title in folded:
            if title and (wanted in title or title in wanted):
                return deck
        deck, title = max(
            folded,
            key=lambda item: difflib.SequenceMatcher(None, wanted, item[1]).ratio(),
        )
        return deck if difflib.SequenceMatcher(None, wanted, title).ratio() >= TITLE_MATCH else None

    def _activate_deck(self, deck: _Deck) -> list[tuple[_Track, str, str]]:
        """Make ``deck`` the active main deck without deleting other decks' progress."""
        selected = {track.key for track in deck.tracks}
        for other in tuple(self._active_tracks.values()):
            if other.key not in selected:
                self._set_track_active(other, False)
        for track in deck.tracks:
            self._abandoned_tasks.pop(track.key, None)
            self._set_track_active(track, True)
        if deck.context_id is not None:
            self._main_context = (deck.agent, deck.context_id)
        newest = max(deck.tracks, key=lambda item: item.version)
        order = (
            self._narration.html_order(deck.agent, deck.html_id)
            if self._narration is not None
            else None
        )
        deleted = self._deleted_pages.get((deck.agent, deck.html_id), ())
        self._board_order = [
            page
            for page in (order if order is not None else newest.page_order())
            if page not in deleted
        ]
        return self._pages(all_decks=True)

    async def _switch_deck(
        self,
        deck: _Deck,
        *,
        aloud: bool,
        interrupt_audio: bool,
    ) -> dict[str, Any]:
        current_key = self._current_deck_key()
        interlude = self._interlude
        target_key = (deck.agent, deck.html_id)
        if (
            interlude is not None
            and interlude.started
            and target_key == (interlude.resume_track.key[0], interlude.resume_track.html_id)
        ):
            if current_key is not None and current_key != target_key:
                self._previous_deck = current_key
            self._control_sequence += 1
            interlude.control_sequence = self._control_sequence
            interlude.was_held = False
            self._hold = self._offer_resume = self._resume_invited = False
            self._stopped = False
            self._asked = None
            self._asked_for_more = self._went_on = False
            if self._asked_of is None:
                self._clear_board_wait()
            await self._end_interlude(interlude)
            if not aloud:
                self._lead = None
            if self._state == "paused":
                await self._set_state("playing")
            self._not_before = self._clock() + CONTROL_GAP_S
            return {"status": "ok", "spoken_by": "system"}
        if current_key == target_key:
            self._hold = self._offer_resume = self._resume_invited = False
            self._stopped = False
            if self._state in {"paused", "ended"}:
                await self._set_state("playing")
            return {"status": "ok", "spoken_by": "system"}
        if current_key is not None:
            self._previous_deck = current_key
        self._control_sequence += 1
        if interlude is not None:
            if self._speech is not None and self._speech.track.key in interlude.tracks:
                await self._interrupt()
            self._discard_interlude(interlude)
        elif self._speech is not None and interrupt_audio:
            await self._interrupt()
        self._activate_deck(deck)
        self._hold = self._offer_resume = self._resume_invited = False
        self._stopped = False
        self._awaiting = self._due = self._suspended_question = None
        self._position = self._view = self._view_id = None
        self._asked = None
        self._asked_for_more = self._went_on = False
        self._clear_board_wait()
        self._in_order = True
        self._order_from = None
        self._ended_before = False
        if self._pick() is not None:
            self._lead = self._lines["switch_resume"].format(title=deck.title) if aloud else None
        else:
            for track in deck.tracks:
                track.spoken.clear()
                track.heard.clear()
            self._lead = self._lines["switch_replay"].format(title=deck.title) if aloud else None
        first = self._pick()
        if first is not None:
            await self._cue_page(first[0], first[1]["pageId"], asked=True)
        self._sync_context_state()
        await self._publish_courseware(outline=all(t.complete for t in deck.tracks))
        await self._set_state("playing")
        self._not_before = self._clock() + CONTROL_GAP_S
        return {"status": "ok", "spoken_by": "system"}

    def _deck_tracks(self, track: _Track) -> list[_Track]:
        return [
            other
            for other in reversed(self._tracks.values())
            if other is track
            or (
                bool(track.html_id)
                and not other.left
                and (other.key[0], other.context_id, other.html_id)
                == (track.key[0], track.context_id, track.html_id)
            )
        ]

    def _pages(self, *, all_decks: bool = False) -> list[tuple[_Track, str, str]]:
        """Narrated pages in the order of the deck on display."""
        interlude = self._interlude
        if interlude is not None and interlude.started and not all_decks:
            tracks = list(interlude.tracks.values())
            current = max(reversed(tracks), key=lambda track: track.version, default=None)
            order = current.page_order() if current is not None else ()
        else:
            tracks = list(self._active_tracks.values())
            order = self._board_order
        narrated = {
            (track.html_id, page): (
                track,
                page,
                track.titles.get(page)
                or next(str(s.get("pageTitle", "")) for s in track.steps if s["pageId"] == page),
            )
            for track in sorted(tracks, key=lambda track: track.version)
            for page in track.pages()
        }
        place = {page: number for number, page in enumerate(order)}
        return sorted(narrated.values(), key=lambda entry: place.get(entry[1], len(place)))

    def _viewed(self) -> tuple[_Track, str, str] | None:
        """The page the learner turned to while the narration stands on another, as
        (track, page, title), or None while they are with the narration."""
        if self._view_id is not None:
            html_id, page = self._view_id
            tracks = sorted(
                reversed(self._tracks.values()), key=lambda track: track.version, reverse=True
            )
            for track in tracks:
                deleted = self._deleted_pages.get((track.key[0], track.html_id), ())
                if (
                    track.html_id == html_id
                    and page not in deleted
                    and (page in track.page_order() or page in track.pages())
                ):
                    title = (
                        track.titles.get(page)
                        or self._view
                        or next(
                            (
                                str(step.get("pageTitle", ""))
                                for step in track.steps
                                if step["pageId"] == page
                            ),
                            "",
                        )
                    )
                    return track, page, title
            return None
        return self._page_named(self._view)[0] if self._view is not None else None

    @staticmethod
    def _page_identified(
        page_id: tuple[str, str], pages: Sequence[tuple[_Track, str, str]]
    ) -> tuple[_Track, str, str] | None:
        return next((entry for entry in pages if (entry[0].html_id, entry[1]) == page_id), None)

    def where(self) -> str | None:
        """Where the lecture stands and what the learner sees, for the model's next reply."""
        pages = self._pages()
        if self._position is not None:
            at = self._position
        else:
            # Nothing has been said in this session: the lecture stands where it was left.
            said = [
                (track, step["pageId"])
                for track, _, _ in pages[:1]
                for step in track.steps
                if step["id"] in track.spoken
            ]
            at = said[-1] if said else None
        numbered = [
            (number, track, page, title) for number, (track, page, title) in enumerate(pages, 1)
        ]
        narrated = next(
            (
                entry
                for entry in numbered
                if at is not None and entry[1].html_id == at[0].html_id and entry[2] == at[1]
            ),
            None,
        )
        viewed = self._viewed()
        if self._view_id is not None and viewed is None:
            if self._language == "en":
                return f"Page {self._view or ''} is not synced. Do not use another page."
            title = self._view or "所选页面"
            return f"学习者现在看到的是《{title}》。这页的内容还未同步，不能用正在讲的其他页代替。"
        if viewed is not None:
            track, page, title = viewed
            board = track.page_order()
            number = board.index(page) + 1 if page in board else 1
            seen = (number, track, page, title)
            count = len(board)
        else:
            seen = narrated
            count = len(pages)
        if seen is None:
            return None
        number, track, page, title = seen
        steps = [step for step in track.steps if step["pageId"] == page]
        held = (
            (", paused" if self._language == "en" else "，讲课现在是暂停的") if self._hold else ""
        )
        if narrated is not None and (track.html_id, page) != (narrated[1].html_id, narrated[2]):
            held += self._lines["away_note"].format(number=narrated[0], title=narrated[3])
        decks = self._decks()
        if len(decks) >= 2:
            current_key = self._current_deck_key()
            listed_decks = (
                ", ".join(f"{deck.number:02d} {deck.title}" for deck in decks)
                if self._language == "en"
                else "、".join(f"{deck.number:02d}《{deck.title}》" for deck in decks)
            )
            current_num = next(
                (deck.number for deck in decks if (deck.agent, deck.html_id) == current_key),
                decks[0].number,
            )
            held += (
                f". Decks: {listed_decks}. Current: {current_num:02d}."
                " Use lecture_control switch with a deck number or title to change decks."
                if self._language == "en"
                else f"（当前黑板共有多份课件：{listed_decks}，正在讲 {current_num:02d}。"
                "学习者要切到另一份课件或回原课继续讲时，调用 lecture_control，"
                "action 用 switch，deck 填编号或标题词。）"
            )
        return self._lines["position_note"].format(
            number=number,
            title=title,
            count=count,
            total=len(steps),
            done=sum(step["id"] in track.spoken for step in steps),
            held=held,
            shows=track.shows.get(page, ""),
        )

    def standing_note(self) -> str | None:
        where = self.where()
        active_lecture = (
            bool(self._active_tracks) and not self._stopped and self._state not in {"idle", "ended"}
        )
        invited = self._invited_prepared()
        prepared = format_prepared_note(
            self._usable_prepared_reports(),
            active_lecture=active_lecture,
            invited=invited,
            language=self._language,
        )
        return f"{where}\n\n{prepared}" if where and prepared else where or prepared

    async def on_user_aggregator_frame(self, aggregator: FrameProcessor, frame: Frame) -> None:
        if isinstance(frame, LLMMessagesAppendFrame):
            for message in frame.messages:
                if (report := parse_prepared_report(message)) is not None:
                    self.observe_prepared_report(report, live=True)

    def sync_prepared_messages(self, messages: Sequence[object]) -> None:
        for message in messages:
            if (report := parse_prepared_report(message)) is not None:
                self.observe_prepared_report(report, live=False)

    def observe_prepared_report(self, report: PreparedReport, *, live: bool) -> None:
        context_key = (report.agent, report.context_id)
        context = self._prepared.get(context_key)
        if context is None:
            context = _PreparedContext(origin_epoch=self._lecture_epoch)
            self._prepared[context_key] = context
        identity = (report.task_id, report.report_id, report.text, report.requested_skill)
        if identity not in context.seen_reports:
            context.seen_reports.add(identity)
            self._prepared_seq += 1
            context.tasks[report.task_id] = replace(report, order=self._prepared_seq)
            if self._prepared_invited == context_key:
                self._invited_prepared()
        current = context.tasks[report.task_id]
        if (
            live
            and not context.live
            and current.report_id == report.report_id
            and current.text == report.text
            and current.requested_skill == report.requested_skill
            and self._is_usable_prepared(current, context)
        ):
            context.live = True
        if (
            context.live
            and context.origin_epoch == self._lecture_epoch
            and not (context.offered or context.declined)
        ):
            self._live_prepared_contexts.add(context_key)
        else:
            self._live_prepared_contexts.discard(context_key)
        if len(self._prepared) > MAX_PREPARED_CONTEXTS:
            for old_key in list(self._prepared):
                if len(self._prepared) <= MAX_PREPARED_CONTEXTS:
                    break
                if (
                    old_key != self._prepared_invited
                    and old_key not in self._live_prepared_contexts
                ):
                    self._prepared.pop(old_key, None)

    def _is_usable_prepared(self, report: PreparedReport, context: _PreparedContext) -> bool:
        context_key = (report.agent, report.context_id)
        task_key = (report.agent, report.task_id)
        return (
            report.task_id not in context.consumed_tasks
            and context_key != self._main_context
            and (self._interlude is None or not self._interlude.matches_context(*context_key))
            and task_key not in self._tracks
            and task_key not in self._resumed
            and task_key not in self._abandoned_tasks
            and (self._lectures is None or self._lectures(report.agent))
            and self._task_state(task_key) not in UNPLAYABLE_TASK_STATES
            and is_usable_prepared_report(report)
        )

    def _effective_prepared(self, context_key: tuple[str, str]) -> PreparedReport | None:
        context = self._prepared.get(context_key)
        if context is None:
            return None
        return max(
            (
                report
                for report in context.tasks.values()
                if self._is_usable_prepared(report, context)
            ),
            key=lambda report: report.order,
            default=None,
        )

    def _usable_prepared_reports(self) -> list[PreparedReport]:
        return sorted(
            (
                report
                for key in self._prepared
                if (report := self._effective_prepared(key)) is not None
            ),
            key=lambda report: report.order,
            reverse=True,
        )

    def _invited_prepared(self) -> PreparedReport | None:
        if self._prepared_invited is None:
            return None
        report = self._effective_prepared(self._prepared_invited)
        if report is None:
            self._clear_prepared_invitation()
        return report

    def _prepared_candidate(self) -> PreparedReport | None:
        if (
            not self._live_prepared_contexts
            or not self._can_prompt(self._clock())
            or not self._hold
            or self._stopped
            or not self._active_tracks
            or self._state in {"idle", "ended"}
            or self._resume_invited
            or self._redraw_invited
            or self._pending_redraw_prompt
            or self._reply_asks_question
            or "<needs_clarification>" in self._tags
            or (self._interlude is not None and not self._interlude.started)
            or self._awaiting is not None
            or self._deletion is not None
            or self._asked is not None
            or self._invited_prepared() is not None
        ):
            return None
        best: PreparedReport | None = None
        for context_key in tuple(self._live_prepared_contexts):
            context = self._prepared.get(context_key)
            if (
                context is None
                or not context.live
                or context.origin_epoch != self._lecture_epoch
                or context.offered
                or context.declined
            ):
                self._live_prepared_contexts.discard(context_key)
                continue
            report = self._effective_prepared(context_key)
            if report is not None and (best is None or report.order > best.order):
                best = report
        return best

    async def _offer_prepared(self, report: PreparedReport) -> None:
        self._prepared_invited_was_resume = self._offer_resume
        self._offer_resume = False
        self._prepared_invited = (report.agent, report.context_id)
        self._prepared[self._prepared_invited].offered = True
        self._live_prepared_contexts.discard(self._prepared_invited)
        await self._speak(format_prepared_offer(report, language=self._language))

    def _clear_prepared_invitation(self) -> None:
        self._prepared_invited = None
        self._prepared_invited_was_resume = False

    def _consume_prepared_task(
        self,
        agent: str,
        context_id: str | None,
        task_id: str | None,
    ) -> None:
        if context_id is None or task_id is None:
            return
        if (context := self._prepared.get((agent, context_id))) is not None:
            context.consumed_tasks.add(task_id)
            if self._prepared_invited == (agent, context_id):
                self._invited_prepared()

    def playback_wait(self) -> list[str]:
        """The learner decision that must survive a reconnect, even in playing mode."""
        if self._awaiting is not None:
            track, step = self._awaiting
            return ["paused" if self._hold else "waiting", *track.key, step["id"]]
        if self._resume_invited:
            return ["consent"]
        if self._hold and self._consent_pending:
            return ["interrupted"]
        return ["paused"] if self._hold else []

    async def _save_said(self) -> None:
        if self._remember is not None:
            progress = {key: sorted(ids) for key, ids in self._resumed.items()}
            progress.update(
                {key: sorted(track.spoken) for key, track in self._tracks.items() if not track.left}
            )
            await self._remember({} if self._stopped else progress)

    async def _leave_other_lectures(self, key: tuple[str, str]) -> None:
        """Keep only the selected Context's deck eligible for playback."""
        target = self._tracks[key]
        context = target.context_id
        if context is None:
            return
        deletion = self._deletion
        if deletion is not None and (deletion.agent, deletion.context_id) != (key[0], context):
            self._discard_deletion()
        if self._line_context is not None and self._line_context != (key[0], context):
            self._line = self._line_context = None
        interlude = self._interlude
        if interlude is not None:
            self._discard_interlude(interlude, keep_context=(key[0], context))
        cut = False
        for other in tuple(self._active_tracks.values()):
            before = other.context_id
            if before is None or (other.key[0], before) == (key[0], context):
                continue
            self._set_track_active(other, False)
            cut |= any(s is not None and s.track is other for s in (self._speech, self._ahead))
            if self._awaiting is not None and self._awaiting[0] is other:
                self._awaiting = self._queued_option = self._nudge_at = None
            if self._suspended_question is not None and self._suspended_question[0] is other:
                self._suspended_question = None
            if self._due is not None and self._due[0] is other:
                self._due = None
        if cut or (self._speech is not None and self._speech.track.left):
            await self._interrupt()

    def _pick(self) -> tuple[_Track, dict[str, Any]] | None:
        """Prefer new requests, or follow the page order after explicit navigation."""
        interlude = self._interlude
        if interlude is not None:
            if not interlude.started:
                return None
            if interlude.in_order:
                for track, page, _ in self._pages():
                    for step in track.steps:
                        if step["pageId"] == page and step["id"] not in track.spoken:
                            return track, step
                return None
            for track in reversed(interlude.tracks.values()):
                if (step := track.next()) is not None:
                    return track, step
            return None
        if self._in_order:
            place = {page: number for number, page in enumerate(self._board_order)}
            unsaid = [
                (place.get(step["pageId"], len(place)), age, position, track, step)
                for age, track in enumerate(self._active_tracks.values())
                for position, step in enumerate(track.steps)
                if step["id"] not in track.spoken
            ]
            if not unsaid:
                return None
            first = min(unsaid, key=lambda entry: entry[:3])
            return first[3], first[4]
        for track in reversed(self._active_tracks.values()):
            step = track.next()
            if step is not None:
                return track, step
        return None

    # ---- speaking ----

    def _hear(self, sounding: bool, now: float) -> None:
        """The learner's voice began or stopped, as the voice detector hears it."""
        self._heard = sounding
        self._heard_until = 0.0 if sounding else now + HEARD_SETTLE_S

    @property
    def _model_busy(self) -> bool:
        return self._waiting_for_first_output or bool(self._pending_replies)

    def _clear_to_speak(self, now: float) -> bool:
        if self._stopped or self._hold or self._speech is not None or self._awaiting is not None:
            return False
        if self._heard or now < self._heard_until:
            return False
        if self._user_speaking or self._model_busy or self._calls or self._flush:
            return False
        if self._await_reply:
            if now < self._reply_deadline:
                return False
            self._await_reply = False
        if now < self._not_before or now < self._expect_until:
            return False
        return not self._bot_speaking

    def _can_prompt(self, now: float) -> bool:
        return (
            not (self._user_speaking or self._model_busy or self._calls or self._bot_speaking)
            and not (self._heard or self._flush)
            and self._line is None
            and self._speech is None
            and self._due is None
            and now >= max(self._not_before, self._expect_until, self._heard_until)
            and (not self._await_reply or now >= self._reply_deadline)
        )

    async def _say(
        self, track: _Track, step: dict[str, Any], text: str, verdict: dict[str, Any] | None
    ) -> _Speech:
        identity = step["id"] if verdict is None else f"{step['id']}#{self._clock():.3f}"
        speech = _Speech(track, step, identity, self._clock(), verdict)
        await self._tts.queue_frame(TTSSpeakFrame(text))
        await self._tts.queue_frame(NarrationStepEndFrame(step_id=identity))
        return speech

    async def _speak(self, line: str) -> None:
        """Say one of the system's own lines: not a step, nothing waits for it to end."""
        await self._tts.queue_frame(TTSSpeakFrame(line))

    def _undisturbed(self) -> bool:
        if self._heard or self._clock() < self._heard_until:
            return False
        return not (self._hold or self._user_speaking or self._model_busy or self._calls)

    async def _look_ahead(self, speech: _Speech) -> None:
        """Hand the next step of the same page to the TTS while this one is still being said.

        Its audio then follows without the wait for synthesis. A page turn and a question keep
        their pause: the next page is only asked for once this one has been said.
        """
        if speech.verdict is not None or speech.step.get("choice") or not self._undisturbed():
            return
        following = speech.track.next(after=speech.step["id"])
        if following is None or following["pageId"] != speech.step["pageId"]:
            return
        newest = self._pick()
        if (self._interlude is not None and newest is None) or (
            newest is not None and newest[0] is not speech.track
        ):
            return
        left, skipped = speech.track.left_of(following)
        self._ahead = await self._say(speech.track, following, left, None)
        self._ahead.skipped = skipped

    async def _interrupt(self) -> None:
        """Stop whatever is being said or about to be said. A processor does not receive its
        own broadcast, so the bookkeeping of an interruption is done here as well."""
        self._waiting_for_first_output = False
        self._pending_replies.clear()
        self._output_replies.clear()
        await self.broadcast_interruption()
        await self._cut(by_learner=False)

    async def _drop_model_words(self, now: float) -> None:
        """A lecture tool did what the learner asked. Whatever the model also said on that
        round has not been heard yet and is dropped: the system confirms in its own words."""
        self._flush = False
        await self._interrupt()
        if not self._hold:
            self._interjected = False
        self._not_before = now + CONTROL_GAP_S
        self._line_at = now + LINE_AFTER_S
        await self._show(self._state)

    async def _advance(self) -> None:
        now = self._clock()
        if (
            self._retrying_start
            and now >= self._reply_deadline
            and not (self._model_busy or self._calls or self._formal_calls)
        ):
            self._report_start_failure()
        deletion = self._deletion
        if deletion is not None and deletion.task_id is not None:
            state = self._task_state((deletion.agent, deletion.task_id))
            if state in TERMINAL:
                if state == "completed":
                    await self.flush_task_events()
                if self._deletion is deletion:
                    self._deletion = None
                    self._deletion_notice(deletion, self._lines["unconfirmed"], now)
        occupancy_changed = False
        for track in self._active_tracks.values():
            if (
                not track.html_id
                and not track.complete
                and self._task_state(track.key) in REQUIRES_PROCESSING
            ):
                track.complete = True
                occupancy_changed = True
        if occupancy_changed:
            self._sync_context_state()
        interlude = self._interlude
        if interlude is not None:
            task_id = interlude.task_id
            primary = (interlude.agent, task_id) if task_id is not None else None
            status = (self._task_state(primary) if primary is not None else None) or interlude.state
            states = {key: self._task_state(key) for key in interlude.tracks}
            for task_id, received_state in interlude.followup_tasks.items():
                key = (interlude.agent, task_id)
                states[key] = states.get(key) or self._task_state(key) or received_state
            if status in UNPLAYABLE_TASK_STATES or any(
                state in UNPLAYABLE_TASK_STATES for state in states.values()
            ):
                await self._end_interlude(interlude, failed=True)
                return
            if (
                interlude.accepted
                and self._speech is None
                and self._due is None
                and not self._flush
            ):
                completed_without_script = (
                    primary is not None
                    and status == "completed"
                    and primary not in interlude.tracks
                ) or any(
                    state == "completed" and key not in interlude.tracks
                    for key, state in states.items()
                )
                if completed_without_script and self._narration is not None:
                    await self.flush_task_events()
                    if self._interlude is not interlude:
                        return
                done = (
                    (primary in interlude.tracks or status == "completed")
                    and not interlude.followup_calls
                    and all(
                        (interlude.agent, task_id) in interlude.tracks
                        or states[(interlude.agent, task_id)] == "completed"
                        for task_id in interlude.followup_tasks
                    )
                    and all(
                        (track.complete or states.get(key) == "completed")
                        and track.next() is None
                        and (self._awaiting is None or self._awaiting[0] is not track)
                        for key, track in interlude.tracks.items()
                    )
                )
                if done:
                    if not interlude.started or not (
                        self._user_speaking or self._heard or self._bot_speaking
                    ):
                        await self._end_interlude(interlude, failed=not interlude.started)
                elif not interlude.started and any(
                    track.next() is not None for track in interlude.tracks.values()
                ):
                    if not (
                        self._user_speaking
                        or self._model_busy
                        or self._calls
                        or self._waiting_for_deletion
                    ):
                        interlude.started = True
                        self._hold = self._offer_resume = self._resume_invited = False
                        if self._awaiting is not None:
                            interlude.question = (self._awaiting[0], self._awaiting[1]["id"])
                            self._awaiting = self._queued_option = self._nudge_at = None
                        self._suspended_question = interlude.question
                        self._view = self._view_id = None
                        self._lead = None
        asked = self._asked
        failed = {
            key
            for key, track in self._active_tracks.items()
            if self._task_state(key) in {"failed", "canceled", "rejected"}
            and not track.keep_script_on_failure
            and not (
                asked is not None
                and key == asked.key
                and track.complete
                and all(_turn(step) <= asked.reach for step in track.steps)
            )
        }
        if failed:
            for key in failed:
                self._set_track_active(self._tracks[key], False)
            if self._due is not None and self._due[0].key in failed:
                self._due = None
            if self._awaiting is not None and self._awaiting[0].key in failed:
                self._awaiting = self._queued_option = self._nudge_at = None
            if self._suspended_question is not None and self._suspended_question[0].key in failed:
                self._suspended_question = None
            if any(
                speech is not None and speech.track.key in failed
                for speech in (self._speech, self._ahead)
            ):
                await self._interrupt()
            self._clear_board_wait()
            self._stalled_at = None
            self._sync_context_state()
            if not self._active_tracks and not self._stopped:
                await self._set_state("idle")
        if self._opening_task is not None:
            key = self._opening_task
            if self._task_state(key) in REQUIRES_PROCESSING:
                await self.flush_task_events()
                if key == self._opening_task and not self._tracks[key].steps:
                    self._report_start_failure()
        empty_completed = {
            key
            for key, track in self._active_tracks.items()
            if self._task_state(key) == "completed" and not track.steps
        }
        if empty_completed:
            for key in empty_completed:
                self._set_track_active(self._tracks[key], False)
            if not self._active_tracks and not self._formal_calls and asked is None:
                self._clear_board_wait()
                self._stalled_at = None
            self._sync_context_state()
        if self._written and self._written[0] and not self._is_writing_courseware():
            await self._publish_courseware(outline=False)
        if asked is not None and self._narration is not None:
            status = self._narration.backend.task_state(*asked.key)
            track = self._tracks.get(asked.key)
            if status in {"failed", "canceled", "rejected"}:
                self._asked = None
                self._asked_for_more = self._went_on = False
                self._clear_board_wait()
                produced = track is not None and any(
                    _turn(step) > asked.reach and (not asked.change or step["pageId"] == asked.page)
                    for step in track.steps
                )
                if track is not None and track.complete and not produced and asked.reach >= 0:
                    track.keep_script_on_failure = True
                if asked.resume_from_pause and not produced:
                    self._hold = True
                    self._due = None
                    if self._speech is not None or self._ahead is not None:
                        await self._interrupt()
                    await self._set_state("paused")
            elif status == "completed":
                if track is not None:
                    await self._check_what_was_asked(track)
                else:
                    self._asked = None
                    self._asked_for_more = self._went_on = False
                    self._clear_board_wait()
            elif track is not None and track.complete and asked.resume_from_pause:
                # The final narration can arrive before the Task's terminal status.
                if not any(_turn(step) > asked.reach for step in track.steps):
                    return
        if self._flush:
            if now >= self._flush_at:
                await self._drop_model_words(now)
            return
        if self._due is not None and self._speech is None and not self._waiting_for_deletion:
            track, step, said, verdict = self._due
            self._due = None
            self._speech = await self._say(track, step, said, verdict)
            return
        speech = self._speech
        if speech is not None:
            if not speech.cued and now - speech.pushed_at > CUE_WAIT_S:
                await self._cue(speech)
            silent = now - max(speech.pushed_at, self._sound_at)
            if now - speech.pushed_at > STEP_TIMEOUT_S:
                logger.warning("Narration step {} never finished; moving on", speech.identity)
                await self._finished(speech)
            elif silent > NO_SOUND_S and not self._bot_speaking and self._undisturbed():
                await self._unheard(speech)
            elif self._ahead is None and not self._waiting_for_deletion:
                await self._look_ahead(speech)
            return
        if (
            self._delegated_at is not None
            and now - self._delegated_at >= WAIT_LINE_AFTER_S
            and not (self._bot_spoke or self._bot_speaking or self._user_speaking)
            and not (self._model_busy or self._calls)
            and (self._pick() is None or self._asked_for_more)
            and self._lecture_coming()
        ):
            # Asked for, accepted, and silent so far: say that it is on its way.
            self._delegated_at = None
            self._pending_board_calls.clear()
            self._accepted_board_call = None
            await self._speak(
                self._lines["on_its_way"] if self._asked_for_more else next(self._wait_lines)
            )
            return
        if (
            self._delegated_at is not None
            and self._bot_spoke
            and self._state in {"idle", "ended"}
            and not (self._bot_speaking or self._user_speaking or self._model_busy or self._calls)
            and now - self._sound_at >= BOARD_LINE_AFTER_S
            and self._pick() is None
            and self._lecture_coming()
        ):
            # A new lecture, announced by the model, whose first page is not there yet.
            self._delegated_at = None
            self._pending_board_calls.clear()
            self._accepted_board_call = None
            await self._speak(self._lines["board"])
            return
        quiet = not (self._user_speaking or self._model_busy or self._calls)
        deletion = self._deletion
        if deletion is not None and deletion.notify_at is not None and now >= deletion.notify_at:
            deletion.notify_at = None
            self._deletion_notice(deletion, self._lines["queued"], now)
        if self._line_context is not None:
            context = (
                (interlude.agent, interlude.context_id)
                if interlude is not None and interlude.started and self._interlude is interlude
                else self._main_context
            )
            if context is None and (track := next(reversed(self._active_tracks.values()), None)):
                context = (track.key[0], track.context_id)
            if self._stopped or self._line_context != context:
                self._line = self._line_context = None
        if self._line is not None:
            if quiet and not self._bot_speaking and now >= self._line_at:
                line, self._line = self._line, None
                self._line_context = None
                await self._speak(line)
            return
        if self._waiting_for_deletion:
            return
        if interlude is not None and not interlude.started and self._interlude is interlude:
            return
        if self._pending_redraw_prompt:
            if self._stopped or self._state in {"idle", "ended"}:
                self._pending_redraw_prompt = False
            elif self._can_prompt(now) and not self._waiting_for_deletion:
                self._pending_redraw_prompt = False
                await self._ask_to_redraw(clear_reply=False)
                return
            else:
                return
        if self._offer_resume:
            if not self._can_prompt(now):
                return
            await self._set_state("paused")
            if (
                not self._offer_resume
                or self._stopped
                or not self._hold
                or self._state != "paused"
                or not self._can_prompt(self._clock())
                or self._waiting_for_deletion
                or self._reply_asks_question
                or "<needs_clarification>" in self._tags
            ):
                return
            if (prepared := self._prepared_candidate()) is not None:
                await self._offer_prepared(prepared)
            elif self._pick() is not None or any(
                not track.complete and not track.left for track in self._tracks.values()
            ):
                self._offer_resume = False
                self._resume_invited = True
                await self._save_said()
                await self._speak(self._lines["resume_question"])
            else:
                self._offer_resume = self._hold = False
                await self._set_state("ended")
            return
        if (prepared := self._prepared_candidate()) is not None:
            await self._offer_prepared(prepared)
            return
        if self._awaiting is not None and self._nudge_at is not None and not self._hold:
            if quiet and not self._bot_speaking and now >= self._nudge_at:
                self._nudge_at = None
                await self._speak(self._lines["nudge"])
            return
        if not self._clear_to_speak(now):
            return
        picked = self._pick()
        if picked is None:
            if self._state != "playing":
                return
            if self._lead == self._lines["return"]:
                self._lead = None
                await self._speak(self._lines["return"])
                return
            if all(track.complete or track.left for track in self._tracks.values()):
                await self._set_state("ended")
                closing, self._ended_before = (
                    self._lines["more"] if self._ended_before else self._lines["end"],
                    True,
                )
                await self._speak(closing)
            elif self._stalled_at is None:
                self._stalled_at = now
            elif now - self._stalled_at >= STALL_LINE_AFTER_S:
                # Said once for this wait; the next step that is said makes it possible again.
                self._stalled_at = float("inf")
                await self._speak(self._lines["stall"])
            return
        track, step = picked
        if self._opening_task == track.key:
            # Cancelling the tool wait leaves the backend selection in flight.
            if self._newer_selection_pending(self._confirmed_formal_order):
                return
            self._opening_task = None
        self._clear_board_wait()
        self._stalled_at = None
        if self._suspended_question == (track, step["id"]):
            if self._asked is not None:
                return
            self._suspended_question = None
            self._awaiting = (track, step)
            self._nudge_at = now + NUDGE_AFTER_S
            if self._position != (track, step["pageId"]):
                await self._cue_step(track, step, asked=False)
            await self._ask(step)
            await self._set_state("waiting")
            return
        is_interlude = self._interlude is not None and track.key in self._interlude.tracks
        self._on_request = self._on_request or is_interlude
        lead, self._lead = self._lead or ("" if is_interlude else self._opening(track, step)), None
        self._interjected = False
        self._thread = (track.key, _turn(step))
        left, skipped = track.left_of(step)
        if lead and self._language == "en":
            lead += " "
        self._speech = await self._say(track, step, lead + left, None)
        self._observe_step(self._speech)
        self._speech.lead_chars, self._speech.skipped = len(lead), skipped
        if not self._bot_speaking:
            # Its first word is the next sound to leave; after another's words that is unknown.
            self._speech.began = float("inf")
        self._speech.asked, self._on_request = self._on_request, False
        await self._set_state("playing")

    def _opening(self, track: _Track, step: dict[str, Any]) -> str:
        """Words that tell the learner where the lecture is going when it is not simply going on."""
        thread, before = (track.key, _turn(step)), self._thread
        order = list(self._tracks)
        if before is not None and thread != before and before[0] in order and not self._in_order:
            newer = (order.index(thread[0]), thread[1]) > (order.index(before[0]), before[1])
            if newer:
                # What the learner asked for. If the lecture went on meanwhile, say it is here.
                late, self._asked_for_more, self._went_on = self._went_on, False, False
                self._on_request = True
                return self._lines["arrived"] if late else ""
            return self._lines["return"]
        if self._asked_for_more and not self._went_on:
            # The wait for the board ran out: the lecture goes on and says so.
            self._went_on = True
            return self._lines["meanwhile"]
        return next(self._bridges) if self._interjected and track.spoken else ""

    async def _unheard(self, speech: _Speech) -> None:
        """The step was handed to the synthesis and nothing has sounded. Clear what is stuck
        and say it again; a step that stays silent a second time is passed over."""
        again = speech.identity not in self._resaid
        logger.warning(
            "Narration step {} made no sound; {}",
            speech.identity,
            "saying it again" if again else "moving on",
        )
        self._resaid.add(speech.identity)
        await self._interrupt()
        if not again and speech.verdict is None:
            speech.track.spoken.add(speech.step["id"])
            if self._awaiting is not None and self._awaiting[1] is speech.step:
                self._awaiting = None
        self._not_before = self._clock() + STEP_GAP_S

    async def _cue(self, speech: _Speech) -> None:
        """Show the page and the step being said. A verdict changes nothing on the page."""
        speech.cued = True
        if speech.verdict is None:
            await self._cue_step(speech.track, speech.step, asked=speech.asked)

    def _observe_step(self, speech: _Speech) -> None:
        if self._observe_output is None or speech.verdict is not None:
            return
        title = str(speech.step.get("pageTitle") or "").strip()
        heading = f"《{title}》：" if title else ""
        if self._language == "en":
            self._observe_output(f"[Narration] {title}: {speech.step['text'][:STEP_PREVIEW_CHARS]}")
            return
        self._observe_output(f"[讲课播报] {heading}{speech.step['text'][:STEP_PREVIEW_CHARS]}")

    async def _cue_step(self, track: _Track, step: dict[str, Any], *, asked: bool) -> None:
        interlude = self._interlude
        if interlude is not None and not interlude.started and interlude.resume_track is track:
            interlude.resume_page = step["pageId"]
        await self._cue_page(track, step["pageId"], step=step, asked=asked)

    async def _cue_page(
        self,
        track: _Track,
        page: str,
        *,
        step: dict[str, Any] | None = None,
        asked: bool = False,
    ) -> None:
        self._position = (track, page)
        await self._emit(
            {
                "type": "lecture_cue",
                "agent": track.key[0],
                "taskId": track.key[1],
                "htmlId": track.html_id,
                "pageId": page,
                "step": int(step["step"]) if step is not None else None,
                **({"id": step["id"], "asked": asked} if step is not None else {}),
            }
        )

    def _abandon_task(self, key: tuple[str, str]) -> None:
        self._abandoned_tasks[key] = None
        if len(self._abandoned_tasks) > LATE_TASK_LIMIT:
            del self._abandoned_tasks[next(iter(self._abandoned_tasks))]

    def _confirm_interlude_followup(
        self,
        interlude: _Interlude,
        task_id: str,
        state: str | None,
    ) -> NarrationUpdated | None:
        key = (interlude.agent, task_id)
        if self._interlude is interlude:
            interlude.followup_tasks[task_id] = state or ""
            return interlude.pending.pop(key, None)
        if self._main_context != (interlude.agent, interlude.context_id):
            self._abandon_task(key)
        return None

    def _discard_interlude(
        self,
        interlude: _Interlude,
        *,
        keep_context: tuple[str, str] | None = None,
    ) -> None:
        self._interlude = None
        if keep_context is not None and interlude.matches_context(*keep_context):
            return
        deletion = self._deletion
        if deletion is not None and interlude.matches_context(deletion.agent, deletion.context_id):
            self._discard_deletion()
        if self._line_context is not None and interlude.matches_context(*self._line_context):
            self._line = self._line_context = None
        if interlude.task_id is not None:
            self._abandon_task((interlude.agent, interlude.task_id))
        elif not interlude.received and interlude.context_id is not None:
            self._abandoned_calls[interlude.call_id] = (interlude.agent, interlude.context_id)
            if len(self._abandoned_calls) > LATE_TASK_LIMIT:
                del self._abandoned_calls[next(iter(self._abandoned_calls))]
        interlude.pending.clear()
        for task_id in interlude.followup_tasks:
            self._abandon_task((interlude.agent, task_id))
        for track in interlude.tracks.values():
            self._set_track_active(track, False)
            if self._awaiting is not None and self._awaiting[0] is track:
                self._awaiting = self._queued_option = self._nudge_at = None
            if self._due is not None and self._due[0] is track:
                self._due = None

    async def _end_interlude(self, interlude: _Interlude, *, failed: bool = False) -> None:
        if self._interlude is not interlude:
            return
        if interlude.started and interlude.tracks:
            ended = max(reversed(interlude.tracks.values()), key=lambda item: item.version)
            if ended.html_id:
                self._previous_deck = (ended.key[0], ended.html_id)
        self._discard_interlude(interlude)
        if self._speech is not None and self._speech.track.key in interlude.tracks:
            await self._interrupt()
        self._clear_board_wait()
        if (
            self._stopped
            or interlude.resume_track.left
            or interlude.control_sequence != self._control_sequence
        ):
            self._sync_context_state()
            return
        if not interlude.started and not interlude.replaced_interlude:
            self._sync_context_state()
            if failed and interlude.from_prepared_offer:
                await self._request_redraw()
            return

        ask_redraw = failed and interlude.from_prepared_offer
        self._hold = self._hold or interlude.was_held or ask_redraw
        self._thread = None
        self._interjected = False
        self._view = self._view_id = None
        self._position = None
        track, page = interlude.resume_track, interlude.resume_page
        if self._suspended_question is None and not failed and not self._hold:
            self._lead = self._lines["return"]
        if page and page not in self._deleted_pages.get((track.key[0], track.html_id), ()):
            last_step = next(
                (
                    step
                    for step in reversed(track.steps)
                    if step["pageId"] == page
                    and (
                        step["id"] in track.spoken
                        or self._suspended_question == (track, step["id"])
                    )
                ),
                None,
            )
            await self._cue_page(track, page, step=last_step, asked=True)
        if interlude.control_sequence == self._control_sequence:
            if self._hold:
                if self._suspended_question is not None and not ask_redraw:
                    original, step_id = self._suspended_question
                    if (question := original.question(step_id)) is not None:
                        self._awaiting = (original, question)
                        self._nudge_at = self._clock() + NUDGE_AFTER_S
                        self._suspended_question = None
                        await self._ask(question)
                await self._set_state("paused")
            elif self._state == "waiting" and self._suspended_question is None:
                await self._set_state("playing")
        self._sync_context_state()
        await self._publish_courseware(outline=track.complete)
        if ask_redraw and interlude.control_sequence == self._control_sequence:
            await self._request_redraw()

    async def _finished(self, speech: _Speech) -> None:
        """The speech is out: move on, or wait for the learner when it asked a question."""
        if self._speech is not speech:
            return
        if not speech.cued:
            await self._cue(speech)
        # The step handed over ahead of time is the one being said from now on. Its audio may
        # still be on its way from the synthesis: its first word is the next sound to leave,
        # not this moment, or a cut before that sound would pass over a sentence never heard.
        self._speech, self._ahead = self._ahead, None
        if self._speech is not None:
            self._speech.pushed_at, self._speech.began = self._clock(), float("inf")
            self._observe_step(self._speech)
        track, step = speech.track, speech.step
        now = self._clock()
        if speech.verdict is not None:
            if speech.verdict.get("right"):
                self._not_before = now + PAGE_GAP_S
            elif self._queued_option is not None:
                await self.answer(self._take_queued())
            return
        if step.get("choice"):
            current = track.question(step["id"])
            if current is None:
                self._queued_option = None
                return
            self._awaiting = (track, current)
            if self._queued_option is not None:
                await self.answer(self._take_queued())
                return
            await self._ask(current)
            self._nudge_at = now + NUDGE_AFTER_S
            await self._set_state("waiting")
            await self._save_said()
            return
        track.spoken.add(step["id"])
        track.heard.pop(step["id"], None)
        await self._save_said()
        self._just_said = (track, step, now)
        following = track.next()
        turning = following is None or following["pageId"] != step["pageId"]
        self._not_before = now + (PAGE_GAP_S if turning else STEP_GAP_S)

    def _take_queued(self) -> int | None:
        option, self._queued_option = self._queued_option, None
        return option

    async def _cut(self, *, by_learner: bool = True) -> None:
        """A step was cut short: it was not heard, so it is said again later. When it was the
        learner who spoke over it, the page is told that the lecture is listening to them."""
        speech = self._speech
        if speech is not None:
            # A step the learner asked for, cut before the page was told of it, is still owed.
            self._on_request = self._on_request or (speech.asked and not speech.cued)
            if speech.verdict is None and speech.began is not None:
                # The sentences that had been heard in full are not said again.
                reached = (self._clock() - speech.began - HEARD_LAG_S) / SLOWEST_S_PER_CHAR
                reached -= speech.lead_chars
                heard = speech.skipped
                for part in _SENTENCE.findall(speech.step["text"])[speech.skipped :]:
                    reached -= len(part)
                    if reached < 0:
                        break
                    heard += 1
                speech.track.heard[speech.step["id"]] = heard
            self._speech = self._ahead = None
            self._interjected = True
        if self._just_said is not None:
            track, ended_step, ended = self._just_said
            self._just_said = None
            if by_learner and self._clock() - ended < HEARD_LAG_S:
                # Its last words had not reached the learner yet: that step was the one cut,
                # in its last sentence.
                track.spoken.discard(ended_step["id"])
                track.heard[ended_step["id"]] = len(_SENTENCE.findall(ended_step["text"])) - 1
                self._interjected = True
        if by_learner and self._interjected and self._state == "playing":
            await self._show("listening")

    async def _ask(self, step: dict[str, Any]) -> None:
        """Tell the model what is being asked, so that it can take an answer said aloud."""
        options = ("; " if self._language == "en" else "；").join(
            f"{index}: {option.get('text', '')}" for index, option in enumerate(step["choice"])
        )
        note = (
            f"Quiz: {step['text']} Options: {options}. Call lecture_answer with its index. "
            "Use lecture_control next to skip. Follow other requests via lecture_control or "
            "lecture_board. Never answer for the learner."
            if self._language == "en"
            else "讲课正在等学习者回答一道选择题，页面上可以直接点选项。"
            f"题目：{step['text']} 选项（序号: 内容）：{options}。"
            "学习者口头说出选择时调用 lecture_answer 传序号，对错由系统朗读；"
            "学习者想跳过时调用 lecture_control 的 next。不要自己说出答案。"
            "学习者这时说的如果不是答案，而是想听别的（换个讲法、在例子上讲、翻到某一页、"
            "在黑板上补内容或改图），说明他现在不想做这道题：照他要的去做，"
            "调用 lecture_control 的 goto 或 next，或者调用 lecture_board，"
            "不要替他作答，也不要让讲课停在这道题上。"
        )
        await self._user_aggregator.queue_frame(
            LLMMessagesAppendFrame(messages=[{"role": "developer", "content": note}])
        )

    async def _set_state(self, state: str) -> None:
        self._state = state
        if state == "ended":
            self._sync_context_state()
        await self._show(state)

    async def _show(self, state: str) -> None:
        """Tell the page what the lecture is doing. Besides the narration's own states the
        page is shown two that last only until the lecture goes on: "listening" from the
        moment the learner cuts a step short, "answering" while the reply to them is spoken."""
        if state == self._shown:
            return
        self._shown = state
        message: dict[str, Any] = {"type": "lecture_state", "state": state}
        if state == "waiting" and self._awaiting is not None:
            message["options"] = [
                str(option.get("text", "")) for option in self._awaiting[1]["choice"]
            ]
        await self._emit(message)

    # ---- the learner's part ----

    async def answer(
        self, option: Any, *, aloud: bool = False, page: tuple[str, str] | None = None
    ) -> dict[str, Any]:
        """Take the learner's choice for the question being waited on and say the verdict.

        ``aloud`` is a choice the model heard: the verdict then waits until that round's own
        words have been dropped. ``page`` is the (htmlId, pageId) a choice was tapped on.
        """
        if self._awaiting is not None:
            track, step = self._awaiting
        elif self._speech is not None and self._speech.step.get("choice"):
            track, step = self._speech.track, self._speech.step
        else:
            return {"status": "ignored", "reason": "The lecture is not waiting for an answer."}
        # A learner who turned to another page with a question of its own answers that one.
        # Taken by its option number alone, the tap would answer the question the lecture is
        # on with a choice made for a different question.
        if page is not None and page != (track.html_id, step["pageId"]):
            return {"status": "ignored", "reason": "The choice is not for the question asked."}
        if self._speech is not None or self._due is not None:
            # The question or an earlier verdict is still being said; take the pick after it.
            if isinstance(option, int) and not isinstance(option, bool):
                self._queued_option = option
            return {"status": "ok", "spoken_by": "system"}
        assert self._awaiting is not None
        choices = step["choice"]
        if (
            not isinstance(option, int)
            or isinstance(option, bool)
            or not 0 <= option < len(choices)
        ):
            return {
                "status": "error",
                "reason": f"option is an index from 0 to {len(choices) - 1}.",
            }
        verdict = choices[option]
        if verdict.get("right"):
            # Settled as soon as it is picked: an interruption of the verdict must not reopen it.
            track.spoken.add(step["id"])
            self._awaiting = None
            if self._suspended_question == (track, step["id"]):
                self._suspended_question = None
            self._queued_option = None
            await self._set_state("playing")
            await self._save_said()
        said = str(verdict.get("say", "")) or (
            self._lines["right"] if verdict.get("right") else self._lines["wrong"]
        )
        if aloud:
            self._due = (track, step, said, verdict)
        else:
            self._speech = await self._say(track, step, said, verdict)
        return {"status": "ok", "right": bool(verdict.get("right")), "spoken_by": "system"}

    def _page_named(self, name: str) -> tuple[tuple[_Track, str, str] | None, bool]:
        """The page a learner means by its number on the board or by words from its title."""
        pages = self._pages()
        wanted = "".join(name.split()).casefold().strip("《》“”\"'。，")
        if not pages:
            return None, False
        if LAST_PAGE_POSITION.fullmatch(wanted):
            return pages[-1], True
        number = PAGE_NUMBER.fullmatch(wanted)
        if number is not None:
            page = page_number(number["english"] or number["ordinal"] or number["digits"])
            target = pages[page - 1] if page is not None and 1 <= page <= len(pages) else None
            return target, False
        folded = [(entry, "".join(entry[2].split()).casefold()) for entry in pages]
        for entry, title in folded:
            if wanted and wanted == title:
                return entry, False
        for entry, title in folded:
            if wanted and title and (wanted in title or title in wanted):
                return entry, False
        if any(word in wanted for word in LAST_PAGE_WORDS):
            return pages[-1], True
        elif any(word in wanted for word in FIRST_PAGE_WORDS):
            return pages[0], False
        else:
            entry, title = max(
                folded, key=lambda pair: difflib.SequenceMatcher(None, wanted, pair[1]).ratio()
            )
            alike = difflib.SequenceMatcher(None, wanted, title).ratio()
            return (entry if alike >= TITLE_MATCH else None), False

    async def control(
        self,
        action: Any,
        *,
        page_name: Any = None,
        page_id: tuple[str, str] | None = None,
        deck_name: Any = None,
        aloud: bool = False,
        interrupt_audio: bool = True,
    ) -> dict[str, Any]:
        """Pause, resume or move the narration, as the learner asked.

        ``aloud`` is a request the model heard: the system then confirms it in words. A button
        on the page needs no words; the lecture just does it.
        A control grouped with another tool lets the current audio drain.
        """
        self._clear_prepared_invitation()
        self._redraw_invited = self._pending_redraw_prompt = False
        if action not in ACTIONS:
            return {"status": "error", "reason": "action is one of " + ", ".join(ACTIONS)}
        if action == "stop":
            self.clear_opening()
            self._opening_task = None
            self._line = None
            if not self._tracks and self._formal_calls:
                self._control_sequence += 1
                self._last_stop_sequence = self._control_sequence
                self._stopped = True
                self._clear_board_wait()
                return {"status": "ok", "action": action}
        if not self._tracks:
            if action == "pause" and self._formal_calls:
                self._control_sequence += 1
                self._hold = True
                await self._set_state("paused")
                return {"status": "ok", "action": action}
            return {"status": "ignored", "reason": "No lecture is being narrated."}
        if action == "switch":
            decks = self._decks()
            if len(decks) < 2:
                return {"status": "ignored", "reason": "Only one lecture deck is on the board."}
            chosen_deck = self._deck_named(deck_name)
            if chosen_deck is None:
                listed_decks = "; ".join(f"{deck.number}. {deck.title}" for deck in decks)
                return {
                    "status": "error",
                    "reason": f"No deck matches. The decks are: {listed_decks}",
                }
            return await self._switch_deck(
                chosen_deck,
                aloud=aloud,
                interrupt_audio=interrupt_audio,
            )
        picked = self._pick()
        if self._position is not None:
            track, page = self._position
        elif picked is not None:
            track, page = picked[0], picked[1]["pageId"]
        else:
            track = next(reversed(self._tracks.values()))
            page = track.pages()[-1] if track.steps else ""
        target: tuple[_Track, str, str] | None = None
        shown = self._pages()
        # Skipping the question advances from where the narration is waiting.
        use_view = aloud and not (action == "next" and self._awaiting is not None)
        viewed = self._viewed() if use_view else None
        if viewed is not None:
            viewed = self._page_identified((viewed[0].html_id, viewed[1]), shown)
        if use_view and action in VIEW_STEPS and self._view_id is not None and viewed is None:
            return {"status": "error", "reason": "The selected page has no narration."}
        selected_id = page_id if action in {"goto", "repeat"} else None
        if selected_id is not None:
            target = self._page_identified(selected_id, self._pages(all_decks=True))
            if target is None:
                deck = next((d for d in self._decks() if d.html_id == selected_id[0]), None)
                if deck is not None:
                    current_key = self._current_deck_key()
                    if current_key is not None and current_key != (deck.agent, deck.html_id):
                        self._previous_deck = current_key
                    if self._interlude is not None:
                        self._discard_interlude(self._interlude)
                    shown = self._activate_deck(deck)
                    target = self._page_identified(selected_id, shown)
                    await self._publish_courseware(outline=all(t.complete for t in deck.tracks))
            if target is None:
                return {"status": "error", "reason": "The selected page has no narration."}
            if target not in shown:
                shown = self._pages(all_decks=True)
        elif viewed is not None and action in VIEW_STEPS:
            # A learner who turned to another page and says "this page" or
            # "the next page" speaks of the page in front of them. Taken from where the
            # narration stands, the lecture would tell a page they are not looking at.
            at = next(
                number
                for number, (shown_track, shown_page, _) in enumerate(shown)
                if shown_track is viewed[0] and shown_page == viewed[1]
            )
            target = shown[min(max(at + VIEW_STEPS[action], 0), len(shown) - 1)]
        elif action in {"goto", "show"}:
            named = "".join(str(page_name or "").split()).strip("《》“”\"'。，")
            if action == "show" and named in BESIDE and shown:
                standing = viewed[:2] if viewed is not None else (track, page)
                here = next(
                    (
                        number
                        for number, (shown_track, shown_page, _) in enumerate(shown)
                        if shown_track is standing[0] and shown_page == standing[1]
                    ),
                    0,
                )
                target = shown[min(max(here + BESIDE[named], 0), len(shown) - 1)]
            else:
                target, by_last_position = self._page_named(named)
                if by_last_position:
                    interlude = self._interlude
                    tracks = (
                        interlude.tracks
                        if interlude is not None and interlude.started
                        else self._active_tracks
                    )
                    if any(not other.complete for other in tracks.values()):
                        return {"status": "error", "reason": self._lines["last_pending"]}
            if target is None:
                titles = "; ".join(
                    f"{number}. {title}" for number, (_, _, title) in enumerate(shown, 1)
                )
                return {"status": "error", "reason": f"No page matches. The pages are: {titles}"}
        elif action == "previous":
            # The page before this one on the board, whichever request wrote it.
            here = next(
                (
                    number
                    for number, (shown_track, shown_page, _) in enumerate(shown)
                    if shown_track is track and shown_page == page
                ),
                0,
            )
            target = shown[here - 1] if here > 0 else None
        self._control_sequence += 1
        interlude = self._interlude
        if interlude is not None:
            if (
                action == "stop"
                or not interlude.started
                or (target is not None and target[0].key not in interlude.tracks)
            ):
                self._discard_interlude(interlude)
                self._clear_board_wait()
            else:
                interlude.control_sequence = self._control_sequence
                if action == "pause":
                    interlude.was_held = True
                elif action == "resume":
                    interlude.was_held = False
        self._asked = None
        self._asked_for_more = self._went_on = False
        if self._asked_of is None:
            self._clear_board_wait()
        if action != "pause":
            self._stopped = action == "stop"
        if action not in {"pause", "resume"}:
            self._on_request = False
            if self._interlude is None:
                self._suspended_question = None
        if self._speech is not None and interrupt_audio:
            # Asked for from the page while a step is being said: stop the voice at once.
            await self._interrupt()
        was_cut = self._interjected
        line: str | None = None
        lead = self._lines[action] if aloud and action in LEADS else None
        if action == "pause":
            self._hold = True
            line = self._lines["pause"]
            await self._set_state("paused")
        elif action == "resume":
            self._hold = False
            if self._awaiting is not None:
                await self._set_state("waiting")
            if not aloud and was_cut:
                lead = next(self._bridges)
        elif action == "stop":
            self._reset_lecture_context()
            self._last_stop_sequence = self._control_sequence
            self._discard_deletion()
            self._hold = False
            self._awaiting = self._due = None
            line = self._lines["stop"]
            self._ended_before = True
            await self._set_state("ended")
        elif target is not None:
            chosen, page, title = target
            place = {(entry[0].key, entry[1]): number for number, entry in enumerate(shown)}
            at = place[(chosen.key, page)]
            # What stands before the page on the board counts as said, the page and what
            # follows it as unsaid, whichever request wrote them; a lecture that was left
            # stays left.
            for every in self._active_tracks.values():
                if (every.key[0], every.html_id) != (chosen.key[0], chosen.html_id):
                    continue
                every.heard.clear()
                for s in every.steps:
                    where = place.get((every.key, s["pageId"]))
                    if where is None or where < at:
                        every.spoken.add(s["id"])
                    else:
                        every.spoken.discard(s["id"])
            if self._interlude is not None:
                self._interlude.in_order = True
            else:
                self._in_order = True
                self._order_from = page
            self._awaiting = self._due = None
            if selected_id is not None:
                self._queued_option = None
            self._ended_before = False
            if action == "show":
                # On the test site a learner asked for page five and then for
                # page one, each time adding "不要讲，我自己先看一下". Going to a page always
                # told it, so both times the lecture began on the page they wanted to read
                # alone. Here the page is turned to and the lecture waits on it until asked.
                self._hold = True
                line = self._lines["show"].format(title=title)
                # A cue without a step: the page shows all of itself and none of it is told.
                await self._cue_page(chosen, page)
                await self._set_state("paused")
            else:
                self._position = None
                self._hold = False
                self._on_request = aloud or selected_id is not None
                if aloud:
                    lead = (
                        self._lines["goto"].format(title=title)
                        if action == "goto"
                        else self._lines[action]
                    )
                else:
                    lead = None
                if self._state in {"ended", "paused", "waiting"}:
                    await self._set_state("playing")
        else:
            pages = track.pages()
            index = pages.index(page) if page in pages else len(pages) - 1
            self._on_request = aloud
            # A page asked for again, or passed over, is told from its first word.
            track.heard.clear()
            if action == "next":
                unsaid = [
                    s for s in track.steps if s["pageId"] == page and s["id"] not in track.spoken
                ]
                # One unsaid step is the one that was being said; more were never begun.
                if lead is not None and len(unsaid) > 1:
                    lead = self._lines["skip"]
                track.spoken.update(s["id"] for s in track.steps if s["pageId"] == page)
                if track.complete and self._pick() is None:
                    line, lead = self._lines["last_page"], None
                    self._ended_before = True
                    # Nothing follows: a page added later was not what this request asked for.
                    self._on_request = False
                    await self._set_state("ended")
            else:
                again = {page} if action == "repeat" else set(pages[max(0, index - 1) : index + 1])
                track.spoken.difference_update(s["id"] for s in track.steps if s["pageId"] in again)
                self._position = None
                if action == "previous" and index == 0 and aloud:
                    lead = self._lines["repeat"]
            if self._awaiting is not None and self._awaiting[1]["pageId"] == page:
                self._awaiting = self._due = self._queued_option = self._nudge_at = None
            self._hold = False
        now = self._clock()
        self._offer_resume = self._resume_invited = self._consent_pending = False
        if action != "pause":
            self._interjected = False
        self._lead = lead
        if self._line_context is None:
            self._line = line if aloud else None
            self._line_at = now + LINE_AFTER_S
        self._not_before = now + CONTROL_GAP_S
        # The learner steered the lecture: it is not listening to a question any more.
        self._sync_context_state()
        await self._show(self._state)
        await self._save_said()
        return {"status": "ok", "action": action}

    async def on_assistant_frame(self, aggregator: FrameProcessor, frame: Frame) -> None:
        # Pipecat schedules the stop callback in a task that inherits this frame's context.
        self._assistant_model_reply.set(
            frame.metadata.get(MODEL_REPLY_TEXT, "")
            if isinstance(frame, LLMFullResponseEndFrame)
            else ""
        )

    async def on_assistant_turn_stopped(
        self, aggregator: FrameProcessor, message: AssistantTurnStoppedMessage
    ) -> None:
        """Check the model's reply to the learner for a promise about the board that came
        without the call. Once per learner turn the model is asked to make it or to let it be."""
        said = self._assistant_model_reply.get()
        if self._retrying_start and not message.interrupted and not self._formal_calls:
            self._report_start_failure()
            return
        if not said:
            return
        if not message.interrupted:
            self._reply_asks_question = said.endswith(("？", "?"))
        unchecked, self._reply_unchecked = self._reply_unchecked, False
        if (
            not unchecked
            or self._formal_calls
            or self._delegated
            or self._acted
            or message.interrupted
        ):
            return
        elif (self._offer_resume or (self._state == "playing" and not self._hold)) and (
            LEAVING_OFF.search(said)
        ):
            logger.warning("The model said it stops telling without the call; pausing")
            await self.control("pause")
            return
        elif self._delegate is None or WITHHOLDING_COMMITMENT.search(said):
            return
        handing_over = bool(self._tags & HANDING_OVER)
        starting = not self._tracks or self._state in {"idle", "ended"}
        if COURSE_PROMISE.search(said) or (starting and START_PROMISE.search(said)):
            prompt = self._lines["keep_start_prompt"]
        elif (self._tracks and PROMISE.search(said)) or (not starting and handing_over):
            prompt = self._lines["keep_promise_prompt"]
        else:
            prompt = self._lines["keep_start_prompt"] if handing_over else None
        if prompt is None:
            return
        self._retrying_start = prompt == self._lines["keep_start_prompt"]
        logger.warning("The model promised a lecture or something on the board without the call")
        # The lecture waits for the model's answer, as it does after a learner's turn.
        self._await_reply, self._reply_deadline = True, self._clock() + REPLY_WAIT_S
        await self._user_aggregator.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": prompt}], run_llm=True
            )
        )

    async def take_material(self, name: Any, text: Any) -> None:
        """Keep a file's text for the next lecture request and have the model say it arrived."""
        if not isinstance(text, str) or not text.strip():
            return
        name = " ".join(str(name or ("Handout" if self._language == "en" else "讲义")).split())[:80]
        text = text.strip()[:MATERIAL_CHARS]
        self._material = (name, text)
        if self._set_session_context is not None:
            self._set_session_context(
                "material",
                f"Use only the supplied handout: {name}.\n{text[:MATERIAL_PREVIEW_CHARS]}"
                if self._language == "en"
                else f"学习者上传了材料《{name}》，可供提前备课，切勿编造未提供细节。\n"
                f"{text[:MATERIAL_PREVIEW_CHARS]}",
            )
        if self._tracks and self._state not in {"idle", "ended", "paused"}:
            # A lecture is going on: it stops, as for the pause button, while this is settled.
            await self.control("pause")
        opening = " ".join(text[:MATERIAL_OPENING].split())
        # Said aloud, a file's name is its name without the ending.
        title = re.sub(r"\.[A-Za-z0-9]{1,5}$", "", name) or name
        prompt = self._lines["material_prompt"].format(name=title, chars=len(text), opening=opening)
        await self._user_aggregator.queue_frame(
            LLMMessagesAppendFrame(
                messages=[{"role": "developer", "content": prompt}], run_llm=True
            )
        )

    async def take_courses(self, courses: Any) -> None:
        """Keep the courses the learner loaded, of those offered, for every lecture request,
        and tell the model what is in them."""
        chosen = courses if isinstance(courses, list) else []
        loaded = tuple(course for course in self._courses if course in chosen)
        changed = loaded != self._loaded
        self._loaded = loaded
        if self._set_session_context is not None:
            selected = (", ".join if self._language == "en" else "；".join)(
                (
                    f"{self._course_titles[course]} ({course})"
                    if self._language == "en"
                    else f"{self._course_titles[course]}（{course}）"
                )
                if course in self._course_titles
                else course
                for course in loaded
            )
            if self._language == "en":
                summary = (
                    f"Loaded course materials: {selected}"
                    if selected
                    else "No course materials loaded."
                )
            else:
                summary = (
                    f"已启用内置课程动画：{selected}"
                    if selected
                    else "未启用内置课程动画，不依赖预设课程片段"
                )
            self._set_session_context("courses", summary)
        names = [name for course in loaded for name in self._course_names.get(course, ())]
        if changed and names:
            listed_names = "；".join(names)[:COURSE_NAMES_CHARS]
            await self._user_aggregator.queue_frame(
                LLMMessagesAppendFrame(
                    messages=[
                        {
                            "role": "developer",
                            "content": (
                                "The learner loaded course materials on these topics: "
                                f"{listed_names}. Speech recognition may mishear English names "
                                "and technical terms. If a spoken name sounds like one of these, "
                                "use the matching course topic in the handoff. Ask if ambiguous. "
                                "Do not read this list aloud."
                                if self._language == "en"
                                else COURSES_PROMPT.format(names=listed_names)
                            ),
                        }
                    ],
                    run_llm=False,
                )
            )

    def _reset_lecture_context(self) -> None:
        self._lecture_epoch += 1
        self._live_prepared_contexts.clear()
        self._course_theme_version = -1
        self._course_theme_deck = None
        if self._course_theme is not None or self._course_art_direction is not None:
            self._course_theme = self._course_art_direction = None
            if self._set_session_context is not None:
                self._set_session_context("theme", None)

    def _record_course_theme(
        self,
        data: Mapping[str, Any],
        *,
        deck_key: tuple[str, str | None, str] | None = None,
        version: int = 0,
        deck_max_version: int = 0,
    ) -> None:
        if (
            deck_key is not None
            and self._course_theme_deck is not None
            and self._course_theme_deck != deck_key
        ):
            self._course_theme_version = -1
            self._course_theme_deck = deck_key
        if version < self._course_theme_version or version < deck_max_version:
            return
        art = parse_art_direction(data.get("courseArtDirection"))
        theme = None if art is not None else normalize_theme(data.get("courseTheme"))
        if art is None and theme is None:
            pages = data.get("pages")
            if isinstance(pages, list):
                for page in reversed(pages):
                    if not isinstance(page, dict):
                        continue
                    raw_source = page.get("source")
                    if not isinstance(raw_source, str):
                        continue
                    for line in raw_source.splitlines():
                        try:
                            record = json.loads(line)
                        except ValueError:
                            continue
                        if not isinstance(record, dict):
                            continue
                        raw_art = (
                            record.get("art_direction")
                            if "art_direction" in record
                            else record.get("design")
                        )
                        art = parse_art_direction(raw_art)
                        if art is not None:
                            break
                        theme = normalize_theme(record.get("theme"))
                        if theme is None and isinstance(record.get("learner"), dict):
                            learner = record["learner"]
                            learner_art = (
                                learner.get("art_direction")
                                if "art_direction" in learner
                                else learner.get("design")
                            )
                            art = parse_art_direction(learner_art)
                            if art is None:
                                theme = resolve_theme(
                                    learner.get("theme"), style=learner.get("style")
                                )
                        if art is not None or theme is not None:
                            break
                    if art is not None or theme is not None:
                        break
        if art is None and theme is None:
            return
        self._course_theme_version = version
        if deck_key is not None:
            self._course_theme_deck = deck_key
        if art is not None:
            art_dict = art.model_dump(mode="json")
            if art_dict == self._course_art_direction and self._course_theme is None:
                return
            self._course_art_direction = art_dict
            self._course_theme = None
            if self._set_session_context is not None:
                marker = designed(art_dict).strip()
                self._set_session_context(
                    "theme",
                    f"当前主课定制视觉画风：{art.name}（{art.mode} 模式）。预备【简短补充】时若"
                    f"学习者未要求换风格，请原样附带 {marker} 以继承原课视觉画风。",
                )
            return
        if theme == self._course_theme and self._course_art_direction is None:
            return
        self._course_theme = theme
        self._course_art_direction = None
        if self._set_session_context is not None and theme is not None:
            self._set_session_context(
                "theme",
                f"当前主课视觉主题：{theme}。预备【简短补充】时若学习者未要求换风格，"
                f"请原样附带 {THEME_OPENS}{theme}{THEME_CLOSES} 以继承原课主题。",
            )

    def attachment(self, *, context_id: str = "", task_id: str = "") -> str:
        """Mark the tutor's delegation and attach course material for new work."""
        material = self.material() if not (context_id or task_id) else None
        opening = f"\n{START_LESSON}"
        if self.opening_reply:
            label = "Learner's reply" if self._language == "en" else "学习者的原话"
            opening += f"\n{label}: {json.dumps(self.opening_reply, ensure_ascii=False)}"
        return opening + (self.course_attachment() or "") + (material or "")

    def course_attachment(self) -> str | None:
        return listed(self._loaded) if self._courses else None

    def material(self) -> str | None:
        """The uploaded material as it follows a delegation's words; given once."""
        if self._material is None:
            return None
        name, text = self._material
        self._material = None
        if self._language == "en":
            body = f"{name}\n{text}".replace("[Handout]", "(Handout)").replace(
                "[/Handout]", "(/Handout)"
            )
            return f"\n[Handout]{body}\n[/Handout]"
        return enclosed(name, text)

    def plain_command(self, text: str) -> str | None:
        """The lecture command a turn amounts to and the lecture can follow now, or None."""
        response = prepared_offer_response(text) if self._invited_prepared() is not None else None
        if response is not None:
            if (
                response == "resume"
                and self._interlude is not None
                and self._interlude.started
                and any(word in text for word in _MAIN_DECK_WORDS)
            ):
                action: str | None = "switch"
            else:
                action = {
                    "accept": "accept_prepared",
                    "decline": "decline_prepared",
                    "resume": "resume",
                }[response]
        elif (switch_target := spoken_switch_deck(text)) is not None:
            action = (
                "switch"
                if len(self._decks()) >= 2 and self._deck_named(switch_target) is not None
                else None
            )
        else:
            action = spoken_command(text)
        if action is None and self._resume_invited and not any(mark in text for mark in "?？"):
            if _RESUME_YES.fullmatch(_PUNCTUATION.sub("", text)) or _english_command(text) in {
                "yes",
                "yes please",
                "sure",
                "okay",
            }:
                action = "resume"
        if action == "switch":
            return action if len(self._decks()) >= 2 else None
        if action is None or not self._tracks or self._state in {"idle", "ended"}:
            return None
        elif action in {"accept_prepared", "decline_prepared"}:
            return action if self._hold and self._awaiting is None else None
        elif self._awaiting is not None and action in {"pause", "resume"}:
            # In front of a question these words may mean something else; the model decides.
            return None
        elif action == "pause" and self._offer_resume:
            return action
        elif (action == "resume") != self._hold and action in {"pause", "resume"}:
            # "继续" while nothing is paused, or "暂停" while paused, is not a command to follow.
            return None
        else:
            return action

    async def command(self, text: str, *, context: LLMContext | None = None) -> bool:
        """Carry out a turn that is nothing but a lecture command. True when it was taken:
        the model then has nothing to do with this turn."""
        action = self.plain_command(text)
        if action is None:
            return False
        invited = self._prepared_invited
        if invited is not None:
            if action in {"decline_prepared", "resume", "switch"}:
                self._prepared[invited].declined = True
                self._live_prepared_contexts.discard(invited)
                self._clear_prepared_invitation()
            if action == "decline_prepared":
                self._await_reply = self._reply_unchecked = False
                await self._speak(self._lines["decline"])
                return True
            if action == "accept_prepared":
                return await self._accept_prepared(context)
        if action == "switch":
            result = await self.control(
                "switch",
                deck_name=spoken_switch_deck(text) or "",
                aloud=True,
            )
        elif action in {"goto", "show", "delete"}:
            target = _ENGLISH_PAGE.fullmatch(_english_command(text))
            assert target is not None
            name = target["number"] or target["ordinal"] or target["title"]
            if action == "delete":
                number = page_number(name)
                if not number or self._llm is None or context is None:
                    return False

                async def deleted(
                    result: object, *, properties: FunctionCallResultProperties | None = None
                ) -> None:
                    if isinstance(result, dict) and result.get("status") == "error":
                        request_id = result.get("request_id")
                        if isinstance(request_id, str) and request_id:
                            # The deletion tracker owns unconfirmed requests and late receipts.
                            return
                        reason = result.get("reason")
                        await self._speak(
                            reason
                            if isinstance(reason, str) and reason in self._lines.values()
                            else self._lines["delete_error"]
                        )

                await self._delete_pages(
                    FunctionCallParams(
                        function_name="lecture_delete_pages",
                        tool_call_id=uuid.uuid4().hex,
                        arguments={"pages": [number]},
                        llm=self._llm,
                        pipeline_worker=self._llm.pipeline_worker,
                        context=context,
                        result_callback=deleted,
                    )
                )
                self._await_reply = self._reply_unchecked = False
                return True
            result = await self.control(action, page_name=name, aloud=True)
        else:
            result = await self.control(action, aloud=True)
        if result["status"] != "ok":
            return False
        # No reply is coming for this turn: nothing to wait for and nothing to check.
        self._await_reply = self._reply_unchecked = False
        return True

    async def _ask_to_redraw(self, *, clear_reply: bool = True) -> None:
        if clear_reply:
            self._await_reply = self._reply_unchecked = False
        self._redraw_invited = True
        await self._speak(self._lines["redraw_question"])

    async def _request_redraw(self, *, clear_reply: bool = False) -> None:
        if self._stopped or self._state in {"idle", "ended"}:
            return
        if self._can_prompt(self._clock()) and not self._waiting_for_deletion:
            self._pending_redraw_prompt = False
            await self._ask_to_redraw(clear_reply=clear_reply)
        else:
            self._pending_redraw_prompt = True

    async def _accept_prepared(self, context: LLMContext | None) -> bool:
        report = self._invited_prepared()
        if report is None:
            return False
        control_sequence = self._control_sequence
        self._await_reply = self._reply_unchecked = False

        async def received(
            result: object,
            *,
            properties: FunctionCallResultProperties | None = None,
        ) -> None:
            interlude = self._interlude
            if (
                interlude is None
                or control_sequence != self._control_sequence
                or properties is None
                or properties.run_llm is not False
                or not isinstance(result, dict)
                or result.get("status") != "result"
            ):
                return
            if interlude.state == "completed" and not any(
                track.next() is not None for track in interlude.tracks.values()
            ):
                await self._end_interlude(interlude, failed=True)
            else:
                self._delegated = True
                self._not_before = self._clock()

        if self._interlude is not None and self._interlude.started:
            track, page = self._interlude.resume_track, self._interlude.resume_page
        elif self._position is not None and not self._position[0].left:
            track, page = self._position
        else:
            track, page = next(reversed(self._active_tracks.values()), None), ""
        llm = self._llm
        if track is None or self._delegate is None or llm is None or context is None:
            self._clear_prepared_invitation()
            await self._ask_to_redraw(clear_reply=True)
            return True
        await self._board_interlude(
            FunctionCallParams(
                function_name=BOARD_TOOL.name,
                tool_call_id=uuid.uuid4().hex,
                arguments={"request": report.title or self._lines["supplement"]},
                llm=llm,
                pipeline_worker=llm.pipeline_worker,
                context=context,
                result_callback=received,
            ),
            track,
            page,
            "",
            context_id=report.context_id,
            task_id=report.task_id,
            agent=report.agent,
            from_prepared_offer=True,
        )
        return True

    async def _retire_pending_opening(self) -> None:
        """Withdraw an unheard lesson without discarding playback already in progress."""
        if self._opening_task is None:
            return
        self._abandon_task(self._opening_task)
        self._set_track_active(self._tracks[self._opening_task], False)
        self._opening_task = self._main_context = None
        self._sync_context_state()
        await self._save_said()

    def _report_start_failure(self, *, unknown: bool = False) -> None:
        self.clear_opening()
        self._opening_task = None
        self._clear_board_wait()
        self._await_reply = self._reply_unchecked = False
        self._line = self._lines["start_unknown" if unknown else "start_failed"]
        self._line_context = None
        self._line_at = self._clock()

    def clear_opening(self) -> None:
        self._retrying_start = False
        self.opening_reply = ""
        if self.opening_topic is not None:
            self.opening_topic = None
            if self._set_session_context is not None:
                self._set_session_context("lecture_opening", None)

    async def on_opening_reply(
        self, aggregator: FrameProcessor, message: UserTurnMessageAddedMessage
    ) -> None:
        self.opening_retry = False
        if self._consent_pending and self.plain_command(message.content) == "resume":
            self._consent_pending = False
        self.opening_reply = message.content if self.opening_topic is not None else ""
        if self.opening_reply and self._set_session_context is not None:
            self._set_session_context("lecture_opening", None)

    async def clarify_opening(self, params: FunctionCallParams) -> None:
        topic = params.arguments.get("topic")
        missing = params.arguments.get("missing")
        prepare = params.arguments.get("prepare")
        if (
            not isinstance(topic, str)
            or not (topic := " ".join(topic.split()))
            or len(topic) > 200
            or not isinstance(missing, str)
            or missing not in OPENING_QUESTIONS[self._language]
            or type(prepare) is not bool
        ):
            await params.result_callback(
                {"status": "error", "reason": "Invalid lesson clarification"}
            )
            return
        if self.opening_topic == topic.casefold():
            should_retry = bool(self.opening_reply) and not self.opening_retry
            self.opening_retry = self.opening_retry or should_retry
            await params.result_callback(
                {
                    "status": "already_asked",
                    "topic": topic,
                    "next": (
                        "Start the lesson using the latest reply. Leave other details unknown."
                        if bool(self.opening_reply)
                        else "Wait for the learner's reply."
                    ),
                },
                properties=FunctionCallResultProperties(run_llm=should_retry),
            )
            return

        # A different lesson is being discussed. Neither an old receipt nor an
        # opening that was accepted but has not started can answer this question.
        self._confirmed_formal_order = next(self._formal_call_order)
        self._formal_selection = True
        self._retrying_start = False
        self._clear_board_wait()
        await self._retire_pending_opening()
        self.opening_topic = topic.casefold()
        self.opening_reply = ""
        self._acted = True
        if self._set_session_context is not None:
            self._set_session_context("lecture_opening", topic if prepare else None)
        question = OPENING_QUESTIONS[self._language][missing]
        await self._speak(question)
        await params.result_callback(
            {"status": "asked", "topic": topic, "question": question},
            properties=FunctionCallResultProperties(run_llm=False),
        )

    async def handle_tool(self, params: FunctionCallParams) -> None:
        """Model tool callback. The system does the speaking, so no further model round."""
        if params.function_name == CLARIFY_TOOL.name:
            await self.clarify_opening(params)
            return
        if params.function_name == DELETE_TOOL.name:
            await self._delete_pages(params)
            return
        if params.function_name == BOARD_TOOL.name:
            await self._board(params)
            return
        if (
            params.function_name == CONTROL_TOOL.name
            and params.arguments.get("action") == "resume"
            and self._hold
            and self._consent_pending
        ):
            await params.result_callback(
                {"status": "ignored", "reason": "Wait for the learner to ask to continue."},
                properties=FunctionCallResultProperties(run_llm=False),
            )
            return
        # A global interruption would cancel the other tools and their spoken results.
        flush_words = params.tool_call_id not in self._mixed_control_calls
        if flush_words:
            self._flush, self._flush_at = True, float("inf")
        try:
            if params.function_name == ANSWER_TOOL.name:
                result = await self.answer(params.arguments.get("option"), aloud=True)
            else:
                result = await self.control(
                    params.arguments.get("action"),
                    page_name=params.arguments.get("page"),
                    deck_name=params.arguments.get("deck"),
                    aloud=True,
                    interrupt_audio=flush_words,
                )
            silent = result["status"] == "ok"
            # A learner's "it did not turn the page" can only be traced from
            # what the model asked for and what came of it.
            logger.info(f"Lecture tool {params.function_name} {dict(params.arguments)}: {result}")
            await params.result_callback(
                result,
                properties=FunctionCallResultProperties(
                    run_llm=False if silent and flush_words else None,
                ),
            )
        except BaseException:
            if flush_words:
                self._flush = False
            raise
        if flush_words:
            if silent:
                self._flush_at = self._clock() + FLUSH_AFTER_S
            else:
                self._flush = False

    async def _delegate_incremental(self, params: FunctionCallParams) -> None:
        assert self._delegate is not None
        if self._delegate_accepts_metadata:
            await cast(SessionDelegate, self._delegate)(
                params, metadata={"narration_incremental": True}
            )
        else:
            await self._delegate(params)

    async def _delete_pages(self, params: FunctionCallParams) -> None:
        numbers = params.arguments.get("pages")
        if (
            not isinstance(numbers, list)
            or not numbers
            or any(type(number) is not int or number < 0 for number in numbers)
            or (0 in numbers and numbers != [0])
        ):
            await params.result_callback(
                {"status": "error", "reason": self._lines["delete_missing"]}
            )
            return
        viewed = self._viewed()
        if self._view_id is not None and viewed is None:
            await params.result_callback({"status": "error", "reason": self._lines["not_synced"]})
            return
        interlude = self._interlude
        tracks = (
            interlude.tracks if interlude is not None and interlude.started else self._active_tracks
        )
        if viewed is not None and viewed[0].key not in tracks:
            viewed = None
        track = viewed[0] if viewed is not None else next(reversed(tracks.values()), None)
        context_id = track.context_id if track is not None else None
        if track is None or self._delegate is None or context_id is None:
            await params.result_callback({"status": "error", "reason": self._lines["not_editable"]})
            return

        # A browser can still be on a Task's old snapshot after a later request revised it.
        deck = self._deck_tracks(track)
        if len(deck) > 1 and numbers != [0] and any(other.html_pages is None for other in deck):
            await params.result_callback(
                {"status": "error", "reason": self._lines["order_pending"]}
            )
            return
        board = (track.key[0], track.html_id)
        order = self._narration.html_order(*board) if self._narration is not None else None
        if order is None:
            current = max(deck, key=lambda other: other.version)
            deleted = self._deleted_pages.get(board, set())
            order = tuple(page for page in current.page_order() if page not in deleted)
        if numbers == [0]:
            if viewed is not None:
                page = viewed[1]
            elif self._position is not None and self._position[0].html_id == track.html_id:
                page = self._position[1]
            else:
                page = None
            ids = [page] if page in order else []
        else:
            ids = [order[number - 1] for number in numbers if 1 <= number <= len(order)]
            if len(ids) != len(numbers):
                ids = []
        if not ids:
            await params.result_callback(
                {"status": "error", "reason": self._lines["confirm_delete"]}
            )
            return
        if len(set(ids)) >= len(order):
            await params.result_callback({"status": "error", "reason": self._lines["keep_one"]})
            return

        page_ids = frozenset(ids)
        in_flight = self._deletion
        if in_flight is not None:
            if (in_flight.agent, in_flight.html_id, in_flight.page_ids) == (*board, page_ids):
                await params.result_callback(
                    {"status": "pending", "reason": self._lines["deleting"]},
                    properties=FunctionCallResultProperties(run_llm=False),
                )
            else:
                await params.result_callback(
                    {"status": "error", "reason": self._lines["previous_delete"]}
                )
            return
        wait = min(DELETE_MAX_WAIT_S, FOLLOW_UP_WAIT_S + DELETE_PAGE_WAIT_S * len(page_ids))
        pending = _PageDeletion(
            track.key[0], context_id, track.html_id, page_ids, self._clock() + wait
        )
        self._deletion = pending

        is_interlude_followup = interlude is not None and interlude.matches_context(
            track.key[0], context_id
        )

        async def settled(result: Any, *, properties: Any = None) -> None:
            if result.get("status") == "accepted" and result.get("task_state") not in {
                "failed",
                "canceled",
                "rejected",
            }:
                properties = FunctionCallResultProperties(run_llm=False)
                task_id = result.get("task_id")
                if isinstance(task_id, str):
                    pending.task_id = task_id
                    if is_interlude_followup and interlude is not None:
                        update = self._confirm_interlude_followup(
                            interlude,
                            task_id,
                            result.get("task_state"),
                        )
                        if update is not None:
                            await self._on_narration(update)
            elif isinstance(request_id := result.get("request_id"), str) and request_id:
                pending.request_id = request_id
                if is_interlude_followup and interlude is not None:
                    matching = [
                        (pending_key, buffered)
                        for pending_key, buffered in list(interlude.pending.items())
                        if buffered.data is not None
                        and (
                            buffered.agent,
                            buffered.context_id
                            or (self._context_of(pending_key) if self._context_of else None),
                        )
                        == (pending.agent, pending.context_id)
                        and buffered.data.get("htmlId") == pending.html_id
                        and pending.page_ids.issubset(buffered.data.get("deletedPageIds", ()))
                    ]
                    for pending_key, buffered in matching:
                        interlude.pending.pop(pending_key, None)
                        await self._on_narration(buffered)
            elif self._deletion is pending:
                self._deletion = None
                if result.get("status") == "accepted":
                    result = {"status": "error", "reason": self._lines["delete_error"]}
            if is_interlude_followup and interlude is not None:
                interlude.followup_calls.discard(params.tool_call_id)
                if not interlude.followup_calls and not self._formal_calls:
                    interlude.pending.clear()
            await params.result_callback(result, properties=properties)

        if is_interlude_followup and interlude is not None:
            interlude.followup_calls.add(params.tool_call_id)
        try:
            await self._delegate_incremental(
                replace(
                    params,
                    function_name="send_message",
                    arguments={
                        "agent": track.key[0],
                        "message": (DELETE_PAGES_EN if self._language == "en" else DELETE_PAGES)
                        + ",".join(dict.fromkeys(ids)),
                        "context_id": context_id,
                    },
                    result_callback=settled,
                )
            )
        except BaseException:
            if self._deletion is pending:
                self._deletion = None
            if is_interlude_followup and interlude is not None:
                interlude.followup_calls.discard(params.tool_call_id)
            raise

    async def _board(self, params: FunctionCallParams) -> None:
        """Hand a request for more on the board to the lecture's backend, with the place the
        lecture has reached. The model has said it will; the new pages are narrated here."""
        self._prepared_invited = None
        invalid_id = invalid_board_identifier(params.arguments)
        if invalid_id is not None:
            await params.result_callback(
                {"status": "error", "reason": f"{invalid_id} must be a nonempty string."}
            )
            return
        request = params.arguments.get("request")
        target_context = params.arguments.get("context_id")
        target_task = params.arguments.get("task_id")
        # What they ask for is about the page in front of them: the one they turned to, if
        # they turned away from the one being told. The request is checked against that page.
        viewed = self._viewed()
        interlude = self._interlude
        if (
            interlude is not None
            and interlude.started
            and viewed is not None
            and viewed[0].key not in interlude.tracks
        ):
            viewed = None
        if viewed is not None:
            track, page = viewed[0], viewed[1]
        elif self._view_id is not None:
            await params.result_callback(
                {"status": "ignored", "reason": "The page in view has not synchronized yet."}
            )
            return
        elif self._position is not None:
            track, page = self._position
        else:
            tracks = (
                interlude.tracks
                if interlude is not None and interlude.started
                else self._active_tracks
            )
            track = next(reversed(tracks.values()), None)
            page = ""
        context_id = track.context_id if track is not None else None
        if (
            self._delegate is None
            or track is None
            or context_id is None
            or not isinstance(request, str)
            or not request.strip()
        ):
            await params.result_callback(
                {
                    "status": "ignored",
                    "reason": "No lecture is on the board. Start one with send_message.",
                }
            )
            return
        title = (
            viewed[2]
            if viewed is not None
            else next((str(s.get("pageTitle", "")) for s in track.steps if s["pageId"] == page), "")
        )
        heard = sum(s["pageId"] == page and s["id"] in track.spoken for s in track.steps)
        change = params.arguments.get("change") is True
        if self._language == "en":
            where = f'page "{title}"' if title else "during the lecture"
            if viewed is None and heard > 1:
                where += f", step {heard - 1}"
        elif viewed is not None:
            where = f"学习者翻到《{viewed[2]}》这一页时提出"
        elif title and heard > 1:
            # The first step is the sentence that opens the page; the rest are what it shows.
            where = f"学习者在讲到《{title}》这一页时提出，当时讲到这一页的第 {heard - 1} 步"
        elif title:
            where = f"学习者在讲到《{title}》这一页时提出"
        else:
            where = "学习者在讲课中提出"
        if self._language == "en":
            kind = "Revision" if change else "Follow-up"
            message = f"{kind} ({where}): {request.strip()}"
        else:
            kind = "修改" if change else "追问"
            message = f"{kind}（{where}）：{request.strip()}"
        prepared = max(
            (
                report
                for (_, prepared_context_id), preparation in self._prepared.items()
                if prepared_context_id == target_context
                for report in preparation.tasks.values()
                if report.task_id == target_task or target_task is None and change
            ),
            key=lambda report: report.order,
            default=None,
        )
        if prepared is not None and prepared.kind == "opening_example":
            await params.result_callback(
                {"status": "error", "reason": "A private example cannot be played separately."}
            )
            return
        prepared_agent = prepared.agent if prepared is not None else track.key[0]
        if target_task is not None:
            key = (prepared_agent, target_task)
            known_task = self._tracks.get(key)
            known_context = known_task.context_id if known_task is not None else None
            if known_context is None and self._narration is not None:
                snapshot = self._narration.backend.snapshot(*key)
                if snapshot is not None:
                    known_context = snapshot.get("contextId")
            if (
                target_context is not None
                and known_context is not None
                and target_context != known_context
            ):
                await params.result_callback(
                    {"status": "error", "reason": "context_id does not match task_id."}
                )
                return
        else:
            known_context = None
        if (
            target_task is not None
            and prepared_agent == track.key[0]
            and target_context == context_id
            and known_context is None
        ):
            await params.result_callback(
                {"status": "error", "reason": "Could not confirm task_id belongs to context_id."}
            )
            return
        if (
            prepared_agent != track.key[0]
            or target_context is not None
            and target_context != context_id
            or target_context is None
            and target_task is not None
            and known_context != context_id
        ):
            await self._board_interlude(
                params,
                track,
                page,
                message,
                context_id=target_context,
                task_id=target_task,
                agent=prepared_agent,
            )
            return
        control_sequence, question = self._control_sequence, self._awaiting
        asked = _Asked(
            key=track.key,
            resume_from_pause=self._hold or self._offer_resume or self._resume_invited,
            reach=track.reach(),
            change=change,
            page=page,
            title=title,
            source=track.shows.get(page, ""),
            pages=frozenset(track.shows.keys() | set(track.pages())),
            steps=len(track.steps),
            about_picture=bool(PICTURE_WORDS.search(request)),
            working=not track.complete,
        )

        is_interlude_followup = interlude is not None and interlude.matches_context(
            track.key[0], context_id
        )

        async def settled(
            result: Any, *, properties: FunctionCallResultProperties | None = None
        ) -> None:
            accepted = isinstance(result, dict) and result.get("status") == "accepted"
            pending_update = None
            if is_interlude_followup and interlude is not None:
                interlude.followup_calls.discard(params.tool_call_id)
                task_id = result.get("task_id") if accepted else None
                if isinstance(task_id, str):
                    pending_update = self._confirm_interlude_followup(
                        interlude,
                        task_id,
                        result.get("task_state"),
                    )
                if not interlude.followup_calls and not self._formal_calls:
                    interlude.pending.clear()
            logger.info(f"Lecture tool lecture_board {kind}（{where}）{request!r}: {result}")
            if accepted and result.get("task_state") in UNPLAYABLE_TASK_STATES:
                result = {**result, "status": "error", "reason": self._lines["board_error"]}
            elif accepted:
                properties = FunctionCallResultProperties(run_llm=False)
                if self._control_sequence == control_sequence:
                    self._asked_for_more, self._went_on = True, False
                    self._hold = self._offer_resume = self._resume_invited = False
                    self._stopped = False
                    if is_interlude_followup and interlude is not None:
                        interlude.in_order = False
                    else:
                        self._in_order = False
                        self._order_from = None
                    if question is not None and self._awaiting is question:
                        self._suspended_question = (question[0], question[1]["id"])
                        self._awaiting = self._queued_option = self._nudge_at = None
                    task_id = result.get("task_id", track.key[1])
                    self._asked = replace(
                        asked,
                        key=(track.key[0], task_id),
                        reach=asked.reach if task_id == track.key[1] else -1,
                        working=asked.working or result.get("task_state") == "working",
                    )
                    delivered = self._tracks.get(self._asked.key)
                    if delivered is not None and delivered.reach() > self._asked.reach:
                        await self._check_what_was_asked(delivered)
                if pending_update is not None:
                    await self._on_narration(pending_update)
            elif isinstance(result, dict) and result.get("request_id"):
                if self._control_sequence == control_sequence:
                    self._clear_board_wait()
                result = unconfirmed_board_result(result, self._language)
            await params.result_callback(result, properties=properties)

        if is_interlude_followup and interlude is not None:
            interlude.followup_calls.add(params.tool_call_id)
        try:
            await self._delegate_incremental(
                replace(
                    params,
                    function_name="send_message",
                    arguments={
                        "agent": track.key[0],
                        "message": message,
                        "context_id": context_id,
                    },
                    result_callback=settled,
                )
            )
        except BaseException:
            if is_interlude_followup and interlude is not None:
                interlude.followup_calls.discard(params.tool_call_id)
            raise

    async def _board_interlude(
        self,
        params: FunctionCallParams,
        track: _Track,
        page: str,
        message: str,
        *,
        context_id: str | None,
        task_id: str | None,
        agent: str,
        from_prepared_offer: bool = False,
    ) -> None:
        was_held = self._hold and not (
            self._offer_resume or self._resume_invited or self._prepared_invited_was_resume
        )
        self._clear_prepared_invitation()
        self._redraw_invited = self._pending_redraw_prompt = False
        assert self._delegate is not None
        previous = self._interlude
        if previous is not None:
            if (
                not previous.started
                or previous.resume_track.left
                or previous.resume_track.context_id is None
                or not self.owns_context(
                    previous.resume_track.key[0],
                    previous.resume_track.context_id,
                )
                or (
                    context_id is not None
                    and (agent, context_id)
                    == (previous.resume_track.key[0], previous.resume_track.context_id)
                )
            ):
                if from_prepared_offer:
                    await self._ask_to_redraw(clear_reply=True)
                await params.result_callback(
                    {"status": "error", "reason": self._lines["interlude_unavailable"]}
                )
                return
            resume_track = previous.resume_track
            resume_page = previous.resume_page
            question = previous.question
            was_held = previous.was_held
            if self._speech is not None and self._speech.track.key in previous.tracks:
                await self._interrupt()
            self._discard_interlude(previous)
            replaced_interlude = True
        else:
            if (
                track.left
                or track.context_id is None
                or not self.owns_context(track.key[0], track.context_id)
            ):
                if from_prepared_offer:
                    await self._ask_to_redraw(clear_reply=True)
                await params.result_callback(
                    {"status": "error", "reason": self._lines["interlude_unavailable"]}
                )
                return
            question = self._suspended_question
            if self._awaiting is not None:
                question = (self._awaiting[0], self._awaiting[1]["id"])
            resume_track, resume_page = track, page
            if self._position is not None and (
                self._position[0].key[0],
                self._position[0].context_id,
            ) == (track.key[0], track.context_id):
                resume_track, resume_page = self._position
            replaced_interlude = False
        interlude = _Interlude(
            call_id=params.tool_call_id,
            context_id=context_id,
            task_id=task_id,
            resume_track=resume_track,
            resume_page=resume_page,
            agent=agent,
            was_held=was_held,
            question=question,
            control_sequence=self._control_sequence,
            from_prepared_offer=from_prepared_offer,
            replaced_interlude=replaced_interlude,
        )
        self._interlude = interlude
        self._sync_context_state()
        is_fast_handoff = task_id is not None and params.arguments.get("change") is not True
        method = "get_task" if is_fast_handoff else "send_message"
        arguments = {"agent": interlude.agent}
        if context_id is not None:
            arguments["context_id"] = context_id
        if task_id is not None:
            arguments["task_id"] = task_id
        if method == "send_message":
            if context_id is None and THEME_OPENS not in message and DESIGN_OPENS not in message:
                if self._course_art_direction is not None:
                    message = message + designed(self._course_art_direction)
                elif self._course_theme is not None:
                    message = message + themed(self._course_theme)
            arguments["message"] = message

        reported = False

        async def settled(
            result: Any,
            *,
            properties: FunctionCallResultProperties | None = None,
        ) -> None:
            nonlocal reported
            reported = True
            interlude.received = True
            abandoned_context = self._abandoned_calls.pop(interlude.call_id, None)
            returned_task = result.get("task_id") if isinstance(result, dict) else None
            returned_context = result.get("context_id") if isinstance(result, dict) else None
            state = result.get("task_state") if isinstance(result, dict) else None
            interlude.state = state if isinstance(state, str) else None
            if isinstance(returned_task, str) and returned_task:
                interlude.task_id = returned_task
            if isinstance(returned_context, str) and returned_context:
                interlude.context_id = returned_context
            key = (interlude.agent, interlude.task_id) if interlude.task_id else None
            if self._interlude is not interlude:
                if key is not None:
                    current = self._interlude
                    if not (
                        (current is not None and (current.agent, current.task_id) == key)
                        or (
                            abandoned_context is not None
                            and self._main_context == abandoned_context
                        )
                        or self.owns(key)
                    ):
                        self._abandon_task(key)
                await params.result_callback(result, properties=properties)
                return
            successful = isinstance(result, dict) and (
                result.get("status") == ("result" if is_fast_handoff else "accepted")
                and state not in UNPLAYABLE_TASK_STATES
                and key is not None
                and (interlude.agent, interlude.context_id)
                != (resume_track.key[0], resume_track.context_id)
            )
            if successful and key is not None:
                interlude.accepted = True
                self._consume_prepared_task(
                    interlude.agent,
                    interlude.context_id,
                    interlude.task_id,
                )
                self._abandoned_tasks.pop(key, None)
                update = interlude.pending.pop(key, None)
                for unselected in interlude.pending:
                    self._abandon_task(unselected)
                interlude.pending.clear()
                if update is not None:
                    await self._on_narration(update)
                elif (delivered := self._tracks.get(key)) is not None:
                    self._set_track_active(delivered, True)
                    interlude.tracks[key] = delivered
                properties = (
                    replace(properties, run_llm=False)
                    if properties is not None
                    else (FunctionCallResultProperties(run_llm=False))
                )
                self._sync_context_state()
            else:
                await self._end_interlude(interlude, failed=True)
                properties = FunctionCallResultProperties(run_llm=True)
                if isinstance(result, dict) and result.get("request_id"):
                    result = unconfirmed_board_result(result, self._language)
                elif state not in {"input_required", "auth_required"} and (
                    not isinstance(result, dict) or result.get("status") != "error"
                ):
                    result = {
                        **(result if isinstance(result, dict) else {}),
                        "status": "error",
                        "reason": self._lines["interlude_error"],
                    }
            await params.result_callback(result, properties=properties)

        try:
            await self._delegate(
                replace(params, function_name=method, arguments=arguments, result_callback=settled)
            )
        except asyncio.CancelledError:
            await self._end_interlude(interlude, failed=True)
            raise
        except Exception as error:
            if reported:
                raise
            logger.warning("Prepared lecture handoff failed: {}", type(error).__name__)
            await settled({"status": "error", "reason": self._lines["interlude_error"]})

    # ---- pipeline ----

    def begin_task_call(self, method: str, call_id: str) -> None:
        if method in {"send_message", "get_task"}:
            self._retrying_start = self._reply_unchecked = False
            self._formal_selection = True
            self._formal_calls[call_id] = (self._control_sequence, next(self._formal_call_order))

    def _newer_selection_pending(self, order: int) -> bool:
        return any(pending > order for _, pending in self._formal_calls.values())

    async def complete_task_call(
        self,
        method: str,
        call_id: str,
        result: Mapping[str, Any],
    ) -> None:
        """Activate a successful direct delegation before deciding whether it owns speech."""
        await self.flush_task_events()
        selection = self._formal_calls.pop(call_id, None)
        # A newer selection takes precedence even while its receipt is pending.
        # An older pending call must not suppress the latest failure or uncertainty.
        if selection is not None and self._newer_selection_pending(selection[1]):
            return
        agent, task_id, context_id = (
            result.get("agent"),
            result.get("task_id"),
            result.get("context_id"),
        )
        if method not in {"send_message", "get_task"} or (
            result.get("status") != ("result" if method == "get_task" else "accepted")
            or result.get("task_state") in UNPLAYABLE_TASK_STATES
            or not isinstance(agent, str)
            or not isinstance(task_id, str)
            or not isinstance(context_id, str)
        ):
            if not self._formal_calls:
                self._formal_updates.clear()
            if (
                selection is not None
                and selection[0] >= self._last_stop_sequence
                and selection[1] > self._confirmed_formal_order
                and (self._lectures is None or isinstance(agent, str) and self._lectures(agent))
                and (method == "send_message" or not self._active_tracks)
            ):
                self._confirmed_formal_order = selection[1]
                await self._retire_pending_opening()
                self._report_start_failure(
                    unknown=result.get("task_state") not in UNPLAYABLE_TASK_STATES
                )
            return
        key = (agent, task_id)
        context = (agent, context_id)
        update = self._formal_updates.pop(key, None)
        if not self._formal_calls:
            self._formal_updates.clear()
        track = self._tracks.get(key)
        interlude = self._interlude
        if selection is not None:
            control_sequence, order = selection
            if control_sequence < self._last_stop_sequence or order < self._confirmed_formal_order:
                if track is None and not (
                    interlude is not None and interlude.matches_task(key, context_id)
                ):
                    self._abandon_task(key)
                return
        preparation = self._prepared.get(context)
        if method == "get_task" and preparation is not None:
            report = preparation.tasks.get(task_id)
            if report is not None and report.kind == "opening_example":
                self._report_start_failure()
                return
        if interlude is not None:
            pending = interlude.pending.pop(key, None)
            if pending is not None and (update is None or pending.revision > update.revision):
                update = pending
        if (
            track is None
            and update is None
            and self._lectures is not None
            and not self._lectures(agent)
        ):
            return
        if selection is not None:
            self._confirmed_formal_order = selection[1]
        self.clear_opening()
        continues_main = (
            context == self._main_context
            and interlude is None
            and not self._stopped
            and (track is None or not track.left)
        )
        self._abandoned_tasks.pop(key, None)
        self._consume_prepared_task(agent, context_id, task_id)
        if continues_main:
            if update is not None:
                await self._on_narration(update)
            elif track is None and result.get("task_state") != "completed":
                track = self._tracks[key] = _Track(key, context_id=context_id)
                self._set_track_active(track, True)
                self._sync_context_state()
            return
        if track is None:
            track = self._tracks[key] = _Track(
                key,
                context_id=context_id,
                complete=result.get("task_state") == "completed",
            )
        self._set_track_active(track, True)
        hold_opening = (
            self._hold and selection is not None and selection[0] < self._control_sequence
        )
        self._main_context = context
        self._opening_task = key if not track.steps else None
        self._reset_lecture_context()
        self._clear_prepared_invitation()
        self._redraw_invited = self._pending_redraw_prompt = False
        self._control_sequence += 1
        await self._leave_other_lectures(key)
        self._hold = hold_opening
        self._offer_resume = self._resume_invited = False
        self._stopped = self._in_order = False
        self._order_from = self._thread = self._lead = None
        self._position = self._view = self._view_id = None
        self._suspended_question = None
        self._asked = None
        self._asked_for_more = self._went_on = False
        self._board_order = list(track.page_order())
        await self._set_state("paused" if self._hold else "playing" if track.steps else "idle")
        if hold_opening:
            await self._save_said()
        if update is not None:
            await self._on_narration(update)
        if track.html_id:
            for other in self._tracks.values():
                if (
                    other.left
                    and (other.key[0], other.context_id, other.html_id)
                    == (agent, context_id, track.html_id)
                    and other.key not in self._abandoned_tasks
                    and self._task_state(other.key) not in UNPLAYABLE_TASK_STATES
                ):
                    self._set_track_active(other, True)
            newest = max(self._deck_tracks(track), key=lambda other: other.version)
            order = self._narration.html_order(agent, track.html_id) if self._narration else None
            deleted = self._deleted_pages.get((agent, track.html_id), ())
            self._board_order = [
                page
                for page in (order if order is not None else newest.page_order())
                if page not in deleted
            ]
        self._sync_context_state()

    async def on_model_frame(self, model: FrameProcessor, frame: Frame) -> None:
        """Track a committed response before its frames queue behind TTS and audio output."""
        if isinstance(frame, LLMResponsePendingFrame):
            self._waiting_for_first_output = frame.pending
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._prepared_invited = None
            self._pending_replies.add(frame.id)
            self._await_reply = False
            self._model_reply_parts = []
        elif isinstance(frame, FunctionCallsStartedFrame):
            if any(call.function_name != CONTROL_TOOL.name for call in frame.function_calls):
                self._mixed_control_calls.update(
                    call.tool_call_id
                    for call in frame.function_calls
                    if call.function_name == CONTROL_TOOL.name
                )
        elif isinstance(frame, (FunctionCallResultFrame, FunctionCallCancelFrame)):
            self._mixed_control_calls.discard(frame.tool_call_id)
        elif isinstance(frame, LLMTextFrame) and self._model_reply_parts is not None:
            if frame.append_to_context:
                self._model_reply_parts.append(frame.text)
        elif isinstance(frame, LLMFullResponseEndFrame):
            reply = "".join(self._model_reply_parts or ())
            for tag in (*TAGS, *CLOSING_TAGS):
                reply = reply.replace(tag, "")
            frame.metadata[MODEL_REPLY_TEXT] = reply.strip()
            self._model_reply_parts = None
        elif isinstance(frame, InterruptionFrame):
            self._model_reply_parts = None
            self._mixed_control_calls.clear()

    def _clear_board_wait(self) -> None:
        self._pending_board_calls.clear()
        self._accepted_board_call = None
        self._delegated_at, self._expect_until = None, 0.0

    def _lecture_coming(self) -> bool:
        """Whether what was last delegated can come back as a lecture."""
        return self._can_lecture(self._asked_of)

    def _can_lecture(self, agent: str | None) -> bool:
        if agent is None or self._lectures is None:
            return True
        return self._lectures(agent)

    def _pause(self, usual: float) -> float:
        """How long to leave after the model's words before the lecture speaks.

        What the model says in the turn in which it hands over ("好，马上开讲") is an
        announcement, not a turn the learner might answer: the lecture follows on the next
        breath. These frames reach this processor behind the audio they belong to, so the
        pause is counted from the moment the words have been heard.
        """
        return HANDOVER_QUIET_S if self._delegated else usual

    async def _quiet(self, on: bool) -> None:
        """Have the page play what the system says quietly, or as loud as before."""
        if on == self._ducked or not self._duck:
            return
        self._ducked, self._unduck_at = on, float("inf")
        await self._emit({"type": "lecture_duck", "on": on})

    async def _loop(self) -> None:
        while True:
            await asyncio.sleep(0.1)
            try:
                if self._ducked and self._clock() >= self._unduck_at:
                    await self._quiet(False)
                await self._advance()
            except Exception as error:  # one bad step must not end the lecture
                logger.warning("Narration tick failed: {}: {}", type(error).__name__, error)

    async def _close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._tick is not None:
            await self.cancel_task(self._tick)
        if self._subscription is not None:
            await self._subscription.close()

    async def cleanup(self) -> None:
        await self._close()
        await super().cleanup()

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        now = self._clock()
        if isinstance(frame, StartFrame):
            self._subscription = self._narration.subscribe(self._on_narration)
            self._tick = self.create_task(self._loop(), "lecture_narration")
        elif isinstance(frame, (EndFrame, CancelFrame)):
            await self._close()
        elif isinstance(frame, RTVIClientMessageFrame) and frame.type in (
            CHOICE_MESSAGE,
            CONTROL_MESSAGE,
            MATERIAL_MESSAGE,
            COURSES_MESSAGE,
            VIEW_MESSAGE,
        ):
            data = frame.data if isinstance(frame.data, dict) else {}
            html_id, page_id = data.get("htmlId"), data.get("pageId")
            named = (
                (html_id, page_id)
                if isinstance(html_id, str) and isinstance(page_id, str)
                else None
            )
            if frame.type == CHOICE_MESSAGE:
                await self.answer(data.get("option"), page=named)
            elif frame.type == CONTROL_MESSAGE:
                action = data.get("action")
                if (
                    action in ("goto", "repeat")
                    and named is None
                    and ("htmlId" in data or "pageId" in data)
                ):
                    return
                result = await self.control(action, page_name=data.get("page"), page_id=named)
                if named is not None and action in ("goto", "repeat") and result["status"] != "ok":
                    await self._emit(
                        {
                            "type": "lecture_control_unavailable",
                            "htmlId": html_id,
                            "pageId": page_id,
                        }
                    )
            elif frame.type == VIEW_MESSAGE:
                page = data.get("page")
                self._view = page if isinstance(page, str) and page else None
                self._view_id = named if isinstance(page, str) else None
            elif frame.type == COURSES_MESSAGE:
                await self.take_courses(data.get("courses"))
            else:
                await self.take_material(data.get("name"), data.get("text"))
            return
        elif isinstance(frame, RTVIServerMessageFrame):
            data = frame.data if isinstance(frame.data, dict) else {}
            if data.get("type") == "action_tag" and isinstance(data.get("tag"), str):
                self._tags.add(data["tag"])
        elif isinstance(frame, NarrationStepEndFrame):
            if self._speech is not None and frame.step_id == self._speech.identity:
                await self._finished(self._speech)
            return
        elif isinstance(frame, TTSStartedFrame):
            if self._speech is not None and not self._speech.cued:
                await self._cue(self._speech)
        elif isinstance(frame, TTSAudioRawFrame):
            # The output passes each piece of audio on once it has been sent. A step handed
            # over ahead keeps the line sounding, so no start of speech marks its first word.
            if self._speech is not None and self._speech.began == float("inf"):
                self._speech.began = now
        elif isinstance(frame, BotStartedSpeakingFrame):
            self._bot_speaking = self._bot_spoke = True
            self._sound_at = now
            if self._speech is not None and self._speech.began == float("inf"):
                self._speech.began = now
            if self._shown == "listening" and self._speech is None:
                await self._show("answering")
        elif isinstance(frame, BotStoppedSpeakingFrame):
            self._bot_speaking = False
            self._sound_at = now
            if self._model_busy:
                self._not_before = max(self._not_before, now + self._pause(RESUME_QUIET_S))
        elif isinstance(frame, UserStartedSpeakingFrame):
            self._user_speaking = True
            self._retrying_start = False
            if self._state == "playing" and not self._hold:
                self._hold = self._offer_resume = self._consent_pending = True
                await self._save_said()
            if self._prepared_invited is None:
                self._prepared_invited_was_resume = False
            self._reply_asks_question = False
            # A new request: what was to open the next step belonged to the one before.
            self._lead = None
            if self._nudge_at is not None:
                # The learner is saying something: the reminder waits its time again.
                self._nudge_at = now + NUDGE_AFTER_S
            self._delegated = self._acted = False
            self._tags.clear()
            self._await_reply, self._reply_deadline = True, float("inf")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            self._user_speaking = False
            # It was a turn: what follows is the reply's business, not a wait of its own.
            self._heard, self._heard_until = False, 0.0
            self._reply_unchecked = True
            self._reply_deadline = now + REPLY_WAIT_S
            self._bot_spoke = False
        elif isinstance(frame, InterruptionFrame):
            self._waiting_for_first_output = False
            self._pending_replies.clear()
            self._output_replies.clear()
            await self._cut()
            # What was being said is gone; whatever comes next is heard at full volume.
            await self._quiet(False)
        elif isinstance(frame, VADUserStartedSpeakingFrame):
            self._hear(True, now)
            if self._bot_speaking:
                await self._quiet(True)
        elif isinstance(frame, VADUserStoppedSpeakingFrame):
            self._hear(False, now)
            if self._ducked:
                self._unduck_at = now + UNDUCK_AFTER_S
        elif isinstance(frame, LLMFullResponseStartFrame):
            self._prepared_invited = None
            if self._resume_invited:
                self._resume_invited = False
                await self._save_said()
            self._redraw_invited = self._pending_redraw_prompt = False
            self._pending_replies.add(frame.id)
            self._output_replies.append(frame.id)
            self._await_reply = False
            self._interjected = True
        elif isinstance(frame, LLMFullResponseEndFrame):
            # TTS and the output queue this marker behind the reply, including silent turns.
            if self._output_replies:
                self._pending_replies.discard(self._output_replies.popleft())
            if not self._calls and not self._pending_replies and not self._acted:
                self._prepared_invited_was_resume = False
            said = str(frame.metadata.get(MODEL_REPLY_TEXT, "") or "")
            if said:
                self._reply_asks_question = said.endswith(("？", "?"))
            self._not_before = max(self._not_before, now + self._pause(REPLY_SETTLE_S))
        elif isinstance(frame, FunctionCallsStartedFrame):
            self._calls.update(call.tool_call_id for call in frame.function_calls)
            self._acted = True
            handed = [
                call
                for call in frame.function_calls
                if call.function_name in DELEGATING
                and (
                    call.function_name != BOARD_TOOL.name
                    or invalid_board_identifier(call.arguments or {}) is None
                )
            ]
            wait_agents = {
                call.tool_call_id: (
                    None
                    if call.function_name == BOARD_TOOL.name
                    else str((call.arguments or {}).get("agent") or "")
                )
                for call in handed
                if call.function_name in {"send_message", BOARD_TOOL.name}
            }
            # Rank board-capable agents higher within a batch, then retain that order
            # as parallel calls settle.
            ordered_agents = sorted(
                wait_agents.items(), key=lambda call: self._can_lecture(call[1])
            )
            for call_id, agent in ordered_agents:
                self._board_call_sequence += 1
                self._pending_board_calls[call_id] = _BoardCall(
                    sequence=self._board_call_sequence, at=now, agent=agent
                )
            if handed and handed[-1].tool_call_id in wait_agents:
                latest = self._pending_board_calls[ordered_agents[-1][0]]
                self._delegated = True
                self._expect_until = now + FOLLOW_UP_WAIT_S
                self._delegated_at, self._asked_of = latest.at, latest.agent
        elif isinstance(frame, (FunctionCallResultFrame, FunctionCallCancelFrame)):
            is_final = (
                isinstance(frame, FunctionCallCancelFrame)
                or frame.properties is None
                or frame.properties.is_final
            )
            if is_final:
                self._calls.discard(frame.tool_call_id)
                request = self._pending_board_calls.pop(frame.tool_call_id, None)
                if request is not None and self._delegated_at is not None:
                    accepted = (
                        isinstance(frame, FunctionCallResultFrame)
                        and isinstance(frame.result, dict)
                        and (
                            frame.result.get("status") == "accepted"
                            or (
                                frame.function_name == BOARD_TOOL.name
                                and frame.result.get("status") == "result"
                            )
                        )
                    )
                    if accepted:
                        previous = self._accepted_board_call
                        if previous is None or request.sequence > previous.sequence:
                            self._accepted_board_call = request
                    else:
                        remaining = list(self._pending_board_calls.values())
                        if self._accepted_board_call is not None:
                            remaining.append(self._accepted_board_call)
                        if remaining:
                            latest = max(remaining, key=lambda call: call.sequence)
                            self._delegated_at, self._asked_of = latest.at, latest.agent
                            self._expect_until = self._delegated_at + FOLLOW_UP_WAIT_S
                        else:
                            self._delegated = False
                            self._clear_board_wait()
            if (
                not self._calls
                and not self._pending_replies
                and (
                    isinstance(frame, FunctionCallCancelFrame)
                    or (frame.properties is not None and frame.properties.run_llm is False)
                )
            ):
                self._prepared_invited_was_resume = False
            if (
                isinstance(frame, FunctionCallResultFrame)
                and frame.function_name == "get_task"
                and frame.properties is not None
                and frame.properties.run_llm is False
                and isinstance(frame.result, dict)
                and frame.result.get("status") == "result"
                and self.owns((frame.result["agent"], frame.result["task_id"]))
            ):
                # The model has handed over speech, so replace the ordinary reply pause.
                self._delegated = True
                self._not_before = now + HANDOVER_QUIET_S
            else:
                self._not_before = max(self._not_before, now + self._pause(RESUME_QUIET_S))
        await self.push_frame(frame, direction)


class LectureCommands(FrameProcessor):
    """Before the model: a turn that is only a lecture command goes straight to the narrator.

    "先暂停一下" needs no thought, and a model round costs a second or two before the lecture
    reacts. Anything that says more than the command passes on to the model untouched.
    """

    def __init__(self, narrator: LectureNarrator, **kwargs: Any):
        super().__init__(**kwargs)
        self._narrator = narrator
        # The note of where the lecture stood at the learner's last turn; replaced each turn.
        self._standing: ChatCompletionDeveloperMessageParam | None = None

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, LLMContextFrame) and direction == FrameDirection.DOWNSTREAM:
            messages = frame.context.messages
            self._narrator.sync_prepared_messages(messages)
            last = messages[-1] if messages else None
            said = last.get("content") if isinstance(last, dict) else None
            spoken = said if isinstance(last, dict) and last.get("role") == "user" else None
            if frame.speculation:
                # A short command is often judged unfinished, and a reply is
                # then made ahead while the turn is waited out. Kept at the end of the turn,
                # that reply stood for the turn and the command never reached the lecture:
                # "继续讲" said to a paused lecture did nothing. The reply made ahead is
                # withdrawn, as it is when it calls a tool, so that the turn ends in the usual
                # way and the command is carried out then.
                if isinstance(spoken, str) and self._narrator.plain_command(spoken) is not None:
                    await self.broadcast_frame(EagerEndOfTurnCancelFrame)
                    return
            elif isinstance(spoken, str) and await self._narrator.command(
                spoken,
                context=frame.context,
            ):
                logger.info("Lecture command taken without a model round: {}", said)
                return
            standing = self._narrator.standing_note()
            previous = next(
                (index for index, message in enumerate(messages) if message is self._standing),
                None,
            )
            if previous is not None or spoken is not None:
                kept = list(messages)
                if previous is not None:
                    kept.pop(previous)
                note: ChatCompletionDeveloperMessageParam | None = None
                if standing is not None:
                    note = {"role": "developer", "content": standing}
                    if spoken is not None:
                        kept.append(note)
                    elif previous is not None:
                        kept.insert(previous, note)
                if note is not None or previous is not None:
                    frame.context.set_messages(kept)
                # A provisional context is a copy, so keep the committed note's identity.
                if not frame.speculation:
                    self._standing = note
        await self.push_frame(frame, direction)
