"""Persistent preparation conversation with structured decisions and history compaction."""

import json
from typing import Any, Literal, cast

from openai import AsyncOpenAI
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from interax_voice.trace import SessionTrace
from voice_intent.config import AgentGuidance, IntentConfig
from voice_intent.prompt import compact_prompt, intent_prompt


class OperationParams(BaseModel):
    model_config = ConfigDict(extra="forbid")
    message: str | dict[str, Any] | None = None
    context_id: str = ""
    task_id: str = ""
    skill: str = ""
    summary: str = Field(default="", max_length=1500)


class Operation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent: str = Field(min_length=1)
    method: Literal["send_message", "get_task", "cancel_task", "archive_task"]
    params: OperationParams

    @model_validator(mode="after")
    def check_arguments(self) -> "Operation":
        if self.method == "archive_task":
            if (
                not self.params.task_id
                or not self.params.summary.strip()
                or self.params.message is not None
                or self.params.skill
            ):
                raise ValueError(
                    "archive_task requires task_id, a summary, and no message or skill"
                )
            return self
        if self.params.summary:
            raise ValueError("summary is only supported by archive_task")
        if self.method == "send_message":
            if not self.params.message:
                raise ValueError("send_message requires a message")
        elif not self.params.task_id or self.params.message is not None or self.params.skill:
            raise ValueError("get_task/cancel_task require task_id and no message or skill")
        return self


class Report(BaseModel):
    model_config = ConfigDict(extra="forbid")
    agent: str = Field(min_length=1)
    context_id: str = ""
    task_id: str = ""
    text: str = Field(min_length=1, max_length=3000)
    artifact_ids: list[str] = Field(default_factory=list)


class Decision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    operations: list[Operation] = Field(default_factory=list[Operation], max_length=16)
    reports: list[Report] = Field(default_factory=list[Report], max_length=16)
    memo: str = Field(default="", max_length=3000)


class IntentModel:
    def __init__(
        self, config: IntentConfig, *, language: str = "zh", trace: SessionTrace | None = None
    ):
        self.language = language
        self.config = config
        self.trace = trace or SessionTrace()
        self._instructions = intent_prompt(config, language)
        self._history: list[ChatCompletionMessageParam] = []
        self._summary = ""
        self._dialogue_revision = 0
        self.agents: list[dict[str, Any]] = []
        self.client = AsyncOpenAI(
            api_key=config.resolve_api_key(),
            base_url=config.base_url,
            timeout=config.timeout_s,
            max_retries=0,
        )

    def set_agent_guidance(self, guidance: dict[str, AgentGuidance]) -> None:
        """Finalize the session instructions after discovering agent capabilities."""
        self.config = self.config.model_copy(update={"agent_guidance": guidance})
        self._instructions = intent_prompt(self.config, self.language)

    def set_agents(self, agents: list[dict[str, Any]]) -> None:
        """Keep capability descriptions in a stable system-prefix order."""
        self.agents = sorted(agents, key=lambda agent: agent["agent"])

    async def __call__(self, snapshot: dict[str, Any]) -> Decision:
        system = (
            self._instructions + "\n" + json.dumps(Decision.model_json_schema(), ensure_ascii=False)
        )
        system += "\nAvailable agents:\n" + json.dumps(
            self.agents, ensure_ascii=False, sort_keys=True
        )
        current = dict(snapshot)
        revision = snapshot.get("dialogue_revision")
        if revision is not None:
            count = revision - self._dialogue_revision
            dialogue = snapshot.get("dialogue", [])
            current["dialogue"] = dialogue[-count:] if count > 0 else []
            if count > len(dialogue):
                current["omitted_dialogue"] = count - len(dialogue)
        user: ChatCompletionMessageParam = {
            "role": "user",
            "content": json.dumps(current, ensure_ascii=False),
        }
        await self._compact(system, user)
        messages: list[ChatCompletionMessageParam] = [{"role": "system", "content": system}]
        if self._summary:
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "Earlier history (for reference):\n"
                        if self.language == "en"
                        else "早期会话摘要（历史参考）：\n"
                    )
                    + self._summary,
                }
            )
            messages.append(
                {
                    "role": "assistant",
                    "content": (
                        "I will use the latest state for decisions."
                        if self.language == "en"
                        else "已读取历史摘要，以最新状态判断操作。"
                    ),
                }
            )
        messages.extend([*self._history, user])
        for attempt in range(2):
            self.trace.record("intent", "request", content={"messages": messages})
            response = await self.client.chat.completions.create(
                model=self.config.model,
                messages=messages,
                response_format={"type": "json_object"},
                max_tokens=4000,
                extra_body=self.config.extra_body,
            )
            content = response.choices[0].message.content
            if not content:
                raise ValueError("Intent model returned no decision")
            try:
                decision = Decision.model_validate_json(content)
            except ValidationError as error:
                if attempt:
                    raise
                messages.extend(
                    [
                        {"role": "assistant", "content": content},
                        {
                            "role": "user",
                            "content": (
                                "Fix the JSON validation errors: "
                                if self.language == "en"
                                else "输出未通过校验，请修正 JSON："
                            )
                            + json.dumps(
                                error.errors(
                                    include_input=False, include_context=False, include_url=False
                                ),
                                ensure_ascii=False,
                            ),
                        },
                    ]
                )
            else:
                # Commit a round only after validation. Failed attempts did not issue operations.
                self._history.extend([user, {"role": "assistant", "content": content}])
                if revision is not None:
                    self._dialogue_revision = revision
                return decision
        raise AssertionError("Decision loop must return or raise")

    async def _compact(self, system: str, user: ChatCompletionMessageParam) -> None:
        """Replace older complete rounds after a successful summary; keep recent rounds intact."""
        size = (
            len(system)
            + len(self._summary)
            + len(json.dumps([*self._history, user], ensure_ascii=False))
        )
        keep = self.config.compact_keep_rounds * 2
        if size <= self.config.compact_trigger_chars or len(self._history) <= keep:
            return
        earlier, recent = self._history[:-keep], self._history[-keep:]
        response = await self.client.chat.completions.create(
            model=self.config.model,
            messages=[
                {"role": "system", "content": compact_prompt(self.language)},
                {
                    "role": "user",
                    "content": json.dumps(
                        {
                            "previous_summary": self._summary,
                            "rounds": earlier,
                            "max_summary_chars": self.config.compact_summary_chars,
                        },
                        ensure_ascii=False,
                    ),
                },
            ],
            response_format={"type": "json_object"},
            max_tokens=4000,
            extra_body=self.config.extra_body,
        )
        payload = json.loads(response.choices[0].message.content or "{}")
        summary = (
            cast(dict[str, object], payload).get("summary") if isinstance(payload, dict) else None
        )
        if not isinstance(summary, str) or not summary.strip():
            raise ValueError("Intent compaction returned no summary")
        if len(summary) > self.config.compact_summary_chars:
            raise ValueError("Intent compaction exceeded its summary budget")
        self._summary = summary
        self._history = recent
        self.trace.record(
            "intent",
            "compact",
            content={
                "summary": summary,
                "compacted_rounds": len(earlier) // 2,
                "retained_rounds": len(recent) // 2,
            },
        )

    async def close(self) -> None:
        await self.client.close()
