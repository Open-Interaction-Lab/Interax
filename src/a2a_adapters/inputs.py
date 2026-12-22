"""Interax Work's query contract: text or JSON Parts, plus optional skill and language metadata."""

import re

from a2a.types import Message
from a2a.utils.errors import ContentTypeNotSupportedError, InvalidParamsError
from google.protobuf.json_format import MessageToDict
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from a2a_adapters import METADATA_LANGUAGE

# Short BCP 47 tags: language, optional script and region.
LANGUAGE_PATTERN = r"[A-Za-z]{2,3}(?:-[A-Za-z]{4})?(?:-(?:[A-Za-z]{2}|[0-9]{3}))?"
SKILL_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"
METADATA_SKILL = "skill"


class QueryPart(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    query: str = Field(min_length=1, max_length=20000)
    skill_hint: str | None = Field(default=None, pattern=SKILL_PATTERN)


class QueryInput(QueryPart):
    conversation_language: str | None = None


def parse_input(message: Message) -> QueryInput:
    if len(message.parts) == 1 and message.parts[0].HasField("data"):
        part = message.parts[0]
        if part.media_type not in {"", "application/json"}:
            raise ContentTypeNotSupportedError("Structured input requires application/json")
        try:
            value = QueryPart.model_validate(MessageToDict(part.data))
        except ValidationError as exc:
            raise InvalidParamsError(
                "Expected JSON with query text and optional skill_hint"
            ) from exc
    elif message.parts and all(
        p.HasField("text") and p.media_type in {"", "text/plain"} for p in message.parts
    ):
        text = "\n".join(p.text for p in message.parts)
        if len(text) > 20000:
            raise InvalidParamsError("Input requires 1 to 20000 characters")
        value = QueryPart(query=text) if text else None
        if value is None:
            raise InvalidParamsError("Input requires 1 to 20000 characters")
    else:
        raise ContentTypeNotSupportedError("Use text/plain Parts or one application/json Part")
    value.query = value.query.strip()
    if not value.query:
        raise InvalidParamsError("Query must not be blank")
    skill = _metadata_skill(message)
    if skill is not None:
        if value.skill_hint not in {None, skill}:
            raise InvalidParamsError("metadata.skill conflicts with JSON skill_hint")
        value.skill_hint = skill
    language = None
    if METADATA_LANGUAGE in message.metadata:
        language = message.metadata[METADATA_LANGUAGE]
        if not isinstance(language, str) or not re.fullmatch(LANGUAGE_PATTERN, language):
            raise InvalidParamsError("metadata.conversation_language must be a short BCP 47 tag")
    return QueryInput(
        query=value.query, skill_hint=value.skill_hint, conversation_language=language
    )


def _metadata_skill(message: Message) -> str | None:
    """Read the Agent Card skill id a client selected through ``Message.metadata``."""
    if not message.HasField("metadata") or METADATA_SKILL not in message.metadata:
        return None
    skill = message.metadata[METADATA_SKILL]
    if not isinstance(skill, str) or re.fullmatch(SKILL_PATTERN, skill) is None:
        raise InvalidParamsError("metadata.skill must be an Agent Card skill id")
    return skill
