"""Frontend HTTP server: voice client, sessions, conversations, health and memory."""

import asyncio
import io
import os
import uuid
import wave
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from pathlib import Path
from weakref import WeakValueDictionary

import aiohttp
from fastapi import APIRouter, FastAPI, Request, WebSocket
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from loguru import logger
from pydantic import ValidationError
from starlette.middleware.base import RequestResponseEndpoint

from interax_voice.application import VoiceApplication
from interax_voice.audio_debug import AudioCapture, PlayedBatch, append_played, is_capture_id
from interax_voice.bailian import open_asr
from interax_voice.config import (
    TURN_TUNABLE,
    SessionOptions,
    TurnConfig,
    VoiceConfig,
)
from interax_voice.conversations import (
    ConversationRecorder,
    ConversationStore,
    is_conversation_id,
    new_conversation,
)
from interax_voice.jobs.ui import job_view
from interax_voice.pipeline import run_session
from interax_voice.recording import purge_recordings_daily
from interax_voice.services import (
    ApiKeyConfig,
    ASRConfig,
    AudioDuplexLLMConfig,
    BailianASRConfig,
    OpenAILiveLLMConfig,
    QwenRealtimeASRConfig,
)
from interax_voice.upstream_auth import inf_auth_headers
from voice_mem.config import MEMORY_AUDIO
from voice_mem.store import MemoryStore

WEB_DIST = Path(__file__).parent / "web" / "dist"
# Default timeout for service health requests.
API_TIMEOUT = aiohttp.ClientTimeout(total=10, sock_connect=5)
HEALTH_TIMEOUT = aiohttp.ClientTimeout(total=3)
# Left-brain facts returned by ``GET /memory``.
MEMORY_LIST_LIMIT = 200
VISITOR_COOKIE = "interax_visitor"
VISITOR_COOKIE_SECONDS = 365 * 24 * 3600
CLIENT_NOT_BUILT_PAGE = """<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>语音客户端尚未构建</title>
<body><h1>语音客户端尚未构建</h1>
<p>请在 <code>src/interax_voice/web</code> 下运行
<code>npm ci &amp;&amp; npm run build</code>，然后重启前台服务。</p></body></html>
"""


async def probe_health(
    http: aiohttp.ClientSession, url: str | None, *, headers: dict[str, str] | None = None
) -> dict:
    """GET ``url``, expecting 200; None leaves the service unchecked."""
    if url is None:
        return {"url": None, "ok": None, "checked": False}
    try:
        async with http.get(url, timeout=HEALTH_TIMEOUT, headers=headers) as response:
            if response.status == 200:
                return {"url": url, "ok": True, "checked": True}
            return {
                "url": url,
                "ok": False,
                "checked": True,
                "error": f"HTTP {response.status}",
            }
    except (aiohttp.ClientError, TimeoutError) as error:
        return {"url": url, "ok": False, "checked": True, "error": repr(error)}


async def probe_asr_protocol(
    http: aiohttp.ClientSession, config: ASRConfig
) -> dict[str, str | bool]:
    """Exercise the configured ASR protocol and release any created session."""
    if not isinstance(config, QwenRealtimeASRConfig):
        return await _probe_asr_protocol(http, config)
    # Finish creating and deleting the remote session even if the health request is cancelled.
    probe = asyncio.create_task(_probe_asr_protocol(http, config))
    try:
        return await asyncio.shield(probe)
    except asyncio.CancelledError:
        await asyncio.gather(probe, return_exceptions=True)
        raise


async def _probe_asr_protocol(
    http: aiohttp.ClientSession, config: ASRConfig
) -> dict[str, str | bool]:
    if isinstance(config, BailianASRConfig):
        socket, _ = await open_asr(
            http,
            url=config.url,
            api_key=config.resolve_api_key(),
            protocol=config.protocol,
            model=config.model,
            language=config.language,
            sample_rate=config.sample_rate,
            timeout=config.timeout,
        )
        # Inference ASR rejects finishing a task without valid audio.
        await socket.close()
        return {"url": config.url, "ok": True, "checked": True}
    url = (
        config.url
        if isinstance(config, QwenRealtimeASRConfig)
        else f"{config.base_url.rstrip('/')}/audio/transcriptions"
    )
    headers = (
        inf_auth_headers()
        if isinstance(config, QwenRealtimeASRConfig)
        else {"Authorization": f"Bearer {config.resolve_api_key()}"}
    )
    if isinstance(config, QwenRealtimeASRConfig):
        async with http.post(
            url, json={"language": config.language}, headers=headers, timeout=API_TIMEOUT
        ) as response:
            response.raise_for_status()
            payload = await response.json()
        if not isinstance(payload, dict):
            raise ValueError("ASR session response requires a non-empty session_id")
        session_id = payload.get("session_id")
        if not isinstance(session_id, str) or not session_id:
            raise ValueError("ASR session response requires a non-empty session_id")
        async with http.delete(
            f"{url.rstrip('/')}/{session_id}", headers=headers, timeout=API_TIMEOUT
        ) as response:
            response.raise_for_status()
    else:
        audio = io.BytesIO()
        with wave.open(audio, "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(16000)
            wav.writeframes(bytes(16000 * 2 // 4))
        form = aiohttp.FormData()
        form.add_field("file", audio.getvalue(), filename="probe.wav", content_type="audio/wav")
        form.add_field("model", config.model)
        if config.language is not None:
            form.add_field("language", config.language.value)
        async with http.post(url, data=form, headers=headers, timeout=API_TIMEOUT) as response:
            response.raise_for_status()
            payload = await response.json()
        if not isinstance(payload, dict):
            raise ValueError("ASR transcription response requires a text field")
        transcript = payload.get("text")
        if not isinstance(transcript, str):
            raise ValueError("ASR transcription response requires a text field")
    return {"url": url, "ok": True, "checked": True}


async def check_upstreams(config: VoiceConfig, http: aiohttp.ClientSession) -> dict[str, dict]:
    """Probe A2A agents and every service that has a ``health_url``; mark the others unchecked."""
    audio_duplex = isinstance(config.llm, AudioDuplexLLMConfig)
    uses_asr = not audio_duplex or (
        isinstance(config.llm, OpenAILiveLLMConfig) and config.llm.use_external_asr
    )
    urls = {
        "asr": config.asr.health_url if uses_asr else None,
        "tts": None if audio_duplex else config.tts.health_url,
        "llm": config.llm.health_url,
    }
    results = await asyncio.gather(
        probe_health(http, urls["asr"], headers=inf_auth_headers()),
        probe_health(http, urls["tts"], headers=inf_auth_headers()),
        probe_health(http, urls["llm"]),
    )
    health = dict(zip(urls, results, strict=True))
    if uses_asr and health["asr"]["ok"]:
        try:
            protocol = await probe_asr_protocol(http, config.asr)
        except (aiohttp.ClientError, TimeoutError, KeyError, ValueError) as error:
            protocol = {
                "ok": False,
                "checked": True,
                "error": f"ASR {config.asr.provider} protocol validation failed: {error}",
            }
            health["asr"].update(ok=False, error=protocol["error"])
        health["asr"]["protocol"] = protocol
    for name, agent in config.a2a.agents.items():
        token = os.environ.get(agent.token_env, "") if agent.token_env else ""
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        health[f"a2a:{name}"] = await probe_health(
            http, f"{agent.url.rstrip('/')}/.well-known/agent-card.json", headers=headers
        )
    return health


def create_app(
    config: VoiceConfig,
    *,
    routers: Sequence[APIRouter] = (),
    application: Callable[[Mapping[str, str]], VoiceApplication] | None = None,
    web_dist: Path | None = None,
    conversation_state_aliases: Mapping[str, str] | None = None,
) -> FastAPI:
    """Create the frontend app with optional application routes and bundled web assets."""
    web_dist = WEB_DIST if web_dist is None else web_dist

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        async with aiohttp.ClientSession(timeout=API_TIMEOUT) as http:
            app.state.http = http
            for name, result in (await check_upstreams(config, http)).items():
                if not result["checked"]:
                    logger.info(f"Upstream {name} has no health_url and is not checked")
                elif result["ok"]:
                    logger.info(f"Upstream {name} is available at {result['url']}")
                else:
                    logger.warning(
                        f"Upstream {name} is unavailable at {result['url']}: {result['error']}"
                    )
            if isinstance(config.llm, AudioDuplexLLMConfig):
                services = (("llm", config.llm),)
                if isinstance(config.llm, OpenAILiveLLMConfig) and config.llm.use_external_asr:
                    services = (("asr", config.asr), *services)
            else:
                services = (("asr", config.asr), ("tts", config.tts), ("llm", config.llm))
            for name, service in services:
                if isinstance(service, ApiKeyConfig):
                    try:
                        service.resolve_api_key()
                    except ValueError as error:
                        logger.error(f"Voice sessions will fail: {name} {error}")
            if config.memory.enabled:
                try:
                    config.memory.resolve_api_key()
                except ValueError as error:
                    logger.error(f"Memory will be unavailable: {error}")
            if not (web_dist / "index.html").exists():
                logger.warning(f"Voice client is not built: {web_dist} has no index.html")
            purging = asyncio.create_task(
                purge_recordings_daily(Path(config.recording.dir), config.recording.retention_days)
            )
            memory = MemoryStore(config.memory) if config.memory.enabled else None
            app.state.memory = memory
            try:
                if memory is None:
                    yield
                    return
                # Loading the models takes ~20 s; sessions run without memory until it is ready.
                opening = asyncio.create_task(memory.open())
                try:
                    yield
                finally:
                    # Queued behind the open on the store's write thread.
                    await memory.close()
                    await opening
            finally:
                purging.cancel()

    app = FastAPI(title="Interax Voice", lifespan=lifespan)
    for router in routers:
        app.include_router(router)
    conversations = ConversationStore(
        Path(config.conversation.dir), application_state_aliases=conversation_state_aliases
    )
    # Connected sessions hold the recorder for their shared conversation.
    recorders: WeakValueDictionary[str, ConversationRecorder] = WeakValueDictionary()
    open_locks: dict[str, tuple[asyncio.Lock, int]] = {}
    per_visitor = config.conversation.per_visitor

    @asynccontextmanager
    async def conversation_open_lock(key: str | None) -> AsyncIterator[None]:
        if key is None:
            yield
            return
        lock, users = open_locks.get(key, (asyncio.Lock(), 0))
        open_locks[key] = (lock, users + 1)
        try:
            async with lock:
                yield
        finally:
            current_lock, remaining = open_locks[key]
            if remaining <= 1:
                open_locks.pop(key, None)
            else:
                open_locks[key] = (current_lock, remaining - 1)

    @app.middleware("http")
    async def name_the_visitor(request: Request, call_next: RequestResponseEndpoint) -> Response:
        known = request.cookies.get(VISITOR_COOKIE, "")
        request.state.visitor = known if is_conversation_id(known) else uuid.uuid4().hex
        response = await call_next(request)
        if per_visitor and request.state.visitor != known:
            # Kept from scripts on the page, which have no use for it; anyone
            # who could read it could read that visitor's conversations.
            response.set_cookie(
                VISITOR_COOKIE,
                request.state.visitor,
                max_age=VISITOR_COOKIE_SECONDS,
                httponly=True,
                samesite="lax",
            )
        return response

    capture_root = Path(config.log.dir) / "audio"

    @app.get("/turn-schemes")
    async def turn_schemes() -> JSONResponse:
        """The configured turn schemes and settings, and the session options' defaults, that a
        connection gets unless it asks for others."""
        return JSONResponse(
            {
                **config.turn.model_dump(include=set(TURN_TUNABLE)),
                "memory_audio": config.memory.memory_audio,
                "record": config.recording.record,
            }
        )

    @app.get("/health")
    async def health(request: Request) -> JSONResponse:
        http = request.app.state.http
        turn = config.turn
        uses_voxturn = "voxturn" in (turn.eot, turn.barge_in)
        upstreams, voxturn = await asyncio.gather(
            check_upstreams(config, http),
            probe_health(
                http,
                f"{turn.voxturn_url.rstrip('/')}/health" if uses_voxturn else None,
                headers=inf_auth_headers(),
            ),
        )
        ok = all(result["ok"] for result in upstreams.values() if result["checked"])
        unused = set()
        if isinstance(config.llm, AudioDuplexLLMConfig):
            unused.add("tts")
            if not isinstance(config.llm, OpenAILiveLLMConfig) or not config.llm.use_external_asr:
                unused.add("asr")
        unchecked = [
            name
            for name, result in upstreams.items()
            if not result["checked"] and name not in unused
        ]
        status = "error" if not ok else "unchecked" if unchecked else "ok"
        # Memory and VoxTurn are optional: the voice works without memory, and sessions fall
        # back to the old turn schemes without VoxTurn, so neither affects ``ok``.
        memory: MemoryStore | None = request.app.state.memory
        memory_status = (
            {"status": "disabled"}
            if memory is None
            else {"status": memory.status, "error": memory.error or None}
        )
        return JSONResponse(
            {
                "ok": ok,
                "status": status,
                "unchecked": unchecked,
                "upstreams": upstreams,
                "voxturn": voxturn,
                "memory": memory_status,
            },
            status_code=200 if ok else 503,
        )

    @app.get("/memory")
    async def memory_list(request: Request) -> JSONResponse:
        memory: MemoryStore | None = request.app.state.memory
        if memory is None:
            return JSONResponse({"status": "disabled"})
        if memory.status != "ready":
            return JSONResponse(
                {"status": memory.status, "space": memory.config.space, "left": [], "right": []}
            )
        return JSONResponse(await memory.list_items(MEMORY_LIST_LIMIT))

    @app.delete("/memory/left/{memory_id}")
    async def memory_delete(memory_id: str, request: Request) -> JSONResponse:
        memory: MemoryStore | None = request.app.state.memory
        if memory is None or memory.status != "ready":
            status = "disabled" if memory is None else memory.status
            return JSONResponse({"status": status}, status_code=409)
        if not await memory.delete_left(memory_id):
            return JSONResponse({"error": f"no memory {memory_id}"}, status_code=404)
        return JSONResponse({"status": "ready", "deleted": memory_id})

    @app.post("/memory/clear")
    async def memory_clear(request: Request) -> JSONResponse:
        memory: MemoryStore | None = request.app.state.memory
        if memory is None or memory.status != "ready":
            status = "disabled" if memory is None else memory.status
            return JSONResponse({"status": status}, status_code=409)
        trash = await memory.clear()
        return JSONResponse({"status": "ready", "trash": str(trash)})

    @app.get("/conversations")
    async def conversation_list(request: Request) -> JSONResponse:
        records = await asyncio.to_thread(conversations.list_all)
        summaries = [
            {
                **record.model_dump(exclude={"turns", "jobs", "owner"}),
                "num_turns": len(record.turns),
            }
            for record in records
            if not per_visitor or record.owner == request.state.visitor
        ]
        return JSONResponse({"conversations": summaries})

    @app.post("/conversations")
    async def conversation_create() -> JSONResponse:
        # Only an id: the record is written once the conversation's first turn ends.
        return JSONResponse({"id": new_conversation().id}, status_code=201)

    @app.get("/conversations/{conversation_id}")
    async def conversation_get(conversation_id: str, request: Request) -> JSONResponse:
        if not is_conversation_id(conversation_id):
            return JSONResponse({"error": "invalid conversation id"}, status_code=400)
        try:
            record = await asyncio.to_thread(conversations.load, conversation_id)
        except ValidationError as error:
            logger.warning(f"Unreadable conversation {conversation_id}: {error!r}")
            return JSONResponse(
                {"error": f"conversation {conversation_id} is unreadable"}, status_code=409
            )
        if record is None or (per_visitor and record.owner != request.state.visitor):
            # Another visitor's conversation is answered like one that does not exist.
            return JSONResponse({"error": f"no conversation {conversation_id}"}, status_code=404)
        return JSONResponse(
            {
                **record.model_dump(exclude={"jobs", "owner"}),
                "jobs": [job_view(job) for job in record.jobs],
            }
        )

    @app.delete("/conversations/{conversation_id}")
    async def conversation_delete(conversation_id: str, request: Request) -> JSONResponse:
        if not is_conversation_id(conversation_id):
            return JSONResponse({"error": "invalid conversation id"}, status_code=400)
        if per_visitor:
            try:
                record = await asyncio.to_thread(conversations.load, conversation_id)
            except ValidationError:
                record = None
            owned = record is not None and record.owner == request.state.visitor
        else:
            owned = True
        if not owned or not await asyncio.to_thread(conversations.delete, conversation_id):
            return JSONResponse({"error": f"no conversation {conversation_id}"}, status_code=404)
        return JSONResponse({"deleted": conversation_id})

    @app.websocket("/ws-client")
    async def ws_client(websocket: WebSocket) -> None:
        # ``?conversation=<id>`` continues that conversation, or starts it under that id.
        conversation_id = websocket.query_params.get("conversation")
        if conversation_id is not None and not is_conversation_id(conversation_id):
            await websocket.close(code=1008, reason="invalid conversation id")
            return
        known = websocket.cookies.get(VISITOR_COOKIE, "")
        visitor = known if is_conversation_id(known) else uuid.uuid4().hex
        # ``?debug_audio=<id>`` records the bot audio this session sends, for playback diagnosis.
        capture_id = websocket.query_params.get("debug_audio")
        query = websocket.query_params
        overrides = {key: query[key] for key in TURN_TUNABLE if key in query}
        options = {key: query[key] for key in SessionOptions.model_fields if key in query}
        close_reason: str | None = None
        accept_before_close = False
        recorder: ConversationRecorder | None = None
        session_application = None
        turn: TurnConfig | None = None
        session_options: SessionOptions | None = None
        async with conversation_open_lock(conversation_id):
            recorder = recorders.get(conversation_id) if conversation_id is not None else None
            saved = None
            if recorder is None and conversation_id is not None:
                try:
                    saved = await asyncio.to_thread(conversations.load, conversation_id)
                except ValidationError as error:
                    logger.warning(f"Unreadable conversation {conversation_id}: {error!r}")
                    close_reason = "unreadable conversation"
            if close_reason is None:
                conversation = recorder.conversation if recorder is not None else saved
                if per_visitor and conversation is not None and conversation.owner != visitor:
                    close_reason = "no such conversation"
                elif capture_id is not None and not is_capture_id(capture_id):
                    close_reason = "invalid debug_audio id"
                else:
                    try:
                        session_application = (
                            application(query) if application is not None else None
                        )
                        turn = TurnConfig.model_validate({**config.turn.model_dump(), **overrides})
                        session_options = SessionOptions.model_validate(
                            {
                                "memory_audio": config.memory.memory_audio,
                                "record": config.recording.record,
                                **options,
                            }
                        )
                    except ValidationError as error:
                        kind = (
                            "turn setting"
                            if error.title == TurnConfig.__name__
                            else "session option"
                        )
                        reason = "; ".join(
                            f"{'.'.join(map(str, e['loc'])) or 'barge_in'}: {e['msg']}"
                            for e in error.errors()
                        )
                        # Accepted first: closing during the handshake hides the reason.
                        accept_before_close = True
                        close_reason = f"invalid {kind}: {reason}"[:120]
                    else:
                        conversation = conversation or new_conversation(conversation_id)
                        if recorder is None:
                            if per_visitor:
                                conversation.owner = visitor
                            recorder = ConversationRecorder(conversations, conversation)
                            recorders[conversation.id] = recorder
        if close_reason is not None:
            if accept_before_close:
                await websocket.accept()
            await websocket.close(code=1008, reason=close_reason)
            return
        assert recorder is not None and turn is not None and session_options is not None
        conversation = recorder.conversation
        emotion, voiceprint = MEMORY_AUDIO[session_options.memory_audio]
        record = session_options.record == "on"
        if not config.memory.allow_client_audio:
            emotion = emotion and config.memory.emotion
            voiceprint = voiceprint and config.memory.voiceprint
        if not config.recording.allow_client_override:
            record = record and config.recording.enabled
        memory = config.memory.model_copy(update={"emotion": emotion, "voiceprint": voiceprint})
        recording = config.recording.model_copy(update={"enabled": record})
        session_config = config.model_copy(
            update={"turn": turn, "memory": memory, "recording": recording}
        )
        await websocket.accept()
        capture = (
            await asyncio.to_thread(AudioCapture.start, capture_root, capture_id)
            if capture_id is not None
            else None
        )
        logger.info(
            f"Voice session connected from {websocket.client} in conversation "
            f"{conversation.id} ({len(conversation.turns)} turns)"
        )
        try:
            await run_session(
                websocket,
                session_config,
                websocket.app.state.http,
                websocket.app.state.memory,
                recorder,
                capture=capture,
                application=session_application,
                conversation_language=session_options.language,
            )
        finally:
            if capture is not None:
                capture.close()
            # Pipecat's own cancel messages are DEBUG; this INFO line marks the session end.
            logger.info(f"Voice session ended from {websocket.client}")

    @app.post("/debug/audio/{capture_id}/played")
    async def debug_audio_played(capture_id: str, batch: PlayedBatch) -> JSONResponse:
        if not await asyncio.to_thread(append_played, capture_root, capture_id, batch):
            return JSONResponse({"error": f"no audio capture {capture_id}"}, status_code=404)
        return JSONResponse({"ok": True})

    @app.get("/")
    async def index() -> Response:
        index_html = web_dist / "index.html"
        if not index_html.exists():
            return HTMLResponse(CLIENT_NOT_BUILT_PAGE, status_code=503)
        return FileResponse(index_html)

    # A client built after startup is served once the server restarts.
    if web_dist.is_dir():
        app.mount("/", StaticFiles(directory=web_dist), name="web")

    return app
