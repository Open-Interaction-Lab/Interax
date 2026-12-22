"""The process-wide VoiceMem space: recall, background writes, listing, deletion and clearing."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import re
import shutil
import threading
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Literal

from loguru import logger
from voicemem import gate, llm_config
from voicemem.config import build_kwargs
from voicemem.leftbrain import mem0_backend_store
from voicemem.leftbrain.cognitive_graph.slot_v2 import SlotV2
from voicemem.leftbrain.query_embedding import query_embedding_scope
from voicemem.memory_api import build_memory_context
from voicemem.utils.common import space

from voice_mem.audio import BYTES_PER_SECOND, TURNS_DIR, AudioLayer, fact_audio
from voice_mem.config import MemoryConfig, NoTrace, Trace

E5_REPO = "intfloat/multilingual-e5-small"
E5_ALLOWED_FILES = [
    "1_Pooling/config.json",
    "config.json",
    "modules.json",
    "model.safetensors",
    "sentence_bert_config.json",
    "sentencepiece.bpe.model",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
]
# Retain the name used by older callers while the cache uses an explicit file allowlist.
E5_SKIPPED_FILES = ["onnx/*", "openvino/*", "pytorch_model.bin"]
# Facts are extracted and stored in this language; the frontend speaks Chinese.
MEMORY_LANGUAGE = "zh"
# With torch using all cores a recall took 1-3 s; 4 keep it near 75 ms (2026-10-29).
EMBED_THREADS = 4
# A write, clearing and shutdown wait this long for background writes; one takes about 20 s.
DRAIN_TIMEOUT_S = 60.0
# Right-brain profile notes listed per slot.
PROFILE_NOTES_PER_SLOT = 8
# With voiceprint on, recall searches this many times top_k and then drops other speakers'
# facts, so a space shared by several speakers still fills top_k with the speaker's own.
SPEAKER_SEARCH_FACTOR = 4
# A role name opening a sentence starts a turn the reply LLM made up; cut there before extraction.
# Without a colon the role name must be glued to CJK text, so prose like "User research" is kept.
MADE_UP_TURN = re.compile(
    r"(?:^|(?<=[。！？!?；;\n.，,]))\s*"
    r"(?:\**(?:user|assistant|human)\**\s*(?:[(（][^)）\n]{0,20}[)）]\s*)?\**\s*[:：]"
    r"|(?:用户|助手)说?\s*[:：])"
    r"|(?:^|(?<=[。！？!?；;\n]))\s*(?:user|assistant|human)(?=[\u4e00-\u9fff，,])",
    re.IGNORECASE,
)
NO_MEMORY_NOTE = (
    "记忆系统里没有找到和这句话相关的记忆。不要编造用户的经历、偏好或计划；用户问起时直接说不记得。"
)

Status = Literal["starting", "ready", "error", "clearing"]


@dataclass(frozen=True)
class Recall:
    """One recall: the gate's route, the block for the LLM and the hits behind it."""

    route: str
    # Prepended to the user's message; empty unless the route is deep.
    context: str
    # ``{id, text, date, score}`` per left-brain fact.
    left: list[dict[str, Any]]
    # ``{content, slot}`` per right-brain note.
    right: list[dict[str, Any]]
    elapsed_ms: float
    # The enrolled speaker recognized in the turn's voice, with voiceprint on.
    speaker: str | None = None


def open_voicemem(config: MemoryConfig, space_dir: Path) -> Any:
    """Configure the shared memory clients, then open and warm the space."""
    # The memory stack (torch, sentence-transformers, mem0) loads only when memory is enabled.
    import torch
    from huggingface_hub import snapshot_download
    from voicemem.core import VoiceMem

    started = time.monotonic()
    # VoiceMem(api_key=...) would overwrite OPENAI_API_KEY for other providers.
    llm_config.memory_credentials = (config.resolve_api_key(), config.llm_base_url)
    os.environ["VOICEMEM_CHAT_MODEL"] = config.llm_model
    os.environ["VOICEMEM_CHAT_EXTRA_BODY"] = json.dumps(config.llm_extra_body)
    logger.info("Preparing memory checkpoint {} in the Hugging Face cache", E5_REPO)
    os.environ["VOICEMEM_E5_MODEL"] = snapshot_download(E5_REPO, allow_patterns=E5_ALLOWED_FILES)
    # mem0 keeps a config file in ~/.mem0 unless told otherwise.
    os.environ["MEM0_DIR"] = str(space_dir.parent.parent / "mem0")
    torch.set_num_threads(EMBED_THREADS)
    vm = VoiceMem(
        memory_root=str(space_dir),
        base_url=config.llm_base_url,
        mode="text_mode",
        memory_language=MEMORY_LANGUAGE,
        top_k=config.top_k,
        # The audio layer computes emotion and speaker itself (voice_mem.audio).
        enable_emotion=False,
        enable_voiceprint=False,
        enable_scene=False,
        enable_music=False,
        enable_abnormal_sound=False,
        **build_kwargs(
            {
                "embedding": {"provider": "local", "config": {"language": MEMORY_LANGUAGE}},
                "slots": {"provider": "local", "config": {"language": MEMORY_LANGUAGE}},
            }
        ),
    )
    # Load E5, the slot classifier, the vector store and the gate's prototypes now, not on
    # the first turn. ``warmup()`` is not used: it also starts VoiceMem's own ASR and VAD.
    vm.search("你好")
    gate.route("帮我想想", language=MEMORY_LANGUAGE)
    logger.info(
        f"Memory space {space_dir} opened in {time.monotonic() - started:.1f}s "
        f"(writes use {config.llm_model})"
    )
    return vm


def release_space(space_dir: Path) -> None:
    """Close the mem0 client VoiceMem caches per space, so the directory can be moved."""
    key = str(space.vectors(space_dir).resolve())
    client = mem0_backend_store._MEM0_CLIENT_CACHE.pop(key, None)
    # mem0 is opened on first use, so a space that was never read has no client.
    if client is not None:
        client.vector_store.client.close()
        client.db.close()


class MemoryStore:
    """Owns the VoiceMem instance shared by every session of the process.

    Recall and listing run on a read pool; writes, deletion, clearing and shutdown run in
    order on a single write thread. Reads are counted in ``num_reads`` and VoiceMem's own
    fact extraction threads in ``pending``, so clearing and shutdown can wait for both, and
    each write waits for the previous turn's extraction to keep turns in order.

    The audio layer loads when a session first asks for it (:meth:`ensure_audio`); each
    recall and write says whether its session uses emotion and voiceprint.
    """

    def __init__(self, config: MemoryConfig) -> None:
        self.config = config
        self.root = Path(config.dir).resolve()
        self.space_dir = self.root / "spaces" / config.space
        self.status: Status = "starting"
        self.error = ""
        self.vm: Any = None
        self.audio: AudioLayer | None = None
        # Why the audio layer failed to load; it is not tried again until a restart.
        self.audio_error = ""
        self.audio_loading: asyncio.Task[AudioLayer | None] | None = None
        self.pending = 0
        self.idle = threading.Condition()
        self.num_reads = 0
        self.reads = threading.Condition()
        # Set once the lifespan stops; later writes and flushes are dropped.
        self.closed = False
        self.last_fact_ids: set[str] = set()
        self.last_note_ids: set[str] = set()
        self.read_pool = ThreadPoolExecutor(2, thread_name_prefix="memory-read")
        self.write_pool = ThreadPoolExecutor(1, thread_name_prefix="memory-write")
        # Matches a recall's voice to a speaker while the read thread searches.
        self.speaker_pool = ThreadPoolExecutor(2, thread_name_prefix="memory-speaker")

    async def open(self) -> None:
        """Open the space; on failure memory stays off and the error is reported in health."""
        try:
            self.vm = await asyncio.get_running_loop().run_in_executor(
                self.write_pool, open_voicemem, self.config, self.space_dir
            )
        # Missing extra, missing model, missing key or a broken space: the voice still works.
        except Exception as error:
            self.status = "error"
            self.error = f"{type(error).__name__}: {error}"
            logger.error(f"Memory is unavailable: {self.error}")
            return
        self.status = "ready"

    async def ensure_audio(self) -> AudioLayer | None:
        """The audio layer, loaded on the write thread by the first call; ``None`` if that failed.

        Concurrent calls share the one load, which a cancelled caller does not stop.
        """
        if self.audio_loading is None:
            self.audio_loading = asyncio.ensure_future(self.load_audio())
        return await asyncio.shield(self.audio_loading)

    async def load_audio(self) -> AudioLayer | None:
        try:
            self.audio = await asyncio.get_running_loop().run_in_executor(
                self.write_pool, AudioLayer, self.config, self.space_dir
            )
        # Missing extra, missing model or a closed store: sessions keep text-only memory.
        except Exception as error:
            self.audio_error = f"{type(error).__name__}: {error}"
            logger.error(f"Memory audio layer is unavailable until a restart: {self.audio_error}")
        return self.audio

    async def close(self) -> None:
        """Wait for background writes (bounded), flush the session batch and release the space."""
        with self.reads:
            self.closed = True
        with self.idle:
            self.idle.notify_all()
        await asyncio.get_running_loop().run_in_executor(self.write_pool, self.close_now)
        self.read_pool.shutdown(wait=False)
        self.write_pool.shutdown(wait=False)
        self.speaker_pool.shutdown(wait=False)

    def close_now(self) -> None:
        with self.reads:
            self.reads.wait_for(lambda: self.num_reads == 0)
        if self.vm is None:
            return
        self.drain()
        self.vm.flush()
        release_space(self.space_dir)
        self.vm = None

    @contextmanager
    def reading(self) -> Iterator[bool]:
        """Count a read if memory is ready, so clearing and closing wait for it to finish."""
        with self.reads:
            ready = self.status == "ready" and not self.closed
            self.num_reads += ready
        try:
            yield ready
        finally:
            with self.reads:
                self.num_reads -= ready
                self.reads.notify_all()

    async def recall(
        self, text: str, audio: bytes = b"", *, emotion: bool = False, voiceprint: bool = False
    ) -> Recall | None:
        """Gate ``text`` and, for a deep turn, search the space; ``None`` while not ready.

        With the session's ``voiceprint`` and the audio layer loaded, ``audio`` (the turn's
        speech) picks whose facts are recalled. With either flag the hits carry their
        speaker and emotion.
        """
        if self.status != "ready" or self.closed:
            return None
        return await asyncio.get_running_loop().run_in_executor(
            self.read_pool,
            partial(self.recall_now, text, audio, emotion=emotion, voiceprint=voiceprint),
        )

    def recall_now(
        self, text: str, audio: bytes = b"", *, emotion: bool = False, voiceprint: bool = False
    ) -> Recall | None:
        with self.reading() as ready:
            if not ready:
                return None
            started = time.perf_counter()
            route = gate.route(text, language=MEMORY_LANGUAGE)
            if route != gate.DEEP:
                self.last_fact_ids = set()
                self.last_note_ids = set()
                return Recall(route, "", [], [], (time.perf_counter() - started) * 1000)
            identifying = (
                self.speaker_pool.submit(self.audio.identify, audio, enroll=False)
                if self.audio is not None and voiceprint
                else None
            )
            top_k = self.config.top_k * (SPEAKER_SEARCH_FACTOR if identifying else 1)
            # Without slots VoiceMem ranks the whole space instead of the matching slots' facts.
            # The scope lets the search reuse the classifier's E5 encoding of the query.
            with query_embedding_scope():
                classified = self.vm.classify(text)
                result = self.vm.search(
                    text, slots=classified.slots, entities=classified.entities, top_k=top_k
                )
            speaker = None
            if identifying is not None:
                # Only the speaker's own and unattributed facts; an unknown voice gets only
                # unattributed ones. Profile notes and the bot's stored replies carry no
                # speaker but belong to someone's conversation, so none are recalled.
                speaker = identifying.result()
                hits = [
                    h
                    for h in result.hits
                    if h.metadata.get("role") != "assistant"
                    and fact_audio(h.metadata)["speaker"] in (None, speaker)
                ]
                result = dataclasses.replace(result, hits=hits[: self.config.top_k], rb_hits=[])
            left = [
                {
                    "id": hit.memory_id,
                    "text": hit.text,
                    "date": hit.observed_at,
                    "score": hit.score,
                    **(fact_audio(hit.metadata) if emotion or voiceprint else {}),
                }
                for hit in result.hits
            ]
            right = [
                {"content": hit.content, "slot": hit.metadata.get("slot_name") or hit.source}
                for hit in result.rb_hits
            ]
            self.last_fact_ids = {hit.memory_id for hit in result.hits}
            self.last_note_ids = {
                hit.metadata["trait_id"] for hit in result.rb_hits if "trait_id" in hit.metadata
            }
            context = build_memory_context(result) or NO_MEMORY_NOTE
            elapsed_ms = (time.perf_counter() - started) * 1000
            return Recall(route, context, left, right, elapsed_ms, speaker)

    def write(
        self,
        user_text: str,
        agent_reply: str,
        session: str,
        trace: Trace | None = None,
        turn: int | None = None,
        audio: bytes = b"",
        *,
        emotion: bool = False,
        voiceprint: bool = False,
    ) -> None:
        """Queue one turn: the user's words and what the bot said, up to any made-up turn.

        The time it waited in the queue and the write itself are recorded in ``trace``, as
        part of ``turn`` however late they finish. ``audio`` is the user's speech of the
        turn; once the audio layer is loaded it is saved with the session's ``emotion``
        label and ``voiceprint`` speaker, if the session uses either.
        """
        if self.closed:
            logger.info(f"Memory write in session {session} skipped: memory is closed")
            return
        made_up = MADE_UP_TURN.search(agent_reply)
        if made_up is not None:
            logger.warning(
                f"Memory write in session {session}: reply cut at char {made_up.start()} "
                f"of {len(agent_reply)}, before a turn the LLM made up"
            )
            agent_reply = agent_reply[: made_up.start()].rstrip()
        self.write_pool.submit(
            self.ingest,
            user_text,
            agent_reply,
            session,
            trace or NoTrace(),
            turn,
            time.time(),
            audio,
            emotion,
            voiceprint,
        )

    def ingest(
        self,
        user_text: str,
        agent_reply: str,
        session: str,
        trace: Trace,
        turn: int | None,
        queued_at: float,
        audio: bytes = b"",
        emotion: bool = False,
        voiceprint: bool = False,
    ) -> None:
        if self.vm is None:
            logger.info(f"Memory write in session {session} skipped: memory is {self.status}")
            return
        with self.idle:
            # Facts are extracted on VoiceMem's own thread; a turn overlapping the previous
            # one would finish out of order and miss its facts when resolving conflicts.
            # Closing and clearing release the wait so they drain all queued writes at once.
            in_order = self.idle.wait_for(
                lambda: self.pending == 0 or self.closed or self.status == "clearing",
                timeout=DRAIN_TIMEOUT_S,
            )
            if not in_order:
                logger.warning(
                    f"Memory write in session {session} starts while the previous one is "
                    f"still running after {DRAIN_TIMEOUT_S:.0f}s"
                )
            self.pending += 1
        started_at = time.time()
        trace.record("memory", "write_queue", queued_at, started_at, turn=turn)
        heard: dict[str, Any] = {}
        if self.audio is not None and audio and (emotion or voiceprint):
            # The audio layer is best-effort: if a model fails, the turn's words are still
            # written, like a turn whose voice was too short to recognize.
            try:
                heard = self.hear(audio, session, emotion, voiceprint)
            except Exception as error:
                logger.warning(
                    f"Memory write in session {session}: audio layer failed ({error!r}); "
                    "writing the words without emotion or speaker"
                )
        saved = Path(heard["audio"]) if "audio" in heard else None
        try:
            self.vm.ingest(
                user_text,
                agent_reply=agent_reply,
                async_facts=True,
                session_id=session,
                on_complete=partial(
                    self.ingested, session, time.monotonic(), trace, turn, started_at, saved
                ),
                **heard,
            )
        # A failed write loses this turn's memory only; the conversation goes on.
        except Exception as error:
            logger.warning(f"Memory write in session {session} failed: {error!r}")
            trace.record("memory", "write", started_at, time.time(), turn=turn, outcome="failed")
            if saved is not None:
                saved.unlink(missing_ok=True)
            self.write_done()

    def hear(self, audio: bytes, session: str, emotion: bool, voiceprint: bool) -> dict[str, Any]:
        """Perceive a written turn's speech and save it, as ``VoiceMem.ingest`` arguments.

        The wav is written last, so a failing model leaves no file behind.
        """
        assert self.audio is not None
        label = self.audio.emotion(audio) if emotion else ""
        speaker = self.audio.identify(audio, enroll=True) if voiceprint else None
        if speaker is not None:
            # VoiceMem copies a registered entity id into each fact's speaker_entity_map, so
            # facts carry their speaker as soon as they are stored. The vendored registry
            # locks bind and save against VoiceMem's own extraction thread (VENDOR.md).
            registry = self.vm._o._get_registry()
            if registry.get(speaker).entity_id != speaker:
                registry.bind(speaker, entity_id=speaker)
        path = self.audio.save_turn(audio)
        logger.info(
            f"Memory write in session {session}: {len(audio) / BYTES_PER_SECOND:.1f}s of speech "
            f"in {path.name}, speaker {speaker or 'unknown'}, emotion {label or 'neutral'}"
        )
        return {"audio": str(path), "emotion": label, "speaker": speaker or "user"}

    def ingested(
        self,
        session: str,
        started: float,
        trace: Trace,
        turn: int | None,
        started_at: float,
        saved: Path | None,
        result: dict[str, Any],
    ) -> None:
        """VoiceMem's completion callback, on its background thread.

        VoiceMem keeps the turn's wav (``saved``) only for the facts it stored; a turn that
        failed or stored no fact has its wav deleted.
        """
        elapsed = time.monotonic() - started
        if saved is not None and (result.get("error") or not result.get("memory_ids")):
            saved.unlink(missing_ok=True)
        if result.get("error"):
            logger.warning(
                f"Memory write in session {session} failed after {elapsed:.1f}s: {result['error']}"
            )
            trace.record("memory", "write", started_at, time.time(), turn=turn, outcome="failed")
        else:
            stored = len(result.get("memory_ids") or [])
            logger.info(f"Memory write in session {session}: {stored} stored in {elapsed:.1f}s")
            trace.record(
                "memory",
                "write",
                started_at,
                time.time(),
                turn=turn,
                outcome="stored",
                num_stored=stored,
            )
        self.write_done()

    def write_done(self) -> None:
        with self.idle:
            self.pending -= 1
            self.idle.notify_all()

    def drain(self) -> None:
        with self.idle:
            if not self.idle.wait_for(lambda: self.pending == 0, timeout=DRAIN_TIMEOUT_S):
                logger.warning(
                    f"Memory: {self.pending} background write(s) still running "
                    f"after {DRAIN_TIMEOUT_S:.0f}s"
                )

    def flush(self) -> None:
        """Queue VoiceMem's end-of-session batch (subgraph checkpoint, long-term attribution)."""
        if not self.closed:
            self.write_pool.submit(self.flush_now)

    def flush_now(self) -> None:
        if self.vm is not None:
            self.vm.flush()

    async def list_items(self, limit: int) -> dict[str, Any]:
        """Left-brain facts (last recall's hits first) and right-brain profile notes."""
        return await asyncio.get_running_loop().run_in_executor(
            self.read_pool, self.list_now, limit
        )

    def list_now(self, limit: int) -> dict[str, Any]:
        with self.reading() as ready:
            if not ready:
                return {"status": self.status, "space": self.config.space, "left": [], "right": []}
            orchestrator = self.vm._o
            user_id = orchestrator._user_id
            repo = orchestrator._get_repo()
            audio_of = (
                {
                    str(entry["id"]): fact_audio(entry)
                    for entry in repo._vector_store._mem0.get_all(
                        filters={"user_id": user_id}, top_k=10_000
                    )["results"]
                }
                if self.audio is not None
                else {}
            )
            slot_of: dict[str, str] = {}
            for slot in SlotV2:
                for memory_id in repo._cognitive_store.memory_ids_for_slots(user_id, [slot]):
                    slot_of.setdefault(memory_id, slot.value)
            facts = [
                {
                    "id": entry["id"],
                    "text": entry["text"],
                    "date": entry["date"],
                    "slot": slot_of.get(entry["id"], SlotV2.DAILY_LIFE.value),
                    "hit": entry["id"] in self.last_fact_ids,
                    **audio_of.get(entry["id"], {}),
                }
                # VoiceMem also stores the assistant's own replies; they are not about the user.
                for entry in repo._vector_store.list_entries(user_id=user_id)
                if entry["role"] != "assistant"
            ]
            # Newest first, with the last recall's hits ahead of the rest.
            facts.sort(key=lambda fact: fact["date"], reverse=True)
            facts.sort(key=lambda fact: not fact["hit"])
            traits = orchestrator._right._traits().all(user_id, per_slot=PROFILE_NOTES_PER_SLOT)
            notes = [
                {"id": t.id, "content": t.claim, "slot": t.slot, "hit": t.id in self.last_note_ids}
                for t in traits
            ]
            return {
                "status": "ready",
                "space": self.config.space,
                "left": facts[:limit],
                "right": notes,
            }

    async def delete_left(self, memory_id: str) -> bool:
        """Delete one left-brain fact; ``False`` when no such fact exists."""
        return await asyncio.get_running_loop().run_in_executor(
            self.write_pool, self.delete_now, memory_id
        )

    def delete_now(self, memory_id: str) -> bool:
        orchestrator = self.vm._o
        repo = orchestrator._get_repo()
        entries = repo._vector_store.list_entries(user_id=orchestrator._user_id)
        if not any(e["id"] == memory_id and e["role"] != "assistant" for e in entries):
            return False
        deleted = bool(repo.delete_memory(memory_id))
        self.last_fact_ids.discard(memory_id)
        # The turn's wav goes with its last fact; other facts of the turn keep it. Checked
        # whether or not the audio layer is loaded now, since an earlier session saved it.
        archive = orchestrator._get_audio_archive()
        user_id = orchestrator._user_id
        wav = archive.get_audio_path(memory_id, user_id)
        archive.delete(memory_id, user_id)
        if (
            wav
            and Path(wav).parent == self.space_dir / TURNS_DIR
            and not archive.get_by_audio(wav, user_id)
        ):
            Path(wav).unlink(missing_ok=True)
        logger.info(f"Memory fact {memory_id} deleted")
        return deleted

    async def clear(self) -> Path:
        """Move the space to ``trash/<space>-<timestamp>`` and continue with an empty one.

        Running writes and reads finish first; recalls meanwhile get no memory.
        """
        with self.reads:
            self.status = "clearing"
        with self.idle:
            self.idle.notify_all()
        try:
            trash = await asyncio.get_running_loop().run_in_executor(
                self.write_pool, self.clear_now
            )
        except Exception as error:
            self.status = "error"
            self.error = f"clearing failed: {type(error).__name__}: {error}"
            logger.error(f"Memory {self.error}")
            raise
        self.status = "ready"
        return trash

    def clear_now(self) -> Path:
        self.close_now()
        trash = self.root / "trash" / f"{self.config.space}-{time.strftime('%Y%m%d-%H%M%S')}"
        trash.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(self.space_dir, trash)
        self.last_fact_ids = set()
        self.last_note_ids = set()
        logger.info(f"Memory space {self.config.space} moved to {trash}")
        self.vm = open_voicemem(self.config, self.space_dir)
        if self.audio is not None:
            self.audio.load_speakers()
        return trash
