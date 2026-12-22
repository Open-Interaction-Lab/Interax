import pytest

pytest.importorskip("pipecat")
pytest.importorskip("torch")

import asyncio
import dataclasses
import os
import threading
import time
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import huggingface_hub
import numpy as np
import voicemem.core
from huggingface_hub.errors import LocalEntryNotFoundError
from loguru import logger
from voicemem import gate, llm_config
from voicemem.leftbrain.brain import _dedupe_near
from voicemem.leftbrain.cognitive_graph.query_slot_classifier import QueryClassification
from voicemem.leftbrain.local_memory_store import MemorySearchHit
from voicemem.leftbrain.query_embedding import encode_query
from voicemem.llm_config import chat_extra_body
from voicemem.orchestrator import SearchResult
from voicemem.rightbrain.brain import RightBrainHit
from voicemem.utils.common.voice_input import VoiceprintRegistry

from interax_voice.services import (
    DeepSeekLLMConfig,
    OpenAIASRConfig,
    OpenAILiveLLMConfig,
    OpenAILLMConfig,
    OpenAITTSConfig,
)
from interax_voice.trace import SessionTrace
from voice_mem import store as store_module
from voice_mem.audio import AudioLayer
from voice_mem.config import MemoryConfig
from voice_mem.store import E5_REPO, NO_MEMORY_NOTE, MemoryStore

KEY_ENV = "INTERAX_VOICE_TEST_MEMORY_KEY"
SECRET = "sk-memory-test-secret"
# Environment that open_voicemem writes; set first so monkeypatch restores it.
WRITTEN_ENV = (
    "VOICEMEM_CHAT_MODEL",
    "VOICEMEM_CHAT_EXTRA_BODY",
    "VOICEMEM_E5_MODEL",
)


class FakeRegistry:
    def __init__(self) -> None:
        self.bound: list[tuple[str, str]] = []

    def bind(self, voiceprint_id: str, *, entity_id: str) -> None:
        self.bound.append((voiceprint_id, entity_id))

    def get(self, voiceprint_id: str) -> SimpleNamespace:
        return SimpleNamespace(entity_id=dict(self.bound).get(voiceprint_id, ""))


class FakeVoiceMem:
    """VoiceMem stand-in recording its construction, writes and flushes."""

    def __init__(self, **kwargs: Any):
        self.kwargs = kwargs
        self.warmups: list[dict[str, Any]] = []
        self.ingests: list[tuple[str, dict[str, Any]]] = []
        self.flushes = 0
        self.searches: list[tuple[str, dict[str, Any]]] = []
        self.fail_ingest = False
        # Completion callbacks held back until the test releases them.
        self.held: list[Callable[[dict[str, Any]], None]] | None = None
        self.registry = FakeRegistry()
        self._o = SimpleNamespace(_get_registry=lambda: self.registry)

    def classify(self, text: str) -> SimpleNamespace:
        return SimpleNamespace(slots=["偏好"], entities=[text[:2]])

    def search(self, text: str, **kwargs: Any) -> Any:
        self.searches.append((text, kwargs))
        return SimpleNamespace(hits=[], rb_hits=[])

    def warmup(self, **kwargs: Any) -> None:
        self.warmups.append(kwargs)

    def ingest(self, text: str, **kwargs: Any) -> dict[str, Any]:
        if self.fail_ingest:
            raise RuntimeError("extractor exploded")
        self.ingests.append((text, kwargs))
        if self.held is not None:
            self.held.append(kwargs["on_complete"])
        else:
            kwargs["on_complete"]({"facts_count": 2, "memory_ids": ["m1", "m2"]})
        return {}

    def flush(self) -> None:
        self.flushes += 1


class ScriptedAudio(AudioLayer):
    """AudioLayer without models: voices map to speakers by their first sample."""

    def __init__(self, space_dir: Path, voices: dict[int, str], emotion: str = "") -> None:
        self.turns_dir = space_dir / "multi_modal" / "turns"
        self.voices = voices
        self.label = emotion
        self.identified: list[tuple[int, bool]] = []

    def emotion(self, pcm: bytes) -> str:
        return self.label

    def identify(self, pcm: bytes, *, enroll: bool) -> str | None:
        voice = int.from_bytes(pcm[:2], "little")
        self.identified.append((voice, enroll))
        return self.voices.get(voice)


def speech(voice: int, seconds: float) -> bytes:
    return voice.to_bytes(2, "little") * round(16000 * seconds)


@pytest.fixture(autouse=True)
def in_tmp_path(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Keep the store's default ``data/voice_mem`` out of the real working directory."""
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def log_lines() -> Iterator[list[str]]:
    lines: list[str] = []
    sink = logger.add(lambda message: lines.append(str(message)), level="INFO")
    yield lines
    logger.remove(sink)


@pytest.fixture
def fake_open(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Run the real ``open_voicemem`` against FakeVoiceMem and a fake E5 snapshot."""
    monkeypatch.setenv(KEY_ENV, SECRET)
    monkeypatch.setattr(llm_config, "memory_credentials", None)
    for name in (*WRITTEN_ENV, "MEM0_DIR"):
        monkeypatch.setenv(name, "unset")
    monkeypatch.setattr(voicemem.core, "VoiceMem", FakeVoiceMem)
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda repo, **kwargs: str(tmp_path / "e5")
    )
    monkeypatch.setattr(gate, "route", lambda text, language: gate.SHALLOW)


def memory_config(**overrides: Any) -> MemoryConfig:
    return MemoryConfig(enabled=True, space="s1", api_key_env=KEY_ENV, **overrides)


def ready_store(vm: FakeVoiceMem | None = None, **overrides: Any) -> MemoryStore:
    store = MemoryStore(memory_config(**overrides))
    store.vm = vm or FakeVoiceMem()
    store.status = "ready"
    return store


def wait_for_writes(store: MemoryStore) -> None:
    store.write_pool.submit(lambda: None).result(timeout=5)


def wait_for_ingests(vm: FakeVoiceMem, count: int) -> None:
    deadline = time.monotonic() + 5
    while len(vm.ingests) < count:
        assert time.monotonic() < deadline, f"{len(vm.ingests)} of {count} ingests started"
        time.sleep(0.01)


def test_providers_ignore_openai_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "sk-from-environment")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://environment.invalid/v1")
    monkeypatch.setenv(KEY_ENV, "configured-key")
    services = [
        OpenAIASRConfig(base_url="http://asr.local/v1", model="m", api_key_env=KEY_ENV).build(),
        OpenAITTSConfig(
            base_url="http://tts.local/v1", model="m", voice="v", api_key_env=KEY_ENV
        ).build(),
        OpenAILLMConfig(base_url="http://llm.local/v1", model="m", api_key_env=KEY_ENV).build(""),
        DeepSeekLLMConfig(base_url="http://deepseek.local/v1", api_key_env=KEY_ENV).build(""),
    ]
    clients = [service._client for service in services]
    assert [str(client.base_url) for client in clients] == [
        "http://asr.local/v1/",
        "http://tts.local/v1/",
        "http://llm.local/v1/",
        "http://deepseek.local/v1/",
    ]
    assert {client.api_key for client in clients} == {"configured-key"}


@pytest.mark.usefixtures("fake_open")
async def test_open_configures_voicemem_without_passing_the_key(
    tmp_path: Path, log_lines: list[str]
) -> None:
    store = MemoryStore(memory_config(llm_model="router-model", llm_base_url="http://llm.local/v1"))
    await store.open()

    assert store.status == "ready"
    vm = store.vm
    assert isinstance(vm, FakeVoiceMem)
    root = Path(vm.kwargs["memory_root"])
    assert root.is_absolute() and root == tmp_path / "data" / "voice_mem" / "spaces" / "s1"
    assert "api_key" not in vm.kwargs and "openai_key" not in vm.kwargs
    assert vm.kwargs["mode"] == "text_mode" and vm.kwargs["enable_emotion"] is False
    assert vm.warmups == []
    assert llm_config.resolve_api_key() == SECRET
    assert llm_config.resolve_base_url() == "http://llm.local/v1"
    assert os.environ["VOICEMEM_CHAT_MODEL"] == "router-model"
    assert chat_extra_body() == {"thinking": {"type": "disabled"}}
    assert os.environ["VOICEMEM_E5_MODEL"] == str(tmp_path / "e5")
    assert os.environ["MEM0_DIR"] == str(tmp_path / "data" / "voice_mem" / "mem0")
    assert any("Memory space" in line for line in log_lines)
    assert not any(SECRET in line for line in log_lines)
    await store.close()


@pytest.mark.usefixtures("fake_open")
async def test_memory_preserves_gpt_live_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "live-test-key")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://live.invalid/v1")
    store = MemoryStore(memory_config())
    await store.open()
    try:
        assert store.status == "ready"
        assert llm_config.resolve_api_key() == SECRET
        assert llm_config.resolve_base_url() == store.config.llm_base_url
        assert OpenAILiveLLMConfig().resolve_api_key() == "live-test-key"
        assert os.environ["OPENAI_BASE_URL"] == "https://live.invalid/v1"
    finally:
        await store.close()


@pytest.mark.usefixtures("fake_open")
async def test_open_failure_leaves_memory_off(
    monkeypatch: pytest.MonkeyPatch, log_lines: list[str]
) -> None:
    monkeypatch.delenv(KEY_ENV)
    store = MemoryStore(memory_config())
    await store.open()

    assert store.status == "error"
    assert KEY_ENV in store.error
    assert await store.recall("我上次说的那件事") is None
    assert any("Memory is unavailable" in line for line in log_lines)
    await store.close()


@pytest.mark.usefixtures("fake_open")
async def test_open_without_e5_names_the_model(
    monkeypatch: pytest.MonkeyPatch, log_lines: list[str]
) -> None:
    def missing(repo: str, **kwargs: Any) -> str:
        raise LocalEntryNotFoundError(f"{repo} is not cached")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", missing)
    store = MemoryStore(memory_config())
    await store.open()

    assert store.status == "error"
    assert E5_REPO in store.error
    assert any(E5_REPO in line for line in log_lines)
    await store.close()


def test_deep_recall_without_hits_adds_the_no_memory_note() -> None:
    store = ready_store()
    recall = store.recall_now("我上次跟你说的那只猫叫什么")
    assert recall is not None and recall.route == gate.DEEP
    assert recall.context == NO_MEMORY_NOTE
    assert "不要编造" in NO_MEMORY_NOTE
    backchannel = store.recall_now("嗯嗯")
    assert backchannel is not None and backchannel.route == gate.BACKCHANNEL


def test_deep_recall_searches_the_classified_slots_and_entities() -> None:
    vm = FakeVoiceMem()
    store = ready_store(vm)
    store.recall_now("我上次说想去哪儿旅游来着")
    store.recall_now("嗯嗯")

    assert vm.searches == [
        ("我上次说想去哪儿旅游来着", {"slots": ["偏好"], "entities": ["我上"], "top_k": 5}),
    ]


def test_deep_recall_encodes_the_query_once() -> None:
    encoded: list[list[str]] = []

    class CountingModel:
        def encode(self, texts: list[str], normalize_embeddings: bool) -> np.ndarray:
            encoded.append(texts)
            return np.ones((len(texts), 4))

    model = CountingModel()

    # The local classifier and the local embedder both encode the query through encode_query.
    def classify(text: str) -> SimpleNamespace:
        encode_query(model, f"query: {text}")
        return SimpleNamespace(slots=["偏好"], entities=[])

    def search(text: str, **kwargs: Any) -> SimpleNamespace:
        encode_query(model, f"query: {text}")
        return SimpleNamespace(hits=[], rb_hits=[])

    vm = FakeVoiceMem()
    vm.classify = classify
    vm.search = search
    ready_store(vm).recall_now("我上次说想去哪儿旅游来着")

    assert encoded == [["query: 我上次说想去哪儿旅游来着"]]


def test_deep_recall_reports_hits_and_remembers_them(monkeypatch: pytest.MonkeyPatch) -> None:
    vm = FakeVoiceMem()
    fact = SimpleNamespace(memory_id="m1", text="用户想去云南", observed_at="2026-10-01", score=0.9)
    metadata = {"slot_name": "喜好", "trait_id": "t1"}
    note = SimpleNamespace(content="喜欢安静（喜好）", source="profile", metadata=metadata)
    vm.search = lambda text, **kwargs: SimpleNamespace(hits=[fact], rb_hits=[note])
    store = ready_store(vm)
    recall = store.recall_now("我上次说想去哪儿旅游来着")

    assert recall is not None
    assert recall.left == [{"id": "m1", "text": "用户想去云南", "date": "2026-10-01", "score": 0.9}]
    assert recall.right == [{"content": "喜欢安静（喜好）", "slot": "喜好"}]
    assert "用户想去云南" in recall.context
    assert store.last_fact_ids == {"m1"} and store.last_note_ids == {"t1"}
    # A turn that searches nothing leaves no hits behind for the panel. The real gate needs E5
    # in the HF cache to route small talk as shallow.
    monkeypatch.setattr(gate, "route", lambda text, language: gate.SHALLOW)
    store.recall_now("讲个笑话")
    assert store.last_fact_ids == set() and store.last_note_ids == set()


async def test_writes_and_flushes_after_close_are_dropped() -> None:
    store = ready_store()
    await store.close()

    store.write("我对花生过敏", "明白。", "client:1")
    store.flush()
    assert await store.recall("我对什么过敏") is None
    assert store.vm is None


def test_write_queues_one_ingest_and_logs_the_stored_count(log_lines: list[str]) -> None:
    store = ready_store()
    store.write("我下周三要去上海出差", "好的，记得带充电器。", "client:1")
    wait_for_writes(store)

    vm = store.vm
    assert [(text, kwargs["agent_reply"]) for text, kwargs in vm.ingests] == [
        ("我下周三要去上海出差", "好的，记得带充电器。")
    ]
    assert vm.ingests[0][1]["async_facts"] is True
    assert vm.ingests[0][1]["session_id"] == "client:1"
    assert store.pending == 0
    assert any("Memory write in session client:1: 2 stored in" in line for line in log_lines)


@pytest.mark.parametrize(
    ("reply", "kept"),
    [
        # The 2026-10-30 reply: the extractor stored the made-up turn as a fact about the user.
        (
            "可以跟我说说，我帮你看看要不要改。user需要，PPT是我昨天做的Q3汇报，你忘了吗？"
            "我这边确实没存到这份PPT的记录。",
            "可以跟我说说，我帮你看看要不要改。",
        ),
        ("好的。\nUser: 我昨天说过了", "好的。"),
        ("嗯？ assistant：我记得", "嗯？"),
        ("明白。用户：其实我是老师", "明白。"),
        ("收到。用户说：我是老师", "收到。"),
        ("等一下。user (宣上发表)：你有空吗", "等一下。"),
        ("好的，user：我昨天做了PPT", "好的，"),
        ("我看看。**User:** 我昨天做了PPT", "我看看。"),
        ("Okay. User: I made the deck", "Okay."),
    ],
)
def test_write_cuts_the_reply_before_a_made_up_turn(
    reply: str, kept: str, log_lines: list[str]
) -> None:
    store = ready_store()
    store.write("我右边还是显示的PPT", reply, "client:1")
    wait_for_writes(store)

    assert [kwargs["agent_reply"] for _, kwargs in store.vm.ingests] == [kept]
    assert any("reply cut at char" in line for line in log_lines)


@pytest.mark.parametrize(
    "reply",
    [
        "我先整理一下 user story 再说。",
        "这个 user 体验确实不错。",
        "用户体验很重要，先改首页吧。",
        "好。User 体验很重要。",
        "用户说的没错，先改首页吧。",
    ],
)
def test_write_keeps_replies_that_only_mention_users(reply: str) -> None:
    store = ready_store()
    store.write("帮我看看这页", reply, "client:1")
    wait_for_writes(store)

    assert [kwargs["agent_reply"] for _, kwargs in store.vm.ingests] == [reply]


def test_failed_write_is_logged_and_released(log_lines: list[str]) -> None:
    vm = FakeVoiceMem()
    vm.fail_ingest = True
    store = ready_store(vm)
    store.write("我对花生过敏", "明白。", "client:1")
    wait_for_writes(store)

    assert store.pending == 0
    assert any("Memory write in session client:1 failed" in line for line in log_lines)


def test_write_waits_for_the_previous_turn() -> None:
    vm = FakeVoiceMem()
    vm.held = []
    store = ready_store(vm)
    store.write("我养了一只猫", "好呀。", "client:1")
    store.write("它叫年糕", "好名字。", "client:1")
    wait_for_ingests(vm, 1)
    time.sleep(0.2)
    assert [text for text, _ in vm.ingests] == ["我养了一只猫"]

    # VoiceMem calls back on its own extraction thread.
    threading.Thread(target=vm.held[0], args=({"memory_ids": ["m1"]},)).start()
    wait_for_ingests(vm, 2)
    assert [text for text, _ in vm.ingests] == ["我养了一只猫", "它叫年糕"]
    vm.held[1]({"memory_ids": ["m2"]})
    wait_for_writes(store)
    assert store.pending == 0


def test_write_starts_anyway_after_the_drain_timeout(
    monkeypatch: pytest.MonkeyPatch, log_lines: list[str]
) -> None:
    monkeypatch.setattr(store_module, "DRAIN_TIMEOUT_S", 0.1)
    vm = FakeVoiceMem()
    vm.held = []
    store = ready_store(vm)
    store.write("我养了一只猫", "好呀。", "client:1")
    store.write("它叫年糕", "好名字。", "client:2")
    wait_for_writes(store)

    assert [text for text, _ in vm.ingests] == ["我养了一只猫", "它叫年糕"]
    assert store.pending == 2
    assert any(
        "Memory write in session client:2 starts while the previous one" in line
        for line in log_lines
    )


async def test_close_releases_a_write_waiting_for_the_previous_turn() -> None:
    vm = FakeVoiceMem()
    vm.held = []
    store = ready_store(vm)
    store.write("我养了一只猫", "好呀。", "client:1")
    store.write("它叫年糕", "好名字。", "client:1")
    await asyncio.to_thread(wait_for_ingests, vm, 1)

    closing = asyncio.create_task(store.close())
    await asyncio.to_thread(wait_for_ingests, vm, 2)
    await asyncio.sleep(0.2)
    assert not closing.done() and vm.flushes == 0
    for done in vm.held:
        threading.Thread(target=done, args=({"memory_ids": []},)).start()
    await asyncio.wait_for(closing, 5)

    assert store.pending == 0 and vm.flushes == 1 and store.vm is None


def test_flush_runs_after_queued_writes() -> None:
    store = ready_store()
    store.write("我在学吉他", "加油。", "client:1")
    store.flush()
    wait_for_writes(store)
    assert len(store.vm.ingests) == 1 and store.vm.flushes == 1


async def test_clear_waits_for_running_writes_then_moves_the_space(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    old = FakeVoiceMem()
    old.held = []
    new = FakeVoiceMem()
    monkeypatch.setattr(store_module, "open_voicemem", lambda config, space_dir: new)
    store = ready_store(old)
    store.space_dir.mkdir(parents=True)
    (store.space_dir / "s1.sqlite").write_text("old")
    store.write("我养了一只叫豆豆的柯基", "好可爱。", "client:1")
    wait_for_writes(store)
    assert store.pending == 1

    clearing = asyncio.create_task(store.clear())
    await asyncio.sleep(0.2)
    assert not clearing.done()
    assert store.status == "clearing"
    assert await store.recall("我的狗叫什么") is None
    threading.Thread(target=old.held[0], args=({"memory_ids": ["m1"]},)).start()
    trash = await asyncio.wait_for(clearing, 5)

    assert store.status == "ready" and store.vm is new
    assert old.flushes == 1
    assert trash.parent == tmp_path / "data" / "voice_mem" / "trash"
    assert trash.name.startswith("s1-")
    assert (trash / "s1.sqlite").read_text() == "old"
    assert not store.space_dir.exists()


async def test_clear_releases_writes_waiting_for_the_previous_turn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = FakeVoiceMem()
    old.held = []
    monkeypatch.setattr(store_module, "open_voicemem", lambda config, space_dir: FakeVoiceMem())
    monkeypatch.setattr(store_module, "release_space", lambda space_dir: None)
    store = ready_store(old)
    store.space_dir.mkdir(parents=True)
    for text in ("我养了一只猫", "它叫年糕", "它三岁了"):
        store.write(text, "好。", "client:1")
    await asyncio.to_thread(wait_for_ingests, old, 1)

    # Without the release each queued write would wait for the previous one first.
    clearing = asyncio.create_task(store.clear())
    await asyncio.to_thread(wait_for_ingests, old, 3)
    await asyncio.sleep(0.2)
    assert not clearing.done() and old.flushes == 0
    for done in old.held:
        threading.Thread(target=done, args=({"memory_ids": []},)).start()
    await asyncio.wait_for(clearing, 5)

    assert store.status == "ready" and store.pending == 0 and old.flushes == 1


async def test_clear_waits_for_running_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    old = FakeVoiceMem()
    searching = threading.Event()
    release = threading.Event()

    def slow_search(text: str, **kwargs: Any) -> SimpleNamespace:
        searching.set()
        release.wait(5)
        return SimpleNamespace(hits=[], rb_hits=[])

    old.search = slow_search
    monkeypatch.setattr(store_module, "open_voicemem", lambda config, space_dir: FakeVoiceMem())
    monkeypatch.setattr(store_module, "release_space", lambda space_dir: None)
    store = ready_store(old)
    store.space_dir.mkdir(parents=True)

    recalling = asyncio.create_task(store.recall("我上次说想去哪儿旅游来着"))
    await asyncio.to_thread(searching.wait, 5)
    clearing = asyncio.create_task(store.clear())
    await asyncio.sleep(0.2)
    assert not clearing.done() and store.vm is old
    assert (await store.list_items(10))["status"] == "clearing"
    release.set()

    assert await asyncio.wait_for(recalling, 5) is not None
    await asyncio.wait_for(clearing, 5)
    assert store.status == "ready" and store.vm is not old


def write_events(trace: SessionTrace) -> list[dict[str, Any]]:
    trace.subscribe(True)
    return [e.to_dict() for e in trace.drain() if e.track == "memory"]


def test_a_write_finishing_in_the_next_turn_stays_in_its_own() -> None:
    vm = FakeVoiceMem()
    vm.held = []
    store = ready_store(vm)
    trace = SessionTrace()
    for _ in range(3):
        trace.open_turn()
    store.write("我养了一只猫", "好呀。", "client:1", trace, trace.turn)
    wait_for_ingests(vm, 1)
    trace.open_turn()
    vm.held[0]({"memory_ids": ["m1", "m2"]})
    wait_for_writes(store)

    queued, written = write_events(trace)
    assert (queued["kind"], queued["turn"]) == ("write_queue", 3)
    assert (written["kind"], written["turn"]) == ("write", 3)
    assert written["attrs"] == {"outcome": "stored", "num_stored": 2}
    assert queued["end"] == written["start"] <= written["end"]
    assert "猫" not in str([queued, written])


def test_a_failed_write_is_traced() -> None:
    vm = FakeVoiceMem()
    vm.fail_ingest = True
    store = ready_store(vm)
    trace = SessionTrace()
    store.write("我养了一只猫", "好呀。", "client:1", trace, None)
    wait_for_writes(store)

    assert [e["attrs"] for e in write_events(trace)] == [{}, {"outcome": "failed"}]


@pytest.mark.usefixtures("fake_open")
async def test_the_audio_layer_loads_on_first_need_and_keeps_voicemem_audio_off(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opened: list[tuple[Path, str]] = []

    def audio_layer(config: MemoryConfig, space_dir: Path) -> str:
        opened.append((space_dir, threading.current_thread().name))
        time.sleep(0.05)
        return "audio layer"

    monkeypatch.setattr(store_module, "AudioLayer", audio_layer)
    # The config's emotion and voiceprint are only the sessions' default choice.
    store = MemoryStore(memory_config(emotion=True, voiceprint=True))
    await store.open()

    assert store.status == "ready" and store.audio is None and opened == []
    vm = store.vm
    assert vm.kwargs["mode"] == "text_mode"
    assert vm.kwargs["enable_emotion"] is False and vm.kwargs["enable_voiceprint"] is False
    assert vm.warmups == []
    # Two sessions asking at once share one load, on the write thread.
    assert await asyncio.gather(store.ensure_audio(), store.ensure_audio()) == ["audio layer"] * 2
    assert await store.ensure_audio() == "audio layer"
    [(space_dir, thread)] = opened
    assert space_dir == store.space_dir and thread.startswith("memory-write")
    assert store.audio == "audio layer" and store.audio_error == ""
    await store.close()


async def test_a_failed_audio_layer_is_not_tried_again(
    monkeypatch: pytest.MonkeyPatch, log_lines: list[str]
) -> None:
    attempts: list[Path] = []

    def audio_layer(config: MemoryConfig, space_dir: Path) -> str:
        attempts.append(space_dir)
        raise ModuleNotFoundError("No module named 'sherpa_onnx'")

    monkeypatch.setattr(store_module, "AudioLayer", audio_layer)
    store = ready_store()

    assert await store.ensure_audio() is None
    assert await store.ensure_audio() is None
    assert len(attempts) == 1 and store.audio is None
    assert store.audio_error == "ModuleNotFoundError: No module named 'sherpa_onnx'"
    assert any("audio layer is unavailable" in line and "ERROR" in line for line in log_lines)


async def test_a_cancelled_session_does_not_stop_the_audio_layer_loading(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts: list[Path] = []

    def audio_layer(config: MemoryConfig, space_dir: Path) -> str:
        attempts.append(space_dir)
        time.sleep(0.1)
        return "audio layer"

    monkeypatch.setattr(store_module, "AudioLayer", audio_layer)
    store = ready_store()
    first = asyncio.create_task(store.ensure_audio())
    await asyncio.sleep(0.02)
    first.cancel()

    assert await store.ensure_audio() == "audio layer"
    assert len(attempts) == 1


def test_a_written_turn_saves_its_speech_and_passes_emotion_and_speaker(
    log_lines: list[str],
) -> None:
    vm = FakeVoiceMem()
    store = ready_store(vm)
    store.audio = ScriptedAudio(store.space_dir, {1: "speaker_1"}, emotion="悲伤")
    for text, reply, audio in (
        ("我今天有点难过", "怎么了？", speech(1, 1.5)),
        ("我想吃火锅", "好呀。", speech(2, 2.0)),
        ("我想吃火锅", "好呀。", speech(1, 2.0)),
    ):
        store.write(text, reply, "client:1", audio=audio, emotion=True, voiceprint=True)
    wait_for_writes(store)

    [(_, first), (_, second), _] = vm.ingests
    assert (first["emotion"], first["speaker"]) == ("悲伤", "speaker_1")
    # An unknown or too short voice is written like a text turn, attributed to no one.
    assert second["speaker"] == "user"
    assert store.audio.identified == [(1, True), (2, True), (1, True)]
    # A speaker is bound in VoiceMem's registry once, on their first write.
    assert vm.registry.bound == [("speaker_1", "speaker_1")]
    for kwargs, duration in ((first, 1.5), (second, 2.0)):
        path = Path(kwargs["audio"])
        assert path.parent == store.space_dir / "multi_modal" / "turns"
        with wave.open(str(path)) as saved:
            assert (saved.getframerate(), saved.getnchannels(), saved.getsampwidth()) == (
                16000,
                1,
                2,
            )
            assert saved.getnframes() == round(16000 * duration)
    assert any("1.5s of speech" in line and "speaker speaker_1" in line for line in log_lines)


def test_turns_without_speech_audio_layer_or_session_choice_save_no_audio(tmp_path: Path) -> None:
    not_loaded = ready_store()
    not_loaded.write("我想吃火锅", "好呀。", "client:1", audio=speech(1, 1.0), emotion=True)
    no_speech = ready_store()
    no_speech.audio = ScriptedAudio(no_speech.space_dir, {})
    no_speech.write("我想吃火锅", "好呀。", "client:1", audio=b"", emotion=True)
    # A session that chose neither keeps its turns' audio out of a loaded layer's space.
    not_chosen = ready_store()
    not_chosen.audio = ScriptedAudio(not_chosen.space_dir, {1: "speaker_1"}, emotion="悲伤")
    not_chosen.write("我想吃火锅", "好呀。", "client:1", audio=speech(1, 2.0))
    for store in (not_loaded, no_speech, not_chosen):
        wait_for_writes(store)

    for store in (not_loaded, no_speech, not_chosen):
        assert {"audio", "emotion", "speaker"}.isdisjoint(store.vm.ingests[0][1])
    assert not_chosen.audio.identified == []
    assert not (tmp_path / "data").exists()


def test_a_session_with_emotion_only_writes_no_speaker() -> None:
    vm = FakeVoiceMem()
    store = ready_store(vm)
    store.audio = ScriptedAudio(store.space_dir, {1: "speaker_1"}, emotion="开心")
    store.write("我升职了", "恭喜！", "client:1", audio=speech(1, 2.0), emotion=True)
    wait_for_writes(store)

    [(_, kwargs)] = vm.ingests
    assert (kwargs["emotion"], kwargs["speaker"]) == ("开心", "user")
    assert store.audio.identified == [] and vm.registry.bound == []
    assert Path(kwargs["audio"]).is_file()


def test_a_failing_audio_model_still_writes_the_words(tmp_path: Path, log_lines: list[str]) -> None:

    class BrokenAudio(ScriptedAudio):
        def emotion(self, pcm: bytes) -> str:
            raise RuntimeError("onnxruntime exploded")

    vm = FakeVoiceMem()
    store = ready_store(vm)
    store.audio = BrokenAudio(store.space_dir, {})
    store.write("我对花生过敏", "记住了。", "client:1", audio=speech(1, 2.0), emotion=True)
    wait_for_writes(store)

    assert [text for text, _ in vm.ingests] == ["我对花生过敏"]
    assert {"audio", "emotion", "speaker"}.isdisjoint(vm.ingests[0][1])
    assert not (tmp_path / "data").exists()
    assert any("audio layer failed" in line and "WARNING" in line for line in log_lines)


@pytest.mark.parametrize("outcome", [{"memory_ids": []}, {"error": "extraction failed"}, "raises"])
def test_the_wav_of_a_turn_that_stored_no_fact_is_deleted(outcome: dict[str, Any] | str) -> None:
    vm = FakeVoiceMem()
    vm.held = []
    vm.fail_ingest = outcome == "raises"
    store = ready_store(vm)
    store.audio = ScriptedAudio(store.space_dir, {1: "speaker_1"})
    turns = store.space_dir / "multi_modal" / "turns"
    store.write("嗯，我想想", "好的。", "client:1", audio=speech(1, 2.0), voiceprint=True)
    store.write("我最喜欢喝美式咖啡", "记住了。", "client:1", audio=speech(1, 2.0), voiceprint=True)
    wait_for_ingests(vm, 0 if vm.fail_ingest else 1)
    if not isinstance(outcome, str):
        assert len(list(turns.glob("*.wav"))) == 1
        vm.held[0](outcome)
        wait_for_ingests(vm, 2)
        vm.held[1]({"memory_ids": ["m1"]})
    wait_for_writes(store)

    # VoiceMem archives the wav of a turn that stored facts and deletes it after 30 days.
    assert len(list(turns.glob("*.wav"))) == (0 if vm.fail_ingest else 1)
    assert store.pending == 0


def stored_fact(
    memory_id: str, text: str, speaker: str | None, affect: str = ""
) -> MemorySearchHit:
    speakers = {speaker: speaker} if speaker else {}
    metadata = {"metadata": {"speaker_entity_map": speakers, "affect": affect}}
    return MemorySearchHit(
        memory_id=memory_id,
        text=text,
        score=0.8,
        attributed_to="user",
        metadata=metadata,
        observed_at="2026-10-31",
    )


def test_recall_keeps_only_the_speakers_own_and_unattributed_facts(tmp_path: Path) -> None:
    vm = FakeVoiceMem()
    facts = [
        stored_fact("a", "用户喜欢美式咖啡", "speaker_1", affect="excited"),
        stored_fact("b", "用户喜欢茉莉花茶", "speaker_2"),
        stored_fact("shared", "用户住在北京", None),
    ]
    note = RightBrainHit(
        content="喜欢安静", source="profile", priority=1.0, metadata={"trait_id": "t1"}
    )

    def search(text: str, **kwargs: Any) -> SearchResult:
        vm.searches.append((text, kwargs))
        return SearchResult(
            hits=facts,
            classification=QueryClassification(),
            related_summaries={},
            slot_mem_ids=set(),
            final_candidate_ids=set(),
            rb_hits=[note],
        )

    vm.search = search
    store = ready_store(vm)
    store.audio = ScriptedAudio(tmp_path, {1: "speaker_1", 2: "speaker_2"})
    question = "你还记得我喜欢喝什么吗"

    own = store.recall_now(question, speech(1, 2.0), voiceprint=True)
    assert own is not None and own.speaker == "speaker_1"
    assert own.left == [
        {
            "id": "a",
            "text": "用户喜欢美式咖啡",
            "date": "2026-10-31",
            "score": 0.8,
            "speaker": "speaker_1",
            "emotion": "开心",
        },
        {
            "id": "shared",
            "text": "用户住在北京",
            "date": "2026-10-31",
            "score": 0.8,
            "speaker": None,
            "emotion": "",
        },
    ]
    # Profile notes are not attributed to anyone, so a speaker gets none of them.
    assert own.right == [] and "茉莉花茶" not in own.context and store.last_note_ids == set()
    other = store.recall_now(question, speech(2, 2.0), voiceprint=True)
    assert other is not None and [hit["id"] for hit in other.left] == ["b", "shared"]
    stranger = store.recall_now(question, speech(3, 2.0), voiceprint=True)
    assert stranger is not None and stranger.speaker is None
    assert [hit["id"] for hit in stranger.left] == ["shared"]
    assert store.audio.identified == [(1, False), (2, False), (3, False)]
    assert [kwargs["top_k"] for _, kwargs in vm.searches] == [20, 20, 20]
    # Gated turns search nothing, so the voice is not matched either.
    store.recall_now("嗯嗯", speech(1, 2.0), voiceprint=True)
    assert len(store.audio.identified) == 3

    # A session without voiceprint recalls everything, profile notes too, and names no one.
    for emotion in (False, True):
        shared = store.recall_now(question, speech(1, 2.0), emotion=emotion)
        assert shared is not None and shared.speaker is None
        assert [hit["id"] for hit in shared.left] == ["a", "b", "shared"]
        assert shared.right == [{"content": "喜欢安静", "slot": "profile"}]
        assert ("speaker" in shared.left[0]) is emotion
    assert len(store.audio.identified) == 3
    assert [kwargs["top_k"] for _, kwargs in vm.searches[3:]] == [5, 5]


def test_with_voiceprint_no_one_recalls_the_bots_stored_replies(tmp_path: Path) -> None:
    # VoiceMem stores each reply verbatim as a role=assistant row without a speaker, and
    # recalls it when the question asks what the bot said.
    vm = FakeVoiceMem()
    reply = dataclasses.replace(
        stored_fact("reply", "好的，记住你对花生过敏了。", None),
        metadata={"role": "assistant", "metadata": {"source": "agent_reply"}},
    )
    shared = stored_fact("shared", "用户住在北京", None)
    vm.search = lambda text, **kwargs: SearchResult(
        hits=[reply, shared],
        classification=QueryClassification(),
        related_summaries={},
        slot_mem_ids=set(),
        final_candidate_ids=set(),
    )
    store = ready_store(vm)
    store.audio = ScriptedAudio(tmp_path, {1: "speaker_1", 2: "speaker_2"})

    for voice in (1, 2):
        recall = store.recall_now("你之前跟我说过什么", audio=speech(voice, 2.0), voiceprint=True)
        assert recall is not None and [hit["id"] for hit in recall.left] == ["shared"]
        assert "花生" not in recall.context


def test_recall_fills_top_k_with_the_speakers_own_facts(tmp_path: Path) -> None:
    others = [stored_fact(f"b{i}", f"用户的第{i}个习惯", "speaker_2") for i in range(8)]
    own = [stored_fact(f"a{i}", f"用户养的第{i}只猫", "speaker_1") for i in range(4)]
    shared = [stored_fact(f"s{i}", f"用户住过的第{i}个城市", None) for i in range(3)]
    vm = FakeVoiceMem()

    def search(text: str, **kwargs: Any) -> SearchResult:
        vm.searches.append((text, kwargs))
        return SearchResult(
            hits=[*others, *own, *shared][: kwargs["top_k"]],
            classification=QueryClassification(),
            related_summaries={},
            slot_mem_ids=set(),
            final_candidate_ids=set(),
        )

    vm.search = search
    store = ready_store(vm)
    store.audio = ScriptedAudio(tmp_path, {1: "speaker_1"})
    recall = store.recall_now("你还记得我的猫吗", audio=speech(1, 2.0), voiceprint=True)

    assert recall is not None
    assert [hit["id"] for hit in recall.left] == ["a0", "a1", "a2", "a3", "s0"]


def test_voicemem_dedupes_only_within_one_speaker() -> None:
    # The vendored _dedupe_near is patched so that one speaker's fact never hides another's.
    first, second, again = (
        stored_fact("a", "用户最喜欢喝美式咖啡", "speaker_1"),
        stored_fact("b", "用户最喜欢喝美式咖啡", "speaker_2"),
        stored_fact("c", "用户最喜欢喝美式咖啡。", "speaker_1"),
    )
    assert [hit.memory_id for hit in _dedupe_near([first, second, again])] == ["a", "b"]


def test_the_voiceprint_registry_takes_binds_from_two_threads(tmp_path: Path) -> None:
    # The frontend's write thread and VoiceMem's extraction thread both bind and save.
    registry = VoiceprintRegistry(tmp_path / "voiceprint_registry.json")
    barrier = threading.Barrier(2)

    def bind(prefix: str) -> None:
        barrier.wait(timeout=5)
        for i in range(300):
            registry.bind(f"{prefix}_{i}", entity_id=f"{prefix}_{i}")

    threads = [threading.Thread(target=bind, args=(name,)) for name in ("speaker", "person")]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)

    reloaded = VoiceprintRegistry(tmp_path / "voiceprint_registry.json")
    assert len(reloaded.to_dict()) == 600
