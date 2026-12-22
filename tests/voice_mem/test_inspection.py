import pytest

pytest.importorskip("pipecat")
pytest.importorskip("sentence_transformers")

# First: the vendored store turns mem0 telemetry off before mem0 is imported.
from voice_mem.store import E5_ALLOWED_FILES, E5_REPO, MemoryStore

pytest.importorskip("mem0")

import dataclasses
import random
import threading
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError
from voicemem import gate, memory_api
from voicemem.core import VoiceMem
from voicemem.leftbrain import mem0_backend_store
from voicemem.leftbrain.cognitive_graph.store import CognitiveGraphStore
from voicemem.leftbrain.local_memory_store import MemorySearchHit
from voicemem.leftbrain.memory_repository import LeftBrainMemoryRepository
from voicemem.orchestrator import Orchestrator, SearchResult
from voicemem.rightbrain.brain import RightBrain, RightBrainHit
from voicemem.rightbrain.traits_store import Trait, TraitStore
from voicemem.utils.common import space

from tests.voice.fakes import closed_port_url
from voice_mem.config import MemoryConfig

KEY_ENV = "INTERAX_VOICE_TEST_MEMORY_KEY"
FACT = "用户住在北京朝阳区"
NUM_WRITERS = 2
NUM_READERS = 4
ROUNDS = 50
NUM_FILLER = 1000
EMBED_DIMS = 384


def test_voicemem_internals_used_by_the_store_exist():
    # The store reaches into VoiceMem internals that a vendor update may rename.
    assert {"memory_root", "mode", "memory_language", "top_k"} <= set(
        VoiceMem.__init__.__code__.co_varnames
    )
    assert {"_get_repo", "Search", "Ingest", "Flush"} <= set(dir(Orchestrator))
    assert hasattr(RightBrain, "_traits") and hasattr(TraitStore, "all")
    assert {"id", "slot", "claim"} <= {f.name for f in dataclasses.fields(Trait)}
    assert hasattr(LeftBrainMemoryRepository, "delete_memory")
    assert hasattr(CognitiveGraphStore, "memory_ids_for_slots")
    store_methods = {"list_entries", "add_text", "delete_memory"}
    assert store_methods <= set(dir(mem0_backend_store.Mem0BackendStore))
    assert isinstance(mem0_backend_store._MEM0_CLIENT_CACHE, dict)
    assert callable(space.vectors) and callable(memory_api.build_memory_context)
    assert {"hits", "rb_hits"} <= {f.name for f in dataclasses.fields(SearchResult)}
    hit_fields = {f.name for f in dataclasses.fields(MemorySearchHit)}
    assert {"memory_id", "text", "observed_at", "score"} <= hit_fields
    assert {"content", "source", "metadata"} <= {f.name for f in dataclasses.fields(RightBrainHit)}
    assert gate.route("嗯嗯", semantic=False) == gate.BACKCHANNEL and gate.is_backchannel("嗯嗯")


@pytest.fixture
async def store(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> AsyncIterator[MemoryStore]:
    """A real space in ``tmp_path`` with local E5; the LLM endpoint refuses connections."""
    try:
        snapshot_download(E5_REPO, local_files_only=True, allow_patterns=E5_ALLOWED_FILES)
    except LocalEntryNotFoundError:
        pytest.skip(f"{E5_REPO} is not in the HF cache")
    monkeypatch.setenv(KEY_ENV, "test-key")
    monkeypatch.setattr("voicemem.llm_config.memory_credentials", None)
    written = ("VOICEMEM_CHAT_MODEL", "VOICEMEM_E5_MODEL")
    for name in (*written, "VOICEMEM_CHAT_EXTRA_BODY", "MEM0_DIR"):
        monkeypatch.setenv(name, "unset")
    config = MemoryConfig(
        enabled=True,
        dir=str(tmp_path / "voice_mem"),
        space="inspect",
        api_key_env=KEY_ENV,
        llm_base_url=f"{closed_port_url()}/v1",
    )
    memory = MemoryStore(config)
    await memory.open()
    assert memory.status == "ready", memory.error
    yield memory
    await memory.close()


def add_fact(memory: MemoryStore, text: str, role: str = "user") -> str:
    orchestrator = memory.vm._o
    vector_store = orchestrator._get_repo()._vector_store
    return vector_store.add_text(orchestrator._user_id, text, attributed_to=role)


async def test_list_delete_and_clear_a_real_space(store: MemoryStore):
    fact_id = add_fact(store, FACT)
    add_fact(store, "好的，我记住了。", role="assistant")

    listed = await store.list_items(50)
    assert listed["status"] == "ready" and listed["space"] == "inspect"
    assert [(f["id"], f["text"]) for f in listed["left"]] == [(fact_id, FACT)]
    recall = await store.recall("我住在哪里")
    assert recall is not None and recall.route == gate.DEEP
    assert [hit["id"] for hit in recall.left] == [fact_id]
    assert (await store.list_items(50))["left"][0]["hit"] is True

    assert await store.delete_left(fact_id) is True
    assert await store.delete_left(fact_id) is False
    assert (await store.list_items(50))["left"] == []
    recall = await store.recall("我住在哪里")
    assert recall is not None and fact_id not in [hit["id"] for hit in recall.left]

    add_fact(store, "用户养了一只叫豆豆的柯基")
    old_space = store.space_dir
    trash = await store.clear()
    assert store.status == "ready"
    assert trash.parent == store.root / "trash" and trash.name.startswith("inspect-")
    assert (trash / "inspect.sqlite").is_file() and (trash / "vectors").is_dir()
    assert old_space.is_dir()
    assert (await store.list_items(50))["left"] == []
    recall = await store.recall("我的狗叫什么")
    assert recall is not None and recall.left == []


async def test_threads_share_one_local_qdrant_store(store: MemoryStore):
    # Recall, listing and VoiceMem's fact threads use the space's one local Qdrant client at once.
    orchestrator = store.vm._o
    vectors = orchestrator._get_repo()._vector_store
    qdrant = vectors._mem0.vector_store
    user_id = orchestrator._user_id
    kept = [add_fact(store, f"用户的第{i}条测试记忆") for i in range(5)]
    rng = random.Random(0)

    def points(count: int) -> tuple[list[list[float]], list[dict[str, str]], list[str]]:
        embeddings = [[rng.uniform(-1, 1) for _ in range(EMBED_DIMS)] for _ in range(count)]
        payloads = [{"user_id": user_id, "data": "填充", "role": "user"}] * count
        return embeddings, payloads, [str(uuid.uuid4()) for _ in range(count)]

    # A larger collection keeps each query running long enough for a write to land inside it.
    embeddings, payloads, filler = points(NUM_FILLER)
    qdrant.insert(vectors=embeddings, payloads=payloads, ids=filler)
    barrier = threading.Barrier(NUM_WRITERS + NUM_READERS)

    def write() -> None:
        barrier.wait(timeout=10)
        for _ in range(ROUNDS):
            embeddings, payloads, ids = points(1)
            qdrant.insert(vectors=embeddings, payloads=payloads, ids=ids)
            qdrant.delete(ids[0])
        memory_id = vectors.add_text(user_id, "写入线程的临时记忆")
        assert vectors.delete_memory(memory_id)

    def read() -> None:
        barrier.wait(timeout=10)
        for _ in range(ROUNDS):
            assert len(qdrant.list(filters={"user_id": user_id}, top_k=20)[0]) == 20
            assert len(vectors.list_entries(user_id=user_id)) >= len(kept) + NUM_FILLER
        assert len(vectors.search("测试记忆", user_id=user_id, top_k=5)) == 5

    with ThreadPoolExecutor(NUM_WRITERS + NUM_READERS) as pool:
        tasks = [pool.submit(write) for _ in range(NUM_WRITERS)]
        tasks += [pool.submit(read) for _ in range(NUM_READERS)]
        for task in tasks:
            task.result(timeout=120)
    assert {e["id"] for e in vectors.list_entries(user_id=user_id)} == {*kept, *filler}


async def test_deleting_a_turns_last_fact_deletes_its_wav(store: MemoryStore):
    orchestrator = store.vm._o
    user_id = orchestrator._user_id
    turns = store.space_dir / "multi_modal" / "turns"
    turns.mkdir(parents=True)
    wav = turns / "20261101-010000-abcd1234.wav"
    wav.write_bytes(b"RIFF")
    first, second = add_fact(store, "用户养了一只猫"), add_fact(store, "用户的猫叫年糕")
    # VoiceMem archives a written turn's wav under every fact it stored from the turn.
    archive = orchestrator._get_audio_archive()
    archive.record([first, second], user_id, str(wav))
    # A session saved the wav earlier; the audio layer is not loaded now.
    assert store.audio is None

    assert await store.delete_left(first) is True
    assert wav.is_file() and archive.get_audio_path(first, user_id) is None
    assert await store.delete_left(second) is True
    assert not wav.exists() and archive.get_by_audio(str(wav), user_id) == []
