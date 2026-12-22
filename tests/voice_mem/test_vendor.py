import importlib
from pathlib import Path

import pytest
import voicemem

VENDOR = Path(voicemem.__file__).parent
EXCLUDED = [
    "assets",
    "audio_timing.py",
    "breeze_fast.py",
    "breeze_tts.py",
    "detokenizer_cache.py",
    "leftbrain/data/mem0_extract_relations_prompt.txt",
    "leftbrain/local_e5_embedder.py",
    "local_llm.py",
    "persona.py",
    "prompt_config.py",
    "prompt_trace.py",
    "reply.py",
    "startup_check.py",
    "tts.py",
    "tts_control.py",
    "utils/audio/asr.py",
    "utils/audio/eot.py",
    "utils/common/turn_ids.py",
]


def test_vendor_is_the_top_level_voicemem_package():
    assert VENDOR.parent.name == "vendor"
    assert VENDOR.parent.parent.name == "voice_mem"


@pytest.mark.parametrize(
    "module", ["voicemem.core", "voicemem.gate", "voicemem.orchestrator", "voicemem.stream"]
)
def test_kept_modules_import(module: str):
    if module == "voicemem.stream":
        # The stream handles audio arrays; the plain development install has no numpy.
        pytest.importorskip("numpy")
    importlib.import_module(module)


@pytest.mark.parametrize("path", EXCLUDED)
def test_excluded_files_are_absent(path: str):
    assert not (VENDOR / path).exists()


def test_vendor_notes_list_every_excluded_file():
    notes = (VENDOR.parent / "VENDOR.md").read_text()
    for path in EXCLUDED:
        assert Path(path).name.removesuffix(".py") in notes, path


def test_voice_mem_does_not_import_the_frontend():
    package = Path(__file__).parents[2] / "src/voice_mem"
    for module in package.glob("*.py"):
        assert "interax_voice" not in module.read_text(), module.name
