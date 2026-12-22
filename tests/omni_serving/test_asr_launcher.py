from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("sglang_omni")

from sglang_omni.models.qwen3_asr.config import (
    Qwen3ASRPipelineConfig,
)

LAUNCHER = Path(__file__).parents[2] / "src" / "omni_serving" / "asr.py"


def test_decode_interval_replaced_and_strategy_kept() -> None:
    spec = importlib.util.spec_from_file_location("omni_asr_launcher", LAUNCHER)
    assert spec is not None and spec.loader is not None
    launcher = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(launcher)
    original = Qwen3ASRPipelineConfig.realtime_transcription
    try:
        launcher.apply_decode_interval(400)
        patched = Qwen3ASRPipelineConfig.realtime_transcription
        assert patched.decode_interval_ms == 400
        assert patched.strategy_cls is original.strategy_cls
        assert patched.server_vad == original.server_vad
        assert patched.max_segment_s == original.max_segment_s
    finally:
        Qwen3ASRPipelineConfig.realtime_transcription = original
