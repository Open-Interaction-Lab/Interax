"""Run ``sgl-omni`` with a configurable Qwen3-ASR live-transcription refresh interval."""

import dataclasses
import os

from sglang_omni.cli import app
from sglang_omni.models.qwen3_asr.config import Qwen3ASRPipelineConfig

DECODE_INTERVAL_ENV = "OMNI_ASR_DECODE_INTERVAL_MS"


def apply_decode_interval(interval_ms: int) -> None:
    """Replace the refresh interval Qwen3-ASR declares for ``/v1/realtime`` (2000 ms upstream)."""
    Qwen3ASRPipelineConfig.realtime_transcription = dataclasses.replace(
        Qwen3ASRPipelineConfig.realtime_transcription, decode_interval_ms=interval_ms
    )


if __name__ == "__main__":
    apply_decode_interval(int(os.environ.get(DECODE_INTERVAL_ENV, "400")))
    app()
