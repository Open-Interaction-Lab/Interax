# Vendored VoiceMem

English | [中文](VENDOR.zh-CN.md)

`voicemem/` derives from VoiceMem-Studio commit `2d9efb5` and is imported as the top-level `voicemem` package. Its Apache-2.0 license is included in [licenses](../../../licenses/voicemem.LICENSE). Modified files carry an Interax modification notice.

## Local patches

| Area | Change and reason |
| --- | --- |
| `leftbrain/mem0_backend_store.py` | Synchronize local Qdrant methods with an RLock because recall, listing, and extraction share the database across threads. Based on VoiceMem-Studio `578a34e`. |
| `leftbrain/brain.py` | Deduplicate near-identical facts within a speaker identity, preserving equivalent facts belonging to other speakers. |
| `utils/common/voice_input.py` | Protect speaker registry mutation and persistence with an RLock. |
| `utils/audio/audio_archive.py` | Delete a memory's audio mapping when its fact is removed. |
| `llm_config.py`, `leftbrain/mem0_backend_store.py`, `utils/fusion/right_channel.py` | Pass the shared memory space’s credentials to VoiceMem and mem0 clients without overwriting OpenAI settings used by GPT-Live. |
| `llm_config.py` and model call sites | Read `VOICEMEM_CHAT_EXTRA_BODY` and pass it to extraction calls, allowing provider-specific thinking settings. |

## Source selection

The copy excludes example assets and Studio compatibility wrappers for TTS, local reply models, personas, reply generation, startup checks, ASR, and end-of-turn detection. It also excludes unused embedder aliases, turn-ID utilities, and relation prompts. Interax supplies its own reply, ASR, TTS, and turn pipeline.

`stream.py` and related transitive modules remain where the ingestion implementation imports shared symbols. Optional modules may contain lazy imports for Studio-only entry points. Interax uses the memory ingestion and search paths.

## Excluded paths

- `assets/`
- `audio_timing.py`, `breeze_fast.py`, `breeze_tts.py`
- `detokenizer_cache.py`, `local_llm.py`
- `persona.py`, `prompt_config.py`, `prompt_trace.py`, `reply.py`
- `startup_check.py`, `tts.py`, `tts_control.py`
- `utils/audio/asr.py`, `utils/audio/eot.py`
- `leftbrain/local_e5_embedder.py`, `utils/common/turn_ids.py`
- `leftbrain/data/mem0_extract_relations_prompt.txt`

## Updating

Copy the selected upstream package, reapply each local patch, retain modification headers, and run `tests/voice_mem`. Ruff and Pyright exclude the vendored package. The Chinese record retains the file-level selection notes.
