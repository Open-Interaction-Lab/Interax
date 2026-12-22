# Voice memory

English | [中文](README.zh-CN.md)

`voice_mem` integrates vendored VoiceMem with Interax Voice. It performs local recall, background fact extraction, speaker-aware memory, and optional emotion analysis. The [vendor record](vendor/VENDOR.md) describes provenance and local patches.

## Enable

The CPU installer installs memory dependencies and prepares E5 and optional audio checkpoints under `.checkpoints/huggingface`. Launch scripts export `HF_HOME` to that location. Missing runtime checkpoints are downloaded through Hugging Face with preparation logs. `HF_HUB_OFFLINE=1` requires a populated cache.

Enable memory in the `[memory]` section of `interax.toml` and configure the extraction-model credential.

```toml
[memory]
enabled = true
space = "default"
llm_base_url = "https://api.deepseek.com"
llm_model = "deepseek-flash"
api_key_env = "DEEPSEEK_API_KEY"
```

`MemoryConfig` in `config.py` is the field reference. Environment overrides use `INTERAX_VOICE_MEMORY_<FIELD>`. Emotion and voiceprint processing require the `voice-mem-audio` extra and their matching configuration flags. Per-session settings select among the modes permitted by server configuration.

## Processing and storage

`MemoryStore` opens a named memory space, warms the CPU embedder, recalls before model generation, and queues completed turns for background extraction. Slow recall is bounded by `recall_timeout_s`. Extraction uses the configured model and `llm_extra_body`.

Memory spaces live under `<memory.dir>/spaces`. Each space contains fact/vector data, notes, and optional multimodal audio/speaker records. Browser management routes list and delete memory. Deleting a fact also removes its associated audio mapping.

`audio.py` uses SenseVoice for emotion and 3D-Speaker for speaker embeddings. Speaker registration and local database access are synchronized across recall and write threads. Reply sanitization avoids writing fabricated dialogue turns into memory.

## Modules

| File | Purpose |
| --- | --- |
| `config.py` | Settings and trace interface |
| `store.py` | Memory spaces, recall, writes, and extraction |
| `audio.py` | Emotion, speaker identity, and audio buffering |
| `processor.py` | Pipecat integration |
| `../interax_voice/server.py` | Memory management endpoints |
| `vendor/` | VoiceMem source and provenance |

## Verify

```bash
python -m pytest tests/voice_mem
```

Some tests require optional dependencies or cached checkpoints. The memory layer logs initialization, recall route/timing, extraction, and audio decisions. Errors are reported through service logs and the memory status interface.
