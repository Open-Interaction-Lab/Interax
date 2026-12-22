# Vendored VoiceMem

[English](VENDOR.md) | 中文

`voicemem/` 拷贝自 VoiceMem 的上游提交，带 6 组本地补丁（涉及 12 个文件，见下文"补丁清单"），以顶层包 `voicemem` 导入。

- 来源：上游 VoiceMem-Studio（Apache-2.0）的 `voicemem/` 包，提交 `2d9efb5`
- 许可证：Apache-2.0，全文见 [licenses/voicemem.LICENSE](../../../licenses/voicemem.LICENSE)。上游没有 NOTICE 文件，所以没有需要随附的 NOTICE
- 拷贝方式：整目录复制，跳过 `__pycache__/` 和下面的排除清单；除补丁外不做格式化或改写
- 补丁标记：每个打过补丁的文件第一行是 `# Modified for Interax: <改动>; see src/voice_mem/vendor/VENDOR.md.`（Apache-2.0 第 4(b) 条要求修改过的文件带上修改说明）
- 升级上游：重新拷贝后按补丁清单逐条重新应用，并保留文件头的修改说明，再跑 `tests/voice_mem`
- 检查范围：ruff 与 pyright 都排除本目录

## 排除的文件

| 路径 | 原因 |
| --- | --- |
| `assets/` | 示例音频，只给 README 和示例用 |
| `tts.py`、`tts_control.py`、`breeze_fast.py`、`breeze_tts.py`、`audio_timing.py` | TTS；都是转发到 Studio 包的兼容壳 |
| `local_llm.py`、`detokenizer_cache.py` | 本地回复模型；转发到 Studio 包的兼容壳 |
| `persona.py`、`prompt_config.py`、`prompt_trace.py` | 回复人设和请求追踪；转发到 Studio 包的兼容壳，只有 `reply.py` 引用 |
| `reply.py` | 回复层，由前台的 LLM 负责 |
| `startup_check.py` | 逐组件测速自检，会加载 ASR、VAD、TTS |
| `utils/audio/asr.py`、`utils/audio/eot.py` | 自带 ASR 和判停，由前台的 ASR 和 turn 策略负责 |
| `leftbrain/local_e5_embedder.py`、`utils/common/turn_ids.py`、`leftbrain/data/mem0_extract_relations_prompt.txt` | 拷贝内没有代码 import 或读取：`local_e5_embedder.py` 是 `LocalEmbedder("e5")` 的旧别名，记忆 id 改由 mem0 生成，relations prompt 没有加载点 |

除最后一行（任何地方都不引用）外，以上文件只在函数内部被延迟 import（`VoiceMem.stream()`、`reply()`、`test()`、`transcribe()`、`utils.get("asr" / "vad" / "tts")`），前台不调用这些入口。

## 保留但不调用的文件

| 路径 | 原因 |
| --- | --- |
| `stream.py` | `Orchestrator._finish_ingest` 每次写入都 `from voicemem.stream import SOUND_ONLY_TEXT` |
| `utils/audio/stream_io.py` | `stream.py` 在模块顶层 import 它的 `resample` |

VoiceMem 自己的情绪检测器（`utils/audio/emotion/detector.py`）要延迟 import 已排除的 `utils.audio.asr`，声纹编码器写死在 perceiver 里，都不使用：前台始终关闭 VoiceMem 的 `enable_emotion`、`enable_voiceprint`，由 `voice_mem/audio.py` 自己算情绪和说话人，再通过 `ingest(emotion=, speaker=)` 传入。

## 补丁清单

| 文件 | 改动 | 原因 | 上游 |
| --- | --- | --- | --- |
| `leftbrain/mem0_backend_store.py` | 新增 `_synchronize_local_qdrant`，在缓存 mem0 客户端前给本地 Qdrant 客户端的 query/search/scroll/upsert/delete/close 等方法加同一把 RLock | 召回、列表、写入线程和 VoiceMem 的事实抽取线程会同时读写同一个本地 Qdrant；不加锁时并发的查询和写入会抛 `IndexError`、`sqlite3.InterfaceError` | VoiceMem-Studio `578a34e` |
| `leftbrain/brain.py` | `_dedupe_near` 只把同一说话人（metadata 的 `speaker_entity_map` 相同）的近重复事实合并 | 打开声纹后两个人说了同样的话时，排序里分数高的一条留下，另一个人的那条被去重掉，再被前台的说话人过滤删掉，这个人就召回不到自己的事实 | 无 |
| `utils/common/voice_input.py` | `VoiceprintRegistry` 加一把 RLock，`bind`、`_save`、`all_display_names` 在锁内读写 `_entries` | 前台在写线程上登记说话人，上一轮写入等满 60 秒后 VoiceMem 的抽取线程可能还在跑并读写同一个注册表；不加锁时保存会遇到 `dictionary changed size during iteration`，这一轮写入失败 | 无 |
| `utils/audio/audio_archive.py` | `AudioArchive` 新增 `delete(memory_id, user_id)`，删掉一条记忆的 wav 映射 | 前台删除一条事实时，要能同时删掉这一轮的录音；原来只有 30 天到期清理，映射行永远保留 | 无 |
| `llm_config.py`、`leftbrain/mem0_backend_store.py`、`utils/fusion/right_channel.py` | 为 VoiceMem 和 mem0 客户端单独传入共享记忆空间的密钥和地址 | 避免覆盖 GPT-Live 使用的 OpenAI 环境变量 | 无 |
| `llm_config.py`；`orchestrator.py`、`leftbrain/extract_facts_openai.py`、`leftbrain/memory_repository_v2.py`、`leftbrain/cognitive_graph/annotator.py`、`leftbrain/cognitive_graph/query_slot_classifier.py`、`rightbrain/brain.py`、`utils/fusion/right_channel.py` | `llm_config.py` 新增 `chat_extra_body()`，读取 `VOICEMEM_CHAT_EXTRA_BODY`（JSON 对象）；其余文件的 11 处 `chat.completions.create` 都传 `extra_body=chat_extra_body()` | DeepSeek 官方端点默认开启 thinking，VoiceMem 的请求 `max_tokens` 只有 80–512，推理可能把额度用完、返回空内容；前台用 `memory.llm_extra_body` 关掉它 | 无 |
