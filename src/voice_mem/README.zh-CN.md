# 语音记忆

[English](README.md) | 中文

`voice_mem` 将 VoiceMem 接入 Interax Voice，支持本地召回、后台事实提取、按说话人管理记忆和可选的情绪分析。第三方来源与本地修改见供应商记录。[VoiceMem 记录](vendor/VENDOR.zh-CN.md)

## 启用

CPU 安装脚本会安装记忆依赖，将 E5 和音频模型下载到 `.checkpoints/huggingface`。启动脚本通过 `HF_HOME` 指定缓存目录。运行时缺少权重会输出准备日志并自动下载。设置 `HF_HUB_OFFLINE=1` 后，需要提前准备缓存。

在 `interax.toml` 的 `[memory]` 区块启用记忆，并通过环境变量提供事实提取模型凭据。

```toml
[memory]
enabled = true
space = "default"
llm_base_url = "https://api.deepseek.com"
llm_model = "deepseek-flash"
api_key_env = "DEEPSEEK_API_KEY"
```

全部配置字段见 `config.py` 中的 `MemoryConfig`。环境变量使用 `INTERAX_VOICE_MEMORY_<FIELD>` 命名。情绪识别和声纹处理需要安装 `voice-mem-audio` 依赖，并启用相应配置。每个会话可在服务端允许的模式中选择。

## 处理与存储

`MemoryStore` 打开指定记忆空间，预热 CPU 嵌入模型，在生成回复前召回相关内容，并将已完成轮次交给后台提取。`recall_timeout_s` 限制召回等待时间。事实提取使用配置指定的模型和 `llm_extra_body`。

记忆空间保存在 `<memory.dir>/spaces` 下，包含事实、向量、笔记，以及可选的音频和说话人记录。浏览器管理接口支持列出和删除记忆。删除事实时会同时清理关联音频映射。

`audio.py` 使用 SenseVoice 分析情绪，使用 3D-Speaker 提取说话人嵌入。说话人注册与本地数据库访问在召回线程和写入线程间同步。回复清理会过滤模型虚构的对话轮次。

## 模块

| 文件 | 职责 |
| --- | --- |
| `config.py` | 配置与追踪接口 |
| `store.py` | 记忆空间、召回、写入和事实提取 |
| `audio.py` | 情绪、说话人识别与音频缓冲 |
| `processor.py` | Pipecat 集成 |
| `../interax_voice/server.py` | 记忆管理接口 |
| `vendor/` | VoiceMem 源码与来源记录 |

## 验证

```bash
python -m pytest tests/voice_mem
```

部分测试需要可选依赖或已缓存的模型。日志记录初始化、召回路由与耗时、事实提取和音频处理决策。服务日志与记忆状态接口会报告错误。
