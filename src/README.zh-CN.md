# 框架源码

[English](README.md) | 中文

项目采用 `src` 布局，发布包根模块为 `interax_work`、`a2a_adapters`、`interax_voice`、`voice_intent`、`voice_mem` 与 `voicemem`。

- `interax_work/`：迁移的 OpenAI Agents SDK、三类 Interax Work Agent、规划调度、STATUS、Renderboard、能力装配与 HTTP Harness。
- `a2a_adapters/`：可选 A2A 1.0 接入层，见 [a2a_adapters/README.md](a2a_adapters/README.zh-CN.md)。
- `interax_voice/`：Interax Voice，中文实时语音前台（Pipecat），用 DeepSeek Search 联网搜索实时信息，通过 A2A 把长任务委托给 Interax Work，并在浏览器里渲染页面；需要安装可选依赖组 `voice`。见 [interax_voice/README.md](interax_voice/README.zh-CN.md)。
- `voice_intent/` 根据对话内容在后台预备任务。
- `voice_mem/`：Interax Voice 的长期记忆。`vendor/voicemem/` 引入 VoiceMem（带少量本地补丁，见 `vendor/VENDOR.md`），以顶层包 `voicemem` 导入；适配层在 Pipecat 流水线里召回和写入记忆；需要安装可选依赖组 `voice-mem`。见 [voice_mem/README.md](voice_mem/README.zh-CN.md)。
- `omni_serving/`：用 SGLang-Omni 部署 Qwen3-ASR 和 Qwen3-TTS 模型服务，以及 VoxTurn 轮次判断服务，运行在独立环境 `.venv-omni` 里。见 [omni_serving/README.md](omni_serving/README.zh-CN.md)。
- `interax_sdk/` 提供随后台发布的浏览器 SDK。

Live Lecture 的应用源码、浏览器、Skill 和启动脚本位于 `examples/live-lecture/`。
