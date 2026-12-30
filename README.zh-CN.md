<h1 align="center">Interax</h1>

<p align="center">
  用 Interax 构建实时应用，让用户一边与 Agent 语音交流，一边看到它生成的交互式 HTML、画板和文件。
</p>

<p align="center">
  <a href="https://interax.sii.edu.cn/welcome"><img src="https://img.shields.io/badge/%E5%9C%A8%E7%BA%BF%E6%BC%94%E7%A4%BA-1685F8?style=for-the-badge&amp;logo=webrtc&amp;logoColor=white" alt="在线演示"></a>&nbsp;
  <a href="https://open-interaction-lab.github.io/blog/interax/"><img src="https://img.shields.io/badge/%E5%8D%9A%E5%AE%A2-F28C28?style=for-the-badge&amp;logo=rss&amp;logoColor=white" alt="博客"></a>&nbsp;
  <a href="docs/README.zh-CN.md"><img src="https://img.shields.io/badge/%E6%96%87%E6%A1%A3-159A80?style=for-the-badge&amp;logo=readthedocs&amp;logoColor=white" alt="文档"></a>&nbsp;
  <a href="docs/pull-requests.zh-CN.md"><img src="https://img.shields.io/badge/%E8%B4%A1%E7%8C%AE%E6%8C%87%E5%8D%97-24292F?style=for-the-badge&amp;logo=github&amp;logoColor=white" alt="贡献指南"></a>
</p>

<p align="center">
  <a href="README.md"><img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-English-6E7781?style=flat" alt="English"></a>&nbsp;
  <img src="https://img.shields.io/badge/%E8%AF%AD%E8%A8%80-%E7%AE%80%E4%BD%93%E4%B8%AD%E6%96%87-1685F8?style=flat" alt="简体中文 (current)">
</p>

**Voice** 处理对话和打断，**Work** 通过 A2A 接收任务并持续返回进度和结果，**浏览器 SDK** 将自己的界面接入 Work。[Live Lecture](examples/live-lecture/README.zh-CN.md) 展示了三者如何协作。

## Agent-Native 快速开始

用编程 Agent 打开仓库，复制下面任一段提示词。

**部署基础框架或 Live Lecture**

```text
请阅读 .agents/skills/interax-deploy/SKILL.md。探测环境，帮我选定框架 Demo 或 Live Lecture、模型路线和隐私设置，完成配置、安装、自检与启动，并给出访问地址。
```

**基于 Interax 开发实时应用**

```text
请阅读 .agents/skills/interax-build-app/SKILL.md。先问清用户第一次如何交互、Agent 要交付什么，再选用最合适的 Interax 扩展接口，实现并测试这条完整流程。
```

## 手动快速开始

在 CPU 主机上运行 Demo 前，请检查[系统依赖](docs/runtime.zh-CN.md#安装框架)，安装 Node.js 22.18+（含 npm）和 uv 0.11.7～0.14.x，并在服务端设置 `DEEPSEEK_API_KEY` 和 `DASHSCOPE_API_KEY`。在仓库根目录依次生成配置、安装依赖并启动 Voice。

```bash
python3 scripts/configure.py --preset cloud-bailian
./scripts/install-cpu.sh
./scripts/start-interax.sh
```

访问 `http://127.0.0.1:8081` 使用 Voice。要打开 Work Demo，在另一个终端运行 `./scripts/start-demo.sh`，然后访问 `http://127.0.0.1:8080`。

生成的配置默认让 Voice 仅监听本机，开启录音（保留 31 天）和记忆。第一步可加 `--no-recording` 或 `--no-memory` 分别关闭。其他路线 `openai-live` 和 `local-gpu` 见[预设与 GPU 部署](docs/runtime.zh-CN.md#生成-interaxtoml)，百炼延迟与超时实测见[语音模型指南](docs/voice-models.zh-CN.md#配置百炼流式-asr-和-tts)。

部署 [Live Lecture](docs/runtime.zh-CN.md#启动-live-lecture) 时，第一步加 `--live-lecture`，再按应用说明安装。切换前先停止框架启动脚本，两者共用 8765、8766、8080 和 8081 端口。

仅需 [Work 和 A2A](src/a2a_adapters/README.zh-CN.md#快速开始) 时，运行 `./scripts/install.sh --profile backend`，无需 Node.js。使用[云端语音且不启用 VoiceMem](docs/runtime.zh-CN.md#轻量安装) 时，运行 `./scripts/install.sh --profile voice-api`。默认的 `full` 模式检测到 `nvidia-smi` 后还会准备[本地 GPU 服务](docs/runtime.zh-CN.md#启动本地-gpu-模型)。

## 核心组件与支持模型

- **Interax Work**（`src/interax_work/`、`src/a2a_adapters/`）：通过 A2A 规划和执行委托任务，持续流式返回进度、文件和交互式 HTML。
- **Interax Voice**（`src/interax_voice/`）：浏览器语音前端，对接可替换的 ASR、TTS、LLM、记忆和轮次检测服务。
- **浏览器 SDK**（`src/interax_sdk/`）：将自定义 Web 前端接入 Work HTTP API。
- **Skills 与示例**（`skills/`、`examples/`、`demo/`）：框架级交互式 `live-slides` Skill、通用 Work Demo，以及独立应用 [Live Lecture](examples/live-lecture/README.zh-CN.md)。

| 层级 | 支持的模型与服务 |
| --- | --- |
| 对话模型（LLM） | DeepSeek（`deepseek-flash`）、OpenAI Live（`gpt-live-1.1`、`gpt-live-1`） |
| 云端语音服务 | 阿里云百炼（`paraformer-realtime-v2`、`cosyvoice-v3-flash`、Qwen Realtime）、OpenAI 兼容语音接口 |
| 本地 GPU 语音 | Qwen3-ASR（`qwen_realtime`）、[Qwen3-TTS CustomVoice](src/omni_serving/README.zh-CN.md#tts-customvoice)（`Vivian`）、VoxTurn 轮次检测（`src/omni_serving/`） |

完整选项与架构边界见[架构与开发指南](docs/README.zh-CN.md)、[语音模型指南](docs/voice-models.zh-CN.md)和[全量配置模板](interax.example.toml)。

## 仓库目录

| 路径 | 职责 |
| --- | --- |
| `src/` | 框架运行时、语音前端、模型服务适配器与浏览器 SDK |
| `skills/` | 框架级交互式 `live-slides` Skill |
| `examples/` | 基于框架扩展接口构建的独立应用（`live-lecture`） |
| `demo/` | Interax Work 通用浏览器客户端 |
| `scripts/` | 预设配置生成器、安装脚本、模型服务与启动脚本 |
| `tests/` | 框架安装、API、契约与运行时测试 |
| `licenses/` | 框架许可证说明与第三方许可条款 |
| `docs/` | 架构、数据流、扩展开发、模型参考与 PR 指南 |

## 测试

按[锁定版本](#可复现安装与包导入)安装后，先[准备浏览器测试环境](tests/README.zh-CN.md#执行)，再在仓库根目录运行离线检查。

```bash
.venv/bin/python -m pytest -m 'not integration and not voice_live'
node --test tests/sdk.test.mjs examples/live-lecture/tests/demo_lecture.test.mjs
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
```

## 可复现安装与包导入

用 Python 3.12 和仓库锁文件安装依赖。仅运行 `uv sync --locked --extra dev` 可能移除可选依赖和示例包。

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
uv self update 0.14.0
uv sync --locked --python 3.12 --extra dev --extra voice --extra a2a --extra lecture --extra voice-mem --extra voice-mem-audio
uv lock --check
```

用 `from interax_work import Agent` 导入或用 `python -m interax_work.harness` 启动。`interax-openai` 发行包将 SDK、内置 Skill 和上游许可证打包到 `interax_work`。上游 `openai-agents` 保留 `agents` 命名空间。Live Lecture 从完整仓库源码安装。

## 许可证

框架与文档采用 [MIT 许可证](LICENSE)。仓库内第三方代码、模型和媒体遵循[各自的许可条款](licenses/README.zh-CN.md)。

## 引用

如果你在研究或项目中使用了 Interax，或觉得它对你有帮助，欢迎引用本项目。

```bibtex
@misc{interax,
    title = {Interax: An open-source agent harness for real-time interaction},
    url = {https://github.com/Open-Interaction-Lab/Interax},
    author = {Zixuan Jiang and Wenming Tu and Ruiyang Xu and Haohui Xie and
              Tianrui Wang and Zhifei Xie and Zhaoyang Ye and Lanxue Zhang and
              Bokai Xu and Tianyu Xie and Shaolei Zhang and
              Zilong Zheng and Ziyang Ma and Xie Chen},
    year = {2026}
}
```
