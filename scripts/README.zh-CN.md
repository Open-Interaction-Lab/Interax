# 脚本目录

[English](README.md) | 中文

安装前在仓库根目录运行 `python3 scripts/configure.py --preset cloud-bailian` 生成 `interax.toml`。Python 3.10 及以上版本无需安装第三方包。其他部署可选 `openai-live` 或 `local-gpu`。选项见[运行配置](../docs/runtime.zh-CN.md)和 `--help`。Shell 启动脚本可从任意目录调用。

- `install.sh`会准备框架、语音前端和浏览器。检测到 NVIDIA 工具时，也会准备 ASR、TTS、VoxTurn 模型环境及权重。

- `install-cpu.sh` 准备 CPU 环境，并检查配置的 ASR 服务。使用 OpenAI Live 原生转写时跳过该检查。端点不可用时安装失败。

- `install-gpu.sh [all|asr|tts|voxturn]` 准备模型服务依赖，并将固定版本的权重下载到 `.checkpoints/`。

- `start-interax.sh` 同时启动 Work 后台、A2A Adapter 和 Voice 前端。

- `start-demo.sh` 启动 Work 浏览器 Demo，默认连接 8765 端口的后台。

- `start-asr.sh`、`start-tts.sh` 和 `start-voxturn.sh` 分别启动 GPU 模型服务。

- `framework/` 和 `model-services/` 存放启动器实现及 GPU 公共配置。

- `start-cpu.sh` 和 `start-work.sh` 保留为兼容入口，分别启动 CPU Voice 服务和独立 Work 后台。

- `environment/` 存放环境维护工具。

- `scripts/` 根目录提供所有公开的 `start-*.sh` 命令。

- 用 `configure.py` 生成或从完整模板 `interax.example.toml` 复制统一的 `interax.toml`，配置 Work、Voice 和模型服务。

- `hatch_build.py` 是内部打包钩子，不属于用户安装流程。

- `environment/update_indexes.py` 刷新指定运行时会话的索引。

应用专属脚本仍位于 `examples/<application>/scripts/`，并使用根目录的 `interax.toml`。

在仓库根目录运行 `./scripts/install-gpu.sh tts` 下载 CustomVoice 权重，再运行 `./scripts/start-tts.sh 1` 在 GPU 1 上启动服务。前台默认使用内置音色 `Vivian`。端口由 `OMNI_TTS_PORT` 设置，默认为 8006。详见[模型服务说明](../src/omni_serving/README.zh-CN.md)。
