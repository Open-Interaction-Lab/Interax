# 许可证说明

[English](README.md) | 中文

Interax 框架源码和文档采用根目录 `LICENSE` 中的 MIT License。该许可证不替代仓库内第三方代码、依赖、模型权重或媒体各自适用的条款。

## 仓库内第三方代码

- `openai-agents-python.LICENSE` 适用于 `src/interax_work/` 中基于 OpenAI Agents SDK 的运行时代码。重新分发时必须保留该声明。该许可文件随运行时代码打包。
- `voicemem.LICENSE` 适用于 vendored VoiceMem 代码。来源和本地修改记录见 `src/voice_mem/vendor/VENDOR.md`。

`pyproject.toml` 列出了 Python 直接依赖。每项依赖均保留其自身许可证。重新分发源码包或 wheel 时，应保留相关声明。

## 模型与媒体

部署前应检查每个模型卡和下载权重的许可证。模型许可可能限制商业用途，即使框架代码采用 MIT License 也不例外。VoxTurn v1 权重采用 CC BY-NC 4.0，不得用于商业用途。商业部署应改用 SmartTurn/词表配置。SenseVoice 和 3D-Speaker 转换权重另有来源，重新分发前应核实原始模型条款。

模型生成内容和用户提供媒体不会自动继承框架许可证。

## 贡献

提交贡献即表示贡献者同意按仓库 MIT License 分发该贡献，同时遵守第三方声明及单独注明的条款。请勿提交无权按这些条款许可的代码或资源。
