# Interax 文档

[English](README.md) | 中文

本文档说明框架架构、运行数据流、扩展接口和贡献流程，面向熟悉 Python、TypeScript、HTTP 与异步编程的框架开发者和 Coding Agent。本文不替代具体模型或服务的运维说明。

## 阅读入口

| 目标 | 文档 |
|---|---|
| 理解框架整体设计 | [框架架构](architecture.zh-CN.md) |
| 跟踪浏览器到后台的请求 | [运行数据流](data-flow.zh-CN.md) |
| 接入前端模型或 A2A artifact，扩展 Skill、工具或应用 | [二次开发指南](extensions.zh-CN.md) |
| 快速向 Coding Agent 提供仓库上下文 | [Coding Agent 指南](coding-agents.zh-CN.md) |
| 准备并提交范围明确的改动 | [Pull Request 指南](pull-requests.zh-CN.md) |
| 安装服务并配置端点 | [运行与部署](runtime.zh-CN.md) |
| 选择 Voice 前端模型 | [Voice 模型配置](voice-models.zh-CN.md) |

## 仓库结构

| 路径 | 职责 |
|---|---|
| `src/interax_work/` | Agent 运行时、工具、工作区、持久化和原生 HTTP 服务 |
| `src/a2a_adapters/` | A2A 服务、Task 与 Session 转换、Artifact 投影 |
| `src/interax_voice/` | 实时语音前端、模型接口、会话流水线和浏览器客户端 |
| `src/interax_sdk/` | Work 服务分发的浏览器 SDK |
| `src/omni_serving/` | 可选的本地 GPU ASR、TTS 和 VoxTurn 服务 |
| `src/voice_mem/` | 可选的持久语音记忆和 VoiceMem 适配代码 |
| `skills/` | 通用 Work 部署可用的框架级 Skill |
| `examples/` | 基于框架扩展点构建的独立应用 |
| `tests/` | 框架、模型协议和启动脚本测试 |
| `interax.example.toml` | 后台、语音和本地模型服务共用配置模板 |

## 开发入口

安装完整框架并查看启动器：

```bash
./scripts/install.sh
./scripts/start-interax.sh --help
./scripts/start-demo.sh --help
```

CPU 安装器会检查配置中的 ASR 健康端点。完整安装器在检测到 NVIDIA 工具时准备本地 GPU 服务。公开服务或修改端点前，请先阅读[运行与部署](runtime.zh-CN.md)。

## 设计边界

框架负责可复用协议和运行服务。应用通过显式扩展接口提供领域提示词、工具、中间件、路由和 Artifact 发布器。应用 Skill 属于应用自身，不会自动进入框架 Skill 列表。[框架架构](architecture.zh-CN.md)与[二次开发指南](extensions.zh-CN.md)详细说明这些边界。
