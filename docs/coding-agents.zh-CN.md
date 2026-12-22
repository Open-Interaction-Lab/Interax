# Coding Agent 指南

[English](coding-agents.md) | 中文

本文为首次进入仓库的 Coding Agent 提供快速入口，说明权威源码位置、扩展边界和必要验证。根目录 [`AGENTS.md`](../AGENTS.md) 与 [`CLAUDE.md`](../CLAUDE.md) 汇总 Coding Agent 开发规范。本文不替代[框架架构](architecture.zh-CN.md)和[二次开发指南](extensions.zh-CN.md)。

## 建立仓库上下文

1. 阅读根目录 `README.md`、`pyproject.toml` 和相关子系统 README。
2. 阅读统一配置 `interax.example.toml`，并检查 `.gitignore` 中生成文件及敏感文件规则。
3. 编辑前同时定位实现和测试。`tests/voice/` 覆盖框架前端；`examples/live-lecture/tests/` 覆盖其应用行为。
4. 修改前运行 `git status --short`，保留与任务无关的用户改动。

根目录 `AGENTS.md` 不是架构规格。若其内容与仓库历史冲突，以当前源码和 `docs/` 中的项目约定为准。

## 选择所属层

| 改动 | 权威源码 | 测试 |
|---|---|---|
| Agent 执行或工具 | `src/interax_work/` | 对应 `tests/` 模块 |
| A2A Task 或投影 | `src/a2a_adapters/` | `tests/test_a2a_adapter.py` 及相关适配器测试 |
| Voice 供应方或流水线 | `src/interax_voice/` | `tests/voice/` |
| 浏览器 SDK | `src/interax_sdk/` | SDK Node 测试和 Demo 测试 |
| 本地模型服务 | `src/omni_serving/` | `tests/omni_serving/`；GPU 测试需要 GPU 主机 |
| 语音记忆 | `src/voice_mem/` | `tests/voice_mem/` |
| 应用行为 | `examples/<name>/` | 对应示例应用测试 |
| 用户配置或启动流程 | `interax.example.toml`、`scripts/`、应用脚本 | 配置、Shell、启动器和运行测试 |

不要将应用概念加入通用流水线。不要为了修复某个应用就扩大框架 Skill 列表。优先使用架构中已有的显式回调和包边界。

## 保持运行契约

- 每个浏览器连接使用独立会话。共享状态必须显式管理并处理并发。
- API 密钥留在服务端。通过指定环境变量读取密钥，不记录密钥值。
- 共用 TOML 按顶层区块隔离。添加区块时同步更新解析器过滤规则和严格类型模型。
- A2A Artifact 应可确定性生成，支持 revision，并保持 ID 稳定。
- 供应方和工具错误应正常传播。不要把失败操作伪装为空成功。
- 本地 GPU 模型服务固定权重版本。VoiceMem 按仓库名下载 E5、SenseVoice 和 3D-Speaker，未指定 revision。`uv.lock` 仅锁定 Python 包版本。权重缓存到 `.checkpoints/`，下载时报告进度。
- 保持应用 Skill 隔离，检查实际 Agent Card，而不只检查 CLI 参数。
- 根目录 Skill 与 `examples/<application>/skills/` 分离。

## 运行聚焦检查

修改 Python 时，遵守 `AGENTS.md` 中的代码规范并运行 Ruff。如果本机已安装 `code-review-style-guide`，可一并参考。

优先使用仓库虚拟环境。常见聚焦检查如下：

```bash
.venv/bin/pytest -q tests/test_a2a_adapter.py
.venv/bin/ruff check src/a2a_adapters tests/test_a2a_adapter.py
.venv/bin/pyright
git ls-files -z '*.sh' | xargs -0 -n1 bash -n
```

可用 [Lychee](https://github.com/lycheeverse/lychee) 离线检查 Markdown 相对链接和锚点。

```bash
git ls-files -z '*.md' | xargs -0 lychee --offline --include-fragments
```

根据改动选择子系统测试。跨层改动运行完整 CPU 安全测试集。纯 CPU 机器不要运行 GPU 集成测试，报告中应注明跳过或硬件要求。浏览器改动应运行对应 Node 测试、类型检查和生产构建。

## 更新文档并交付

公共接口、配置键、启动路径或扩展流程变化时，同步更新英文与中文文档。检查相对链接和锚点。本机已安装中文文档检查器时，对修改的中文 Markdown 运行检查。未安装时，对照英文版人工校对。提交前检查 diff 中是否有密钥、生成文件、过期引用和无关改动。说明未运行的命令及原因。
