# 二次开发指南

[English](extensions.md) | 中文

本文说明如何接入前端模型、增加 A2A Artifact、扩展后台 Skill 与工具，以及构建完整应用。适用于需要修改 TOML 配置以外行为的开发者。增加框架扩展前，先确认该能力能否被多个应用复用。领域逻辑应放在 `examples/`。

## 接入前端模型

语音模型在 `src/interax_voice/services.py` 中通过带 `provider` 判别字段的配置选择。每个供应方配置负责校验和构建 Pipecat 服务，流水线与会话生命周期仍由框架管理。

1. 查找供应方协议及 `src/interax_voice/services.py` 中最接近的实现。
2. 添加类型化配置模型，设置 `extra="forbid"`，只保留模型必需字段。
3. 实现服务工厂，确保凭据留在服务端并正常传播供应方错误。
4. 将新变体加入 ASR、TTS 或 LLM 联合类型，并更新默认值及分派逻辑。
5. 为配置、健康检查、请求负载、流式行为和错误处理添加模拟协议测试。
6. 在供应方参考文档和共享 TOML 示例中说明字段及环境变量名称。

供应方特有逻辑应留在适配器中。除非协议确有要求，不要把供应方判断塞入通用流水线处理器。

## 增加 A2A Artifact

适配器通过 `a2a_adapters.__main__.main` 和 `AdapterRuntime` 的 `artifact_publishers` 参数接收应用发布器。发布器需实现 `src/a2a_adapters/extensions.py` 中的 `ArtifactPublisher` 协议。

```python
from collections.abc import Sequence

from a2a.types import Artifact
from a2a_adapters.__main__ import main
from interax_work.status_view import StatusSnapshot


class ReportPublisher:
    uri = "urn:interax:reports:v1"
    description = "Publishes application reports"
    media_type = "application/json"

    def initialize(self, snapshot: StatusSnapshot) -> object:
        return frozenset(path for item in snapshot.plan_items for path in item.files)

    def project(
        self,
        snapshot: StatusSnapshot,
        baseline: object,
        *,
        session_id: str,
        requests: Sequence[str],
        complete: bool,
        published: frozenset[str],
    ) -> Sequence[Artifact]:
        return ()


if __name__ == "__main__":
    main(artifact_publishers=(ReportPublisher(),))
```

将空投影替换为确定性 Artifact，并确保同一对象跨 revision 使用稳定 ID。在应用后台入口注册发布器。只有服务确实实现了某 URI 才能在 Agent Card 中公布。测试初始状态、增量、最终状态、重复发布和序列化。

## 增加后台 Skill 和工具

需要向模型提供指令、参考资料和工作流程时使用 Skill。通用 Skill 放在 `skills/<skill-name>/`，仅应用可用的 Skill 放在 `examples/<application>/skills/`。目录内应有 `SKILL.md`，写清用途和触发条件。Skill 指令只能依赖运行时实际提供的工具。

需要类型化输入、受控副作用或稳定机器接口时使用 Python 工具。把工具注册给负责该操作的 Agent 或应用。边界处校验输入，将文件访问限制在目标工作区，并在失败时返回明确错误。不要将普通推理包装成工具。

每个 Skill 和工具都应有测试，证明其只在目标部署中加载，并验证未授权或格式错误的调用不能产生副作用。应用私有 Skill 不应进入根目录框架目录。

## 构建前端应用

`VoiceApplication` 是会话组装接口。工厂返回应用配置及会话回调，后者可注册处理器、工具、后台投影、恢复逻辑和清理操作。

```python
from collections.abc import Mapping

from interax_voice.application import SessionExtension, VoiceApplication, VoiceSession


def create_application(query: Mapping[str, str]) -> VoiceApplication:
    def create_session(session: VoiceSession) -> SessionExtension:
        async def close() -> None:
            return None

        return SessionExtension(close=close)

    return VoiceApplication(create_session=create_session, prompt="Application instructions")
```

调用 `interax_voice.server.create_app` 时，随配置和路由传入 `application=create_application`。Voice 会在每次建立连接时将 WebSocket 查询参数传给工厂。配置应有明确类型，每个连接的状态应在 `create_session` 内创建。不要把可变会话对象放入进程级全局变量。需要跨连接保存状态时，通过对话 Recorder 写入带版本的命名空间，并实现 `recover`。

## 构建独立示例应用

在 `examples/<name>/` 下创建可独立安装的包，包括 `src/<package>/`、私有 `skills/`、`scripts/`、测试和中英文 README。应用应依赖根框架，不复制框架内部实现。领域提示词、路由、浏览器资源、模型协议和 Artifact 发布器均归应用管理。

只允许使用一个 Skill 的应用后台，应向 A2A 适配器传入明确的应用名称和 Skill 根目录。增加部署测试检查 Agent Card，并拒绝其他 Skill 提示。`examples/live-lecture/` 展示了应用边界和打包后 Skill 定位方式。

只公开必要的启动脚本。示例安装器应调用根安装器、安装应用包、按需构建浏览器，并复用根目录 `interax.toml`。测试重复安装行为，确保不覆盖用户配置。

## 验证改动

先运行聚焦测试，再运行所属子系统测试。新增模型服务时，用不依赖真实凭据的测试覆盖网络协议。新增应用时，测试包安装、隔离 Skill 列表、启动就绪、浏览器资源、退出清理以及至少一条端到端用户路径。更新受影响文档的中英文版本，并运行链接与风格检查。
