# Interax Work HTTP 服务

[English](README.md) | 中文

本目录实现 Interax Work 原生 HTTP API 与 Session 编排，浏览器 SDK 位于 `src/interax_sdk/`。

- `service.py`：Session、顺序命令队列、原子边界让行、恢复、只读资源与 quick 调用。
- `catalog.py`：从已有工作区状态发现历史身份、Skill 与时间，校验根路径和重复身份。
- `http.py`：命令路由、STATUS、登记文件、鉴权、CORS、SDK 分发与 NDJSON。
- `quick.py`：单轮 Agent 的临时文件工作区与关闭清理。
- `__main__.py`：`python -m interax_work.harness` 部署入口；`__init__.py`：服务端导出。

`service.py` 为每个 Session 和 Quick 调用分别管理 tools/MCP 连接，进入与退出发生在同一异步任务中。`catalog.py` 直接从磁盘提供历史目录和 STATUS/文件读取；打开、委托和恢复命令按需加载 Agent。

Session 生命周期与扩展方式见[二次开发指南](../../../docs/extensions.zh-CN.md)，请求处理和恢复流程见[运行数据流](../../../docs/data-flow.zh-CN.md)。
