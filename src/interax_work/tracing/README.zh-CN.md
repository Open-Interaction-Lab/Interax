# 运行追踪

[English](README.md) | 中文

保留上游 trace / span、处理器和导出实现；Interax Work 的规划与执行默认关闭追踪。

- `traces.py`、`spans.py`、`span_data.py`：追踪对象、跨度与记录结构。
- `create.py`、`scope.py`、`context.py`：创建记录与当前异步上下文。
- `provider.py`、`setup.py`、`config.py`：追踪提供器、初始化和配置。
- `processor_interface.py`、`processors.py`：处理器接口、批处理与导出。
- `model_tracing.py`：模型调用的追踪策略。
- `logger.py`、`util.py`、`__init__.py`：日志、辅助函数与公开入口。

接入自有导出器时，应确定业务数据、采样、保留期限和访问范围。仓库的隐私与部署边界见[运行指南](../../../docs/runtime.zh-CN.md)。
