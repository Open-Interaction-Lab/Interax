# Runtime tracing

English | [中文](README.zh-CN.md)

Trace and span objects, processors, and exporters are implemented here. Interax Work disables tracing for planning and execution by default.

- `traces.py`, `spans.py`, and `span_data.py` define trace records.
- `create.py`, `scope.py`, and `context.py` manage record creation and asynchronous context.
- `provider.py`, `setup.py`, and `config.py` configure tracing.
- `processor_interface.py` and `processors.py` implement processing, batching, and export.
- `model_tracing.py` controls model-call tracing.
- `logger.py`, `util.py`, and `__init__.py` provide logging, shared operations, and exports.

See the root security policy when configuring custom exporters and data retention.
