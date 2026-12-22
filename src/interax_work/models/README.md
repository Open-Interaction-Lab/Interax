# Model adapters

English | [中文](README.zh-CN.md)

Model providers, API requests, streaming conversion, and retries are implemented here.

- `interface.py` defines the model protocol.
- `openai_provider.py`, `multi_provider.py`, and `default_models.py` select providers and default models.
- `openai_responses.py`, `openai_chatcompletions.py`, and `chatcmpl_*.py` implement Responses and Chat Completions requests and conversions.
- Files prefixed with `_` contain internal client, state, tracing, retry, and compatibility support.
