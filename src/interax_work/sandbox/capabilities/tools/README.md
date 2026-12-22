# Sandbox tool adapters

English | [中文](README.zh-CN.md)

- `apply_patch_tool.py` sends model patches to the filesystem capability.
- `shell_tool.py` adapts shell execution and output.
- `view_image.py` returns images from the sandbox.
- `_input_errors.py` handles invalid tool inputs.
- `__init__.py` exports tools.

Tools are installed with their owning capability, which provides paths and host permissions.
