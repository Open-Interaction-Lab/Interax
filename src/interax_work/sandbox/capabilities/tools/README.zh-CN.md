# Sandbox 工具适配

[English](README.md) | 中文

- `apply_patch_tool.py`：将模型补丁请求交给 Sandbox 文件修改能力。
- `shell_tool.py`：命令执行与输出适配。
- `view_image.py`：读取并返回隔离环境中的图像。
- `_input_errors.py`：工具输入错误的统一处理。
- `__init__.py`：包入口。

这些工具随所属 Sandbox 能力装配，路径和宿主权限由后端能力层提供。
