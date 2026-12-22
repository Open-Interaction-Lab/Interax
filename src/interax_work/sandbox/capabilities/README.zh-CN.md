# Sandbox 宿主能力

[English](README.md) | 中文

能力对象将宿主授权的操作加入 SandboxAgent。

- `capability.py`、`capabilities.py`：单项能力接口与能力集合。
- `filesystem.py`、`shell.py`：文件系统与命令执行能力。
- `skills.py`：Skill 材料及相关能力。
- `memory.py`、`compaction.py`：记忆与上下文压缩。
- [tools/](tools/README.zh-CN.md)：对模型暴露的具体工具适配。
- `__init__.py`：能力包入口。

宿主按业务范围配置能力；工具输入和执行权限在具体实现中校验。
