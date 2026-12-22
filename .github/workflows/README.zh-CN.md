# GitHub Actions

[English](README.md) | 中文

`ci.yml` 在 Python 3.10–3.14 上运行 CPU 安全的 Python 测试、浏览器 SDK 测试、Lint、格式和核心类型检查。语音任务使用 Python 3.12 与 Node.js 22.18，按锁文件安装语音环境，再测试框架及 Live Lecture 的浏览器和语音子系统。

语音任务设置 `HF_HUB_OFFLINE=1`，需要本地尚未缓存权重的测试会跳过。真实模型服务测试在配置了服务凭据的环境中运行。

修改依赖、协议或浏览器资源时，同步更新工作流和对应安装或测试命令。另见 [Pull Request 指南](../../docs/pull-requests.zh-CN.md)。
