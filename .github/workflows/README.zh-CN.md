# GitHub Actions

[English](README.md) | 中文

`ci.yml` 在 Python 3.10–3.14 上运行 CPU 测试、SDK 测试、Lint、格式和核心类型检查。每个任务都安装 Playwright Chromium 以检查页面布局。语音任务使用 Python 3.12 和 Node.js 22.18，依次构建 Live Lecture 和框架前端，再运行浏览器和语音测试。

两组任务都按 `uv.lock` 安装依赖，使用 Ubuntu 22.04 和 Node.js 22.18。画板沙箱依赖 Linux 用户和网络命名空间。开发依赖固定了画板驱动使用的 Playwright 版本。升级时需同步更新锁文件，并验证 Chromium 启动、页面布局和进程回收。

语音测试使用三个并行进程。单个用例超过 150 秒会报错并输出线程栈，每个任务最长运行 45 分钟。

语音任务设置 `HF_HUB_OFFLINE=1`，需要本地尚未缓存权重的测试会跳过。真实模型服务测试在配置了服务凭据的环境中运行。

修改依赖、协议或浏览器资源时，同步更新工作流和对应安装或测试命令。另见 [Pull Request 指南](../../docs/pull-requests.zh-CN.md)。
