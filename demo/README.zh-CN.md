# Interax 工作台

[English](README.md) | 中文

通用部署和实时讲课共用这套工作台。它创建 Work Session、提交委托、呈现计划与画板，并支持预览 Item 版本。Skill 生成讲稿步骤时，页面会显示讲课控件。

## 启动

在两个终端分别启动框架服务和工作台：

```bash
./scripts/start-interax.sh
./scripts/start-demo.sh
```

访问 `http://127.0.0.1:8080`。通用部署开放框架级 Skills。实时讲课启动器使用同一页面，并将 Skill 限定为 `live-lecture`。

浏览器通过同源代理访问 Work API，凭据保留在服务端。
