# Interax Workbench

English | [中文](README.zh-CN.md)

The generic and Live Lecture deployments use the same browser workbench. It creates Work sessions, submits delegations, renders plans and pages, and previews Item revisions. Lecture controls appear when the selected Skill produces narration steps.

## Start

Start the framework services and workbench in separate terminals:

```bash
./scripts/start-interax.sh
./scripts/start-demo.sh
```

Open `http://127.0.0.1:8080`. The generic deployment exposes the framework Skills. The Live Lecture launcher uses this same page with only the `live-lecture` Skill enabled.

The browser uses a same-origin proxy to reach the Work API. Credentials remain on the server.
