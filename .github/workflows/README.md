# GitHub Actions

English | [中文](README.zh-CN.md)

`ci.yml` runs CPU-safe Python tests, SDK tests, lint, formatting and core type checks on Python 3.10–3.14. Each job installs Playwright Chromium for layout checks. The voice job uses Python 3.12 and Node.js 22.18. It builds Live Lecture first, builds the framework client, then runs the browser and voice tests with both clients available.

Both jobs install dependencies from `uv.lock` and use Ubuntu 22.04 and Node.js 22.18 for the canvas sandbox. The sandbox needs Linux user and network namespaces. The dev dependencies pin Playwright to the version used by the canvas driver. When updating it, update the lockfile and verify the Chromium launch, layout and cleanup tests together.

The voice tests run on three workers. A test that exceeds 150 seconds fails with a thread dump. Each job has a 45-minute limit.

The voice job sets `HF_HUB_OFFLINE=1`. Tests requiring uncached checkpoints skip. Live provider checks run in an environment with provider credentials.

When changing dependencies, protocol contracts, or browser assets, update the workflow and the relevant installer or test command. See the [pull request guide](../../docs/pull-requests.md).
