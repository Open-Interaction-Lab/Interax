# Animation video runtime

English | [中文](README.zh-CN.md)

The Animation Skill ships Remotion templates and render configuration here.

- `package.json` and `package-lock.json` define Node dependencies.
- `src/` contains the composition and scene components.
- `render.json` defines dimensions, frame rate, and default and maximum duration.

## Install

Video export requires Node.js, npm, and Chromium. From the repository root, run the following commands.

```bash
cd skills/animation/remotion
npm ci
npx remotion browser ensure
```

The Work Remotion tool reads this directory and writes video to the task's declared output path. Keep composition parameters consistent with `render.json`, and update the lockfile after dependency changes. Verify HTML animation and video export separately.
