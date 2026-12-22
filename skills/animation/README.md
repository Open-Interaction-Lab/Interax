# Animation Skill

English | [中文](README.zh-CN.md)

Create a session with `client.createSession({ application: "animation" })` to build browser animations, teaching scenes, or explicitly requested videos.

## Files

- `SKILL.md` defines animation, stage, and video instructions.
- `items.json` defines heading, stage, scene, caption, and video Items and their revision policies.
- `visual.json` defines canvas slots and scene transitions.
- `config.toml` binds the Skill to the agent.
- `tools.json` declares allowed Renderboard, Search / Fetch, Remotion, and workspace capabilities.
- `example.py` selects browser animation or video output from the request.
- `materials/page.html` supplies the page shell.
- `remotion/` supplies optional video templates and render settings.

## Requests and delivery

Ask for a bouncing ball affected by gravity, a visual explanation of a concept, or an MP4 export. Browser animation is the default. Each animation is a self-contained stage Item that runs on page load. A multi-concept lesson uses separate Pages and stable stage identities, with later stages submitted as revisions.

For an explicit video request, the workflow publishes a storyboard, calls `remotion_render`, and inserts its actual `asset_url` into a video Item. Browser playback and exported video require separate acceptance checks.

`tools.json` declares capabilities. The framework provides their implementations. Workers research current factual claims using search results and fetch sources when the returned content is incomplete.

## Example requests

```text
Make a bouncing ball affected by gravity and add a short explanation.
Teach two concepts with a diagram, formula, and brief explanation for each.
Render this lesson as an MP4.
```

Browser animation is the default. One animation request creates a self-contained `stage` Item that moves as soon as the page loads and does not depend on an external library. Multi-concept lessons use a separate Page and stable stage identity for each concept. Later stages revise the same Item.

For an explicit MP4 or video request, `example.py` selects the video path, publishes a visible storyboard, calls `remotion_render`, and places the returned `asset_url` in a `video` Item. Its revision abstract describes the actual playback or rendering result. Browser animation and exported video need separate acceptance checks.

For current factual claims, the worker searches first and uses returned text when complete. It fetches a source page when the search text is missing, truncated, or the user requested a particular source. A supplied reference or pure concept animation can be drawn directly.
