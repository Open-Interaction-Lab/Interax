from __future__ import annotations

import base64
import sys
from pathlib import Path
from typing import Any, cast

import pytest
from starlette.applications import Starlette
from starlette.responses import HTMLResponse
from starlette.routing import Route

from interax_work.applications import AgentApplication
from interax_work.browser_computer import BrowserComputer
from interax_work.capabilities import CapabilityConfig, ComputerCapabilityConfig, MCPTransportConfig
from interax_work.config import load_config
from interax_work.harness.service import SessionService

from .live_support import live_server

ROOT = Path(__file__).resolve().parents[1]


def server_script(path: Path) -> str:
    path.write_text(
        """from mcp.server.mcpserver import MCPServer\n\n"""
        """server = MCPServer("interax-test")\n\n"""
        """@server.tool()\n"""
        """def echo(text: str) -> str:\n"""
        '''    """Return the supplied text with a marker."""\n'''
        """    return "echo:" + text\n\n"""
        """@server.tool()\n"""
        """def add(left: int, right: int) -> int:\n"""
        '''    """Add two integers."""\n'''
        """    return left + right\n\n"""
        """if __name__ == "__main__":\n"""
        """    server.run("stdio")\n""",
        encoding="utf-8",
    )
    return str(path)


async def test_real_stdio_mcp_discovers_and_calls_tool(tmp_path: Path) -> None:
    config = MCPTransportConfig(
        name="calculator",
        transport="stdio",
        command=sys.executable,
        args=(server_script(tmp_path / "server.py"),),
        cwd=str(tmp_path),
        allowed_tools=("echo",),
        timeout_seconds=20,
    )
    server: Any = config.build()
    async with server:
        tools = await server.list_tools()
        assert [tool.name for tool in tools] == ["echo"]
        result = await server.call_tool("echo", {"text": "Interax"})

    assert not result.is_error
    assert result.content[0].text == "echo:Interax"  # pyright: ignore[reportAttributeAccessIssue]


@pytest.mark.integration
async def test_real_browser_computer_navigates_clicks_types_and_captures_png() -> None:
    async def index(_: Any) -> HTMLResponse:
        return HTMLResponse(
            """<!doctype html><html><body style="margin:0;padding:24px">
<label>Name <input id="name"></label>
<button id="go" onclick="greet()">Greet</button>
<h1>Waiting</h1>
<script>
function greet() {
  const name = document.querySelector('#name').value;
  document.querySelector('h1').textContent = 'Hello ' + name;
}
</script>
</body></html>"""
        )

    app = Starlette(routes=[Route("/", index)])
    async with live_server(app) as address:
        computer = BrowserComputer(
            start_url=f"{address}/",
            headless=True,
            viewport=(800, 600),
            allowed_origins=(address,),
        )
        try:
            page = await cast(Any, computer)._ensure_page()
            name_box = await page.locator("#name").bounding_box()
            go_box = await page.locator("#go").bounding_box()
            assert name_box is not None and go_box is not None
            await computer.click(
                round(name_box["x"] + name_box["width"] / 2),
                round(name_box["y"] + name_box["height"] / 2),
                "left",
            )
            await computer.type("Interax")
            await computer.click(
                round(go_box["x"] + go_box["width"] / 2),
                round(go_box["y"] + go_box["height"] / 2),
                "left",
            )
            await computer.wait()
            assert await page.locator("h1").inner_text() == "Hello Interax"
            assert "Hello Interax" in await computer.read_page()
            image = base64.b64decode(await computer.screenshot())
            assert image.startswith(b"\x89PNG\r\n\x1a\n")
            assert len(image) > 100
            with pytest.raises(PermissionError):
                await computer.goto("https://example.com/")
        finally:
            await computer.close()


async def test_browser_computer_requires_declared_origin() -> None:
    computer = BrowserComputer(
        start_url="https://allowed.example/",
        headless=True,
        allowed_origins=("https://allowed.example",),
    )
    with pytest.raises(PermissionError, match="not declared"):
        await computer.goto("https://other.example/")


async def test_browser_computer_without_origins_allows_only_loopback() -> None:
    computer = BrowserComputer(start_url="about:blank", headless=True)
    assert computer.allows_url("http://127.0.0.1:8765/")
    assert computer.allows_url("http://localhost:8765/")
    assert not computer.allows_url("https://example.com/")
    await computer.close()


@pytest.mark.integration
async def test_deepseek_selects_mcp_and_browser_tools(tmp_path: Path) -> None:
    async def index(_: Any) -> HTMLResponse:
        return HTMLResponse(
            """<!doctype html><html><body>
<h1>Waiting</h1>
<script>addEventListener('DOMContentLoaded',()=>{
  document.querySelector('h1').textContent='Browser Ready';
});</script>
</body></html>"""
        )

    async with live_server(Starlette(routes=[Route("/", index)])) as address:
        application = AgentApplication(
            name="capability-agent",
            description="Exercise declared MCP and browser capabilities",
            capabilities=CapabilityConfig(
                mcp={
                    "calculator": MCPTransportConfig(
                        name="calculator",
                        transport="stdio",
                        command=sys.executable,
                        args=(server_script(tmp_path / "server.py"),),
                        cwd=str(tmp_path),
                        allowed_tools=("add",),
                        timeout_seconds=20,
                    )
                },
                computer=ComputerCapabilityConfig(
                    enabled=True,
                    start_url=f"{address}/",
                    allowed_origins=(address,),
                    headless=True,
                    viewport_width=800,
                    viewport_height=600,
                ),
            ),
            quick_instructions=(
                "Use the add MCP tool for arithmetic and browser tools to inspect the declared "
                "page. Use browser_read_page to read visible text. Report the exact results "
                "you observed."
            ),
        )
        service = SessionService(
            load_config(ROOT / "interax.toml"),
            skill_root=ROOT / "skills",
            workspace_parent=tmp_path,
            applications=(application,),
        )
        try:
            events = [
                event
                async for event in service.quick_session(
                    "Use the calculator MCP tool to add 17 and 25, then use the browser tools to "
                    "load the declared page and report the heading text. State both exact values.",
                    application="capability-agent",
                )
            ]
            output = events[-1]
            assert output["type"] == "completed", events
            assert "42" in output["output"], output
            assert "Browser Ready" in output["output"], output
        finally:
            await service.close()
