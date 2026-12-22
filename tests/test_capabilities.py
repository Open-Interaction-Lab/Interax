from __future__ import annotations

from pathlib import Path
from typing import cast

from interax_work import Agent, Runner
from interax_work.capabilities import browser_function_tools, workspace_shell_tool
from interax_work.testing import ScriptedModel, assistant_message, function_call
from interax_work.tool import Tool


class _OriginRestrictedComputer:
    def __init__(self) -> None:
        self.urls: list[str] = []

    async def goto(self, url: str) -> str:
        self.urls.append(url)
        if "example.com" in url:
            raise PermissionError(f"Browser origin is not declared: {url}")
        return url


async def test_browser_permission_error_is_returned_to_the_model_for_correction() -> None:
    computer = _OriginRestrictedComputer()
    model = ScriptedModel(
        [
            [function_call("browser_goto", {"url": "https://example.com/"}, call_id="denied")],
            [function_call("browser_goto", {"url": "http://127.0.0.1:8765/"}, call_id="allowed")],
            [assistant_message("Loaded the declared page.")],
        ]
    )
    agent = Agent(
        name="browser-recovery",
        model=model,
        tools=cast(list[Tool], browser_function_tools(computer)),
    )

    result = await Runner.run(agent, "Inspect the declared page.")

    assert result.final_output == "Loaded the declared page."
    assert computer.urls == ["https://example.com/", "http://127.0.0.1:8765/"]
    assert "PermissionError" in str(model.calls[1].input)
    assert "Browser origin is not declared" in str(model.calls[1].input)
    model.assert_complete()


async def test_shell_permission_error_is_returned_to_the_model(tmp_path: Path) -> None:
    model = ScriptedModel(
        [
            [function_call("run_shell", {"command": "python -c 1"}, call_id="denied")],
            [function_call("run_shell", {"command": "ls"}, call_id="allowed")],
            [assistant_message("Listed the workspace.")],
        ]
    )
    agent = Agent(
        name="shell-recovery",
        model=model,
        tools=[workspace_shell_tool(workspace_root=tmp_path, allowed_commands=("ls",))],
    )

    result = await Runner.run(agent, "Run an allowlisted command.")

    assert result.final_output == "Listed the workspace."
    assert "PermissionError" in str(model.calls[1].input)
    assert "Shell command is not allowlisted" in str(model.calls[1].input)
    model.assert_complete()
