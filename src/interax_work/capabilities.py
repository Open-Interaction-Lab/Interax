"""Declared host capabilities for persistent Agents and request-local Quick calls."""

from __future__ import annotations

import asyncio
import os
import shlex
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .mcp import (
    MCPServer,
    MCPServerSse,
    MCPServerStdio,
    MCPServerStreamableHttp,
)
from .tool import ComputerTool, FunctionTool, function_tool


class MCPTransportConfig(BaseModel):
    """One declarative MCP stdio, SSE or Streamable HTTP connection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
    enabled: bool = True
    transport: Literal["stdio", "sse", "streamable_http"]
    command: str | None = None
    args: tuple[str, ...] = ()
    cwd: str | None = None
    env_from: dict[str, str] = Field(default_factory=dict)
    url: str | None = None
    headers_from: dict[str, str] = Field(default_factory=dict)
    allowed_tools: tuple[str, ...] = ()
    blocked_tools: tuple[str, ...] = ()
    require_approval: Literal["always", "never"] = "never"
    cache_tools: bool = True
    timeout_seconds: float = Field(default=30, gt=0)

    @field_validator("env_from", "headers_from")
    @classmethod
    def validate_environment_names(cls, value: dict[str, str]) -> dict[str, str]:
        import re

        if any(re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", item) is None for item in value.values()):
            raise ValueError("MCP credentials reference environment variable names")
        return value

    @model_validator(mode="after")
    def valid_transport_fields(self) -> MCPTransportConfig:
        if self.transport == "stdio":
            if not self.command:
                raise ValueError("stdio MCP transports require command")
            if self.url is not None or self.headers_from:
                raise ValueError("stdio MCP transports use command, args and environment")
        else:
            if not self.url:
                raise ValueError("HTTP MCP transports require url")
            if self.command is not None or self.args or self.cwd is not None or self.env_from:
                raise ValueError("HTTP MCP transports use url and headers")
        if set(self.allowed_tools) & set(self.blocked_tools):
            raise ValueError("MCP tools cannot be both allowed and blocked")
        return self

    def public_summary(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "enabled": self.enabled,
            "transport": self.transport,
            "allowed_tools": list(self.allowed_tools),
            "blocked_tools": list(self.blocked_tools),
            "require_approval": self.require_approval,
            "url": _redacted_url(self.url),
        }

    def build(self) -> MCPServer:
        environment = {
            name: _environment_value(variable) for name, variable in self.env_from.items()
        }
        headers = {
            name: _environment_value(variable) for name, variable in self.headers_from.items()
        }
        tool_filter = {
            key: list(value)
            for key, value in (
                ("allowed_tool_names", self.allowed_tools),
                ("blocked_tool_names", self.blocked_tools),
            )
            if value
        }
        options: dict[str, Any] = {
            "name": self.name,
            "cache_tools_list": self.cache_tools,
            "client_session_timeout_seconds": self.timeout_seconds,
            "tool_filter": tool_filter or None,
            "require_approval": self.require_approval,
            "failure_error_function": _capability_tool_error,
        }
        if self.transport == "stdio":
            if self.command is None:
                raise ValueError("stdio MCP transports require command")
            return MCPServerStdio(
                params={
                    "command": self.command,
                    "args": list(self.args),
                    **({"env": environment} if environment else {}),
                    **({"cwd": Path(self.cwd).resolve()} if self.cwd else {}),
                },
                **options,
            )
        if self.transport == "sse":
            if self.url is None:
                raise ValueError("HTTP MCP transports require url")
            return MCPServerSse(
                params={"url": self.url, "headers": headers},
                **options,
            )
        if self.url is None:
            raise ValueError("HTTP MCP transports require url")
        return MCPServerStreamableHttp(
            params={"url": self.url, "headers": headers},
            **options,
        )


class ShellCapabilityConfig(BaseModel):
    """Host command execution limited to an Agent-owned workspace."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    allowed_commands: tuple[str, ...] = ()
    timeout_seconds: float = Field(default=120, gt=0)
    max_output_chars: int = Field(default=20_000, ge=1)

    @field_validator("allowed_commands")
    @classmethod
    def validate_commands(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if any(not item.strip() or "/" in item or "\\" in item for item in value):
            raise ValueError("Shell allowlists contain executable names only")
        return value

    def public_summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "allowed_commands": list(self.allowed_commands),
            "timeout_seconds": self.timeout_seconds,
            "max_output_chars": self.max_output_chars,
        }


class ComputerCapabilityConfig(BaseModel):
    """Browser Computer Use through one isolated Playwright session."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    backend: Literal["browser"] = "browser"
    start_url: str = "about:blank"
    headless: bool = True
    viewport_width: int = Field(default=1280, gt=0)
    viewport_height: int = Field(default=720, gt=0)
    allowed_origins: tuple[str, ...] = ()

    @field_validator("allowed_origins")
    @classmethod
    def validate_origins(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        normalized: list[str] = []
        for entry in value:
            parts = urlsplit(entry)
            if (
                parts.scheme not in {"http", "https"}
                or not parts.hostname
                or parts.path not in {"", "/"}
                or parts.query
                or parts.fragment
                or parts.username is not None
                or parts.password is not None
            ):
                raise ValueError(
                    "Computer Use origins require HTTP(S) scheme, host and optional port"
                )
            origin = f"{parts.scheme}://{parts.hostname}"
            if parts.port is not None:
                origin += f":{parts.port}"
            normalized.append(origin)
        if len(normalized) != len(set(normalized)):
            raise ValueError("Computer Use origins require unique values")
        return tuple(normalized)

    def public_summary(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "backend": self.backend,
            "start_url": self.start_url,
            "viewport": {"width": self.viewport_width, "height": self.viewport_height},
            "allowed_origins": list(self.allowed_origins),
        }


class CapabilityConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    mcp: dict[str, MCPTransportConfig] = Field(default_factory=dict)
    shell: ShellCapabilityConfig = Field(default_factory=ShellCapabilityConfig)
    computer: ComputerCapabilityConfig = Field(default_factory=ComputerCapabilityConfig)

    @model_validator(mode="after")
    def names_match(self) -> CapabilityConfig:
        if any(identity != config.name for identity, config in self.mcp.items()):
            raise ValueError("MCP map keys must equal their configured names")
        return self

    def summaries(self) -> tuple[dict[str, Any], ...]:
        return (
            {
                "id": "mcp",
                "title": "MCP servers",
                "abstract": f"{len(self.mcp)} declared MCP connections",
                "value": {
                    "servers": [
                        config.public_summary() for config in self.mcp.values() if config.enabled
                    ]
                },
            },
            {
                "id": "shell",
                "title": "Shell execution",
                "abstract": (
                    f"Workspace shell {'enabled' if self.shell.enabled else 'disabled'} with "
                    f"{len(self.shell.allowed_commands)} allowlisted commands"
                ),
                "value": self.shell.public_summary(),
            },
            {
                "id": "computer",
                "title": "Computer Use",
                "abstract": (
                    f"Browser Computer Use {'enabled' if self.computer.enabled else 'disabled'}"
                ),
                "value": self.computer.public_summary(),
            },
        )

    def mcp_servers(self) -> list[MCPServer]:
        return [config.build() for config in self.mcp.values() if config.enabled]


@dataclass
class RuntimeCapabilities:
    tools: list[Any] = field(default_factory=list)
    mcp_servers: list[MCPServer] = field(default_factory=list)
    computer_tool: ComputerTool[Any] | None = None
    shell_tool: FunctionTool | None = None
    closers: list[Callable[[], Any]] = field(default_factory=list)

    async def close(self) -> None:
        for closer in reversed(self.closers):
            result = closer()
            if asyncio.iscoroutine(result):
                await result
        self.closers.clear()


def build_runtime_capabilities(
    config: CapabilityConfig,
    *,
    workspace_root: Path,
    chat_completions: bool = False,
) -> RuntimeCapabilities:
    """Build opt-in tools; credentials stay in the host environment."""
    built = RuntimeCapabilities(mcp_servers=config.mcp_servers())
    if config.shell.enabled:
        shell = workspace_shell_tool(
            workspace_root=workspace_root,
            allowed_commands=config.shell.allowed_commands,
            timeout_seconds=config.shell.timeout_seconds,
            max_output_chars=config.shell.max_output_chars,
        )
        built.tools.append(shell)
        built.shell_tool = shell
    if config.computer.enabled:
        from .browser_computer import BrowserComputer

        computer = BrowserComputer(
            start_url=config.computer.start_url,
            headless=config.computer.headless,
            viewport=(config.computer.viewport_width, config.computer.viewport_height),
            allowed_origins=config.computer.allowed_origins,
        )
        if chat_completions:
            built.tools.extend(browser_function_tools(computer))
        else:
            tool = ComputerTool(computer=computer)
            built.tools.append(tool)
            built.computer_tool = tool
        built.closers.append(computer.close)
    return built


def workspace_shell_tool(
    *,
    workspace_root: Path,
    allowed_commands: Sequence[str] = (),
    timeout_seconds: float = 120,
    max_output_chars: int = 20_000,
) -> FunctionTool:
    """Return an explicit shell tool that never escapes the Agent workspace."""
    root = workspace_root.resolve()
    allowlist = frozenset(allowed_commands)

    @function_tool(failure_error_function=_capability_tool_error)
    async def run_shell(command: str, timeout: float | None = None) -> str:
        """Run an allowlisted command inside the Agent workspace and return bounded output."""
        limit = min(timeout or timeout_seconds, timeout_seconds)
        try:
            parts = shlex.split(command)
        except ValueError as error:
            raise ValueError("Shell command requires valid quoting") from error
        if not parts:
            raise ValueError("Shell command requires an executable")
        if not allowlist or parts[0] not in allowlist:
            raise PermissionError(f"Shell command is not allowlisted: {parts[0]}")
        process = await asyncio.create_subprocess_exec(
            *parts,
            cwd=root,
            env=_shell_environment(),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=limit)
        except asyncio.TimeoutError:
            process.kill()
            await process.communicate()
            raise TimeoutError(f"Shell command exceeded {limit:g}s") from None
        output = (stdout + stderr).decode("utf-8", errors="replace")
        if len(output) > max_output_chars:
            output = output[-max_output_chars:]
        return f"exit_code={process.returncode}\n{output}"

    run_shell.name = "run_shell"
    return run_shell


def browser_function_tools(computer: Any) -> list[FunctionTool]:
    """Expose browser Computer Use as function tools for Chat Completions providers.

    DeepSeek and other OpenAI-compatible Chat Completions endpoints reject hosted
    ``computer_use_preview`` tools.  These tools carry the same screenshot/coordinate
    contract through ordinary function calls, so the Agent can operate the declared
    browser without changing its planning model.
    """

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_screenshot() -> str:
        """Capture the current browser viewport as a base64 PNG screenshot."""
        return await computer.screenshot()

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_click(x: int, y: int, button: str = "left") -> str:
        """Click a browser viewport coordinate with left, right or wheel button."""
        if button not in {"left", "right", "wheel", "back", "forward"}:
            raise ValueError("Browser click button is invalid")
        await computer.click(x, y, button)
        return f"Clicked {button} at ({x}, {y})"

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_double_click(x: int, y: int) -> str:
        """Double-click a browser viewport coordinate."""
        await computer.double_click(x, y)
        return f"Double-clicked at ({x}, {y})"

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_scroll(x: int, y: int, scroll_x: int = 0, scroll_y: int = 0) -> str:
        """Scroll at a browser viewport coordinate by horizontal and vertical deltas."""
        await computer.scroll(x, y, scroll_x, scroll_y)
        return f"Scrolled at ({x}, {y}) by ({scroll_x}, {scroll_y})"

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_type(text: str) -> str:
        """Type text into the currently focused browser element."""
        await computer.type(text)
        return f"Typed {len(text)} characters"

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_keypress(keys: list[str]) -> str:
        """Press a key chord such as ["ctrl", "c"] in the browser."""
        await computer.keypress(keys)
        return f"Pressed {'+'.join(keys)}"

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_wait() -> str:
        """Wait for the current browser page to finish loading."""
        await computer.wait()
        return "Browser page is ready"

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_goto(url: str) -> str:
        """Navigate the isolated browser to a URL allowed by its configured origins."""
        return await computer.goto(url)

    @function_tool(failure_error_function=_capability_tool_error)
    async def browser_read_page(max_chars: int = 20_000) -> str:
        """Read the current URL, title and visible text from the browser page."""
        return await computer.read_page(max_chars=max_chars)

    return [
        browser_screenshot,
        browser_click,
        browser_double_click,
        browser_scroll,
        browser_type,
        browser_keypress,
        browser_wait,
        browser_goto,
        browser_read_page,
    ]


def _capability_tool_error(_context: Any, error: Exception) -> str:
    """Return an actionable capability failure so the model can correct its next call."""
    return f"{type(error).__name__}: {error}"


def _environment_value(variable: str) -> str:
    value = os.environ.get(variable)
    if not value:
        raise RuntimeError(f"Missing environment variable: {variable}")
    return value


def _shell_environment() -> dict[str, str]:
    return {
        name: value
        for name, value in os.environ.items()
        if name in {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "TEMP", "TMP"}
    }


def _redacted_url(url: str | None) -> str | None:
    if not url:
        return None
    from urllib.parse import urlsplit, urlunsplit

    parts = urlsplit(url)
    return urlunsplit((parts.scheme, parts.netloc.split("@")[-1], parts.path, "", ""))


__all__ = [
    "CapabilityConfig",
    "ComputerCapabilityConfig",
    "MCPTransportConfig",
    "RuntimeCapabilities",
    "ShellCapabilityConfig",
    "build_runtime_capabilities",
    "browser_function_tools",
    "workspace_shell_tool",
]
