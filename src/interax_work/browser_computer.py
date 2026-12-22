"""Playwright-backed local Computer implementation for browser tasks."""

from __future__ import annotations

import asyncio
import json
from typing import Any
from urllib.parse import urlsplit

from .computer import AsyncComputer, Button, Environment


class BrowserComputer(AsyncComputer):
    """One isolated browser session exposed through the Computer Use contract.

    The model sees screenshots and coordinate actions.  Navigation is restricted to the
    configured origins so a workspace Agent cannot silently operate an unrelated tab.
    """

    def __init__(
        self,
        *,
        start_url: str = "about:blank",
        headless: bool = True,
        viewport: tuple[int, int] = (1280, 720),
        allowed_origins: tuple[str, ...] = (),
        browser_executable: str | None = None,
    ) -> None:
        self.start_url = start_url
        self.headless = headless
        self.viewport = viewport
        self.allowed_origins = frozenset(allowed_origins)
        self.browser_executable = browser_executable
        self._playwright: Any = None
        self._browser: Any = None
        self._context: Any = None
        self._page: Any = None
        self._lock = asyncio.Lock()

    @property
    def environment(self) -> Environment | None:
        return "browser"

    @property
    def dimensions(self) -> tuple[int, int] | None:
        return self.viewport

    async def _ensure_page(self) -> Any:
        if self._page is not None:
            return self._page
        try:
            from playwright.async_api import async_playwright
        except ImportError as error:
            raise RuntimeError("Computer Use requires the playwright package") from error
        self._playwright = await async_playwright().start()
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
            executable_path=self.browser_executable,
        )
        self._context = await self._browser.new_context(
            viewport={"width": self.viewport[0], "height": self.viewport[1]}
        )
        self._page = await self._context.new_page()
        if self.start_url != "about:blank":
            self._assert_origin(self.start_url)
            await self._page.goto(self.start_url, wait_until="domcontentloaded")
        return self._page

    def allows_url(self, url: str) -> bool:
        """Return whether navigation to an HTTP(S) URL satisfies the origin policy."""
        origin = _origin(url)
        if urlsplit(origin).hostname in {"localhost", "127.0.0.1", "::1"}:
            return True
        return origin in self.allowed_origins

    def _assert_origin(self, url: str) -> None:
        origin = _origin(url)
        if not self.allows_url(url):
            raise PermissionError(f"Browser origin is not declared: {origin}")

    async def screenshot(self) -> str:
        import base64

        page = await self._ensure_page()
        return base64.b64encode(await page.screenshot(type="png")).decode("ascii")

    async def click(self, x: int, y: int, button: Button) -> None:
        page = await self._ensure_page()
        await page.mouse.click(x, y, button=button)

    async def double_click(self, x: int, y: int) -> None:
        page = await self._ensure_page()
        await page.mouse.dblclick(x, y)

    async def scroll(self, x: int, y: int, scroll_x: int, scroll_y: int) -> None:
        page = await self._ensure_page()
        await page.mouse.move(x, y)
        await page.mouse.wheel(scroll_x, scroll_y)

    async def type(self, text: str) -> None:
        page = await self._ensure_page()
        await page.keyboard.type(text)

    async def wait(self) -> None:
        page = await self._ensure_page()
        await page.wait_for_load_state("networkidle")

    async def move(self, x: int, y: int) -> None:
        page = await self._ensure_page()
        await page.mouse.move(x, y)

    async def keypress(self, keys: list[str]) -> None:
        page = await self._ensure_page()
        if len(keys) == 1:
            await page.keyboard.press(keys[0])
            return
        for key in keys[:-1]:
            await page.keyboard.down(key)
        await page.keyboard.press(keys[-1])
        for key in reversed(keys[:-1]):
            await page.keyboard.up(key)

    async def drag(self, path: list[tuple[int, int]]) -> None:
        page = await self._ensure_page()
        if not path:
            raise ValueError("Drag requires at least one waypoint")
        async with self._lock:
            await page.mouse.move(*path[0])
            await page.mouse.down()
            try:
                for point in path[1:]:
                    await page.mouse.move(*point)
            finally:
                await page.mouse.up()

    async def goto(self, url: str) -> str:
        """Navigate within a declared origin and return the resulting URL."""
        self._assert_origin(url)
        page = await self._ensure_page()
        await page.goto(url, wait_until="domcontentloaded")
        return page.url

    async def read_page(self, max_chars: int = 20_000) -> str:
        """Return the current URL, title and visible text for non-visual model inspection."""
        page = await self._ensure_page()
        text = await page.locator("body").inner_text()
        if len(text) > max_chars:
            text = text[:max_chars]
        return json.dumps(
            {"url": page.url, "title": await page.title(), "text": text},
            ensure_ascii=False,
        )

    async def close(self) -> None:
        if self._context is not None:
            await self._context.close()
        if self._browser is not None:
            await self._browser.close()
        if self._playwright is not None:
            await self._playwright.stop()
        self._playwright = self._browser = self._context = self._page = None


def _origin(url: str) -> str:
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise PermissionError("Browser navigation requires an HTTP or HTTPS URL")
    port = f":{parts.port}" if parts.port is not None else ""
    return f"{parts.scheme}://{parts.hostname}{port}"


__all__ = ["BrowserComputer"]
