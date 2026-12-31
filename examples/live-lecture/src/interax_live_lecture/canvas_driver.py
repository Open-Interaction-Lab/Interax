from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
from asyncio.subprocess import Process, SubprocessStreamProtocol
from contextlib import suppress

from playwright._impl._connection import Connection
from playwright._impl._driver import compute_driver_executable, get_driver_env
from playwright._impl._object_factory import create_remote_object
from playwright._impl._transport import PipeTransport, _get_stderr_fileno
from playwright.async_api import Playwright

logger = logging.getLogger(__name__)

DRIVER_SHUTDOWN_SECONDS = 0.5
DRIVER_KILL_SECONDS = 0.75
PROCESS_SNAPSHOT_SECONDS = 0.25


def kill_driver_tree(pid: int) -> set[int]:
    """Signal the driver's own group and the separate groups started by Chromium."""
    if sys.platform == "win32":
        subprocess.run(
            ("taskkill", "/pid", str(pid), "/t", "/f"),
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=PROCESS_SNAPSHOT_SECONDS,
            check=False,
        )
        return set()

    with suppress(ProcessLookupError):
        os.kill(pid, signal.SIGSTOP)
    groups = {pid}
    try:
        snapshot = subprocess.check_output(
            ("ps", "-A", "-o", "pid=,ppid=,pgid="),
            text=True,
            timeout=PROCESS_SNAPSHOT_SECONDS,
        )
        children: dict[int, list[tuple[int, int]]] = {}
        for row in snapshot.splitlines():
            child, parent, group = map(int, row.split())
            children.setdefault(parent, []).append((child, group))
        descendants = list(children.get(pid, ()))
        for child, group in descendants:
            descendants.extend(children.get(child, ()))
            groups.add(group)
    finally:
        for group in groups:
            with suppress(ProcessLookupError):
                os.killpg(group, signal.SIGKILL)
    return groups


class DriverPipe(PipeTransport):
    """Own the subprocess from pipe setup, before subprocess_exec returns it."""

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        super().__init__(loop)
        self.process: Process | None = None
        self.is_ready = False
        self.is_closing = False

    async def connect(self) -> None:
        loop = asyncio.get_running_loop()
        self._stopped_future = loop.create_future()
        pipe = self

        class DriverProtocol(SubprocessStreamProtocol):
            def connection_made(self, transport: asyncio.BaseTransport) -> None:
                super().connection_made(transport)
                pipe.process = Process(transport, self, loop)
                if pipe.is_closing:
                    transport.close()

        startupinfo = None
        if sys.platform == "win32":
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            startupinfo.wShowWindow = subprocess.SW_HIDE

        executable, entrypoint = compute_driver_executable()
        try:
            await loop.subprocess_exec(
                lambda: DriverProtocol(32768, loop),
                executable,
                entrypoint,
                "run-driver",
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=_get_stderr_fileno(),
                env=get_driver_env(),
                startupinfo=startupinfo,
                start_new_session=sys.platform != "win32",
            )
        except (OSError, RuntimeError, ValueError) as error:
            self.on_error_future.set_exception(error)
            raise
        assert self.process is not None
        self._proc = self.process
        self._output = self._proc.stdin
        self.is_ready = True

    async def reap(self, *, force: bool = False) -> None:
        self.is_closing = True
        process = self.process
        if process is None or process.returncode is not None:
            return
        if not force:
            with suppress(ProcessLookupError):
                process.terminate()
            try:
                await asyncio.wait_for(process.wait(), timeout=DRIVER_SHUTDOWN_SECONDS)
                return
            except asyncio.TimeoutError:
                pass
        try:
            groups = await asyncio.to_thread(kill_driver_tree, process.pid)
        finally:
            with suppress(ProcessLookupError):
                process.kill()
            await asyncio.wait_for(process.wait(), timeout=DRIVER_KILL_SECONDS)

        # A descendant may still be exiting after the driver has been reaped.
        async def wait_for_groups() -> None:
            while groups:
                for group in tuple(groups):
                    try:
                        os.killpg(group, 0)
                    except ProcessLookupError:
                        groups.remove(group)
                    except PermissionError:
                        # macOS can report EPERM while the last member exits.
                        # Keep polling within the existing shutdown deadline.
                        continue
                if groups:
                    await asyncio.sleep(0.01)

        await asyncio.wait_for(wait_for_groups(), timeout=DRIVER_KILL_SECONDS)


class CanvasPlaywright:
    """Run Playwright's pipe connection with a bounded driver shutdown."""

    def __init__(self) -> None:
        loop = asyncio.get_running_loop()
        self.pipe = DriverPipe(loop)
        self.connection = Connection(None, create_remote_object, self.pipe, loop)
        self.connection_task: asyncio.Task[None] | None = None

    async def start(self) -> Playwright:
        self.connection_task = asyncio.create_task(self.connection.run())
        ready, _ = await asyncio.wait(
            {self.connection_task, self.connection.playwright_future, self.pipe.on_error_future},
            return_when=asyncio.FIRST_COMPLETED,
        )
        if self.pipe.on_error_future in ready:
            self.pipe.on_error_future.result()
        if self.connection_task in ready:
            self.connection_task.result()
            raise RuntimeError("Playwright disconnected during startup")
        return Playwright(self.connection.playwright_future.result())

    async def stop(self, *, force: bool = False) -> None:
        task = self.connection_task
        stopping = None
        try:
            if not force and self.pipe.is_ready and task is not None and not task.done():
                stopping = asyncio.create_task(self.connection.stop_async())
                done, _ = await asyncio.wait({stopping}, timeout=DRIVER_SHUTDOWN_SECONDS)
                if done:
                    stopping.result()
                else:
                    force = True
                    logger.debug("Playwright driver did not exit after closing its input pipe")
        finally:
            try:
                await self.pipe.reap(force=force or not self.pipe.is_ready)
            finally:
                if self.connection._closed_error is None:
                    self.connection.cleanup()
                if stopping is not None and not stopping.done():
                    stopping.cancel()
                if task is not None and not task.done():
                    task.cancel()
                await asyncio.gather(
                    *(pending for pending in (stopping, task) if pending is not None),
                    return_exceptions=True,
                )
                for future in (self.connection.playwright_future, self.pipe.on_error_future):
                    if not future.done():
                        future.cancel()
                    elif not future.cancelled():
                        future.exception()
