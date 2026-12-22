"""Session-local ordered subscriptions, independent of transport and consumers."""

import asyncio
import copy
from collections.abc import Awaitable, Callable
from typing import Generic, TypeVar

from loguru import logger

T = TypeVar("T")


class Subscription(Generic[T]):
    """One consumer queue. Failed deliveries retry in order until explicitly closed.

    Callbacks should be idempotent: a callback can fail after making partial progress.
    Queues retain all pending events for this session; there is no durable event log.
    """

    def __init__(
        self, callback: Callable[[T], Awaitable[None]], detach: Callable[["Subscription[T]"], None]
    ):
        self._callback = callback
        self._detach = detach
        self._queue: asyncio.Queue[T] = asyncio.Queue()
        self._worker: asyncio.Task | None = None
        self._closed = False

    def put(self, event: T) -> None:
        if self._closed:
            return
        self._queue.put_nowait(copy.deepcopy(event))
        if self._worker is None:
            self._worker = asyncio.create_task(self._run())

    async def _run(self) -> None:
        while not self._closed:
            event = await self._queue.get()
            try:
                while not self._closed:
                    try:
                        await self._callback(copy.deepcopy(event))
                        break
                    except Exception as error:
                        logger.warning("Event consumer failed ({}); retrying", type(error).__name__)
                        await asyncio.sleep(0.25)
            finally:
                self._queue.task_done()

    async def flush(self) -> None:
        """Wait for this consumer only; publishers never wait for consumer work."""
        await self._queue.join()

    async def close(self) -> None:
        self._closed = True
        self._detach(self)
        worker, self._worker = self._worker, None
        if worker is not None and worker is not asyncio.current_task():
            worker.cancel()
            await asyncio.gather(worker, return_exceptions=True)
        while not self._queue.empty():
            self._queue.get_nowait()
            self._queue.task_done()


class EventSource(Generic[T]):
    """Ordered event publication with independent queues for each subscriber."""

    def __init__(self):
        self._subscriptions: set[Subscription[T]] = set()
        self._closed = False

    def subscribe(self, callback: Callable[[T], Awaitable[None]]) -> Subscription[T]:
        if self._closed:
            raise RuntimeError("Event source is closed")
        subscription = Subscription(callback, self._subscriptions.discard)
        self._subscriptions.add(subscription)
        return subscription

    def publish(self, event: T) -> None:
        if not self._closed:
            for subscription in self._subscriptions:
                subscription.put(event)

    async def close(self) -> None:
        self._closed = True
        for subscription in list(self._subscriptions):
            await subscription.close()
        self._subscriptions.clear()
