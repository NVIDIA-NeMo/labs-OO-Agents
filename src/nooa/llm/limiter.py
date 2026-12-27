# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission limits shared by every ``LLM`` that calls the same endpoint.

A ``Limiter`` is handed to ``LLM`` with a key that names the endpoint. The
``LLM`` holds a slot of that key around each attempt (never during the wait
between retries) and, after a rate limit, calls ``cool_down`` so every
``LLM`` sharing the limiter pauses that endpoint, not just the one that hit
the limit.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from typing import Protocol, runtime_checkable

__all__ = ["ConcurrencyLimiter", "Limiter"]


@runtime_checkable
class Limiter(Protocol):
    """Admission control per endpoint ``key``, shared by the ``LLM``s that hold it.

    ``slot(key)`` waits for a free slot for this endpoint and holds it for
    the ``async with`` block. ``cool_down(key, seconds)`` pauses the endpoint
    for at least ``seconds``: slots handed out after it wait until the pause
    is over. Only async calls go through a limiter; ``LLM.call`` (blocking)
    bypasses it.
    """

    def slot(self, key: str) -> AbstractAsyncContextManager[None]: ...

    def cool_down(self, key: str, seconds: float) -> None: ...


class ConcurrencyLimiter:
    """An in-process ``Limiter``: at most ``max_concurrent`` calls per key at once.

    Each key gets its own semaphore and cooldown deadline. A cooldown only
    ever extends the pause: a shorter one does not end an earlier, longer
    one. Use one instance within one event loop. ``clock`` and ``sleep`` are
    for tests.
    """

    def __init__(
        self,
        max_concurrent: int,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
    ) -> None:
        if max_concurrent < 1:
            raise ValueError("max_concurrent must be at least 1")
        self.max_concurrent = max_concurrent
        self._clock = clock
        self._sleep = sleep
        self._semaphores: dict[str, asyncio.Semaphore] = {}
        self._resume_at: dict[str, float] = {}

    def cool_down(self, key: str, seconds: float) -> None:
        """Pause ``key`` for at least ``seconds`` from now."""
        if seconds <= 0:
            return
        resume_at = self._clock() + seconds
        if resume_at > self._resume_at.get(key, float("-inf")):
            self._resume_at[key] = resume_at

    def slot(self, key: str) -> AbstractAsyncContextManager[None]:
        """Wait out a cooldown of ``key`` and for a free slot, then hold it."""
        return self._slot(key)

    @asynccontextmanager
    async def _slot(self, key: str) -> AsyncIterator[None]:
        await self._wait_cooldown(key)
        semaphore = self._semaphores.get(key)
        if semaphore is None:
            semaphore = self._semaphores[key] = asyncio.Semaphore(self.max_concurrent)
        async with semaphore:
            # A cooldown may have started while this call waited for the slot.
            await self._wait_cooldown(key)
            yield

    async def _wait_cooldown(self, key: str) -> None:
        while (left := self._resume_at.get(key, 0.0) - self._clock()) > 0:
            await self._sleep(left)
