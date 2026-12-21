# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound native callback lifetimes without changing middleware outcomes."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

_logger = logging.getLogger(__name__)
_CANCELLATION_GRACE_SECONDS = 1.0


async def execute_callback(
    execute: Callable[[Callable[..., Awaitable[Any]]], Awaitable[Any]],
    callback: Callable[..., Awaitable[Any]],
) -> Any:
    """Finish callback cleanup before releasing operation-local Python values."""
    loop = asyncio.get_running_loop()
    caller = asyncio.current_task()
    active: dict[asyncio.Future[None], asyncio.Task[Any] | None] = {}
    closing = False
    propagating: BaseException | None = None

    async def wrapped(*args, **kwargs):
        if closing:
            raise asyncio.CancelledError
        completed = loop.create_future()
        active[completed] = asyncio.current_task()
        try:
            return await callback(*args, **kwargs)
        finally:
            del active[completed]
            completed.set_result(None)

    try:
        return await execute(wrapped)
    except BaseException as exc:
        propagating = exc
        raise
    finally:
        closing = True
        deadline = loop.time() + _CANCELLATION_GRACE_SECONDS
        interrupted = None
        # Relay initiates callback cancellation. Issuing another cancel here
        # races its cancellation and can interrupt the callback's finally block.
        while active:
            remaining = deadline - loop.time()
            if remaining <= 0:
                for task in set(active.values()):
                    if task is not None and task is not caller and not task.done():
                        task.cancel()
                _logger.warning(
                    "Relay callback cleanup exceeded %s seconds for %s (tasks %s)",
                    _CANCELLATION_GRACE_SECONDS,
                    getattr(callback, "__qualname__", type(callback).__name__),
                    [task.get_name() for task in active.values() if task is not None],
                )
                break
            try:
                await asyncio.wait(tuple(active), timeout=remaining)
            except asyncio.CancelledError as exc:
                # Repeated cancellation does not extend the shared deadline.
                interrupted = interrupted or exc
        if interrupted is not None and not isinstance(propagating, asyncio.CancelledError):
            raise interrupted
