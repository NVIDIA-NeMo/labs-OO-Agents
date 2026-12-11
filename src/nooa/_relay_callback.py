# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Keep a native Relay call and its Python callbacks' lifetimes aligned."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable
from typing import Any

_CANCELLATION_GRACE_SECONDS = 1.0
_logger = logging.getLogger(__name__)


async def execute_callback(
    execute: Callable[[Callable[..., Awaitable[Any]]], Awaitable[Any]],
    callback: Callable[..., Awaitable[Any]],
) -> Any:
    """Preserve callback outcomes and bound cleanup across retries and fan-out.

    Relay can cancel its native future before its Python callbacks finish
    unwinding. Allow all active callbacks one shared cleanup grace period.
    Callback exception text stays private; the original failure reaches Python.
    """
    loop = asyncio.get_running_loop()
    active: dict[asyncio.Future[None], asyncio.Task[Any] | None] = {}
    cancelled = False
    failures: dict[BaseException, BaseException] = {}
    failure: BaseException | None = None
    succeeded = False
    caller = asyncio.current_task()
    cancellations_before = caller.cancelling() if caller is not None else 0

    async def wrapped(*args: Any, **kwargs: Any) -> Any:
        nonlocal failure, succeeded
        if cancelled:
            raise asyncio.CancelledError
        completed: asyncio.Future[None] = loop.create_future()
        active[completed] = asyncio.current_task()
        try:
            result = await callback(*args, **kwargs)
        except asyncio.CancelledError as exc:
            failure = exc
            sanitized = asyncio.CancelledError()
            failures[sanitized] = exc
            raise sanitized from None
        except BaseException as exc:
            failure = exc
            sanitized = RuntimeError("NOOA callback failed")
            failures[sanitized] = exc
            raise sanitized from None
        else:
            succeeded = True
            return result
        finally:
            del active[completed]
            completed.set_result(None)

    def cancel_active() -> None:
        for task in set(active.values()):
            if (
                task is not None
                and task is not caller
                and not task.done()
                and not task.cancelling()
            ):
                task.cancel()

    async def drain_active() -> asyncio.CancelledError | None:
        nonlocal cancelled
        cancelled = True
        interrupted = None
        deadline = loop.time() + _CANCELLATION_GRACE_SECONDS
        cancel_active()
        while active:
            remaining = deadline - loop.time()
            if remaining <= 0:
                for task in set(active.values()):
                    if task is not None and task is not caller and not task.done():
                        task.cancel()
                _logger.warning(
                    "NeMo Relay callback tasks %s exceeded cancellation cleanup grace (%s s); "
                    "callback cancellation requested, but user work may still be running",
                    [id(task) for task in active.values()],
                    _CANCELLATION_GRACE_SECONDS,
                )
                break
            try:
                # Wait directly on invocation futures, without detached waiter tasks.
                await asyncio.wait(tuple(active), timeout=remaining)
            except asyncio.CancelledError as interruption:
                # Repeated cancellation cannot extend the shared deadline.
                if interrupted is None:
                    interrupted = interruption
        return interrupted

    try:
        result = await execute(wrapped)
    except asyncio.CancelledError as exc:
        caller_cancelled = caller is not None and caller.cancelling() > cancellations_before
        interrupted = await drain_active()
        if interrupted is not None and not caller_cancelled:
            raise interrupted from None
        if (
            (caller is None or caller.cancelling() == cancellations_before)
            and type(exc) is asyncio.CancelledError
            and exc in failures
        ):
            raise failures[exc] from None
        raise
    except BaseException as exc:
        interrupted = await drain_active()
        if interrupted is not None:
            raise interrupted from None
        # Relay preserves the sanitized exception instance across its boundary.
        # Restore only that branch's failure, leaving unrelated hook errors intact.
        if type(exc) is RuntimeError and exc in failures:
            raise failures[exc] from None
        raise
    interrupted = await drain_active()
    if interrupted is not None:
        raise interrupted from None
    if not succeeded and failure is not None:
        # Preserve a failure converted by a hook if no callback actually succeeded.
        raise failure from None
    return result
