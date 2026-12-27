# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Retries, admission and exception mapping shared by ``LLM`` and ``DecisionModel``.

Both clients send one adapter call per attempt and must behave the same:
the same ``RetrySettings`` semantics (Retry-After, rate limits counted
apart), the same limiter use around each attempt and the same rule that
turns any other exception into a ``ModelError`` subclass. See the ``LLM``
class for the rules.
"""

from __future__ import annotations

import logging
import random
from collections.abc import Awaitable, Callable
from typing import TYPE_CHECKING, NoReturn

from nooa.llm.errors import BadRequest, CallTimeout, ModelError, RateLimited, Transient
from nooa.llm.limiter import Limiter

if TYPE_CHECKING:
    from nooa.llm.llm import RetrySettings

__all__ = ["as_failure", "raise_as_failure", "send_with_retries", "send_with_retries_sync"]

logger = logging.getLogger("nooa.llm.llm")

_RETRYABLE = (RateLimited, Transient, CallTimeout)


class _Call:
    """The retry counters of one call."""

    def __init__(self) -> None:
        self.rate_limit_retries = 0
        self.other_retries = 0


async def send_with_retries[T](
    send: Callable[[], Awaitable[T]],
    *,
    retry: RetrySettings,
    sleep: Callable[[float], Awaitable[object]],
    limiter: Limiter | None,
    limiter_key: str,
) -> T:
    """Await ``send()`` until it succeeds or fails for good; raises ``ModelError``.

    Each attempt holds a slot of ``limiter`` (if any) under ``limiter_key``;
    the wait between attempts does not. After a rate limit the endpoint is
    paused in the limiter.
    """
    call = _Call()
    while True:
        try:
            if limiter is None:
                return await send()
            async with limiter.slot(limiter_key):
                return await send()
        except Exception as exc:
            delay = _retry_or_raise(exc, call, retry, limiter=limiter, limiter_key=limiter_key)
            await sleep(delay)


def send_with_retries_sync[T](
    send: Callable[[], T],
    *,
    retry: RetrySettings,
    sleep_sync: Callable[[float], object],
) -> T:
    """Blocking twin of ``send_with_retries``; it bypasses any limiter."""
    call = _Call()
    while True:
        try:
            return send()
        except Exception as exc:
            sleep_sync(_retry_or_raise(exc, call, retry, limiter=None, limiter_key=""))


def _retry_or_raise(
    exc: Exception,
    call: _Call,
    settings: RetrySettings,
    *,
    limiter: Limiter | None,
    limiter_key: str,
) -> float:
    """The wait before retrying after ``exc``; raises the failure when it is not retried.

    With a ``limiter``, a rate limit also pauses the endpoint in it.
    """
    failure = as_failure(exc)
    delay = _delay(failure, call, settings)
    if limiter is not None and isinstance(failure, RateLimited):
        if failure.retry_after is not None:
            pause = failure.retry_after
        elif delay is not None:
            pause = delay
        else:
            pause = settings.rate_limit_base_delay
        limiter.cool_down(limiter_key, pause)
    if delay is None:
        if failure is exc:
            raise failure
        raise failure from exc
    return delay


def _delay(failure: ModelError, call: _Call, settings: RetrySettings) -> float | None:
    """Seconds to wait before the next attempt, or ``None`` to give up.

    Counts the retry in ``call`` when it returns a wait.
    """
    if not isinstance(failure, _RETRYABLE):
        return None
    if isinstance(failure, RateLimited):
        retry = call.rate_limit_retries + 1
        cap = settings.max_retries + settings.rate_limit_extra_retries
        base, factor = settings.rate_limit_base_delay, settings.rate_limit_exponential_base
    else:
        retry = call.other_retries + 1
        cap = settings.max_retries
        base, factor = settings.base_delay, settings.exponential_base
    if retry > cap:
        return None
    if failure.retry_after is not None:
        if failure.retry_after > settings.max_delay:
            return None
        delay = failure.retry_after
    else:
        delay = min(base * factor ** (retry - 1), settings.max_delay)
        spread = delay * settings.jitter * (2 * random.random() - 1)
        delay = max(0.0, min(delay + spread, settings.max_delay))
    if isinstance(failure, RateLimited):
        call.rate_limit_retries = retry
    else:
        call.other_retries = retry
    return delay


def raise_as_failure(exc: Exception) -> NoReturn:
    """Raise ``exc`` as a ``ModelError`` (see ``as_failure``)."""
    failure = as_failure(exc)
    if failure is exc:
        raise failure
    raise failure from exc


def as_failure(exc: Exception) -> ModelError:
    """``exc`` itself if it is a ``ModelError``, else the failure that stands for it.

    See the ``LLM`` class for the rule; the original exception is kept as
    ``__cause__``. Call it while ``exc`` is being handled, so an unexpected
    exception is logged with its traceback.
    """
    if isinstance(exc, ModelError):
        return exc
    if isinstance(exc, TimeoutError):
        failure = CallTimeout(f"timed out: {type(exc).__name__}: {exc}")
    elif isinstance(exc, OSError):
        failure = Transient(f"connection failed: {type(exc).__name__}: {exc}")
    else:
        logger.exception("unexpected exception during a model call; it is not retried")
        failure = BadRequest(
            f"unexpected {type(exc).__name__} during the model call (not retried): {exc}",
        )
    failure.__cause__ = exc
    return failure
