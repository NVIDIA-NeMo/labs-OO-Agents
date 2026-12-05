# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``LLM`` class: the one way NOOA code calls a model.

``LLM`` wraps one adapter and does everything that must behave the same for
every provider: the history rule, the request checks, retries with backoff and
Retry-After, admission through an optional shared ``Limiter``, one
observation per call (usage, timing, outcome), and turning any other
exception into an ``LLMFailure`` subclass. Adapters only translate.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import NoReturn

from pydantic import BaseModel, ConfigDict, Field

from nooa.llm._history import apply_history_rule
from nooa.llm.adapter import Adapter
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import (
    LLMBadRequest,
    LLMFailure,
    LLMRateLimited,
    LLMTimeout,
    LLMTransient,
)
from nooa.llm.limiter import Limiter
from nooa.llm.types import LLMRequest, LLMResponse

__all__ = ["LLM", "CallRecord", "RetrySettings"]

logger = logging.getLogger(__name__)

_RETRYABLE = (LLMRateLimited, LLMTransient, LLMTimeout)


class RetrySettings(BaseModel):
    """How the ``LLM`` class retries ``LLMRateLimited``, ``LLMTransient`` and ``LLMTimeout``.

    Other failures are never retried. Rate limits are counted apart from the
    other two: a call may retry ``transient`` and ``timeout`` failures
    ``max_retries`` times in total, and rate limits
    ``max_retries + rate_limit_extra_retries`` times, whatever order they
    come in. The wait before retry ``n`` (1-based, counted within its own
    group) is ``base_delay * exponential_base ** (n - 1)``, or
    ``rate_limit_base_delay * rate_limit_exponential_base ** (n - 1)`` for
    rate limits, capped at ``max_delay`` and spread by up to ``jitter`` of
    itself either way. When the failure says ``retry_after``, the wait is
    exactly that; a ``retry_after`` above ``max_delay`` is not waited for and
    the failure is raised.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_retries: int = Field(default=3, ge=0)
    base_delay: float = Field(default=1.0, ge=0)
    max_delay: float = Field(default=60.0, ge=0)
    exponential_base: float = Field(default=2.0, ge=1)
    jitter: float = Field(default=0.3, ge=0, le=1)
    rate_limit_extra_retries: int = Field(default=3, ge=0)
    rate_limit_base_delay: float = Field(default=3.0, ge=0)
    rate_limit_exponential_base: float = Field(default=3.0, ge=1)


@dataclass(frozen=True)
class CallRecord:
    """What one ``acall`` or ``call`` did, given to the ``observe`` hook.

    ``model`` is the provider model id of the ``LLM`` that made the call
    (also on failed calls). ``request`` is what the adapter was sent (after the history rule), or
    the request as given when preparing it failed;
    ``response`` is set on success (its ``usage`` is the call's usage),
    ``failure`` on failure. ``attempts`` counts adapter sends (0 when
    preparing the request failed); ``retried`` holds the failures that were
    retried, oldest first; ``duration_s`` is the wall time of the whole call,
    waits included.
    """

    model: str
    request: LLMRequest
    response: LLMResponse | None
    failure: LLMFailure | None
    attempts: int
    duration_s: float
    retried: tuple[LLMFailure, ...] = ()


class _Call:
    """The running state of one call."""

    def __init__(self, request: LLMRequest) -> None:
        self.start = time.monotonic()
        self.sent = request
        self.attempts = 0
        self.retried: list[LLMFailure] = []
        self.rate_limit_retries = 0
        self.other_retries = 0


class LLM:
    """A model to call: ``model``, ``capabilities``, ``acall`` and ``call``.

    ``model`` is the provider model id of the loaded entry (such as
    ``"gpt-5-2025-08"``), for logs and traces.

    ``max_output_tokens`` is the reply ceiling this ``LLM`` was loaded with
    (``None``: unknown, the adapter's default). The runtime reads it to
    reserve room for the reply when it budgets the context; it doesn't change
    requests (the adapter already sends the ceiling).

    ``observe`` is called once after every call that ended in a response or
    an ``LLMFailure`` (not after cancellation) with a ``CallRecord``. It runs
    inline, before the call returns, so it must be quick (hand slow work such
    as uploads to a queue); an exception in it is logged and ignored.
    ``sleep`` and ``sleep_sync`` wait between retries; tests replace them.

    ``limiter`` (with ``limiter_key``, which names the endpoint) admits
    each attempt of ``acall``: the ``LLM`` holds a slot around each send and
    releases it before waiting to retry; after a rate limit it calls
    ``limiter.cool_down(limiter_key, seconds)`` with the provider's
    ``retry_after``, or else the wait before its own retry, so every ``LLM``
    sharing the limiter pauses that endpoint. Blocking ``call`` bypasses the
    limiter. Without a limiter, calls are admitted at once.

    Exceptions become ``LLMFailure`` by one rule, wherever they come from
    (preparing the request, the adapter, or checking its response):

    - an ``LLMFailure`` is raised as it is;
    - a ``TimeoutError`` becomes ``LLMTimeout``, any other ``OSError`` (such
      as ``ConnectionError``) ``LLMTransient``; both are retried;
    - any other exception is a bug (the adapter didn't map an error, or
      failed to read a reply it may have been charged for): it becomes
      ``LLMBadRequest``, is logged with its traceback and is not retried.

    The original exception is kept as ``__cause__``. Cancellation and other
    ``BaseException`` that are not ``Exception`` are never wrapped.
    """

    def __init__(
        self,
        adapter: Adapter,
        *,
        model: str,
        max_output_tokens: int | None = None,
        retry: RetrySettings | None = None,
        observe: Callable[[CallRecord], None] | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        sleep_sync: Callable[[float], object] = time.sleep,
        limiter: Limiter | None = None,
        limiter_key: str | None = None,
    ) -> None:
        if limiter is not None and not limiter_key:
            raise ValueError("a limiter needs a limiter_key naming the endpoint")
        if max_output_tokens is not None and max_output_tokens <= 0:
            raise ValueError(f"max_output_tokens must be positive, got {max_output_tokens}")
        self._adapter = adapter
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._limiter = limiter
        self._limiter_key = limiter_key or ""
        self._retry = retry or RetrySettings()
        self._observe = observe
        self._sleep = sleep
        self._sleep_sync = sleep_sync

    @property
    def model(self) -> str:
        """The provider model id of the loaded entry, such as ``"gpt-5-2025-08"``."""
        return self._model

    @property
    def max_output_tokens(self) -> int | None:
        """The reply ceiling this ``LLM`` was loaded with; ``None`` if unknown.

        The runtime uses it to reserve room for the reply when budgeting
        context. It doesn't change requests: the adapter already sends it.
        """
        return self._max_output_tokens

    @property
    def capabilities(self) -> Capabilities:
        """What this model can take; read it, never work it out."""
        return self._adapter.capabilities

    async def acall(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` and return the response; raises ``LLMFailure``.

        The response's output always carries the adapter's ``replay_scope``.
        Each attempt holds a slot of the limiter, if there is one.
        """
        call = _Call(request)
        try:
            call.sent = self._prepare(request)
            while True:
                call.attempts += 1
                try:
                    if self._limiter is None:
                        response = await self._adapter.send(call.sent)
                    else:
                        async with self._limiter.slot(self._limiter_key):
                            response = await self._adapter.send(call.sent)
                except Exception as exc:
                    await self._sleep(self._retry_or_raise(exc, call, limited=True))
                    continue
                response = self._checked(response)
                self._record(call, response, None)
                return response
        except Exception as exc:
            self._fail(exc, call)

    def call(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``acall``, through the adapter's ``send_sync``.

        It bypasses the limiter: it neither waits for a slot nor reports
        rate limits to it.
        """
        call = _Call(request)
        try:
            call.sent = self._prepare(request)
            while True:
                call.attempts += 1
                try:
                    response = self._adapter.send_sync(call.sent)
                except Exception as exc:
                    self._sleep_sync(self._retry_or_raise(exc, call, limited=False))
                    continue
                response = self._checked(response)
                self._record(call, response, None)
                return response
        except Exception as exc:
            self._fail(exc, call)

    # ---- shared by acall and call ----

    def _prepare(self, request: LLMRequest) -> LLMRequest:
        """Check the request, then apply the history rule to a copy of it."""
        capabilities = self.capabilities
        if request.tools and not capabilities.tools:
            names = ", ".join(tool.name for tool in request.tools)
            raise LLMBadRequest(
                f"this model can't use tools, but the request passes tools ({names}); "
                "check llm.capabilities.tools before passing tools",
            )
        return apply_history_rule(request, capabilities, self._adapter.replay_scope)

    def _checked(self, response: object) -> LLMResponse:
        """``response`` with its output tagged with the adapter's ``replay_scope``.

        Adapters are expected to tag their outputs; this makes sure of it, so
        the history rule can always tell where an output's provider data came from.
        """
        if not isinstance(response, LLMResponse):
            raise LLMBadRequest(
                f"the model adapter returned {type(response).__name__}, not an LLMResponse",
            )
        scope = self._adapter.replay_scope
        if response.output.replay_scope == scope:
            return response
        output = response.output.model_copy(update={"replay_scope": scope})
        return response.model_copy(update={"output": output})

    def _retry_or_raise(self, exc: Exception, call: _Call, *, limited: bool) -> float:
        """The wait before retrying after ``exc``; raises the failure when it is not retried.

        With ``limited``, a rate limit also pauses the endpoint in the limiter.
        """
        failure = _as_failure(exc)
        delay = self._delay(failure, call)
        if limited and self._limiter is not None and isinstance(failure, LLMRateLimited):
            if failure.retry_after is not None:
                pause = failure.retry_after
            elif delay is not None:
                pause = delay
            else:
                pause = self._retry.rate_limit_base_delay
            self._limiter.cool_down(self._limiter_key, pause)
        if delay is None:
            if failure is exc:
                raise failure
            raise failure from exc
        call.retried.append(failure)
        return delay

    def _delay(self, failure: LLMFailure, call: _Call) -> float | None:
        """Seconds to wait before the next attempt, or ``None`` to give up.

        Counts the retry in ``call`` when it returns a wait.
        """
        settings = self._retry
        if not isinstance(failure, _RETRYABLE):
            return None
        if isinstance(failure, LLMRateLimited):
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
        if isinstance(failure, LLMRateLimited):
            call.rate_limit_retries = retry
        else:
            call.other_retries = retry
        return delay

    def _fail(self, exc: Exception, call: _Call) -> NoReturn:
        """Raise ``exc`` as an ``LLMFailure`` after reporting it to ``observe``."""
        failure = _as_failure(exc)
        self._record(call, None, failure)
        if failure is exc:
            raise failure
        raise failure from exc

    def _record(
        self, call: _Call, response: LLMResponse | None, failure: LLMFailure | None
    ) -> None:
        if self._observe is None:
            return
        record = CallRecord(
            model=self._model,
            request=call.sent,
            response=response,
            failure=failure,
            attempts=call.attempts,
            duration_s=time.monotonic() - call.start,
            retried=tuple(call.retried),
        )
        try:
            self._observe(record)
        except Exception:
            logger.exception("LLM observe hook failed; the call result is unchanged")


def _as_failure(exc: Exception) -> LLMFailure:
    """``exc`` itself if it is an ``LLMFailure``, else the failure that stands for it.

    See the ``LLM`` class for the rule; the original exception is kept as
    ``__cause__``. Call it while ``exc`` is being
    handled, so an unexpected exception is logged with its traceback.
    """
    if isinstance(exc, LLMFailure):
        return exc
    if isinstance(exc, TimeoutError):
        failure = LLMTimeout(f"timed out: {type(exc).__name__}: {exc}")
    elif isinstance(exc, OSError):
        failure = LLMTransient(f"connection failed: {type(exc).__name__}: {exc}")
    else:
        logger.exception("unexpected exception during a model call; it is not retried")
        failure = LLMBadRequest(
            f"unexpected {type(exc).__name__} during the model call (not retried): {exc}",
        )
    failure.__cause__ = exc
    return failure
