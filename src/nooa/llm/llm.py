# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``LLM`` class: the one way NOOA code calls a model.

``LLM`` wraps one adapter and does everything that must behave the same for
every provider: the history rule, the request checks, retries with backoff and
Retry-After, admission through an optional shared ``Limiter``, and turning
any other exception into a ``ModelError`` subclass. Adapters only translate.
"""

from __future__ import annotations

import asyncio
import logging
import random
import time
from collections.abc import Awaitable, Callable
from typing import NoReturn
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nooa.llm._history import apply_history_rule
from nooa.llm.adapter import Adapter
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import (
    BadRequest,
    CallTimeout,
    ModelError,
    RateLimited,
    Transient,
)
from nooa.llm.limiter import Limiter
from nooa.llm.types import LLMRequest, LLMResponse, LLMUsage, Text, ToolCall
from nooa.media import Audio, Image, Video

__all__ = ["LLM", "RetrySettings"]

logger = logging.getLogger(__name__)

_RETRYABLE = (RateLimited, Transient, CallTimeout)


class RetrySettings(BaseModel):
    """How the ``LLM`` class retries ``RateLimited``, ``Transient`` and ``CallTimeout``.

    Other failures are never retried. Rate limits are counted apart from the
    other two: a call may retry ``Transient`` and ``CallTimeout`` failures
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


class _Call:
    """The retry counters of one call."""

    def __init__(self) -> None:
        self.rate_limit_retries = 0
        self.other_retries = 0


def public_endpoint(endpoint: str | None) -> str | None:
    """``endpoint`` without credentials, query or fragment: ``scheme://host[:port]/path``.

    An address can carry a secret (``https://user:key@host``, ``?api-key=...``);
    what is left names the server and route, which is all a replay scope or a
    limiter key needs. ``None`` and ``""`` stay as they are.
    """
    if not endpoint:
        return endpoint
    parts = urlsplit(endpoint)
    host = parts.netloc.rpartition("@")[2]
    return urlunsplit((parts.scheme, host, parts.path, "", ""))


class LLM:
    """A model to call: ``model``, ``capabilities``, ``acall`` and ``call``.

    ``model`` is the provider model id of the loaded entry (such as
    ``"gpt-5-2025-08"``), for logs and traces.

    ``max_output_tokens`` is the reply ceiling the adapter sends, as the
    adapter reports it (``None``: none is sent, the server's default). The
    runtime reads it to reserve room for the reply when it budgets the
    context; it doesn't change requests.

    ``endpoint`` names the address the adapter calls (the loader passes the
    entry's endpoint address; ``None``: the adapter's default address). With
    the adapter's class and ``model`` it makes the ``replay_scope`` the ``LLM``
    sets on every output it returns, also on the partial response of
    ``OutputLimit`` and ``Refused``. The history rule keeps the provider
    data (``native``, reasoning, produced media) of earlier outputs only
    when their scope is this one, so two ``LLM`` objects read each other's
    provider data only when they use the same adapter class, endpoint and
    model; adapters never set the scope. The scope holds the endpoint
    without credentials, query or fragment (``public_endpoint``), so no
    secret in the address reaches the stored history or traces.

    ``sleep`` and ``sleep_sync`` wait between retries; tests replace them.

    The ``LLM`` checks each reply's usage against the ``LLMUsage`` counting
    rule; when the known counts break it, it keeps them as reported and logs
    one warning per ``LLM`` naming the rule, the model and the numbers.

    ``limiter`` (with ``limiter_key``, which names the endpoint) admits
    each attempt of ``acall``: the ``LLM`` holds a slot around each send and
    releases it before waiting to retry; after a rate limit it calls
    ``limiter.cool_down(limiter_key, seconds)`` with the provider's
    ``retry_after``, or else the wait before its own retry, so every ``LLM``
    sharing the limiter pauses that endpoint. Blocking ``call`` bypasses the
    limiter. Without a limiter, calls are admitted at once.

    With ``tool_use="must_not"`` the ``LLM`` removes the ``ToolCall`` parts
    from the reply's output (some models call a tool all the same) and, with
    an ``output_type``, parses the text that is left. A reply that had only
    tool calls raises ``BadRequest``, not retried.

    Exceptions become ``ModelError`` by one rule, wherever they come from
    (preparing the request, the adapter, or checking its response, where a
    response that is not an ``LLMResponse`` raises ``BadRequest``):

    - a ``ModelError`` is raised as it is;
    - a ``TimeoutError`` becomes ``CallTimeout``, any other ``OSError`` (such
      as ``ConnectionError``) ``Transient``; both are retried;
    - any other exception is a bug (the adapter didn't map an error, or
      failed to read a reply it may have been charged for): it becomes
      ``BadRequest``, is logged with its traceback and is not retried.

    The original exception is kept as ``__cause__``. Cancellation and other
    ``BaseException`` that are not ``Exception`` are never wrapped.
    """

    def __init__(
        self,
        adapter: Adapter,
        *,
        model: str,
        endpoint: str | None = None,
        reasoning_level: str | None = None,
        retry: RetrySettings | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        sleep_sync: Callable[[float], object] = time.sleep,
        limiter: Limiter | None = None,
        limiter_key: str | None = None,
    ) -> None:
        if limiter is not None and not limiter_key:
            raise ValueError("a limiter needs a limiter_key naming the endpoint")
        self._adapter = adapter
        self._model = model
        kind = type(adapter)
        address = public_endpoint(endpoint) or "default"
        self._replay_scope = f"{kind.__module__}.{kind.__qualname__}|{address}|{model}"
        self._reasoning_level = reasoning_level
        self._limiter = limiter
        self._limiter_key = limiter_key or ""
        self._retry = retry or RetrySettings()
        self._sleep = sleep
        self._sleep_sync = sleep_sync
        self._usage_warned = False

    @property
    def model(self) -> str:
        """The provider model id of the loaded entry, such as ``"gpt-5-2025-08"``."""
        return self._model

    @property
    def max_output_tokens(self) -> int | None:
        """The reply ceiling the adapter sends; ``None`` if it sends none.

        The runtime uses it to reserve room for the reply when budgeting
        context. It doesn't change requests: the adapter already sends it.
        """
        return self._adapter.max_output_tokens

    @property
    def reasoning_level(self) -> str | None:
        """The reasoning level this ``LLM`` was loaded with; ``None`` if the
        entry sets none.

        For traces. It doesn't change requests: the adapter already sends it.
        """
        return self._reasoning_level

    @property
    def capabilities(self) -> Capabilities:
        """What this model can take; read it, never work it out."""
        return self._adapter.capabilities

    async def acall(self, request: LLMRequest) -> LLMResponse:
        """Send ``request`` and return the response; raises ``ModelError``.

        Each attempt holds a slot of the limiter, if there is one.
        """
        call = _Call()
        try:
            sent = self._prepare(request)
            while True:
                try:
                    if self._limiter is None:
                        response = await self._adapter.asend(sent)
                    else:
                        async with self._limiter.slot(self._limiter_key):
                            response = await self._adapter.asend(sent)
                except Exception as exc:
                    await self._sleep(self._retry_or_raise(exc, sent, call, limited=True))
                    continue
                return self._tagged(_held_to(sent, _checked(response)))
        except Exception as exc:
            _raise_as_failure(exc)

    def call(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``acall``, through the adapter's ``send``.

        It bypasses the limiter: it neither waits for a slot nor reports
        rate limits to it.
        """
        call = _Call()
        try:
            sent = self._prepare(request)
            while True:
                try:
                    response = self._adapter.send(sent)
                except Exception as exc:
                    self._sleep_sync(self._retry_or_raise(exc, sent, call, limited=False))
                    continue
                return self._tagged(_held_to(sent, _checked(response)))
        except Exception as exc:
            _raise_as_failure(exc)

    # ---- shared by acall and call ----

    def _prepare(self, request: LLMRequest) -> LLMRequest:
        """Check the request, then apply the history rule to a copy of it."""
        capabilities = self.capabilities
        if request.tools and not capabilities.tools:
            names = ", ".join(tool.name for tool in request.tools)
            raise BadRequest(
                f"this model can't use tools, but the request passes tools ({names}); "
                "check llm.capabilities.tools before passing tools",
            )
        return apply_history_rule(request, capabilities, self._replay_scope)

    def _tagged(self, response: LLMResponse) -> LLMResponse:
        """``response`` with this ``LLM``'s ``replay_scope`` on its output.

        Also checks its usage against the ``LLMUsage`` counting rule (see
        ``_check_usage``).
        """
        self._check_usage(response.usage)
        if response.output.replay_scope == self._replay_scope:
            return response
        output = response.output.model_copy(update={"replay_scope": self._replay_scope})
        return response.model_copy(update={"output": output})

    def _check_usage(self, usage: LLMUsage | None) -> None:
        """Log one warning per ``LLM`` when ``usage`` breaks the ``LLMUsage`` counting rule.

        The counts are kept as reported: the warning points at an adapter or
        provider that counts differently, so totals over responses may be off.
        """
        if self._usage_warned or usage is None:
            return
        problem = _usage_problem(usage)
        if problem is None:
            return
        self._usage_warned = True
        logger.warning(
            "model %s reported usage that breaks the LLMUsage counting rule: %s; "
            "the counts are kept as reported (warned once per LLM)",
            self._model,
            problem,
        )

    def _retry_or_raise(
        self, exc: Exception, request: LLMRequest, call: _Call, *, limited: bool
    ) -> float:
        """The wait before retrying after ``exc``; raises the failure when it is not retried.

        With ``limited``, a rate limit also pauses the endpoint in the limiter.
        A partial response loses its tool calls when ``request`` says the model
        must not call one, and keeps its failure type even with no part left.
        """
        failure = _as_failure(exc)
        partial = getattr(failure, "partial", None)
        if isinstance(partial, LLMResponse):  # OutputLimit and Refused
            if request.tool_use == "must_not":
                partial = _without_tool_calls(partial)
            failure.partial = self._tagged(partial)  # type: ignore[attr-defined]
        delay = self._delay(failure, call)
        if limited and self._limiter is not None and isinstance(failure, RateLimited):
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
        return delay

    def _delay(self, failure: ModelError, call: _Call) -> float | None:
        """Seconds to wait before the next attempt, or ``None`` to give up.

        Counts the retry in ``call`` when it returns a wait.
        """
        settings = self._retry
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


def _usage_problem(usage: LLMUsage) -> str | None:
    """Which ``LLMUsage`` counting rule ``usage`` breaks, with its numbers; ``None`` if none.

    Only known counts are compared: with one cache count unknown, the known
    one alone must not exceed ``input_tokens``.
    """
    cached, written, total = (
        usage.cached_input_tokens,
        usage.cache_write_input_tokens,
        usage.input_tokens,
    )
    if total is not None and (cached is not None or written is not None):
        if (cached or 0) + (written or 0) > total:
            return (
                "cached_input_tokens + cache_write_input_tokens <= input_tokens "
                f"does not hold ({cached} + {written} > {total})"
            )
    reasoning, output = usage.reasoning_tokens, usage.output_tokens
    if reasoning is not None and output is not None and reasoning > output:
        return f"reasoning_tokens <= output_tokens does not hold ({reasoning} > {output})"
    return None


def _checked(response: object) -> LLMResponse:
    """``response`` if the adapter returned an ``LLMResponse``; else ``BadRequest``."""
    if not isinstance(response, LLMResponse):
        raise BadRequest(
            f"the model adapter returned {type(response).__name__}, not an LLMResponse",
        )
    return response


_MEDIA = (Image, Audio, Video)
"""The media an output can hold: an answer, like text."""


def _without_tool_calls(response: LLMResponse) -> LLMResponse:
    """``response`` with the ``ToolCall`` parts removed from its output."""
    parts = response.output.parts
    kept = tuple(part for part in parts if not isinstance(part, ToolCall))
    if len(kept) == len(parts):
        return response
    return response.model_copy(
        update={"output": response.output.model_copy(update={"parts": kept})}
    )


def _held_to(request: LLMRequest, response: LLMResponse) -> LLMResponse:
    """``response`` without tool calls when ``request`` says the model must not call one.

    Some models call a tool even though the request said they must not, so
    their ``ToolCall`` parts are removed from the output. A reply left with
    no answer (no text and no media, only reasoning or nothing) is a
    ``BadRequest``, not retried.
    """
    if request.tool_use != "must_not":
        return response
    parts = response.output.parts
    kept = tuple(part for part in parts if not isinstance(part, ToolCall))
    if len(kept) == len(parts):
        return response
    texts = [part.text for part in kept if isinstance(part, Text)]
    if not texts and not any(isinstance(part, _MEDIA) for part in kept):
        names = ", ".join(part.name for part in parts if isinstance(part, ToolCall))
        raise BadRequest(
            "the request said the model must not call a tool (tool_use='must_not'), "
            f"but the model answered only with tool calls ({names}) and no text or media",
        )
    logger.info("removed tool calls from a reply to a request with tool_use='must_not'")
    update: dict[str, object] = {"output": response.output.model_copy(update={"parts": kept})}
    if request.output_type is not None and response.parsed is None:
        # the adapter does not parse a turn that calls tools; without them it is the answer
        try:
            update["parsed"] = request.output_type.model_validate_json("".join(texts))
        except ValidationError as exc:
            raise BadRequest("the answer does not fit the output type") from exc
    return response.model_copy(update=update)


def _raise_as_failure(exc: Exception) -> NoReturn:
    """Raise ``exc`` as a ``ModelError`` (see ``_as_failure``)."""
    failure = _as_failure(exc)
    if failure is exc:
        raise failure
    raise failure from exc


def _as_failure(exc: Exception) -> ModelError:
    """``exc`` itself if it is a ``ModelError``, else the failure that stands for it.

    See the ``LLM`` class for the rule; the original exception is kept as
    ``__cause__``. Call it while ``exc`` is being
    handled, so an unexpected exception is logged with its traceback.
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
