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
import time
from collections.abc import Awaitable, Callable, Sequence
from urllib.parse import urlsplit, urlunsplit

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from nooa.llm._history import apply_history_rule
from nooa.llm._retry import raise_as_failure, send_with_retries, send_with_retries_sync
from nooa.llm.adapter import LLMAdapter
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import BadRequest, InvalidOutput, ModelError, OutputLimit, Refused
from nooa.llm.estimate import Part
from nooa.llm.limiter import Limiter
from nooa.llm.types import LLMRequest, LLMResponse, LLMUsage, Text, ToolCall, Turn
from nooa.llm.usage import UsageCounter, current_usage_counter
from nooa.media import Audio, Image, Video

__all__ = ["LLM", "RetrySettings"]

logger = logging.getLogger(__name__)


class RetrySettings(BaseModel):
    """How ``LLM`` and ``DecisionModel`` retry ``RateLimited``, ``Transient`` and ``CallTimeout``.

    Both use the same rules. ``LLM`` retries the adapter request of one
    ``acall``/``call`` (one chat turn); ``DecisionModel`` retries the adapter
    request of one ``adecide``/``decide`` (one decision request). The checks
    each class makes on the request before sending run once and are not
    retried. Other failures (``Refused``, ``BadRequest`` and the rest) are
    never retried. Rate limits are counted apart from the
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
    """A model to call: ``model``, ``capabilities``, ``acall``, ``call`` and ``estimate_tokens``.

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
    ``OutputLimit``, ``Refused`` and ``InvalidOutput``. The history rule keeps the provider
    data (``native``, reasoning, produced media) of earlier outputs only
    when their scope is this one, so two ``LLM`` objects read each other's
    provider data only when they use the same adapter class, endpoint and
    model; adapters never set the scope. The scope holds the endpoint
    without credentials, query or fragment (``public_endpoint``), so no
    secret in the address reaches the stored history or traces.

    ``sleep`` and ``sleep_sync`` wait between retries; tests replace them.

    ``estimate_tokens`` estimates the input tokens of a request, or of some
    turns and parts; the adapter estimates them (see ``LLMAdapterBase``),
    synchronously and locally, and calibrates its estimate from the usage
    of the requests it sends.

    The ``LLM`` checks each reply's usage against the ``LLMUsage`` counting
    rule; when the known counts break it, it keeps them as reported and logs
    one warning per ``LLM`` naming the rule, the model and the numbers.

    Each ``acall`` and ``call`` adds the usage of its reply to a
    ``UsageCounter``: the ``usage`` counter given here, else the current one
    (see ``counting_usage``), else none; only that one counter gets it. A reply that ends in ``OutputLimit``,
    ``Refused`` or ``InvalidOutput`` adds the usage of its partial response
    (it was still paid for); another failure adds nothing. A call is counted
    once, for its final reply, not for each retry. A reply without usage
    makes both totals unknown.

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
        adapter: LLMAdapter,
        *,
        model: str,
        endpoint: str | None = None,
        reasoning_level: str | None = None,
        retry: RetrySettings | None = None,
        sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
        sleep_sync: Callable[[float], object] = time.sleep,
        limiter: Limiter | None = None,
        limiter_key: str | None = None,
        usage: UsageCounter | None = None,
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
        self._usage = usage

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
        try:
            sent = self._prepare(request)
            response = await send_with_retries(
                lambda: self._adapter.asend(sent),
                retry=self._retry,
                sleep=self._sleep,
                limiter=self._limiter,
                limiter_key=self._limiter_key,
            )
            return self._counted(self._tagged(_held_to(sent, _checked(response))))
        except Exception as exc:
            self._tag_partial(exc, request)
            self._count_partial(exc)
            raise_as_failure(exc)

    def call(self, request: LLMRequest) -> LLMResponse:
        """Blocking twin of ``acall``, through the adapter's ``send``.

        It bypasses the limiter: it neither waits for a slot nor reports
        rate limits to it.
        """
        try:
            sent = self._prepare(request)
            response = send_with_retries_sync(
                lambda: self._adapter.send(sent),
                retry=self._retry,
                sleep_sync=self._sleep_sync,
            )
            return self._counted(self._tagged(_held_to(sent, _checked(response))))
        except Exception as exc:
            self._tag_partial(exc, request)
            self._count_partial(exc)
            raise_as_failure(exc)

    def estimate_tokens(self, items: LLMRequest | Sequence[Turn | Part]) -> int:
        """The estimated input tokens of a request, or of some turns and parts.

        Synchronous and local by contract: it never awaits and makes no
        network call or other I/O. For turns and parts the estimate counts
        only those items, with no per-request or per-message overhead, so it
        is additive: ``estimate_tokens([a, b]) == estimate_tokens([a]) +
        estimate_tokens([b])``. A ``str`` part is text (``Content``), and a
        bare ``str`` given as ``items`` counts as one text part, not as a
        sequence of characters. A request counts its turns plus its tools and
        output type; the default estimate adds no overhead to that. An
        adapter that overrides the estimate may add a request-level overhead
        (e.g. the framing of the tool list), but only for an ``LLMRequest``,
        so turns and parts stay additive.

        A request is estimated as given: ``call``/``acall`` first apply the
        history rule (turns this model can't take are masked, other scopes'
        provider data left out), so what is sent can be a little smaller.
        The adapter calibrates against what it actually sent, so the ratio
        itself is not skewed by that difference.
        """
        return self._adapter.estimate_tokens(items)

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

    def _counted(self, response: LLMResponse) -> LLMResponse:
        """Add ``response``'s usage to the counter (see ``_add_usage``) and return it."""
        self._add_usage(response.usage)
        return response

    def _count_partial(self, exc: Exception) -> None:
        """Add the usage of the partial response of ``OutputLimit``, ``Refused`` or ``InvalidOutput``, if any."""
        partial = getattr(exc, "partial", None)
        if isinstance(exc, (OutputLimit, Refused, InvalidOutput)) and isinstance(
            partial, LLMResponse
        ):
            self._add_usage(partial.usage)

    def _add_usage(self, usage: LLMUsage | None) -> None:
        """Add ``usage`` to this ``LLM``'s ``usage`` counter, else to the current one, if any."""
        counter = self._usage if self._usage is not None else current_usage_counter()
        if counter is not None:
            counter.add(usage)

    def _tag_partial(self, exc: Exception, request: LLMRequest) -> None:
        """Tag the partial response of a failure (``OutputLimit``, ``Refused``, ``InvalidOutput``) like a response.

        The partial loses its tool calls when ``request`` says the model must
        not call one, and keeps its failure type even with no part left.
        """
        partial = getattr(exc, "partial", None)
        if isinstance(exc, ModelError) and isinstance(partial, LLMResponse):
            if request.tool_use == "must_not":
                partial = _without_tool_calls(partial)
            exc.partial = self._tagged(partial)  # type: ignore[attr-defined]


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
    ``BadRequest``, not retried; an answer left that does not fit the
    request's ``output_type`` is ``InvalidOutput``, as from an adapter.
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
            raise InvalidOutput(
                f"the answer does not fit {request.output_type.__name__}: "
                f"{exc.error_count()} validation error(s)",
                partial=response.model_copy(update=update),
                validation_error=str(exc),
            ) from exc
    return response.model_copy(update=update)
