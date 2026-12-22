# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter protocols: the only provider-specific code, one class per API.

``LLMAdapter`` is the protocol of LLM adapters (wrapped by ``LLM``),
``DecisionAdapter`` the protocol of decision adapters (wrapped by
``DecisionModel``). ``LLMAdapterBase`` gives LLM adapters the default token
estimate.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

from nooa.llm.capabilities import Capabilities
from nooa.llm.estimate import DEFAULT_TOKENS_PER_CHAR, Part, calibrated, default_estimate
from nooa.llm.types import LLMRequest, LLMResponse, LLMUsage, Turn

if TYPE_CHECKING:
    from nooa.decisions.requests import DecisionRequest, DecisionResponse

__all__ = ["DecisionAdapter", "LLMAdapter", "LLMAdapterBase"]


@runtime_checkable
class LLMAdapter(Protocol):
    """Translates one request into one API call and the reply back.

    ``capabilities`` are read-only facts about the model at this endpoint.
    ``send`` (blocking) and ``asend`` (async) each make exactly one API call,
    with SDK retries off. Every failure is raised as a ``ModelError``
    subclass (``RateLimited``, ``BadRequest``...), never as an SDK or HTTP
    exception.

    ``max_output_tokens`` is the reply ceiling the adapter sends on every
    call (``None``: it sends none, so the server's default applies). The
    ``LLM`` reports it, so the runtime can reserve room for the reply.

    ``connection_settings`` (on the class) names the adapter's settings whose
    values must not be shared between loads: entries that differ in one of
    them get their own connections and their own limiter key, entries that
    differ only in other settings share both. The loader reads it, so it
    never needs to know an adapter's setting names. Default: none.

    An adapter may also estimate input tokens: ``estimate_tokens(items)``
    (synchronous and local, never any I/O) returns the estimated input
    tokens of a request or of some turns and parts, and
    ``observe_usage(request, usage)`` is told the usage of each reply.
    ``LLMAdapterBase`` gives both by default (characters times a ratio
    calibrated from replies). For an adapter without them, the ``LLM`` uses
    the same default itself.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ()
    capabilities: Capabilities
    max_output_tokens: int | None

    def send(self, request: LLMRequest) -> LLMResponse: ...

    async def asend(self, request: LLMRequest) -> LLMResponse: ...


class LLMAdapterBase:
    """The default token estimate of an LLM adapter; subclass it to inherit it.

    ``estimate_tokens`` is local and synchronous by contract: it never makes
    a network call or any other I/O, so callers may use it anywhere. The
    default counts characters (see ``nooa.llm.estimate.default_estimate``)
    times the adapter's ratio of tokens per character. An adapter may
    override it, with a local tokenizer for example.

    ``observe_usage`` is called by the ``LLM`` with each sent request and its
    reply's usage; the default calibrates the ratio from the reported
    ``input_tokens`` (see ``nooa.llm.estimate.calibrated``). The ratio is one
    float per adapter, shared by all callers and replaced in one assignment,
    so concurrent calls can't leave it half-updated.
    """

    _tokens_per_char: float | None = None  # None until the first reply calibrates it

    def estimate_tokens(self, items: LLMRequest | Sequence[Turn | Part]) -> int:
        """The estimated input tokens of a request, or of just these turns and parts."""
        ratio = self._tokens_per_char
        return default_estimate(items, DEFAULT_TOKENS_PER_CHAR if ratio is None else ratio)

    def observe_usage(self, request: LLMRequest, usage: LLMUsage | None) -> None:
        """Calibrate the ratio from the usage of the reply to ``request``."""
        self._tokens_per_char = calibrated(self._tokens_per_char, request, usage)


@runtime_checkable
class DecisionAdapter(Protocol):
    """Translates one decision request into one call of its API and back.

    ``capabilities`` are read-only facts about the decision model at this
    endpoint; only ``media_input`` (which images a request may carry) applies to
    decisions. ``send`` (blocking) and ``asend`` (async) make exactly one
    API call each: no retries, and no request checks beyond what the wire
    format needs to be built (an adapter may keep defensive image checks,
    unreachable through ``DecisionModel``); the ``DecisionModel`` that
    wraps the adapter does the retries and the request checks. Every failure is
    raised as a ``ModelError`` subclass; no HTTP exception leaks out.
    ``connection_settings`` works as for ``LLMAdapter``.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ()
    capabilities: Capabilities

    def send(self, request: DecisionRequest) -> DecisionResponse: ...

    async def asend(self, request: DecisionRequest) -> DecisionResponse: ...
