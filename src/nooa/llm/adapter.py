# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter protocols: the only provider-specific code, one class per API.

``LLMAdapter`` is the protocol of LLM adapters (wrapped by ``LLM``),
``DecisionAdapter`` the protocol of decision adapters (wrapped by
``DecisionModel``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, Protocol, runtime_checkable

from nooa.llm.capabilities import Capabilities
from nooa.llm.types import LLMRequest, LLMResponse

if TYPE_CHECKING:
    from nooa.decisions.requests import DecisionRequest, DecisionResponse

__all__ = ["DecisionAdapter", "LLMAdapter"]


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
    """

    connection_settings: ClassVar[tuple[str, ...]] = ()
    capabilities: Capabilities
    max_output_tokens: int | None

    def send(self, request: LLMRequest) -> LLMResponse: ...

    async def asend(self, request: LLMRequest) -> LLMResponse: ...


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
