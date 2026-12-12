# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter protocols: the only provider-specific code, one class per API.

``Adapter`` is the protocol of LLM adapters (wrapped by ``LLM``),
``DecisionAdapter`` the protocol of decision adapters (wrapped by
``DecisionModel``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from nooa.llm.capabilities import Capabilities
from nooa.llm.types import LLMRequest, LLMResponse

if TYPE_CHECKING:
    from nooa.decisions.client import DecisionRequest, DecisionResponse

__all__ = ["Adapter", "DecisionAdapter"]


@runtime_checkable
class Adapter(Protocol):
    """Translates one request into one call of its API and back.

    ``capabilities`` are read-only facts about the model at this endpoint.

    ``send`` (blocking) and ``asend`` (async) make exactly one API call
    each, like ``LLM.call`` and ``LLM.acall``: no retries (SDK retries stay
    off), no history rule, no request checks; the ``LLM`` class that wraps
    the adapter does those, and it also tags each output with its
    ``replay_scope``. Every failure is raised as a ``ModelError`` subclass
    (``RateLimited``, ``BadRequest``...); no SDK or HTTP exception leaks
    out.
    """

    capabilities: Capabilities

    def send(self, request: LLMRequest) -> LLMResponse: ...

    async def asend(self, request: LLMRequest) -> LLMResponse: ...


@runtime_checkable
class DecisionAdapter(Protocol):
    """Translates one decision request into one call of its API and back.

    ``capabilities`` are read-only facts about the decision model at this
    endpoint; only ``media`` (which images a request may carry) applies to
    decisions. ``send`` (blocking) and ``asend`` (async) make exactly one
    API call each: no retries, and no request checks beyond what the wire
    format needs to be built (an adapter may keep defensive image checks,
    unreachable through ``DecisionModel``); the ``DecisionModel`` that
    wraps the adapter does the retries and the request checks. Every failure is
    raised as a ``ModelError`` subclass; no HTTP exception leaks out.
    """

    capabilities: Capabilities

    def send(self, request: DecisionRequest) -> DecisionResponse: ...

    async def asend(self, request: DecisionRequest) -> DecisionResponse: ...
