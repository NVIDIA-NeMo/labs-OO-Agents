# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``Adapter`` protocol: the only provider-specific code, one class per API."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from nooa.llm.capabilities import Capabilities
from nooa.llm.types import LLMRequest, LLMResponse

__all__ = ["Adapter"]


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
