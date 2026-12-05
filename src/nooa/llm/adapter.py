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
    """Translates one request into one API call and the reply back.

    ``capabilities`` are read-only facts about the model at this endpoint.
    ``send`` (blocking) and ``asend`` (async) each make exactly one API call,
    with SDK retries off. Every failure is raised as a ``ModelError``
    subclass (``RateLimited``, ``BadRequest``...), never as an SDK or HTTP
    exception.
    """

    capabilities: Capabilities

    def send(self, request: LLMRequest) -> LLMResponse: ...

    async def asend(self, request: LLMRequest) -> LLMResponse: ...
