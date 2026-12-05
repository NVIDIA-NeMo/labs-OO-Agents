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
    ``replay_scope`` is an opaque tag for this adapter at this endpoint and
    model: two adapters share it only when each can read the other's
    ``native`` data. The adapter sets it as ``Output.replay_scope`` on every
    output it returns (the ``LLM`` class guarantees the tag either way), and
    the ``LLM`` class leaves out the provider data of earlier outputs whose
    scope differs.

    ``send`` and ``send_sync`` make exactly one API call each: no retries
    (SDK retries stay off), no history rule, no request checks; the ``LLM``
    class that wraps the adapter does those. Every failure is raised as an
    ``LLMFailure`` subclass (``LLMRateLimited``, ``LLMBadRequest``...); no
    SDK or HTTP exception leaks out.
    """

    capabilities: Capabilities
    replay_scope: str

    async def send(self, request: LLMRequest) -> LLMResponse: ...

    def send_sync(self, request: LLMRequest) -> LLMResponse: ...
