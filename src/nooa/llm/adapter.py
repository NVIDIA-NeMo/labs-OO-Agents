# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``Adapter`` protocol: the only provider-specific code, one class per API."""

from __future__ import annotations

from typing import ClassVar, Protocol, runtime_checkable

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
