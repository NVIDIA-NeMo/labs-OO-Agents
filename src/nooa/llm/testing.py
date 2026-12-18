# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A scripted adapter for tests: ``FakeAdapter`` and ``fake_llm``.

``fake_llm("hello", Output(parts=(ToolCall(...),)), RateLimited("busy"))``
returns an ``LLM`` that answers each call with the next item of its script and
records every request it was sent. It never contacts anything, so tests of
agents, strategies and hosts run without a network or a config file.

Script items:

- a ``str``: a reply with that text;
- an ``Output``: a reply with these parts;
- an ``LLMResponse``: returned as it is (the ``LLM`` class sets its
  ``replay_scope``, as for every adapter);
- an exception (a ``ModelError`` subclass such as ``RateLimited``,
  ``OutputLimit`` or ``Refused``, or any other): raised by that send, so the
  ``LLM`` class retries or maps it as it would for a real adapter;
- a callable: called with the ``LLMRequest`` and its result used as above.

With an ``output_type`` in the request, a text reply is validated into it as
``parsed`` (a reply that calls tools is not parsed), as the real adapters do.
"""

from __future__ import annotations

import asyncio
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any, ClassVar

from pydantic import ValidationError

from nooa.llm.capabilities import Capabilities, MediaSupport
from nooa.llm.errors import BadRequest
from nooa.llm.limiter import Limiter
from nooa.llm.llm import LLM, RetrySettings
from nooa.llm.types import LLMRequest, LLMResponse, LLMUsage, Output, Text, ToolCall

__all__ = [
    "FAKE_CAPABILITIES",
    "FakeAdapter",
    "FakeExhausted",
    "FakeLLM",
    "ScriptItem",
    "fake_llm",
]

ScriptItem = str | Output | LLMResponse | BaseException | Callable[[LLMRequest], Any]
"""What a script may hold; see the module docstring."""

FAKE_CAPABILITIES = Capabilities(
    tools=True,
    media_input={
        "image/*": MediaSupport(url=True),
        "application/pdf": MediaSupport(url=True),
        "audio/*": MediaSupport(),
        "video/*": MediaSupport(url=True),
    },
    context_window=128_000,
)
"""The fake's default: tools and every media kind, so the history rule masks nothing."""


class FakeExhausted(BadRequest):
    """A strict ``FakeAdapter`` was sent a request after its script ran out."""


class FakeAdapter:
    """An adapter that plays a script and records each request it is sent.

    ``requests`` holds every request in order, as the adapter got it (after
    the ``LLM`` class applied the history rule). ``remaining`` counts the
    script items left. When the script is used up, a ``strict`` adapter
    raises ``FakeExhausted``; otherwise it answers with empty text.
    ``max_output_tokens`` is the reply ceiling it reports (``None``: none);
    the fake sends nothing, so it only sets ``LLM.max_output_tokens``.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ()  # the fake makes no connections

    def __init__(
        self,
        *script: ScriptItem,
        capabilities: Capabilities = FAKE_CAPABILITIES,
        model: str = "fake-model",
        strict: bool = True,
        usage: LLMUsage | None = None,
        max_output_tokens: int | None = None,
    ) -> None:
        self.capabilities = capabilities
        self.model = model
        self.max_output_tokens = max_output_tokens
        self.strict = strict
        self.usage = usage
        self.requests: list[LLMRequest] = []
        self._script: deque[ScriptItem] = deque(script)

    @property
    def remaining(self) -> int:
        """How many script items are left."""
        return len(self._script)

    def extend(self, items: Iterable[ScriptItem]) -> None:
        """Append items to the script."""
        self._script.extend(items)

    def send(self, request: LLMRequest) -> LLMResponse:
        return self._next(request)

    async def asend(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(0)
        return self._next(request)

    def _next(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        if not self._script:
            if self.strict:
                raise FakeExhausted(
                    f"the fake LLM has no scripted reply for call {len(self.requests)}; "
                    "add one to its script or pass strict=False"
                )
            return self._response(request, Output(parts=(Text(text=""),)))
        item = self._script.popleft()
        if callable(item) and not isinstance(item, BaseException):
            item = item(request)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, LLMResponse):
            return item
        if isinstance(item, str):
            item = Output(parts=(Text(text=item),))
        if isinstance(item, Output):
            return self._response(request, item)
        raise TypeError(
            "a fake LLM script item must be a str, Output, LLMResponse, exception or callable, "
            f"not {type(item).__name__}"
        )

    def _response(self, request: LLMRequest, output: Output) -> LLMResponse:
        calls = any(isinstance(part, ToolCall) for part in output.parts)
        parsed = None
        if request.output_type is not None and not calls:
            text = "".join(part.text for part in output.parts if isinstance(part, Text))
            try:
                parsed = request.output_type.model_validate_json(text)
            except ValidationError as exc:
                raise BadRequest(
                    f"fake: the answer does not fit {request.output_type.__name__}: "
                    f"{exc.error_count()} validation error(s)"
                ) from exc
        return LLMResponse(
            output=output,
            parsed=parsed,
            usage=self.usage,
            model_name=self.model,
        )


class FakeLLM(LLM):
    """The ``LLM`` that ``fake_llm`` returns: an ``LLM`` with its fake adapter at hand."""

    def __init__(self, adapter: FakeAdapter, **options: Any) -> None:
        super().__init__(adapter, model=adapter.model, **options)
        self.fake = adapter

    @property
    def requests(self) -> list[LLMRequest]:
        """Every request the adapter was sent, in order."""
        return self.fake.requests


async def _no_wait(seconds: float) -> None:
    await asyncio.sleep(0)


def _no_wait_sync(seconds: float) -> None:
    return None


def fake_llm(
    *script: ScriptItem,
    capabilities: Capabilities = FAKE_CAPABILITIES,
    model: str = "fake-model",
    endpoint: str | None = None,
    strict: bool = True,
    usage: LLMUsage | None = None,
    max_output_tokens: int | None = None,
    retry: RetrySettings | None = None,
    limiter: Limiter | None = None,
    limiter_key: str | None = None,
) -> FakeLLM:
    """An ``LLM`` around a ``FakeAdapter`` playing ``script``.

    Retries follow ``retry`` as for any ``LLM`` but never wait, so a scripted
    ``RateLimited`` followed by a reply is retried at once. ``model`` and
    ``endpoint`` make up the ``replay_scope`` the ``LLM`` sets on outputs, as
    for any ``LLM``: two fakes replay each other's provider data only when
    both match.
    """
    adapter = FakeAdapter(
        *script,
        capabilities=capabilities,
        model=model,
        strict=strict,
        usage=usage,
        max_output_tokens=max_output_tokens,
    )
    return FakeLLM(
        adapter,
        endpoint=endpoint,
        retry=retry,
        sleep=_no_wait,
        sleep_sync=_no_wait_sync,
        limiter=limiter,
        limiter_key=limiter_key,
    )
