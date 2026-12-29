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
- a stored assistant turn (``nooa.llm_types.LLMResponse``, the event an agent
  keeps in its history): answered with its parts, ``parsed`` value, usage,
  model name and ``raw_response`` exactly as stored; its text is not parsed,
  so a script can hand the caller an answer that does not fit the output
  type. A stored turn that was cut off (``finish_reason="length"``) raises
  ``OutputLimit`` with that reply as its ``partial``, as an adapter would;
- an exception (a ``ModelError`` subclass such as ``RateLimited``,
  ``OutputLimit`` or ``Refused``, or any other): raised by that send, so the
  ``LLM`` class retries or maps it as it would for a real adapter;
- a callable: called with the ``LLMRequest`` and its result used as above.

With an ``output_type`` in the request, a text reply is validated into it as
``parsed`` (a reply that calls tools is not parsed), as the real adapters do;
one that does not fit raises ``InvalidOutput`` with the reply.

``tool_reply`` and ``reasoning_reply`` build the common ``Output`` items.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections import deque
from collections.abc import Callable, Iterable
from typing import Any, ClassVar

from pydantic import ValidationError

from nooa.llm.adapter import LLMAdapterBase
from nooa.llm.adapters._shared import RejectedMedia
from nooa.llm.capabilities import Capabilities, MediaSupport
from nooa.llm.errors import BadRequest, InvalidOutput, OutputLimit
from nooa.llm.limiter import Limiter
from nooa.llm.llm import LLM, RetrySettings
from nooa.llm.types import (
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Text,
    ToolCall,
)

__all__ = [
    "FAKE_CAPABILITIES",
    "FakeAdapter",
    "FakeExhausted",
    "FakeLLM",
    "ScriptItem",
    "fake_llm",
    "reasoning_reply",
    "tool_reply",
]

ScriptItem = str | Output | LLMResponse | BaseException | Callable[[LLMRequest], Any]
"""What a script may hold (and a stored turn, see the module docstring)."""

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


class FakeAdapter(LLMAdapterBase):
    """An adapter that plays a script and records each request it is sent.

    ``requests`` holds every request in order, as the adapter got it (after
    the ``LLM`` class applied the history rule) and sent it: like the real
    adapters, it leaves out an attachment refused with ``MediaRejected`` and
    sends the request once more (``RejectedMedia``), so a retry is a request
    of its own. ``remaining`` counts the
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
        self._rejected = RejectedMedia()  # the attachments this model refused
        self._script: deque[ScriptItem] = deque(script)

    @property
    def remaining(self) -> int:
        """How many script items are left."""
        return len(self._script)

    def extend(self, items: Iterable[ScriptItem]) -> None:
        """Append items to the script."""
        self._script.extend(items)

    def send(self, request: LLMRequest) -> LLMResponse:
        return self._rejected.send(request, self._calibrating(self._next))

    async def asend(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(0)
        return self._rejected.send(request, self._calibrating(self._next))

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
        if _is_stored_turn(item):
            return self._stored_response(request, item)
        if isinstance(item, str):
            item = Output(parts=(Text(text=item),))
        if isinstance(item, Output):
            return self._response(request, item)
        raise TypeError(
            "a fake LLM script item must be a str, Output, LLMResponse, stored turn, "
            "exception or callable, "
            f"not {type(item).__name__}"
        )

    def _stored_response(self, request: LLMRequest, turn: Any) -> LLMResponse:
        """The reply for a stored turn: its parts, parsed value, usage, model and raw reply."""
        usage = self.usage
        if turn.usage is not None:
            usage = LLMUsage(**{name: getattr(turn.usage, name) for name in LLMUsage.model_fields})
        response = self._response(request, turn.output, parse=False)
        update: dict[str, Any] = {
            "usage": usage,
            "parsed": turn.parsed,
            "raw_response": turn.raw_response,
        }
        if turn.model_name:
            update["model_name"] = turn.model_name
        response = response.model_copy(update=update)
        if turn.finish_reason == "length":
            raise OutputLimit("fake: the stored reply was cut off", partial=response)
        return response

    def _response(self, request: LLMRequest, output: Output, *, parse: bool = True) -> LLMResponse:
        calls = any(isinstance(part, ToolCall) for part in output.parts)
        parsed = None
        if parse and request.output_type is not None and not calls:
            text = "".join(part.text for part in output.parts if isinstance(part, Text))
            try:
                parsed = request.output_type.model_validate_json(text)
            except ValidationError as exc:
                raise InvalidOutput(
                    f"fake: the answer does not fit {request.output_type.__name__}: "
                    f"{exc.error_count()} validation error(s)",
                    partial=LLMResponse(output=output, usage=self.usage, model_name=self.model),
                    validation_error=str(exc),
                ) from exc
        return LLMResponse(
            output=output,
            parsed=parsed,
            usage=self.usage,
            model_name=self.model,
        )


def _is_stored_turn(item: Any) -> bool:
    """Whether ``item`` is a stored assistant turn (``nooa.llm_types.LLMResponse``).

    Looked up only once that module is loaded, so ``nooa.llm`` does not import it:
    without it loaded, no stored turn exists.
    """
    module = sys.modules.get("nooa.llm_types")
    stored = getattr(module, "LLMResponse", None) if module is not None else None
    return isinstance(stored, type) and isinstance(item, stored)


def tool_reply(
    name: str,
    arguments: dict[str, Any] | str | None = None,
    *,
    text: str = "",
    call_id: str = "call_fake_123",
) -> Output:
    """A reply calling tool ``name`` with ``arguments`` (a dict is written as JSON).

    ``text``, when given, comes before the call, as a model's note would.
    """
    if not isinstance(arguments, str):
        arguments = json.dumps(arguments or {})
    call = ToolCall(id=call_id, name=name, arguments=arguments)
    return Output(parts=(Text(text=text), call) if text else (call,))


def reasoning_reply(reasoning: str, text: str) -> Output:
    """A reply with a reasoning summary followed by ``text``."""
    return Output(parts=(Reasoning(text=reasoning), Text(text=text)))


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

    ``max_output_tokens`` is the reply ceiling the ``LLM`` reports, as if
    loaded with it. Retries follow ``retry`` as for any ``LLM`` but never wait, so a scripted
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
