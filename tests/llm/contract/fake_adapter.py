# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small in-repo adapter for a made-up chat API, used to run the LLM contract suite.

It works like a real adapter: it turns a request into a JSON body, sends it
through a transport (here a fake one that replays recorded responses), maps
the reply back and maps every transport error to a ``ModelError`` subclass. Real adapters
replace ``FakeTransport`` with a fake HTTP layer serving recorded responses
(see the ``llm_suite`` module docstring).
"""

from __future__ import annotations

import asyncio
import json
from typing import Any, ClassVar

from pydantic import ValidationError

from nooa.llm import (
    AuthError,
    BadRequest,
    CacheBoundary,
    CallTimeout,
    Capabilities,
    ConfigError,
    ContextExceeded,
    Input,
    Instructions,
    InvalidOutput,
    LLMAdapterBase,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    MediaLimit,
    MediaRejected,
    ModelError,
    Output,
    OutputLimit,
    RateLimited,
    Reasoning,
    Refused,
    Text,
    ToolCall,
    ToolResult,
    Transient,
)
from nooa.llm.adapters._shared import RejectedMedia
from nooa.media import Image, Media


class FakeSDKError(Exception):
    """What the fake SDK raises for an HTTP error; ``status`` is the HTTP status."""

    def __init__(self, message: str, *, status: int, body: Any = None, headers: Any = None) -> None:
        super().__init__(message)
        self.status = status
        self.body = body or {}
        self.headers = headers or {}


class FakeConnectionError(Exception):
    """What the fake SDK raises when the connection fails."""


class FakeTimeoutError(Exception):
    """What the fake SDK raises when the transport times out."""


_TRANSPORT_ERRORS = {"connection": FakeConnectionError, "timeout": FakeTimeoutError}
_SDK_RETRIED_STATUS = frozenset({408, 409, 429})


class FakeTransport:
    """Replays recorded responses in order and keeps every request body it got.

    A recording is a response body, ``{"error": {...}}`` for an HTTP error
    (``headers`` in it are the response headers), ``{"raise": "connection"}``
    / ``{"raise": "timeout"}`` for a transport failure, ``{"raise": exc}`` to
    raise the exception ``exc`` or ``{"raw": b"..."}`` for a raw reply body.
    A body goes back as JSON bytes, as a real transport returns it. ``max_retries`` mimics
    an SDK's own retry loop, which retries 408, 409, 429, 5xx and transport
    failures; adapters must set it to 0.
    """

    def __init__(self, recordings: list[dict[str, Any]], *, max_retries: int = 2) -> None:
        self._recordings = list(recordings)
        self.max_retries = max_retries
        self.requests: list[dict[str, Any]] = []

    def post(self, body: dict[str, Any]) -> bytes:
        for attempt in range(self.max_retries + 1):
            self.requests.append(json.loads(json.dumps(body)))
            recording = self._recordings.pop(0)
            retry = attempt < self.max_retries
            if isinstance(recording.get("raise"), Exception):
                raise recording["raise"]
            if "raw" in recording:
                return recording["raw"]
            if "raise" in recording:
                if retry:
                    continue
                raise _TRANSPORT_ERRORS[recording["raise"]](recording.get("message", ""))
            if "error" in recording:
                error = recording["error"]
                status = error["status"]
                if retry and (status in _SDK_RETRIED_STATUS or status >= 500):
                    continue
                raise FakeSDKError(
                    "HTTP error", status=status, body=error, headers=error.get("headers")
                )
            return json.dumps(recording).encode()
        raise AssertionError("unreachable")


_BY_CODE: dict[str, type[ModelError]] = {
    "context_length_exceeded": ContextExceeded,
    "media_too_large": MediaLimit,
    "media_rejected": MediaRejected,
    "max_tokens": OutputLimit,
    "unknown_model": ConfigError,
}


def _status_failure(status: int, code: str) -> type[ModelError]:
    if code in _BY_CODE:
        return _BY_CODE[code]
    if status == 429:
        return RateLimited
    if status == 408:
        return CallTimeout
    if status in (401, 403):
        return AuthError
    if status >= 500:
        return Transient
    return BadRequest


def _retry_after(headers: dict[str, str]) -> float | None:
    """Seconds from a ``Retry-After`` header given in seconds; ``None`` when absent or a date."""
    value = {k.lower(): v for k, v in headers.items()}.get("retry-after")
    try:
        return max(0.0, float(value)) if value is not None else None
    except ValueError:
        return None


class FakeChatAdapter(LLMAdapterBase):
    """Adapter for the made-up ``fake-chat`` API."""

    connection_settings: ClassVar[tuple[str, ...]] = ()  # no setting separates connections

    def __init__(self, capabilities: Capabilities, transport: FakeTransport, *, model: str) -> None:
        self.capabilities = capabilities
        self._rejected = RejectedMedia()  # the attachments this model refused
        self.max_output_tokens = None  # the made-up API has no reply ceiling
        self._transport = transport
        self._transport.max_retries = 0  # the LLM class is the only retry owner
        self._model = model

    def send(self, request: LLMRequest) -> LLMResponse:
        return self._rejected.send(request, self._calibrating(self._send_once))

    async def asend(self, request: LLMRequest) -> LLMResponse:
        return await self._rejected.asend(request, self._acalibrating(self._asend_once))

    def _send_once(self, request: LLMRequest) -> LLMResponse:
        return self._reply(request, self._post(self._body(request)))

    async def _asend_once(self, request: LLMRequest) -> LLMResponse:
        body = self._body(request)
        await asyncio.sleep(0)
        return self._reply(request, self._post(body))

    # ---- request ----

    def _body(self, request: LLMRequest) -> dict[str, Any]:
        messages: list[dict[str, Any]] = []
        for turn in request.turns:
            if isinstance(turn, Instructions):
                messages.append({"role": "system", "content": turn.text})
            elif isinstance(turn, Input):
                messages.extend(self._input(turn))
            elif isinstance(turn, Output):
                messages.append(self._output(turn))
            elif isinstance(turn, CacheBoundary) and messages:
                messages[-1]["cache"] = True
        body: dict[str, Any] = {"model": self._model, "messages": messages}
        if request.tools:
            body["tools"] = [
                {
                    "name": tool.name,
                    "description": tool.description,
                    "schema": tool.parameters_model.model_json_schema(),
                }
                for tool in request.tools
            ]
            if request.tool_use == "must_not":
                body["tool_choice"] = "none"
        if request.output_type is not None:
            body["response_schema"] = request.output_type.model_json_schema()
        return body

    def _content(self, items: Any) -> list[dict[str, Any]]:
        blocks = []
        for item in items:
            if isinstance(item, Media):
                blocks.append(
                    {"type": item.modality, "mime": item.media_type, "url": item.data_url}
                )
            else:
                blocks.append({"type": "text", "text": item})
        return blocks

    def _input(self, turn: Input) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        user: list[Any] = []
        for part in turn.parts:
            if isinstance(part, ToolResult):
                content = [part.content] if isinstance(part.content, str) else part.content
                messages.append(
                    {"role": "tool", "id": part.tool_call_id, "content": self._content(content)}
                )
            else:
                user.append(part)
        if user:
            messages.append({"role": "user", "content": self._content(user)})
        return messages

    def _output(self, turn: Output) -> dict[str, Any]:
        message: dict[str, Any] = {"role": "assistant", "content": ""}
        for part in turn.parts:
            if isinstance(part, Text):
                message["content"] += part.text
            elif isinstance(part, ToolCall):
                call = {"id": part.id, "name": part.name, "arguments": part.arguments}
                message.setdefault("tool_calls", []).append(call)
            elif isinstance(part, Reasoning) and part.native is not None:
                message["reasoning"] = {"summary": part.text, "signature": part.native["signature"]}
            elif isinstance(part, Media):  # media this adapter produced: sent back by reference
                message.setdefault("media", []).append({"ref": part.content_hash})
        return message

    # ---- response ----

    def _post(self, body: dict[str, Any]) -> dict[str, Any]:
        try:
            raw = self._transport.post(body)
        except FakeTimeoutError as exc:
            raise CallTimeout(f"fake-chat timed out: {exc}") from exc
        except FakeConnectionError as exc:
            raise Transient(f"fake-chat connection failed: {exc}") from exc
        except FakeSDKError as exc:
            code = str(exc.body.get("code", ""))
            raise _status_failure(exc.status, code)(
                f"fake-chat returned HTTP {exc.status} {code}".strip(),
                retry_after=_retry_after(exc.headers),
            ) from exc
        except Exception as exc:  # any other transport failure, as SDKs report them
            raise Transient(f"fake-chat: the call failed: {type(exc).__name__}: {exc}") from exc
        try:
            reply = json.loads(raw)
        except ValueError as exc:  # not JSON or not UTF-8
            raise BadRequest(f"fake-chat: invalid reply: {exc}") from exc
        if not (
            isinstance(reply, dict)
            and isinstance(reply.get("message"), dict)
            and {"model", "finish"} <= reply.keys()
        ):
            raise BadRequest("fake-chat: invalid reply: not a reply object")
        return reply

    def _reply(self, request: LLMRequest, reply: dict[str, Any]) -> LLMResponse:
        message = reply["message"]
        parts: list[Any] = []
        if "reasoning" in message:
            reasoning = message["reasoning"]
            native = {"signature": reasoning["signature"]}
            parts.append(Reasoning(text=reasoning["summary"], native=native))
        if message.get("content"):
            parts.append(Text(text=message["content"]))
        for call in message.get("tool_calls", []):
            parts.append(ToolCall(id=call["id"], name=call["name"], arguments=call["arguments"]))
        for image in message.get("images", []):
            parts.append(Image.from_url(image, media_type="image/png"))
        usage = reply.get("usage", {})
        response = LLMResponse(
            output=Output(parts=tuple(parts)),
            usage=LLMUsage(
                # a count the fake provider did not send stays None
                input_tokens=usage.get("in"),
                output_tokens=usage.get("out"),
                cached_input_tokens=usage.get("cached"),
                cost_usd=usage.get("cost"),  # None: the fake provider sent no cost
            ),
            model_name=reply["model"],
        )
        if reply["finish"] == "length":
            raise OutputLimit("fake-chat: the reply reached its ceiling", partial=response)
        if reply["finish"] == "refused":
            raise Refused("fake-chat refused", reason=message.get("refusal"), partial=response)
        parsed = None
        # a turn that calls tools is not the answer yet: nothing to parse
        if request.output_type is not None and not message.get("tool_calls"):
            try:
                parsed = request.output_type.model_validate_json(message.get("content") or "")
            except ValidationError as exc:
                raise InvalidOutput(
                    "fake-chat: the answer does not fit the output type",
                    partial=response,
                    validation_error=str(exc),
                ) from exc
        return response.model_copy(update={"parsed": parsed})
