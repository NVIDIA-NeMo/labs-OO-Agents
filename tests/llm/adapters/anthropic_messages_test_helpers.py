# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Anthropic Messages responses for the tests, and a replaying ``httpx2`` transport.

The response bodies are hand-written in the shape the API returns (ids,
usage, stop reasons, thinking blocks with signatures, error objects). A
recording is ``{"status", "json", "headers"}`` for an HTTP answer,
``{"status", "content"}`` for a raw body, or ``{"raise": "connection" |
"timeout"}`` for a transport failure (``{"raise": exc}`` raises the
exception ``exc``). The
``anthropic`` SDK is built on ``httpx2``, so the transport is an
``httpx2.MockTransport``.
"""

from __future__ import annotations

import json
from typing import Any

import httpx2

from nooa.llm import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    ModelError,
    RateLimited,
    Transient,
)
from tests.llm.contract.llm_suite import error_case, media_rejected_recordings

MODEL = "claude-sonnet-4-6"
SIGNATURE = "EqQBCkgIBxABGAIqQKZr4mJ9cXbF3hN0Qe5v+ZtT8sLk2Wj/pR7yU1oG6aD4fH9iK3mN5bV8cX2zQ=="
REDACTED = (
    "EmwKAhgBEgy3va3pzix/LafPsn4aDFIT2Xlxh0L5L8rLVyIwxtE3rAFBa8cr3qpPkNRj2YfWXGmKDxH4mPnZ5sQ7vB1"
)


def message(
    *content: dict[str, Any],
    stop_reason: str | None = None,
    input_tokens: int = 14,
    output_tokens: int = 4,
    cache_read: int = 0,
    cache_write: int = 0,
    thinking_tokens: int | None = None,
) -> dict[str, Any]:
    """A Messages response body; text-only content when given strings."""
    blocks = list(content) or [text("Hello!")]
    has_calls = any(block["type"] == "tool_use" for block in blocks)
    usage: dict[str, Any] = {
        "input_tokens": input_tokens,
        "cache_creation_input_tokens": cache_write,
        "cache_read_input_tokens": cache_read,
        "cache_creation": {
            "ephemeral_5m_input_tokens": cache_write,
            "ephemeral_1h_input_tokens": 0,
        },
        "output_tokens": output_tokens,
        "service_tier": "standard",
    }
    if thinking_tokens is not None:
        usage["output_tokens_details"] = {"thinking_tokens": thinking_tokens}
    body = {
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": MODEL,
        "content": blocks,
        "stop_reason": stop_reason or ("tool_use" if has_calls else "end_turn"),
        "stop_sequence": None,
        "usage": usage,
    }
    return {"status": 200, "json": body}


def text(value: str) -> dict[str, Any]:
    return {"type": "text", "text": value}


def tool_use(
    name: str = "lookup", call_id: str = "toolu_01A09q90qw90lq917835lq9", **arguments: Any
) -> dict[str, Any]:
    return {
        "type": "tool_use",
        "id": call_id,
        "name": name,
        "input": arguments or {"query": "population of Paris"},
    }


def thinking(value: str, signature: str = SIGNATURE) -> dict[str, Any]:
    return {"type": "thinking", "thinking": value, "signature": signature}


def lookup_call(query: str = "population of Paris") -> dict[str, Any]:
    return message(text("I'll look that up."), tool_use(query=query))


def error(
    status: int,
    error_type: str,
    message_: str,
    *,
    headers: dict[str, str] | None = None,
    error_code: str | None = None,
) -> dict[str, Any]:
    """An Anthropic error response."""
    error_body: dict[str, Any] = {"type": error_type, "message": message_}
    if error_code is not None:
        error_body["details"] = {"error_code": error_code}
    body = {"type": "error", "error": error_body, "request_id": "req_011CSHoEeqs5C35K2UUqR7Fy"}
    return {"status": status, "json": body, "headers": headers or {}}


ERRORS: dict[type[ModelError], dict[str, Any]] = {
    RateLimited: error(
        429,
        "rate_limit_error",
        "This request would exceed the rate limit for your organization of 450,000 input "
        "tokens per minute.",
        headers={"retry-after": "2", "anthropic-ratelimit-input-tokens-remaining": "0"},
    ),
    Transient: error(529, "overloaded_error", "Overloaded"),
    CallTimeout: error(504, "timeout_error", "Request timed out"),
    ContextExceeded: error(
        400, "invalid_request_error", "prompt is too long: 208310 tokens > 200000 maximum"
    ),
    MediaLimit: error(
        400,
        "invalid_request_error",
        "messages.0.content.1.image.source.base64: image exceeds 5 MB maximum: 7340032 bytes > 5242880 bytes",
    ),
    MediaRejected: error(
        400,
        "invalid_request_error",
        "messages.0.content.1.image.source.base64.data: Could not process image",
    ),
    BadRequest: error(
        400,
        "invalid_request_error",
        'messages: roles must alternate between "user" and "assistant", but found '
        'multiple "user" roles in a row',
    ),
    AuthError: error(401, "authentication_error", "invalid x-api-key"),
    ConfigError: error(404, "not_found_error", "model: claude-9-nonexistent"),
}

ANSWER = json.dumps({"city": "Paris", "population": 2102650})
REASONING = "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391."

RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [message(text("Hello! How can I help you today?"))],
    "tool_call": [
        lookup_call(),
        message(text("About 2.1 million people live in Paris."), input_tokens=420),
    ],
    "structured_output": [message(text(ANSWER), input_tokens=180, output_tokens=16)],
    "structured_output_mismatch": [message(text(json.dumps({"city": "Paris"})))],
    "structured_output_tool_call": [lookup_call()],
    "reasoning": [
        message(thinking(REASONING), text("391"), output_tokens=96, thinking_tokens=80),
        message(text("408")),
        message(text("408")),
    ],
    "media_input": [message(text("The image is a single pixel."), input_tokens=40)],
    "media_tool_result": [message(text("The screenshot is a single pixel."), input_tokens=600)],
    "instructions_mid_history": [message(text("Bonjour !"))],
    "cache_boundary": [message(text("Hello."), input_tokens=8, cache_read=4102)],
    "cut_off": [
        message(text("Once upon a time, in a city by the sea, there"), stop_reason="max_tokens")
    ],
    "refusal": [message(text("I can't help with that."), stop_reason="refusal")],
    # the SDK would retry these on its own; the adapter turns that off
    "error_connection": [{"raise": "connection"}, message()],
    "error_transport_timeout": [{"raise": "timeout"}, message()],
    **{error_case(cls): [recording, message()] for cls, recording in ERRORS.items()},
    "media_rejected": media_rejected_recordings(ERRORS[MediaRejected], message()),
}


class Replay:
    """An ``httpx2`` mock transport that answers with recordings in order.

    ``bodies`` holds the JSON body of every request it got, failed ones too.
    """

    def __init__(self, recordings: list[dict[str, Any]]) -> None:
        self._recordings = list(recordings)
        self.bodies: list[Any] = []
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        recording = self._recordings.pop(0)
        if isinstance(recording.get("raise"), Exception):
            raise recording["raise"]
        if recording.get("raise") == "connection":
            raise httpx2.ConnectError("[Errno 104] Connection reset by peer", request=request)
        if recording.get("raise") == "timeout":
            raise httpx2.ReadTimeout("The read operation timed out", request=request)
        headers = {"request-id": "req_011CSHoEeqs5C35K2UUqR7Fy", **recording.get("headers", {})}
        if "content" in recording:  # a raw body, sent as JSON whatever it holds
            headers["content-type"] = "application/json"
            return httpx2.Response(
                recording["status"], content=recording["content"], headers=headers
            )
        return httpx2.Response(recording["status"], json=recording["json"], headers=headers)

    def sync_client(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self.handle))

    def async_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))
