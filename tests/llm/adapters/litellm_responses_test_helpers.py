# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Test helpers of the ``litellm-responses`` tests: a replaying HTTP transport and provider responses.

The adapter calls LiteLLM, and LiteLLM calls the provider's HTTP API. The
tests replace the HTTP layer under LiteLLM (``install_replay``), so LiteLLM's
own request and response transformation runs for real; no request leaves the
process. The test modules import the ``replay_check`` fixture, which fails a
test that made a request no recording was left for, or to another host.

A recording is ``{"status", "json", "headers"}`` for an HTTP answer (or
``"content"``, a raw body, in place of ``"json"``), or
``{"raise": "connection" | "timeout"}`` for a transport failure
(``{"raise": exc}`` raises the exception ``exc``). The
responses are hand-written in the shape each API returns:

- ``OPENAI_RECORDINGS``: OpenAI Responses API bodies, for ``openai/`` models
  (LiteLLM sends the request natively, to ``/v1/responses``);
- ``ANTHROPIC_RECORDINGS``: Anthropic Messages bodies, for ``anthropic/``
  models, which LiteLLM reaches through its chat bridge, with signed
  thinking and prompt-cache usage;
- ``completion``: a Chat Completions body, for the bridged OpenAI-compatible
  providers of the unit tests (DeepSeek).
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Any

import httpx
import pytest
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport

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

# ---- replaying transport ----


class Replay:
    """Answers the provider's HTTP requests with recordings, in order.

    A recording with ``content`` answers with that raw body (as JSON
    content), one with ``json`` with that body. ``bodies`` holds the JSON body of every request to ``host`` (``None``
    for a request without a body, such as a GET), failed ones too;
    ``requests`` the requests themselves. A request to any other host is
    kept in ``stray``, and a request after the last recording in ``extra``;
    both are refused as a connection error, and the ``replay_check``
    fixture fails the test for them at teardown (an error raised here
    would reach the test only as an adapter failure).
    """

    def __init__(self, recordings: list[dict[str, Any]], host: str) -> None:
        self._recordings = list(recordings)
        self.host = host
        self.bodies: list[Any] = []
        self.requests: list[httpx.Request] = []
        self.stray: list[str] = []
        self.extra: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != self.host:
            self.stray.append(str(request.url))
            raise httpx.ConnectError("no network in tests", request=request)
        self.requests.append(request)
        self.bodies.append(json.loads(request.content) if request.content else None)
        if not self._recordings:
            self.extra.append(f"{request.method} {request.url}")
            raise httpx.ConnectError("more requests than recordings", request=request)
        recording = self._recordings.pop(0)
        if isinstance(recording.get("raise"), Exception):
            raise recording["raise"]
        if recording.get("raise") == "connection":
            raise httpx.ConnectError("[Errno 104] Connection reset by peer", request=request)
        if recording.get("raise") == "timeout":
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        headers = {"request-id": "req_0123456789abcdef", **recording.get("headers", {})}
        if "content" in recording:  # a raw body, for replies that are not JSON
            headers.setdefault("content-type", "application/json")
            return httpx.Response(
                recording["status"],
                content=recording["content"],
                headers=headers,
                request=request,
            )
        return httpx.Response(
            recording["status"], json=recording["json"], headers=headers, request=request
        )


INSTALLED: list[Replay] = []  # the replays of the running test, for its teardown check


def install_replay(monkeypatch: pytest.MonkeyPatch, replay: Replay) -> None:
    """Route every HTTP request of the process to ``replay`` for one test.

    LiteLLM builds and caches its own HTTP clients (httpx, or aiohttp under
    httpx), so the tests replace the transports' send methods rather than
    inject a client. LiteLLM's lookup of Anthropic's remote beta-header
    config is turned off, so it reads its local copy.
    """

    def handle(transport: object, request: httpx.Request) -> httpx.Response:
        request.read()
        return replay.handle(request)

    async def handle_async(transport: object, request: httpx.Request) -> httpx.Response:
        await request.aread()
        return replay.handle(request)

    INSTALLED.append(replay)
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", handle_async)


@pytest.fixture(autouse=True)
def replay_check() -> Iterator[None]:
    """Fail a test whose adapter made a request no recording was left for, or to another host.

    Autouse in the test modules that import it.
    """
    INSTALLED.clear()
    yield
    replays = list(INSTALLED)
    INSTALLED.clear()
    for replay in replays:
        assert replay.extra == [], f"requests after the last recording: {replay.extra}"
        assert replay.stray == [], f"requests to another host: {replay.stray}"


# ---- OpenAI Responses ----


OPENAI_MODEL = "gpt-4.1-mini-2025-04-14"
REASONING_MODEL = "o4-mini-2025-04-16"
ANSWER = json.dumps({"city": "Paris", "population": 2102650})
ENCRYPTED = "gAAAAABpXk2vQ1rEu7xYt9fC0dL3mN6pQ8sV2wZ5aB7cD9eF1gH3iJ5kL7mN9oP1qR3sT5uV7wX9yZ"
SUMMARY = "Multiplying 17 by 23: 17 * 20 = 340 and 17 * 3 = 51, so 391."


def output_text(text: str, *, item_id: str = "msg_0a1b2c3d4e5f", phase: str | None = None) -> dict:
    item: dict[str, Any] = {
        "type": "message",
        "id": item_id,
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": [], "logprobs": []}],
    }
    if phase is not None:
        item["phase"] = phase
    return item


def refusal(text: str) -> dict[str, Any]:
    """An assistant message that refuses."""
    return {
        "type": "message",
        "id": "msg_0a1b2c3d4e5f",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "refusal", "refusal": text}],
    }


def function_call(
    query: str = "population of Paris", call_id: str = "call_Hq3nB8xYt2", name: str = "lookup"
) -> dict[str, Any]:
    return {
        "type": "function_call",
        "id": "fc_68a1b2c3d4e5f6",
        "call_id": call_id,
        "name": name,
        "arguments": json.dumps({"query": query}),
        "status": "completed",
    }


def reasoning_item(summary: str = SUMMARY, encrypted: str | None = ENCRYPTED) -> dict[str, Any]:
    item: dict[str, Any] = {
        "type": "reasoning",
        "id": "rs_68a1b2c3d4e5f6a7",
        "summary": [{"type": "summary_text", "text": summary}] if summary else [],
    }
    if encrypted is not None:
        item["encrypted_content"] = encrypted
    return item


def response(
    *output: dict[str, Any],
    status: str = "completed",
    incomplete_reason: str | None = None,
    error: dict[str, Any] | None = None,
    model: str = OPENAI_MODEL,
    input_tokens: int = 19,
    output_tokens: int = 3,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> dict[str, Any]:
    """A Responses API response body."""
    if not output and status != "failed":
        output = (output_text("Hello! How can I help you today?"),)
    body = {
        "id": "resp_68a1b2c3d4e5f6a7b8c9d0e1",
        "object": "response",
        "created_at": 1765000000,
        "status": status,
        "background": False,
        "error": error,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "instructions": None,
        "max_output_tokens": None,
        "model": model,
        "output": list(output),
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "reasoning": {"effort": None, "summary": None},
        "service_tier": "default",
        "store": False,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "tool_choice": "auto",
        "tools": [],
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {"cached_tokens": cached_tokens},
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": input_tokens + output_tokens,
        },
        "user": None,
        "metadata": {},
    }
    return {"status": 200, "json": body}


def lookup(query: str = "population of Paris") -> dict[str, Any]:
    return response(function_call(query))


def openai_error(
    status: int,
    message: str,
    *,
    type_: str = "invalid_request_error",
    code: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    body = {"error": {"message": message, "type": type_, "param": None, "code": code}}
    return {"status": status, "json": body, "headers": headers or {}}


OPENAI_ERRORS: dict[type[ModelError], dict[str, Any]] = {
    RateLimited: openai_error(
        429,
        "Rate limit reached for gpt-4.1-mini in organization org-abc on tokens per min "
        "(TPM): Limit 200000, Used 199850, Requested 420. Please try again in 2s.",
        type_="tokens",
        code="rate_limit_exceeded",
        headers={"retry-after": "2", "x-ratelimit-remaining-tokens": "0"},
    ),
    Transient: openai_error(
        503, "The server is overloaded or not ready yet.", type_="server_error"
    ),
    CallTimeout: openai_error(408, "Request timed out.", type_="timeout"),
    ContextExceeded: openai_error(
        400,
        "This model's maximum context length is 1047576 tokens. However, your messages "
        "resulted in 1203311 tokens. Please reduce the length of the messages.",
        code="context_length_exceeded",
    ),
    MediaLimit: openai_error(400, "Too many images in request. Max is 500 images."),
    MediaRejected: openai_error(
        400,
        "You uploaded an unsupported image. Please make sure your image has of one the "
        "following formats: ['png', 'jpeg', 'gif', 'webp'].",
        code="invalid_image_format",
    ),
    BadRequest: openai_error(
        400, "Invalid value for 'messages[0].role': 'robot'.", code="invalid_value"
    ),
    AuthError: openai_error(401, "Incorrect API key provided: sk-test.", code="invalid_api_key"),
    ConfigError: openai_error(
        404,
        "The model `gpt-9-nonexistent` does not exist or you do not have access to it.",
        code="model_not_found",
    ),
}


OPENAI_RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [response()],
    "tool_call": [
        lookup(),
        response(output_text("About 2.1 million people live in Paris."), input_tokens=88),
    ],
    "structured_output": [response(output_text(ANSWER), input_tokens=74, output_tokens=14)],
    "structured_output_mismatch": [response(output_text(json.dumps({"city": "Paris"})))],
    "structured_output_tool_call": [lookup()],
    "reasoning": [
        response(
            reasoning_item(),
            output_text("391"),
            model=REASONING_MODEL,
            output_tokens=96,
            reasoning_tokens=90,
        ),
        response(output_text("408"), model=REASONING_MODEL),
        response(output_text("408"), model=REASONING_MODEL),
    ],
    "media_input": [response(output_text("The image is a single pixel."), input_tokens=280)],
    "media_tool_result": [
        response(output_text("The screenshot is a single pixel."), input_tokens=300)
    ],
    "instructions_mid_history": [response(output_text("Bonjour !"))],
    "cache_boundary": [
        response(output_text("Hello."), input_tokens=4113, output_tokens=2, cached_tokens=3968)
    ],
    "cut_off": [
        response(
            output_text("Once upon a time, in a small village"),
            status="incomplete",
            incomplete_reason="max_output_tokens",
            output_tokens=8,
        )
    ],
    "refusal": [response(refusal("I'm sorry, but I can't help with that."))],
    # LiteLLM's own async HTTP client reconnects once after a connection error,
    # so the failure is recorded twice for the adapter to see it
    "error_connection": [{"raise": "connection"}, {"raise": "connection"}, response()],
    "error_transport_timeout": [{"raise": "timeout"}, response()],
    **{error_case(cls): [recording, response()] for cls, recording in OPENAI_ERRORS.items()},
    "media_rejected": media_rejected_recordings(OPENAI_ERRORS[MediaRejected], response()),
}


# ---- Chat Completions (OpenAI-compatible providers through the bridge) ----


def completion(
    content: str | None = "Hello.",
    *,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str | None = None,
    prompt_tokens: int = 19,
    completion_tokens: int = 3,
    cached_tokens: int = 0,
    reasoning_tokens: int = 0,
    refusal: str | None = None,
    **message_extra: Any,
) -> dict[str, Any]:
    """A Chat Completions response body."""
    message: dict[str, Any] = {
        "role": "assistant",
        "content": content,
        "refusal": refusal,
        "annotations": [],
        **message_extra,
    }
    if tool_calls:
        message["tool_calls"] = tool_calls
    body = {
        "id": "chatcmpl-CXrS7zQ1aB2cD3eF4gH5iJ6kL7mN8",
        "object": "chat.completion",
        "created": 1765000000,
        "model": OPENAI_MODEL,
        "choices": [
            {
                "index": 0,
                "message": message,
                "logprobs": None,
                "finish_reason": finish_reason or ("tool_calls" if tool_calls else "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens, "audio_tokens": 0},
            "completion_tokens_details": {
                "reasoning_tokens": reasoning_tokens,
                "audio_tokens": 0,
                "accepted_prediction_tokens": 0,
                "rejected_prediction_tokens": 0,
            },
        },
        "service_tier": "default",
        "system_fingerprint": "fp_6d7dcc9a98",
    }
    return {"status": 200, "json": body}


# ---- Anthropic Messages (through the bridge) ----

ANTHROPIC_MODEL = "claude-sonnet-4-5-20250929"


def message(
    *content: dict[str, Any],
    stop_reason: str | None = None,
    input_tokens: int = 21,
    output_tokens: int = 5,
    cache_read: int = 0,
    cache_write: int = 0,
) -> dict[str, Any]:
    """An Anthropic Messages response body."""
    if not content:
        content = (text_block("Hello! How can I help you today?"),)
    has_tool = any(block["type"] == "tool_use" for block in content)
    body = {
        "id": "msg_01XFDUDYJgAACzvnptvVoYEL",
        "type": "message",
        "role": "assistant",
        "model": ANTHROPIC_MODEL,
        "content": list(content),
        "stop_reason": stop_reason or ("tool_use" if has_tool else "end_turn"),
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "cache_creation_input_tokens": cache_write,
            "cache_read_input_tokens": cache_read,
            "output_tokens": output_tokens,
            "service_tier": "standard",
        },
    }
    return {"status": 200, "json": body}


def text_block(text: str) -> dict[str, Any]:
    return {"type": "text", "text": text}


def anthropic_lookup(query: str = "population of Paris") -> dict[str, Any]:
    return message(
        {
            "type": "tool_use",
            "id": "toolu_01A09q90qw90lq917835lq9",
            "name": "lookup",
            "input": {"query": query},
        }
    )


def anthropic_error(
    status: int, type_: str, text: str, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    body = {"type": "error", "error": {"type": type_, "message": text}}
    return {"status": status, "json": body, "headers": headers or {}}


THINKING = "17 * 23: 17 * 20 = 340, 17 * 3 = 51, so 391."
SIGNATURE = "EqQBCgIYAhIM1gbcDa9GJwZA2b3hGgxBdjrkzLoky3dl1pkiMOYds"

ANTHROPIC_ERRORS: dict[type[ModelError], dict[str, Any]] = {
    RateLimited: anthropic_error(
        429,
        "rate_limit_error",
        "This request would exceed the rate limit for your organization of 50 requests per minute.",
        headers={"retry-after": "2", "anthropic-ratelimit-requests-remaining": "0"},
    ),
    Transient: anthropic_error(529, "overloaded_error", "Overloaded"),
    CallTimeout: anthropic_error(408, "timeout_error", "Request timed out"),
    ContextExceeded: anthropic_error(
        400, "invalid_request_error", "prompt is too long: 215312 tokens > 200000 maximum"
    ),
    MediaLimit: anthropic_error(
        400,
        "invalid_request_error",
        "messages.0.content.1.image.source.base64: image exceeds 5 MB maximum: "
        "6291456 bytes > 5242880 bytes",
    ),
    MediaRejected: anthropic_error(400, "invalid_request_error", "Could not process image"),
    BadRequest: anthropic_error(
        400, "invalid_request_error", "messages: roles must alternate between user and assistant"
    ),
    AuthError: anthropic_error(401, "authentication_error", "invalid x-api-key"),
    ConfigError: anthropic_error(404, "not_found_error", "model: claude-9-nonexistent"),
}

ANTHROPIC_RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [message()],
    "tool_call": [
        anthropic_lookup(),
        message(text_block("About 2.1 million people live in Paris."), input_tokens=90),
    ],
    "structured_output": [message(text_block(ANSWER), input_tokens=80, output_tokens=16)],
    "structured_output_mismatch": [message(text_block(json.dumps({"city": "Paris"})))],
    "structured_output_tool_call": [anthropic_lookup()],
    "reasoning": [
        message(
            {"type": "thinking", "thinking": THINKING, "signature": SIGNATURE},
            text_block("391"),
            output_tokens=120,
        ),
        message(text_block("408")),
        message(text_block("408")),
    ],
    "media_input": [message(text_block("A single pixel."), input_tokens=300)],
    "media_tool_result": [message(text_block("The screenshot is one pixel."), input_tokens=310)],
    "instructions_mid_history": [message(text_block("Bonjour !"))],
    "cache_boundary": [message(input_tokens=12, cache_read=4101, output_tokens=4)],
    "cut_off": [
        message(
            text_block("Once upon a time, in a small village"),
            stop_reason="max_tokens",
            output_tokens=8,
        )
    ],
    "refusal": [message(text_block(""), stop_reason="refusal", output_tokens=0)],
    # LiteLLM's own HTTP client reconnects once after a connection error, so
    # the failure is recorded twice for the adapter to see it
    "error_connection": [{"raise": "connection"}, {"raise": "connection"}, message()],
    "error_transport_timeout": [{"raise": "timeout"}, message()],
    **{error_case(cls): [recording, message()] for cls, recording in ANTHROPIC_ERRORS.items()},
    "media_rejected": media_rejected_recordings(ANTHROPIC_ERRORS[MediaRejected], message()),
}
