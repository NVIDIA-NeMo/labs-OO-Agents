# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Chat Completions responses for the tests, and a replaying ``httpx`` transport.

The response bodies are hand-written in the shape the API returns (ids,
usage details, error objects; the ``reasoning`` case in the shape OpenRouter,
a compatible server, returns). A recording is ``{"status", "json",
"headers"}`` for an HTTP answer, ``{"status", "content"}`` for a raw body,
or ``{"raise": "connection" | "timeout"}`` for a transport failure
(``{"raise": exc}`` raises the exception ``exc``).
"""

from __future__ import annotations

import json
from typing import Any

import httpx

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

MODEL = "gpt-4.1-mini-2025-04-14"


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
        "model": MODEL,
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


def lookup_call(query: str = "population of Paris", call_id: str = "call_Hq3nB8xYt2") -> dict:
    arguments = json.dumps({"query": query})
    return completion(
        None,
        tool_calls=[
            {
                "id": call_id,
                "type": "function",
                "function": {"name": "lookup", "arguments": arguments},
            }
        ],
    )


def error(
    status: int,
    message: str,
    *,
    type_: str = "invalid_request_error",
    code: str | None = None,
    param: str | None = None,
    headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    """An OpenAI error response."""
    body = {"error": {"message": message, "type": type_, "param": param, "code": code}}
    return {"status": status, "json": body, "headers": headers or {}}


ERRORS: dict[type[ModelError], dict[str, Any]] = {
    RateLimited: error(
        429,
        "Rate limit reached for gpt-4.1-mini in organization org-abc on tokens per min "
        "(TPM): Limit 200000, Used 199850, Requested 420. Please try again in 2s.",
        type_="tokens",
        code="rate_limit_exceeded",
        headers={"retry-after": "2", "x-ratelimit-remaining-tokens": "0"},
    ),
    Transient: error(
        503, "The server is overloaded or not ready yet.", type_="server_error", code=None
    ),
    CallTimeout: error(408, "Request timed out.", type_="timeout", code=None),
    ContextExceeded: error(
        400,
        "This model's maximum context length is 1047576 tokens. However, your messages "
        "resulted in 1203311 tokens. Please reduce the length of the messages.",
        code="context_length_exceeded",
        param="messages",
    ),
    MediaLimit: error(
        400,
        "Too many images in request. Max is 500 images.",
        code=None,
        param="messages",
    ),
    MediaRejected: error(
        400,
        "You uploaded an unsupported image. Please make sure your image has of one the "
        "following formats: ['png', 'jpeg', 'gif', 'webp'].",
        code="invalid_image_format",
        param=None,
    ),
    BadRequest: error(
        400,
        "Invalid value for 'messages[0].role': 'robot'.",
        code="invalid_value",
        param="messages[0].role",
    ),
    AuthError: error(
        401,
        "Incorrect API key provided: sk-test. You can find your API key at "
        "https://platform.openai.com/account/api-keys.",
        code="invalid_api_key",
    ),
    ConfigError: error(
        404,
        "The model `gpt-9-nonexistent` does not exist or you do not have access to it.",
        code="model_not_found",
    ),
}

ANSWER = json.dumps({"city": "Paris", "population": 2102650})

RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [completion("Hello! How can I help you today?")],
    "tool_call": [
        lookup_call(),
        completion("About 2.1 million people live in Paris.", prompt_tokens=88),
    ],
    "structured_output": [completion(ANSWER, prompt_tokens=74, completion_tokens=14)],
    "structured_output_mismatch": [completion(json.dumps({"city": "Paris"}))],
    "structured_output_tool_call": [lookup_call()],
    "reasoning": [
        completion(
            "391",
            completion_tokens=96,
            reasoning_tokens=90,
            reasoning="17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391.",
            reasoning_details=[
                {
                    "type": "reasoning.text",
                    "text": "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391.",
                    "signature": "EqgBCkgIBxABGAIqQJ3kZ7tH2xY0vB8fQm1Lw9a",
                    "format": "anthropic-claude-v1",
                    "index": 0,
                }
            ],
        ),
        completion("408"),
        completion("408"),
    ],
    "media_input": [
        completion("The image is a single pixel, almost transparent.", prompt_tokens=280)
    ],
    "media_tool_result": [completion("The screenshot is a single pixel.", prompt_tokens=300)],
    "instructions_mid_history": [completion("Bonjour !")],
    "cache_boundary": [
        completion("Hello.", prompt_tokens=4113, completion_tokens=2, cached_tokens=3968)
    ],
    "cut_off": [
        completion(
            "Once upon a time, in a small village", finish_reason="length", completion_tokens=8
        )
    ],
    "refusal": [completion(None, refusal="I'm sorry, but I can't help with that.")],
    "media_output": [
        completion(
            None,
            audio={
                "id": "audio_6853b2f1c4e08191",
                "data": "UklGRiQAAABXQVZFZm10IBAAAAABAAEAQB8AAIA+AAACABAAZGF0YQAAAAA=",
                "expires_at": 2000000000,
                "transcript": "Here is a small red square.",
            },
            completion_tokens=40,
        ),
        completion("You're welcome."),
    ],
    # the SDK would retry these on its own; the adapter turns that off
    "error_connection": [{"raise": "connection"}, completion()],
    "error_transport_timeout": [{"raise": "timeout"}, completion()],
    **{error_case(cls): [recording, completion()] for cls, recording in ERRORS.items()},
    "media_rejected": media_rejected_recordings(ERRORS[MediaRejected], completion()),
}


class Replay:
    """An ``httpx`` mock transport that answers with recordings in order.

    ``bodies`` holds the JSON body of every request it got, failed ones too.
    """

    def __init__(self, recordings: list[dict[str, Any]]) -> None:
        self._recordings = list(recordings)
        self.bodies: list[Any] = []
        self.requests: list[httpx.Request] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        recording = self._recordings.pop(0)
        if isinstance(recording.get("raise"), Exception):
            raise recording["raise"]
        if recording.get("raise") == "connection":
            raise httpx.ConnectError("[Errno 104] Connection reset by peer", request=request)
        if recording.get("raise") == "timeout":
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        if "content" in recording:  # a raw body, such as one that is not JSON
            return httpx.Response(
                recording["status"],
                content=recording["content"],
                headers={"content-type": "application/json"},
            )
        return httpx.Response(
            recording["status"],
            json=recording["json"],
            headers={"x-request-id": "req_0123456789abcdef", **recording.get("headers", {})},
        )

    def sync_client(self) -> httpx.Client:
        return httpx.Client(transport=httpx.MockTransport(self.handle))

    def async_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handle))
