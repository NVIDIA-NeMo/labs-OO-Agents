# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Responses API responses for the tests, and a replaying ``httpx`` transport.

The response bodies are hand-written in the shape the API returns (ids,
output items, usage details, error objects). A recording is ``{"status", "json", "headers"}``
for an HTTP answer, ``{"status", "content"}`` for a raw body, or
``{"raise": "connection" | "timeout"}`` for a transport failure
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
from tests.llm.contract.llm_suite import PNG_BASE64, error_case, media_rejected_recordings

MODEL = "gpt-5-mini-2025-08-07"
ENCRYPTED = (
    "gAAAAABpNwA0q1lUxR3QqYV4m2lW8d1c0lH6pR0sJk7bVtZpQe9yF5cX2nW8mK4jL1oP3rS6tU"
    "9vW2xY5zA8bC1dE4fG7hI0jK3lM6nO9pQ2rS5tU8vW1xY4zA7bC0dE3fG6hI9jK2lM5nO8pQ=="
)
SUMMARY = "**Multiplying 17 by 23**\n\n17 * 20 = 340 and 17 * 3 = 51, so 391."


def message(text: str, *, id_: str = "msg_0a1b2c3d4e5f60718293a4b5c6d7e8f9", **extra: Any) -> dict:
    """An assistant message output item."""
    return {
        "id": id_,
        "type": "message",
        "status": "completed",
        "content": [{"type": "output_text", "annotations": [], "logprobs": [], "text": text}],
        "role": "assistant",
        **extra,
    }


def function_call(
    query: str = "population of Paris", call_id: str = "call_Hq3nB8xYt2", name: str = "lookup"
) -> dict:
    """A function call output item."""
    return {
        "id": "fc_0a1b2c3d4e5f60718293a4b5c6d7e8f9",
        "type": "function_call",
        "status": "completed",
        "arguments": json.dumps({"query": query}),
        "call_id": call_id,
        "name": name,
    }


def reasoning(summary: str | None = SUMMARY, encrypted: str | None = ENCRYPTED) -> dict:
    """A reasoning output item."""
    item: dict[str, Any] = {
        "id": "rs_0a1b2c3d4e5f60718293a4b5c6d7e8f9",
        "type": "reasoning",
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
    input_tokens: int = 19,
    output_tokens: int = 3,
    cached_tokens: int = 0,
    cache_write_tokens: int = 0,
    reasoning_tokens: int = 0,
) -> dict[str, Any]:
    """A Responses API response body; without items, one message saying hello."""
    body = {
        "id": "resp_0a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f6071",
        "object": "response",
        "created_at": 1765000000,
        "status": status,
        "background": False,
        "error": error,
        "incomplete_details": {"reason": incomplete_reason} if incomplete_reason else None,
        "instructions": None,
        "max_output_tokens": None,
        "max_tool_calls": None,
        "model": MODEL,
        "output": list(output) or [message("Hello.")],
        "parallel_tool_calls": True,
        "previous_response_id": None,
        "prompt_cache_key": None,
        "reasoning": {"effort": "medium", "summary": None},
        "safety_identifier": None,
        "service_tier": "default",
        "store": False,
        "temperature": 1.0,
        "text": {"format": {"type": "text"}, "verbosity": "medium"},
        "tool_choice": "auto",
        "tools": [],
        "top_logprobs": 0,
        "top_p": 1.0,
        "truncation": "disabled",
        "usage": {
            "input_tokens": input_tokens,
            "input_tokens_details": {
                "cached_tokens": cached_tokens,
                "cache_write_tokens": cache_write_tokens,
            },
            "output_tokens": output_tokens,
            "output_tokens_details": {"reasoning_tokens": reasoning_tokens},
            "total_tokens": input_tokens + output_tokens,
        },
        "user": None,
        "metadata": {},
    }
    return {"status": 200, "json": body}


def answer(text: str = "Hello.", **kwargs: Any) -> dict[str, Any]:
    return response(message(text), **kwargs)


def answer_refusal(refusal: str) -> dict[str, Any]:
    """A reply whose message is a refusal."""
    item = message("")
    item["content"] = [{"type": "refusal", "refusal": refusal}]
    return response(item)


def image_generation_call(result: str = PNG_BASE64) -> dict[str, Any]:
    """An image_generation_call output item of the built-in image_generation tool."""
    return {
        "id": "ig_0a1b2c3d4e5f60718293a4b5c6d7e8f9",
        "type": "image_generation_call",
        "status": "completed",
        "result": result,
        "output_format": "png",
        "revised_prompt": "A small red square on a white background.",
    }


def lookup_call(query: str = "population of Paris", call_id: str = "call_Hq3nB8xYt2") -> dict:
    return response(function_call(query, call_id), output_tokens=18)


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
        "Rate limit reached for gpt-5-mini in organization org-abc on tokens per min "
        "(TPM): Limit 500000, Used 499850, Requested 420. Please try again in 2s.",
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
        "Your input exceeds the context window of this model. Please adjust your input "
        "and try again.",
        code="context_length_exceeded",
        param="input",
    ),
    MediaLimit: error(
        400,
        "Too many images in request. Max is 500 images.",
        code=None,
        param="input",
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
        "Invalid value: 'robot'. Supported values are: 'assistant', 'system', "
        "'developer', and 'user'.",
        code="invalid_value",
        param="input[0].role",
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
    "text_reply": [answer("Hello! How can I help you today?", output_tokens=10)],
    "tool_call": [
        lookup_call(),
        answer("About 2.1 million people live in Paris.", input_tokens=88),
    ],
    "structured_output": [answer(ANSWER, input_tokens=74, output_tokens=14)],
    "structured_output_mismatch": [answer(json.dumps({"city": "Paris"}))],
    "structured_output_tool_call": [lookup_call()],
    "reasoning": [
        response(reasoning(), message("391"), output_tokens=212, reasoning_tokens=192),
        answer("408"),
        answer("408"),
    ],
    "media_input": [answer("The image is a single pixel, almost transparent.", input_tokens=280)],
    "media_tool_result": [answer("The screenshot is a single pixel.", input_tokens=300)],
    "instructions_mid_history": [answer("Bonjour !")],
    "cache_boundary": [answer("Hello.", input_tokens=4113, output_tokens=2, cached_tokens=3968)],
    "cut_off": [
        response(
            message("Once upon a time, in a small village", status="incomplete"),
            status="incomplete",
            incomplete_reason="max_output_tokens",
            output_tokens=8,
        )
    ],
    "refusal": [answer_refusal("I'm sorry, but I can't help with that.")],
    "media_output": [
        response(
            image_generation_call(),
            message("Here is a small red square."),
            output_tokens=1100,
        ),
        answer("You're welcome."),
    ],
    # the SDK would retry these on its own; the adapter turns that off
    "error_connection": [{"raise": "connection"}, answer()],
    "error_transport_timeout": [{"raise": "timeout"}, answer()],
    **{error_case(cls): [recording, answer()] for cls, recording in ERRORS.items()},
    "media_rejected": media_rejected_recordings(ERRORS[MediaRejected], answer()),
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
