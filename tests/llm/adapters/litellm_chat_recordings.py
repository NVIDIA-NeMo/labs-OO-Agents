# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider responses for the ``litellm-chat`` tests.

The tests replay them through ``litellm_replay.install_replay``, under
LiteLLM, which runs for real. Two providers are recorded, both hand-written
in the shape their API returns:

- ``OPENAI_RECORDINGS``: OpenAI Chat Completions bodies, for ``openai/`` models
  (LiteLLM calls the openai SDK; the ``reasoning`` case is in the shape of a
  compatible server that returns ``reasoning_content``);
- ``ANTHROPIC_RECORDINGS``: Anthropic Messages bodies, for ``anthropic/``
  models (LiteLLM's own HTTP client), with signed thinking and prompt-cache
  usage.

The unit tests add Gemini ``generateContent`` bodies of their own.

A recording is ``{"status", "json", "headers"}`` for an HTTP answer, or
``{"raise": "connection" | "timeout"}`` for a transport failure.
"""

from __future__ import annotations

import json
from typing import Any

from nooa.llm import FailureKind

OPENAI_MODEL = "gpt-4.1-mini-2025-04-14"
ANTHROPIC_MODEL = "claude-sonnet-4-5-20250929"
ANSWER = json.dumps({"city": "Paris", "population": 2102650})


# ---- OpenAI Chat Completions ----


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


def openai_lookup(query: str = "population of Paris", call_id: str = "call_Hq3nB8xYt2") -> dict:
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


OPENAI_ERRORS: dict[FailureKind, dict[str, Any]] = {
    "rate_limit": openai_error(
        429,
        "Rate limit reached for gpt-4.1-mini in organization org-abc on tokens per min "
        "(TPM): Limit 200000, Used 199850, Requested 420. Please try again in 2s.",
        type_="tokens",
        code="rate_limit_exceeded",
        headers={"retry-after": "2", "x-ratelimit-remaining-tokens": "0"},
    ),
    "transient": openai_error(
        503, "The server is overloaded or not ready yet.", type_="server_error"
    ),
    "timeout": openai_error(408, "Request timed out.", type_="timeout"),
    "context_window": openai_error(
        400,
        "This model's maximum context length is 1047576 tokens. However, your messages "
        "resulted in 1203311 tokens. Please reduce the length of the messages.",
        code="context_length_exceeded",
    ),
    "media_limit": openai_error(400, "Too many images in request. Max is 500 images."),
    "media_rejected": openai_error(
        400,
        "You uploaded an unsupported image. Please make sure your image has of one the "
        "following formats: ['png', 'jpeg', 'gif', 'webp'].",
        code="invalid_image_format",
    ),
    "bad_request": openai_error(
        400, "Invalid value for 'messages[0].role': 'robot'.", code="invalid_value"
    ),
    "auth": openai_error(401, "Incorrect API key provided: sk-test.", code="invalid_api_key"),
    "config": openai_error(
        404,
        "The model `gpt-9-nonexistent` does not exist or you do not have access to it.",
        code="model_not_found",
    ),
}

OPENAI_RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [completion("Hello! How can I help you today?")],
    "tool_call": [
        openai_lookup(),
        completion("About 2.1 million people live in Paris.", prompt_tokens=88),
    ],
    "tool_choice_required": [openai_lookup()],
    "tool_choice_none": [completion("I can look that up: Paris has about 2.1 million people.")],
    "tool_choice_named": [openai_lookup("current time in Paris")],
    "structured_output": [completion(ANSWER, prompt_tokens=74, completion_tokens=14)],
    "structured_output_mismatch": [completion(json.dumps({"city": "Paris"}))],
    "structured_output_tool_call": [openai_lookup()],
    "reasoning": [
        completion(
            "391",
            completion_tokens=96,
            reasoning_tokens=90,
            reasoning_content="17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391.",
        ),
        completion("408"),
        completion("408"),
    ],
    "media_input": [completion("The image is a single pixel.", prompt_tokens=280)],
    "media_tool_result": [completion("The screenshot is a single pixel.", prompt_tokens=300)],
    "instructions_mid_history": [completion("Bonjour !")],
    "cache_boundary": [
        completion("Hello.", prompt_tokens=4113, completion_tokens=2, cached_tokens=3968)
    ],
    # the openai SDK would retry these on its own; the adapter turns that off
    "error_connection": [{"raise": "connection"}, completion()],
    "error_transport_timeout": [{"raise": "timeout"}, completion()],
    **{f"error_{kind}": [recording, completion()] for kind, recording in OPENAI_ERRORS.items()},
}
OPENAI_ERROR_STATUS = {kind: recording["status"] for kind, recording in OPENAI_ERRORS.items()}


# ---- Anthropic Messages ----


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

ANTHROPIC_ERRORS: dict[FailureKind, dict[str, Any]] = {
    "rate_limit": anthropic_error(
        429,
        "rate_limit_error",
        "This request would exceed the rate limit for your organization of 50 requests per minute.",
        headers={"retry-after": "2", "anthropic-ratelimit-requests-remaining": "0"},
    ),
    "transient": anthropic_error(529, "overloaded_error", "Overloaded"),
    "timeout": anthropic_error(408, "timeout_error", "Request timed out"),
    "context_window": anthropic_error(
        400, "invalid_request_error", "prompt is too long: 215312 tokens > 200000 maximum"
    ),
    "media_limit": anthropic_error(
        400,
        "invalid_request_error",
        "messages.0.content.1.image.source.base64: image exceeds 5 MB maximum: "
        "6291456 bytes > 5242880 bytes",
    ),
    "media_rejected": anthropic_error(400, "invalid_request_error", "Could not process image"),
    "bad_request": anthropic_error(
        400, "invalid_request_error", "messages: roles must alternate between user and assistant"
    ),
    "auth": anthropic_error(401, "authentication_error", "invalid x-api-key"),
    "config": anthropic_error(404, "not_found_error", "model: claude-9-nonexistent"),
}

ANTHROPIC_RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [message()],
    "tool_call": [
        anthropic_lookup(),
        message(text_block("About 2.1 million people live in Paris."), input_tokens=90),
    ],
    "tool_choice_required": [anthropic_lookup()],
    "tool_choice_none": [message(text_block("Paris has about 2.1 million people."))],
    "tool_choice_named": [anthropic_lookup("current time in Paris")],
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
    # LiteLLM's own HTTP client reconnects once after a connection error, so
    # the failure is recorded twice for the adapter to see it
    "error_connection": [{"raise": "connection"}, {"raise": "connection"}, message()],
    "error_transport_timeout": [{"raise": "timeout"}, message()],
    **{f"error_{kind}": [recording, message()] for kind, recording in ANTHROPIC_ERRORS.items()},
}
ANTHROPIC_ERROR_STATUS = {kind: rec["status"] for kind, rec in ANTHROPIC_ERRORS.items()}
