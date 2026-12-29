# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Gemini ``generateContent`` responses for the tests, and a replaying ``httpx2`` transport.

The response bodies are hand-written in the shape the REST API returns
(camelCase, ``thoughtSignature`` in base64, ``usageMetadata``, Google error
objects). A recording is ``{"status", "json", "headers"}`` for an HTTP
answer, or ``{"raise": "connection" | "timeout"}`` for a transport failure.
The ``google-genai`` SDK is built on ``httpx2``, so the transport is an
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

MODEL = "gemini-4-neon"
SIGNATURE = "AQIDBAUGBwgJCgsMDQ4PEBESExQVFhcYGRobHB0eHyAhIiMkJSYnKCkqKywtLi8wMTIzNDU2Nzg5Ojs8PT4_QEFCQ0RFRkdISUpLTE1OT1BRUlNUVVZXWFlaW1xdXl9g"
SIGNATURE_2 = "yMnKy8zNzs_Q0dLT1NXW19jZ2tvc3d7f4OHi4-Tl5ufo6err7O3u7_Dx8vP09fb3-Pk="


def reply(
    *parts: dict[str, Any],
    finish_reason: str | None = "STOP",
    prompt_tokens: int = 14,
    candidates_tokens: int = 4,
    cached_tokens: int | None = None,
    thoughts_tokens: int | None = None,
    response_id: str = "tE4ka6zGKreEpucP6sH46AQ",
    finish_message: str | None = None,
) -> dict[str, Any]:
    """A ``generateContent`` response body; one text part when no parts are given."""
    usage: dict[str, Any] = {
        "promptTokenCount": prompt_tokens,
        "candidatesTokenCount": candidates_tokens,
        "totalTokenCount": prompt_tokens + candidates_tokens + (thoughts_tokens or 0),
        "trafficType": "ON_DEMAND",
    }
    if cached_tokens is not None:
        usage["cachedContentTokenCount"] = cached_tokens
    if thoughts_tokens is not None:
        usage["thoughtsTokenCount"] = thoughts_tokens
    candidate: dict[str, Any] = {
        "content": {"role": "model", "parts": list(parts) or [text("Hello!")]},
    }
    if finish_reason is not None:
        candidate["finishReason"] = finish_reason
    if finish_message is not None:
        candidate["finishMessage"] = finish_message
    body = {
        "candidates": [candidate],
        "usageMetadata": usage,
        "modelVersion": MODEL,
        "createTime": "2026-12-17T21:05:56.697132Z",
        "responseId": response_id,
    }
    return {"status": 200, "json": body}


def text(value: str, signature: str | None = None) -> dict[str, Any]:
    part: dict[str, Any] = {"text": value}
    if signature is not None:
        part["thoughtSignature"] = signature
    return part


def thought(value: str, signature: str | None = None) -> dict[str, Any]:
    part: dict[str, Any] = {"text": value, "thought": True}
    if signature is not None:
        part["thoughtSignature"] = signature
    return part


def function_call(
    name: str = "lookup",
    call_id: str | None = "call_9122797495483494615",
    signature: str | None = SIGNATURE,
    **arguments: Any,
) -> dict[str, Any]:
    call: dict[str, Any] = {"name": name, "args": arguments or {"query": "population of Paris"}}
    if call_id is not None:
        call["id"] = call_id
    part: dict[str, Any] = {"functionCall": call}
    if signature is not None:
        part["thoughtSignature"] = signature
    return part


def lookup_call(query: str = "population of Paris") -> dict[str, Any]:
    return reply(function_call(query=query), thoughts_tokens=34)


def error(
    code: int, status: str, message: str, *, headers: dict[str, str] | None = None
) -> dict[str, Any]:
    """A Google API error response."""
    body = {"error": {"code": code, "message": message, "status": status}}
    return {"status": code, "json": body, "headers": headers or {}}


ERRORS: dict[type[ModelError], dict[str, Any]] = {
    RateLimited: error(
        429,
        "RESOURCE_EXHAUSTED",
        "Resource exhausted. Please try again later.",
        headers={"retry-after": "2"},
    ),
    Transient: error(503, "UNAVAILABLE", "The model is overloaded. Please try again later."),
    CallTimeout: error(
        504, "DEADLINE_EXCEEDED", "Deadline expired before operation could complete."
    ),
    ContextExceeded: error(
        400,
        "INVALID_ARGUMENT",
        "The input token count (1250000) exceeds the maximum number of tokens allowed (1048576).",
    ),
    MediaLimit: error(
        400, "INVALID_ARGUMENT", "Request payload size exceeds the limit: the image is too large."
    ),
    MediaRejected: error(400, "INVALID_ARGUMENT", "Unable to process input image. Please retry."),
    BadRequest: error(
        400,
        "INVALID_ARGUMENT",
        "Please ensure that function call turn comes immediately after a user turn or after a "
        "function response turn.",
    ),
    # the Gemini API reports a bad key as 400 INVALID_ARGUMENT (reason API_KEY_INVALID)
    AuthError: error(400, "INVALID_ARGUMENT", "API key not valid. Please pass a valid API key."),
    ConfigError: error(
        404, "NOT_FOUND", "models/gemini-9-nonexistent is not found for API version v1beta."
    ),
}

ANSWER = json.dumps({"city": "Paris", "population": 2102650})
REASONING = "17 * 23 = 17 * 20 + 17 * 3 = 340 + 51 = 391."

RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [reply(text("Hello! How can I help you today?"))],
    "tool_call": [
        lookup_call(),
        reply(text("About 2.1 million people live in Paris."), prompt_tokens=120),
    ],
    "structured_output": [reply(text(ANSWER), prompt_tokens=180, candidates_tokens=16)],
    "structured_output_mismatch": [reply(text(json.dumps({"city": "Paris"})))],
    "structured_output_tool_call": [lookup_call()],
    "reasoning": [
        reply(
            thought(REASONING),
            text("391", signature=SIGNATURE),
            candidates_tokens=2,
            thoughts_tokens=80,
        ),
        reply(text("408")),
        reply(text("408")),
    ],
    "media_input": [reply(text("The image is a single pixel."), prompt_tokens=270)],
    "media_tool_result": [reply(text("The screenshot is a single pixel."), prompt_tokens=600)],
    "instructions_mid_history": [reply(text("Bonjour !"))],
    "cache_boundary": [reply(text("Hello."), prompt_tokens=4110, cached_tokens=4096)],
    "cut_off": [
        reply(text("Once upon a time, in a city by the sea, there"), finish_reason="MAX_TOKENS")
    ],
    "refusal": [reply(text(""), finish_reason="SAFETY")],
    "error_connection": [{"raise": "connection"}, reply()],
    "error_transport_timeout": [{"raise": "timeout"}, reply()],
    **{error_case(cls): [recording, reply()] for cls, recording in ERRORS.items()},
    "media_rejected": media_rejected_recordings(ERRORS[MediaRejected], reply()),
}


class Replay:
    """An ``httpx2`` mock transport that answers with recordings in order.

    ``bodies`` holds the JSON body of every request it got, failed ones too;
    ``requests`` the requests themselves.
    """

    def __init__(self, recordings: list[dict[str, Any]]) -> None:
        self._recordings = list(recordings)
        self.bodies: list[Any] = []
        self.requests: list[httpx2.Request] = []

    def handle(self, request: httpx2.Request) -> httpx2.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        recording = self._recordings.pop(0)
        if recording.get("raise") == "connection":
            raise httpx2.ConnectError("[Errno 104] Connection reset by peer", request=request)
        if recording.get("raise") == "timeout":
            raise httpx2.ReadTimeout("The read operation timed out", request=request)
        headers = {"x-goog-request-id": "tE4ka6zGKreEpucP6sH46AQ", **recording.get("headers", {})}
        return httpx2.Response(recording["status"], json=recording["json"], headers=headers)

    def sync_client(self) -> httpx2.Client:
        return httpx2.Client(transport=httpx2.MockTransport(self.handle))

    def async_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(transport=httpx2.MockTransport(self.handle))
