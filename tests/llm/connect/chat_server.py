# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An offline Chat server for the Connect CLI tests: the adapters' HTTP answered in-process.

``chat_endpoint`` serves an OpenAI-compatible Chat Completions server
through the adapters' own HTTP clients (the native adapters' rows get mock
transports; see ``tests/llm/connect/plugin_http.py``). The Responses and
Anthropic and Gemini adapters get 404, as from a server that only speaks Chat. No
socket is opened.
"""

from __future__ import annotations

import contextlib
import json
from collections.abc import Iterator
from typing import Any

import httpx
import httpx2

from tests.llm.adapters.openai_chat_test_helpers import completion, error
from tests.llm.connect.plugin_http import served

CITY = json.dumps({"name": "Paris", "country": "France"})


def reply(content: str | None, **kwargs: Any) -> httpx.Response:
    return httpx.Response(200, json=completion(content, **kwargs)["json"])


def refuse(status: int, message: str) -> httpx.Response:
    body = error(status, message)
    return httpx.Response(body["status"], json=body["json"])


def chat_handler(*, efforts=("low", "high"), media=False, auth=True):
    """A Chat Completions server: tools, both JSON modes, both roles, ``efforts`` levels."""

    def handle(body: dict[str, Any]) -> httpx.Response:
        if not auth:
            return refuse(401, "invalid api key")
        if body.get("tools"):
            call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "record_city", "arguments": json.dumps({"city": "Paris"})},
            }
            return reply(None, tool_calls=[call])
        if body.get("response_format") is not None:
            return reply(CITY)
        for message in body["messages"]:
            if message["role"] in ("system", "developer"):
                return reply("The code word is MAPLE.")
            content = message.get("content")
            if isinstance(content, list) and any(p.get("type") != "text" for p in content):
                return reply("Red.") if media else refuse(400, "only text is supported")
        effort = body.get("reasoning_effort")
        if effort is not None:
            if effort not in efforts:
                return refuse(400, f"reasoning_effort {effort} is not supported")
            # the reply's output count includes its reasoning
            return reply("391", completion_tokens=43, reasoning_tokens=40)
        if "17" in json.dumps(body["messages"]):
            return reply("391")
        return reply("OK")

    return handle


def missing(http: Any = httpx):
    def handle(body: dict[str, Any]) -> Any:
        return http.Response(404, json={"error": {"message": "not found", "type": "error"}})

    return handle


@contextlib.contextmanager
def chat_endpoint(handler=None) -> Iterator[dict[str, list]]:
    """The native adapters, Chat answered by ``handler``; yields the bodies per adapter."""
    handlers = {
        "openai-chat": (handler or chat_handler(), httpx),
        "openai-responses": (missing(), httpx),
        "anthropic-messages": (missing(httpx2), httpx2),
        "google-genai": (missing(httpx2), httpx2),
    }
    with contextlib.ExitStack() as stack:
        yield {
            name: stack.enter_context(served(name, answer, http=http))
            for name, (answer, http) in handlers.items()
        }
