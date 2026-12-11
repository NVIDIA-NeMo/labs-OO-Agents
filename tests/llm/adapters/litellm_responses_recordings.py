# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Provider responses for the ``litellm-responses`` tests.

The tests replay them through ``litellm_replay.install_replay``, under
LiteLLM, which runs for real. ``OPENAI_RECORDINGS`` are OpenAI Responses API
bodies, hand-written in the shape the API returns, for ``openai/`` models
(LiteLLM sends the request natively, to ``/v1/responses``). For a bridged
provider the tests reuse the Anthropic Messages bodies of the
``litellm-chat`` tests: through LiteLLM's chat bridge the provider sees the
same Messages API.
"""

from __future__ import annotations

import json
from typing import Any

from tests.llm.adapters.litellm_chat_recordings import OPENAI_ERRORS
from tests.llm.contract.suite import error_case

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
}
