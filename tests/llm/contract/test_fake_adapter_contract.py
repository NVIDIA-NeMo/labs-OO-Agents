# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The contract suite run against the in-repo fake adapter.

This is the template for a real adapter's contract test module: recorded
responses per case, ``make_adapter`` wiring the adapter to a replaying
transport whose recorder it keeps on the test, and ``wire_requests`` and
``tool_choice_on_wire`` reading what was sent.
"""

from __future__ import annotations

import json
from typing import Any

from nooa.llm import (
    Capabilities,
    LLMAuthError,
    LLMBadRequest,
    LLMConfigError,
    LLMContextExceeded,
    LLMFailure,
    LLMMediaLimit,
    LLMMediaRejected,
    LLMOutputLimit,
    LLMRateLimited,
    LLMTimeout,
    LLMTransient,
)
from tests.llm.contract.fake_adapter import FakeChatAdapter, FakeTransport
from tests.llm.contract.suite import AdapterContract, error_case

MODEL = "fake-model-1"


def _answer(content: str = "Hello.", **message: Any) -> dict[str, Any]:
    return {
        "model": MODEL,
        "message": {"content": content, **message},
        "finish": "tool_calls" if message.get("tool_calls") else "stop",
        "usage": {"in": 12, "out": 3},
    }


def _lookup_call(query: str = "Paris") -> dict[str, Any]:
    arguments = json.dumps({"query": query})
    return _answer("", tool_calls=[{"id": "call_9", "name": "lookup", "arguments": arguments}])


_ERRORS: dict[type[LLMFailure], dict[str, Any]] = {
    LLMRateLimited: {"status": 429, "headers": {"Retry-After": "2"}},
    LLMTransient: {"status": 503},
    LLMTimeout: {"status": 408},
    LLMContextExceeded: {"status": 400, "code": "context_length_exceeded"},
    LLMMediaLimit: {"status": 400, "code": "media_too_large"},
    LLMMediaRejected: {"status": 400, "code": "media_rejected"},
    LLMOutputLimit: {"status": 400, "code": "max_tokens"},
    LLMBadRequest: {"status": 400},
    LLMAuthError: {"status": 401},
    LLMConfigError: {"status": 404, "code": "unknown_model"},
}

RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [_answer()],
    "tool_call": [_lookup_call(), _answer("About 2.1 million people live in Paris.")],
    "tool_choice_required": [_lookup_call()],
    "tool_choice_none": [_answer("I can't look that up right now.")],
    "tool_choice_named": [_lookup_call("time in Paris")],
    "structured_output": [_answer(json.dumps({"city": "Paris", "population": 2100000}))],
    "structured_output_mismatch": [_answer(json.dumps({"city": "Paris"}))],
    "structured_output_tool_call": [_lookup_call()],
    "reasoning": [
        _answer("391", reasoning={"summary": "17 * 23 = 391", "signature": "sig-abc"}),
        _answer("408"),
        _answer("408"),
    ],
    "media_input": [_answer("A tiny test image.")],
    "media_tool_result": [_answer("The screenshot shows a test image.")],
    "instructions_mid_history": [_answer("Bonjour.")],
    "cache_boundary": [{**_answer(), "usage": {"in": 1500, "out": 3, "cached": 1408}}],
    # a real SDK would retry these on its own; the adapter must turn that off
    "error_connection": [{"raise": "connection", "message": "connection reset by peer"}, _answer()],
    "error_transport_timeout": [{"raise": "timeout", "message": "read timed out"}, _answer()],
    **{error_case(cls): [{"error": error}, _answer()] for cls, error in _ERRORS.items()},
}


class TestFakeChatContract(AdapterContract):
    error_status_codes = {cls: error["status"] for cls, error in _ERRORS.items()}

    def make_adapter(self, case: str, capabilities: Capabilities) -> FakeChatAdapter:
        self.transport = FakeTransport(RECORDINGS[case])
        return FakeChatAdapter(capabilities, self.transport, model=MODEL)

    def wire_requests(self) -> list[Any]:
        return self.transport.requests

    def tool_choice_on_wire(self, body: Any) -> str:
        choice = body["tool_choice"]
        return choice["name"] if isinstance(choice, dict) else choice
