# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LLM contract suite run against the in-repo fake adapter.

This is the template for a real adapter's contract test module: recorded
responses per case, ``make_adapter`` wiring the adapter to a replaying
transport whose recorder it keeps on the test, and ``wire_requests``
reading what was sent.
"""

from __future__ import annotations

import json
from typing import Any

from nooa.llm import (
    AuthError,
    BadRequest,
    CallTimeout,
    Capabilities,
    ConfigError,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    ModelError,
    OutputLimit,
    RateLimited,
    Transient,
)
from tests.llm.contract.fake_adapter import FakeChatAdapter, FakeTransport
from tests.llm.contract.llm_suite import LLMAdapterContract, error_case, media_rejected_recordings

MODEL = "fake-model-1"
RED_SQUARE = "https://example.com/red-square.png"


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


_ERRORS: dict[type[ModelError], dict[str, Any]] = {
    RateLimited: {"status": 429, "headers": {"Retry-After": "2"}},
    Transient: {"status": 503},
    CallTimeout: {"status": 408},
    ContextExceeded: {"status": 400, "code": "context_length_exceeded"},
    MediaLimit: {"status": 400, "code": "media_too_large"},
    MediaRejected: {"status": 400, "code": "media_rejected"},
    OutputLimit: {"status": 400, "code": "max_tokens"},
    BadRequest: {"status": 400},
    AuthError: {"status": 401},
    ConfigError: {"status": 404, "code": "unknown_model"},
}

RECORDINGS: dict[str, list[dict[str, Any]]] = {
    "text_reply": [_answer()],
    "tool_call": [_lookup_call(), _answer("About 2.1 million people live in Paris.")],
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
    "cache_boundary": [
        {**_answer(), "usage": {"in": 1500, "out": 3, "cached": 1408, "cost": 0.0004}}
    ],
    "cut_off": [{**_answer("Once upon a time"), "finish": "length"}],
    "refusal": [{**_answer("", refusal="I can't help with that."), "finish": "refused"}],
    "media_output": [_answer("A red square.", images=[RED_SQUARE]), _answer("You're welcome.")],
    # a real SDK would retry these on its own; the adapter must turn that off
    "error_connection": [{"raise": "connection", "message": "connection reset by peer"}, _answer()],
    "error_transport_timeout": [{"raise": "timeout", "message": "read timed out"}, _answer()],
    **{error_case(cls): [{"error": error}, _answer()] for cls, error in _ERRORS.items()},
    "media_rejected": media_rejected_recordings({"error": _ERRORS[MediaRejected]}, _answer()),
}


class TestFakeChatContract(LLMAdapterContract):
    recordings = RECORDINGS
    media_output_capabilities = LLMAdapterContract.capabilities.model_copy(
        update={"media_output": ("image/*",)}
    )

    def make_adapter(self, case: str, capabilities: Capabilities) -> FakeChatAdapter:
        self.transport = FakeTransport(self.recordings[case])
        return FakeChatAdapter(capabilities, self.transport, model=MODEL)

    def wire_requests(self) -> list[Any]:
        return self.transport.requests

    def make_raw_adapter(
        self, reply: bytes | Exception, capabilities: Capabilities
    ) -> FakeChatAdapter:
        recording = {"raise": reply} if isinstance(reply, Exception) else {"raw": reply}
        self.transport = FakeTransport([recording])
        return FakeChatAdapter(capabilities, self.transport, model=MODEL)

    async def test_unreported_usage_counts_are_none(self) -> None:
        _, _, response = await self._run("text_reply", "async")
        assert response.usage is not None
        assert (response.usage.input_tokens, response.usage.output_tokens) == (12, 3)
        assert response.usage.cached_input_tokens is None
        assert response.usage.reasoning_tokens is None

    async def test_foreign_reasoning_may_repeat_the_visible_text(self, mode: str) -> None:
        # the summary equals the answer: leaving out the reasoning keeps the text
        reply = _answer("391", reasoning={"summary": "391", "signature": "sig-abc"})
        self.recordings = {**RECORDINGS, "reasoning": [reply, _answer("408"), _answer("408")]}
        await self.test_reasoning_of_another_replay_scope_is_left_out(mode)
        assert "sig-abc" not in json.dumps(self.wire_requests()[-1])
