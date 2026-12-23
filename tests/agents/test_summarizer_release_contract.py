# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The live smoke test must fail if summarization stops working."""

import json

import httpx
import httpx2
import pytest

from nooa.agents import TokenBudgetSummarizer
from nooa.llm import RetrySettings, load_llm
from tests.integration.test_summarizer_live import exercise_summarization, sdk_http_client

_ENTRIES = {
    "openai": {
        "adapter": "openai-responses",
        "model": "test",
        "base_url": "https://provider.test/v1",
        "api_key_env": "TEST_PROVIDER_KEY",
        "max_output_tokens": 2048,
        "capabilities": {"tools": True, "context_window": 128_000},
    },
    "anthropic": {
        "adapter": "anthropic-messages",
        "model": "claude-test",
        "base_url": "https://provider.test",
        "api_key_env": "TEST_PROVIDER_KEY",
        "max_output_tokens": 2048,
        "capabilities": {"tools": True, "context_window": 200_000},
    },
}


@pytest.mark.parametrize("family", ["openai", "anthropic"])
@pytest.mark.parametrize("broken", [None, "schedule", "collapse", "facts"])
async def test_release_scenario_detects_missing_summarization(family, broken, monkeypatch):
    """Exercise the same scenario through mocked HTTP, including negative controls."""
    calls = 0

    async def send(client, request, **kwargs):
        nonlocal calls
        calls += 1
        text = "READY" if calls == 1 else "Launch ticket-4242 on 2026-11-04.\nOwner: alex.moreau."
        if calls == 2 and broken == "facts":
            text = "A launch was planned."
        if family == "openai":
            data = {
                "id": f"r{calls}",
                "created_at": 0,
                "status": "completed",
                "output": (
                    [
                        {
                            "id": f"m{calls}",
                            "type": "message",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": text,
                                    "annotations": [],
                                }
                            ],
                        }
                    ]
                    if calls == 2
                    else [
                        {
                            "type": "function_call",
                            "call_id": f"c{calls}",
                            "name": "return_result",
                            "arguments": json.dumps({"result": text}),
                        }
                    ]
                ),
                "usage": {"input_tokens": 8000, "output_tokens": 20, "total_tokens": 8020},
            }
        else:
            data = {
                "id": f"r{calls}",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": (
                    [{"type": "text", "text": text}]
                    if calls == 2
                    else [
                        {
                            "type": "tool_use",
                            "id": f"c{calls}",
                            "name": "return_result",
                            "input": {"result": text},
                        }
                    ]
                ),
                "stop_reason": "end_turn" if calls == 2 else "tool_use",
                "usage": {"input_tokens": 8000, "output_tokens": 20},
            }
        response_class = httpx.Response if family == "openai" else httpx2.Response
        return response_class(200, json=data, request=request)

    monkeypatch.setenv("TEST_PROVIDER_KEY", "test")
    monkeypatch.setattr(sdk_http_client(family), "send", send)
    if broken == "schedule":

        async def no_schedule(self, ctx, nxt):
            return await nxt(ctx)

        monkeypatch.setattr(TokenBudgetSummarizer, "_compact_after_call", no_schedule)
    elif broken == "collapse":
        monkeypatch.setattr(TokenBudgetSummarizer, "_handle_before_turn", lambda *_: None)
    llm = load_llm(
        "release-gate",
        config={"release-gate": _ENTRIES[family]},
        retry=RetrySettings(max_retries=0, rate_limit_extra_retries=0),
    )
    if broken:
        message = {
            "schedule": "did not schedule",
            "collapse": "did not apply",
            "facts": "lost a key fact",
        }[broken]
        with pytest.raises(AssertionError, match=message):
            await exercise_summarization(llm, family, monkeypatch)
    else:
        assert (await exercise_summarization(llm, family, monkeypatch))["applied"] is True
