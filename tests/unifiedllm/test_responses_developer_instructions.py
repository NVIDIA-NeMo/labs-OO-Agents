# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The system prompt goes first in Responses ``input``, never in ``instructions``."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from nooa.unifiedllm import ResponsesClient


def _reply():
    return SimpleNamespace(
        output=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        status="completed",
        model="gpt-6.2-sol",
        usage=None,
    )


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_leading_system_prompt_is_a_leading_developer_message(monkeypatch, is_async):
    captured = []

    def respond(**kwargs):
        captured.append({k: copy.deepcopy(v) for k, v in kwargs.items() if k != "client"})
        return _reply()

    async def arespond(**kwargs):
        return respond(**kwargs)

    monkeypatch.setattr("litellm.responses", respond)
    monkeypatch.setattr("litellm.aresponses", arespond)
    client = ResponsesClient("openai/gpt-6.2-sol", api_key="test")
    messages = [
        {"role": "system", "content": "First"},
        {"role": "system", "content": "Second"},
        {"role": "user", "content": "Hi"},
    ]
    try:
        if is_async:
            await client.acall(messages)
        else:
            client.call(messages)
    finally:
        await client.aclose()

    (params,) = captured
    assert "instructions" not in params
    assert params["input"] == [
        {"role": "developer", "content": [{"type": "input_text", "text": "First\n\nSecond"}]},
        {"role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
    ]


def test_no_system_prompt_adds_no_developer_message(monkeypatch):
    captured = []

    def respond(**kwargs):
        captured.append({k: copy.deepcopy(v) for k, v in kwargs.items() if k != "client"})
        return _reply()

    monkeypatch.setattr("litellm.responses", respond)
    with ResponsesClient("openai/gpt-6.2-sol", api_key="test") as client:
        client.call([{"role": "user", "content": "Hi"}])

    (params,) = captured
    assert "instructions" not in params
    assert params["input"] == [{"role": "user", "content": [{"type": "input_text", "text": "Hi"}]}]


def test_calibration_counts_passthrough_instructions_once(monkeypatch):
    """A passthrough ``instructions`` field is billed input, so calibration counts it."""
    calibrated = []

    def respond(**kwargs):
        reply = _reply()
        reply.usage = {"input_tokens": 10, "output_tokens": 1, "total_tokens": 11}
        return reply

    monkeypatch.setattr("litellm.responses", respond)
    monkeypatch.setattr(
        "nooa.unifiedllm.unifiedllm._update_token_calibration",
        lambda *args, **kwargs: calibrated.append(kwargs.get("instructions")),
    )
    with ResponsesClient("openai/gpt-6.2-sol", api_key="test") as client:
        client.call([{"role": "user", "content": "Hi"}], instructions="Passthrough")
        client.call(
            [{"role": "system", "content": "System"}, {"role": "user", "content": "Hi"}],
            instructions="Passthrough",
        )

    assert calibrated == ["Passthrough", "System\n\nPassthrough"]
