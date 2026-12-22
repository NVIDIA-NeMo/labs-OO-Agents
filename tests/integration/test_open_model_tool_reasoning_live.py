# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in Hub reasoning/tool replay: two capped calls per model, no retries.

NOOA_RUN_OPEN_MODEL_REPLAY=1 uv run --env-file ../.env pytest -m integration -s
    tests/integration/test_open_model_tool_reasoning_live.py

Tests raw reasoning_content on the next HTTP request after SQLite close/reopen,
not merely its visibility somewhere in answer text. No opaque state is printed.
Set NOOA_TEST_OMITTED_REASONING=1 for one additional continuation per model,
removing reasoning_content after the adapter's serialization. It reports whether the route
rejects the omitted field; it does not assume every gateway enforces it.
"""

import json
import os

import httpx
import pytest

from nooa.llm import (
    Input,
    Instructions,
    LLMRequest,
    Reasoning,
    RetrySettings,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    load_llm,
)
from nooa.llm_types import LLMResponse
from nooa.storage.sqlite import SQLiteStorageManager

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(
        os.getenv("NOOA_RUN_OPEN_MODEL_REPLAY") != "1",
        reason="set NOOA_RUN_OPEN_MODEL_REPLAY=1 to spend inference tokens",
    ),
]

MODELS = {
    "deepseek": "nvidia/deepseek-ai/deepseek-v4-pro",
    "kimi": "nvidia/moonshotai/kimi-k3",
    "glm": "nvidia/zai-org/glm-5.3",
    "qwen": "nvidia/qwen/qwen3-5-397b-a17b",
}


def lookup(key: str) -> int:
    """Look up the offset needed to finish the comparison."""
    return 0


def load_family(family: str):
    """The family's Hub model through ``openai-chat``: capped, no retries."""
    entry = {
        "adapter": "openai-chat",
        "model": MODELS[family],
        "base_url": "https://inference-api.nvidia.com/v1",
        "api_key_env": "NVIDIA_INFERENCE_API_KEY",
        "max_output_tokens": 1536,
        "reasoning_field": "reasoning_content",
        "timeout": 120,
        "capabilities": {"tools": True, "context_window": 128_000},
    }
    return load_llm(
        family,
        config={family: entry},
        retry=RetrySettings(max_retries=0, rate_limit_extra_retries=0),
    )


def text_of(output) -> str:
    return "".join(part.text for part in output.parts if isinstance(part, Text))


def tool_calls_of(output) -> list[ToolCall]:
    return [part for part in output.parts if isinstance(part, ToolCall)]


@pytest.mark.asyncio
@pytest.mark.parametrize("family", MODELS)
async def test_open_model_tool_reasoning_after_sqlite_resume(family, tmp_path, monkeypatch):
    sent = []
    omitted_status = []
    omit_reasoning = False
    original_send = httpx.AsyncClient.send

    async def capture(client, request, *args, **kwargs):
        if request.method == "POST" and request.url.host == "inference-api.nvidia.com":
            body = json.loads(request.content)
            if omit_reasoning:
                assistant = next(m for m in body["messages"] if m.get("role") == "assistant")
                assert assistant.pop("reasoning_content"), "expected a nonempty source field"
                # Modify only the final wire body, after the adapter built it.
                request = httpx.Request(
                    request.method,
                    request.url,
                    headers={k: v for k, v in request.headers.items() if k != "content-length"},
                    content=json.dumps(body).encode(),
                    extensions=request.extensions,
                )
            sent.append(body)
        response = await original_send(client, request, *args, **kwargs)
        if omit_reasoning:
            await response.aread()
            omitted_status.append(
                {
                    "http_status": response.status_code,
                    "error_names_reasoning_content": response.is_error
                    and "reasoning_content" in response.text,
                }
            )
        return response

    monkeypatch.setattr(httpx.AsyncClient, "send", capture)
    turns = [
        Instructions(text="Use the lookup tool when asked. Think briefly."),
        Input(
            parts=(
                "Is 17 times 19 less than 18 squared plus offset? First call lookup with "
                "key=offset; do not answer until the tool returns. Then give the difference.",
            )
        ),
        Input(parts=("Live context: phase=before lookup.",)),
    ]
    tools = (Tool.from_callable(lookup, description="Look up an offset"),)
    llm = load_family(family)
    # A reply cut off at the ceiling raises OutputLimit instead of returning.
    seed = await llm.acall(LLMRequest(turns=tuple(turns), tools=tools))
    reasoning = "".join(part.text for part in seed.output.parts if isinstance(part, Reasoning))
    print(
        json.dumps(
            {
                "family": family,
                "phase": "seed",
                "usage": seed.usage.model_dump() if seed.usage else None,
                "tool_calls": len(tool_calls_of(seed.output)),
                "reasoning_chars": len(reasoning),
            }
        ),
        flush=True,
    )
    message = seed.raw_response.choices[0].message
    raw = (message.model_extra or {}).get("reasoning_content")
    assert isinstance(raw, str) and raw, "route returned no readable reasoning"
    assert tool_calls_of(seed.output)
    database = tmp_path / "session.db"
    with SQLiteStorageManager(database) as storage:
        storage.event_backend.store("1", LLMResponse.from_response(seed))
    with SQLiteStorageManager(database) as storage:
        restored = next(storage.event_backend.all_events())
    assert isinstance(restored, LLMResponse)
    assert restored.reasoning == raw
    assert restored.raw_response is None
    history = LLMRequest(
        turns=(
            *turns,
            restored.output,
            Input(
                parts=(
                    *(
                        ToolResult(tool_call_id=call.id, content="0")
                        for call in restored.tool_calls
                    ),
                    "Live context: lookup complete. Answer concisely.",
                )
            ),
        ),
        tools=tools,
    )
    result = await load_family(family).acall(history)
    assert len(sent) == 2, "probe must not retry"
    replay = next(m for m in sent[1]["messages"] if m.get("role") == "assistant")
    assert replay.get("reasoning_content") == raw, "native reasoning field changed on wire"
    assert not tool_calls_of(result.output)
    assert text_of(result.output)
    print(
        json.dumps(
            {
                "family": family,
                "phase": "resumed",
                "usage": result.usage.model_dump() if result.usage else None,
                "wire_reasoning_equal": True,
                "sqlite_reasoning_equal": True,
            }
        ),
        flush=True,
    )
    if os.getenv("NOOA_TEST_OMITTED_REASONING") == "1":
        omit_reasoning = True
        error_type = None
        omitted_result = None
        try:
            omitted_result = await load_family(family).acall(history)
        except Exception as exc:
            # This is an observational negative probe: record rejection, never
            # relabel auth/rate-limit/transport failures as required reasoning.
            error_type = type(exc).__name__
        assert len(sent) == 3, "probe must not retry"
        assert len(omitted_status) == 1, "no provider result; negative probe inconclusive"
        expected = json.loads(json.dumps(sent[1]))
        assistant = next(m for m in expected["messages"] if m.get("role") == "assistant")
        del assistant["reasoning_content"]
        assert sent[2] == expected, "A/B request changed more than the reasoning field"
        print(
            json.dumps(
                {
                    "family": family,
                    "phase": "omitted_reasoning",
                    **omitted_status[0],
                    "only_reasoning_field_changed": True,
                    "error_type": error_type,
                    "answered": bool(omitted_result and text_of(omitted_result.output)),
                    "usage": (
                        omitted_result.usage.model_dump()
                        if omitted_result and omitted_result.usage
                        else None
                    ),
                }
            ),
            flush=True,
        )
        assert omitted_status[0]["http_status"] in {200, 400, 422}, "inconclusive route failure"
