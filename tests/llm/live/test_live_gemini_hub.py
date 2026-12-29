# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in live tests of the ``google-genai`` adapter at the NVIDIA inference hub.

The hub serves Gemini on its Vertex AI route; the entry reaches it through
settings only (``vertexai``, ``project``, ``location``, ``base_url``,
``api_version`` and a static access token). Like the OpenRouter tests they
are marked ``live`` (deselected by default) and skipped unless
``NOOA_LIVE_TESTS=1`` and ``NVIDIA_INFERENCE_API_KEY`` are set::

    NOOA_LIVE_TESTS=1 .venv/bin/python -m pytest -m live tests/llm/live/test_live_gemini_hub.py -q

See docs/live-tests.md.
"""

from __future__ import annotations

import asyncio
import json
import os
from collections.abc import AsyncIterator
from typing import Any

import pytest
from pydantic import BaseModel

from nooa.llm import (
    LLM,
    Input,
    Instructions,
    LLMRequest,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    close_llm_connections,
    load_llm,
)

pytest.importorskip("nooa.llm.adapters.google_genai")

KEY_ENV = "NVIDIA_INFERENCE_API_KEY"
MODEL = "gemini-4-neon"

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("NOOA_LIVE_TESTS") != "1" or not os.environ.get(KEY_ENV),
        reason=f"live test: set NOOA_LIVE_TESTS=1 and {KEY_ENV}",
    ),
]


def entry(model: str = MODEL) -> dict[str, Any]:
    """The hub entry for a Gemini model (the hub id is gcp/google/<model>)."""
    return {
        "adapter": "google-genai",
        "model": f"publishers/google/models/gcp/google/{model}",
        "vertexai": True,
        "project": "p",
        "location": "global",
        "base_url": "https://inference-api.nvidia.com/vertex_ai",
        "api_version": "v1",
        "api_key_env": None,
        "access_token_env": KEY_ENV,
        "capabilities": {
            "tools": True,
            "reasoning_levels": ["minimal", "low", "medium", "high"],
            "max_output_tokens": 65536,
        },
    }


def load() -> LLM:
    return load_llm(
        "gemini", config={"gemini": entry()}, reasoning_level="low", max_output_tokens=2048
    )


@pytest.fixture(autouse=True)
async def close_connections() -> AsyncIterator[None]:
    yield
    await close_llm_connections()


class LookupArgs(BaseModel):
    query: str


LOOKUP = Tool(name="lookup", description="Look up one fact.", parameters_model=LookupArgs)


async def test_plain_text() -> None:
    response = await load().acall(LLMRequest(turns=[Input(parts=["Say hello in one word."])]))
    assert any(isinstance(p, Text) and p.text.strip() for p in response.output.parts)
    assert response.usage is not None and response.usage.input_tokens


async def test_tool_loop_replays_signatures_and_hits_the_cache() -> None:
    llm = load()
    # a prefix long enough for Gemini's implicit cache (1k-4k tokens minimum)
    handbook = "\n".join(f"Rule {i}: district {i} has {i * 37 % 101} parks." for i in range(400))
    turns: list[Any] = [
        Instructions(text=f"Use the lookup tool for facts.\n{handbook}"),
        Input(parts=["What is the population of Paris? Use the lookup tool."]),
    ]
    first = await llm.acall(
        LLMRequest(turns=[*turns, Input(parts=["<context>1</context>"])], tools=[LOOKUP])
    )
    calls = [p for p in first.output.parts if isinstance(p, ToolCall)]
    assert calls, "the model did not call the tool"
    assert any(p.native and "thought_signature" in p.native for p in first.output.parts)
    turns += [
        first.output,
        Input(parts=[ToolResult(tool_call_id=c.id, content="2,102,650 people") for c in calls]),
    ]
    request = LLMRequest(turns=[*turns, Input(parts=["<context>2</context>"])], tools=[LOOKUP])
    second = await llm.acall(request)
    assert "2" in "".join(p.text for p in second.output.parts if isinstance(p, Text))
    await asyncio.sleep(3)
    again = await llm.acall(request)
    usage = again.usage
    assert usage is not None and usage.input_tokens
    assert usage.cached_input_tokens, f"no implicit cache hit: {json.dumps(usage.model_dump())}"


async def test_connect_detect_and_placement_checks() -> None:
    """The Connect plugin's detect and placement checks at the hub (about 35,000 tokens).

    The placement check passes where the hub caches a long
    ``systemInstruction``; either way it must give a clear answer.
    """
    from nooa.llm.connect import Endpoint, plan, run_checks
    from nooa.llm.connect.plugins.google_genai import PLACEMENT_CHECK

    hub = entry()
    endpoint = Endpoint(model=hub["model"], base_url=hub["base_url"], api_key_env=None)
    answers = {key: hub[key] for key in ("vertexai", "project", "location", "api_version")} | {
        "access_token_env": KEY_ENV
    }
    planned = plan("google-genai", endpoint, answers)
    checks = [c for c in planned.checks if c.name in ("text", PLACEMENT_CHECK)]
    results = [r async for r in run_checks(planned.plugin, "probe", planned.settings, checks)]
    statuses = {r.name: r.status for r in results}
    assert statuses["text"] == "passed", results[0].detail
    assert statuses[PLACEMENT_CHECK] in ("passed", "failed"), results[1].detail
