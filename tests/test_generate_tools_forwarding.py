# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression tests for ActorRuntime.generate() tool-list forwarding.

Bedrock via litellm rejects ``tools=[]`` with UnsupportedParamsError ("Bedrock
doesn't support tool calling without tools= param specified"). Callers like
``PredictStrategy`` pass ``tools=[]`` to signal "tool-free generation"; the
runtime must translate that intent to "omit tools from the request": the
request carries no tools (an empty tuple), and every adapter then leaves the
``tools`` parameter out of the provider call.

These tests pin that behaviour both at the generate() seam and end-to-end
through PredictStrategy.
"""

from typing import Any

import pytest
from pydantic import BaseModel

from nooa import Agent, PredictStrategy, strategy
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse


def _resp(content: Any) -> LLMResponse:
    """Build a minimal LLMResponse for a fake_llm."""
    return LLMResponse(
        raw_response=None,
        content=content,
        tool_calls=[],
        finish_reason="stop",
    )


class _Label(BaseModel):
    label: str


@pytest.mark.asyncio
async def test_generate_empty_tools_list_is_normalized_to_none():
    """generate(tools=[]) must send a request without tools.

    The fake records each request; a tool-free request has ``tools == ()``.
    """
    fake = fake_llm(_resp(_Label(label="x")))

    class A(Agent, llm=fake):
        @strategy(PredictStrategy())
        async def classify(self, text: str) -> _Label:
            """Classify {text}."""
            ...

    agent = A()
    await agent.classify("hello")

    assert fake.requests[-1].tools == (), (
        f"Expected a request without tools, got {fake.requests[-1].tools!r}. "
        "ActorRuntime.generate() must send no tools for an empty tool list so "
        "providers that reject tools=[] (Bedrock) work."
    )


# Non-empty tools paths are exercised end-to-end by the existing CodeAct and
# PurePython strategy tests — those strategies always pass a real tools list
# to generate() and would break if the normalization over-applied.
