# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom's own texts name the configured Python tool (CodeActConfig.python_tool_name)."""

import json

import pytest
from nooa_atom.agent.agent import AtomCodeAct

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall


def _cell(code: str, call_id: str) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(id=call_id, name="run_code", arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
    )


@pytest.mark.asyncio
async def test_description_and_import_hint_name_the_configured_tool():
    llm = FakeLLMClient(
        scripted_responses=[
            _cell("import no_such_task_pkg_xyz", "a"),
            _cell("return_result(1)", "b"),
        ]
    )

    class Worker(Agent, llm=llm):
        @strategy(AtomCodeAct(config=CodeActConfig(python_tool_name="run_code", prefill=None)))
        async def work(self) -> int:
            """Do the work."""
            ...

    agent = Worker()
    try:
        assert await agent.work() == 1
    finally:
        await agent.aclose()

    [tool] = llm.calls[0].tools
    assert tool.name == "run_code"
    assert "run_code runs in Atom's own Python (your thinking environment)" in tool.description
    assert "python_cell runs" not in tool.description
    after_error = "\n".join(str(message.get("content", "")) for message in llm.calls[1].messages)
    assert "run_code runs in Atom's own Python, not the task's" in after_error
    assert "python_cell runs" not in after_error
