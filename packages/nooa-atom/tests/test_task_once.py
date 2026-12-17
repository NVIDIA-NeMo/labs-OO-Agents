# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom shows its turn method's task text once (``TaskOnce``)."""

import json

from nooa_atom.agent.agent import AtomAgent
from nooa_atom.agent.task_message import TaskOnce

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.events import LLMResponse, Task
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.unifiedllm import FakeLLMClient, ToolCall

MARKER = "Follow the long standing instructions of this method."


def _finish(call_id: str) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=(
            ToolCall(
                id=call_id,
                name="python_cell",
                arguments=json.dumps({"code": "return_result('ok')"}),
            ),
        ),
        finish_reason="tool_calls",
    )


def _agent(calls: int):
    llm = FakeLLMClient(scripted_responses=[_finish(f"c{i}") for i in range(calls)])

    class TurnAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None, task_message=TaskOnce())))
        async def handle(self, text: str) -> str:
            """Follow the long standing instructions of this method."""
            ...

    return TurnAgent(), llm


def _tasks(agent) -> list[str]:
    events = (agent.events.get(tag) for tag in agent.events.keys())
    return [e.prompt for e in events if isinstance(e, Task)]


async def test_the_task_text_is_recorded_on_the_first_turn_only():
    agent, llm = _agent(calls=3)
    for text in ("one", "two", "three"):
        assert await agent.handle(text) == "ok"
    [task] = _tasks(agent)
    assert MARKER in task
    rendered = "\n".join(str(m.get("content", "")) for m in llm.calls[-1].messages)
    assert rendered.count("## Task: handle") == 1


async def test_the_task_text_returns_once_the_earlier_one_is_gone():
    agent, _ = _agent(calls=2)
    await agent.handle("one")
    # A summary replaces the first turn, task prompt included.
    tags = agent.events.keys()
    agent.events.collapse(tags[0], tags[-1], "Earlier turn: answered ok.")
    await agent.handle("two")
    [task] = _tasks(agent)
    assert MARKER in task


def test_atoms_turn_method_uses_it():
    config = AtomAgent.handle._strategy_override.config
    assert isinstance(config.task_message, TaskOnce)
