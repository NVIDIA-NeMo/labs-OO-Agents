# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CodeActConfig.repeat_task_prompt=False`` shows a method's task text once.

A method that runs once per turn records its full task prompt on the first
call. Later calls record a one-line reminder while the full prompt is still in
the transcript, and the full prompt again once it is gone.
"""

import json

import pytest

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


def _agent(repeat: bool, calls: int):
    llm = FakeLLMClient(scripted_responses=[_finish(f"c{i}") for i in range(calls)])

    class TurnAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None, repeat_task_prompt=repeat)))
        async def handle(self, text: str) -> str:
            """Follow the long standing instructions of this method."""
            ...

    return TurnAgent(), llm


def _tasks(agent) -> list[str]:
    events = (agent.events.get(tag) for tag in agent.events.keys())
    return [e.prompt for e in events if isinstance(e, Task)]


async def test_default_repeats_the_full_task_prompt():
    agent, _ = _agent(repeat=True, calls=2)
    await agent.handle("one")
    await agent.handle("two")
    tasks = _tasks(agent)
    assert len(tasks) == 2
    assert all(MARKER in task for task in tasks)


async def test_a_later_call_records_a_one_line_reminder():
    agent, llm = _agent(repeat=False, calls=3)
    for text in ("one", "two", "three"):
        await agent.handle(text)
    first, second, third = _tasks(agent)
    assert MARKER in first
    for later in (second, third):
        assert MARKER not in later
        assert later.startswith("## Task: handle")
        assert "same task" in later.lower()
        assert len(later) < len(first)
    # The model's last request holds the full text once and the reminders after it.
    rendered = "\n".join(str(m.get("content", "")) for m in llm.calls[-1].messages)
    assert rendered.count("## Task: handle\n\n" + MARKER) == 1
    assert rendered.count("(the same task as above, for the new input below)") == 2


async def test_the_full_prompt_returns_once_the_earlier_one_is_gone():
    agent, _ = _agent(repeat=False, calls=2)
    await agent.handle("one")
    # A summary replaces the first turn, task prompt included.
    tags = agent.events.keys()
    agent.events.collapse(tags[0], tags[-1], "Earlier turn: answered ok.")
    await agent.handle("two")
    (task,) = _tasks(agent)
    assert MARKER in task


@pytest.mark.parametrize("repeat", [True, False])
async def test_the_first_call_always_records_the_full_prompt(repeat):
    agent, _ = _agent(repeat=repeat, calls=1)
    await agent.handle("one")
    (task,) = _tasks(agent)
    assert MARKER in task and "would recurse" in task
