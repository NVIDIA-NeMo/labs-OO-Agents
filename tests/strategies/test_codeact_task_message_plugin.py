# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CodeActConfig.task_message``: a plugin decides the task message of a call."""

import json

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


def _agent(plugin, calls: int):
    llm = FakeLLMClient(scripted_responses=[_finish(f"c{i}") for i in range(calls)])

    class TurnAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None, task_message=plugin)))
        async def handle(self, text: str) -> str:
            """Follow the long standing instructions of this method."""
            ...

    return TurnAgent(), llm


def _tasks(agent) -> list[str]:
    events = (agent.events.get(tag) for tag in agent.events.keys())
    return [e.prompt for e in events if isinstance(e, Task)]


class _Replace:
    def get_text(self, call, text, runtime):
        return f"Short task for {call.method_name}."


class _Skip:
    def get_text(self, call, text, runtime):
        return None


class _Record:
    def __init__(self):
        self.seen = []

    def get_text(self, call, text, runtime):
        self.seen.append((call.method_name, text))
        return text


async def test_without_a_plugin_every_call_records_the_task_prompt():
    agent, _ = _agent(None, calls=2)
    await agent.handle("one")
    await agent.handle("two")
    tasks = _tasks(agent)
    assert len(tasks) == 2
    assert all(MARKER in task and "would recurse" in task for task in tasks)


async def test_a_plugin_receives_the_built_prompt_and_may_keep_it():
    plugin = _Record()
    agent, _ = _agent(plugin, calls=1)
    await agent.handle("one")
    [(method, text)] = plugin.seen
    assert method == "handle" and MARKER in text
    assert _tasks(agent) == [text]


async def test_a_plugin_may_replace_the_task_prompt():
    agent, llm = _agent(_Replace(), calls=1)
    await agent.handle("one")
    assert _tasks(agent) == ["Short task for handle."]
    assert "Short task for handle." in str(llm.calls[0].messages)


async def test_a_plugin_may_record_no_task_message():
    agent, llm = _agent(_Skip(), calls=1)
    assert await agent.handle("one") == "ok"
    assert _tasks(agent) == []
    assert "## Task: handle" not in str(llm.calls[0].messages)
