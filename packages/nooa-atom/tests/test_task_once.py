# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom shows its turn method's task text once (``once_per_prompt``).

Every call records its ``Task``; Atom's view leaves a repeated one out of a
request while an identical earlier one is still in the history.
"""

import json
from types import SimpleNamespace

from nooa_atom.agent.base import _ATOM_VIEW
from nooa_atom.agent.prefill import NotificationPrefill
from nooa_atom.agent.task_message import once_per_prompt

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.config.strategy_config import Prefill
from nooa.default_context_view import CodeActV2View
from nooa.events import LLMResponse, Task
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.unifiedllm import FakeLLMClient, ToolCall

MARKER = "Follow the long standing instructions of this method."
HEADER = "## Task: handle"
# Run in a cell: collapse everything before the newest Task (the earlier turns).
COLLAPSE_EARLIER_TURNS = """
tags = self.events.keys()
starts = [i for i, t in enumerate(tags) if type(self.events.get(t)).__name__ == "Task"]
self.events.collapse(tags[0], tags[starts[-1] - 1], "Earlier turn: answered ok.")
print("collapsed")
"""


def _cell(call_id: str, code: str) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=(
            ToolCall(id=call_id, name="python_cell", arguments=json.dumps({"code": code})),
        ),
        finish_reason="tool_calls",
    )


def _finish(call_id: str) -> LLMResponse:
    return _cell(call_id, "return_result('ok')")


class _TagSpy(CodeActV2):
    """CodeActV2 that keeps each call's ``task_tag``."""

    tags: list = []

    async def execute(self, runtime, call):
        try:
            return await super().execute(runtime, call)
        finally:
            _TagSpy.tags.append(call.task_tag)


def _agent(responses, view=_ATOM_VIEW):
    llm = FakeLLMClient(scripted_responses=responses)

    class TurnAgent(Agent, llm=llm):
        @strategy(_TagSpy(config=CodeActConfig(prefill=None)), context_view=view)
        async def handle(self, text: str) -> str:
            """Follow the long standing instructions of this method."""
            ...

    return TurnAgent(), llm


def _tasks(agent) -> list[str]:
    events = (agent.events.get(tag) for tag in agent.events.keys())
    return [e.prompt for e in events if isinstance(e, Task)]


def _rendered(request) -> str:
    return "\n".join(str(m.get("content", "")) for m in request.messages)


async def test_a_repeated_task_renders_once_while_the_first_is_visible():
    agent, llm = _agent([_finish(f"c{i}") for i in range(3)])
    for text in ("one", "two", "three"):
        assert await agent.handle(text) == "ok"
    tasks = _tasks(agent)
    assert len(tasks) == 3 and all(MARKER in task for task in tasks)
    for request in llm.calls:
        assert _rendered(request).count(HEADER) == 1


async def test_every_call_records_its_task_and_task_tag():
    _TagSpy.tags = []
    seen = []
    agent, _ = _agent([_finish(f"c{i}") for i in range(3)])
    # nooa-memory resets its per-task recall on this notification.
    agent.event_manager.on("Task", seen.append)
    for text in ("one", "two", "three"):
        await agent.handle(text)
    assert len(_TagSpy.tags) == 3 and None not in _TagSpy.tags
    assert len(set(_TagSpy.tags)) == 3
    assert all(isinstance(agent.events.get(tag), Task) for tag in _TagSpy.tags)
    assert len(seen) == 3


async def test_the_text_returns_on_the_next_request_once_the_earlier_task_is_gone():
    agent, llm = _agent([_finish("c0"), _cell("c1", COLLAPSE_EARLIER_TURNS), _finish("c2")])
    await agent.handle("one")
    # Turn two: the first request shows turn one's Task only; the cell then
    # removes turn one (as a summary at BeforeTurn would) mid-invocation.
    assert await agent.handle("two") == "ok"
    first, after = llm.calls[1], llm.calls[2]
    assert _rendered(first).count(HEADER) == 1
    assert "Earlier turn: answered ok." in _rendered(after)
    assert _rendered(after).count(HEADER) == 1
    assert MARKER in _rendered(after)


async def test_a_view_without_the_rule_renders_every_task():
    agent, llm = _agent([_finish(f"c{i}") for i in range(2)], view=CodeActV2View())
    await agent.handle("one")
    await agent.handle("two")
    assert _rendered(llm.calls[-1]).count(HEADER) == 2


def test_only_identical_tasks_repeat():
    a, b = Task(prompt="same"), Task(prompt="same")
    other = Task(prompt="other")
    with_image = Task(prompt="same", images=[{"type": "image", "data": "x"}])
    assert once_per_prompt([a, other, b, with_image]) == (a, other, with_image)


def test_atoms_view_applies_the_rule():
    first, again = Task(prompt="same"), Task(prompt="same")
    owner = SimpleNamespace(event_manager=SimpleNamespace(values=lambda: [first, again]))
    assert tuple(_ATOM_VIEW.history(owner, None)) == (first,)


def test_atoms_prefill_satisfies_the_prefill_protocol():
    assert isinstance(NotificationPrefill(), Prefill)
