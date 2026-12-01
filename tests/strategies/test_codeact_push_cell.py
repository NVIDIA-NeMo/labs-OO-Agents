# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``Agent.push_cell`` runs a runtime-written cell in the agent's CodeAct loop.

A pushed cell runs before the loop's next model call, in push order, through
the prefill path: a call the model did not make, with the cell's output as its
tool result. A function is asked for the code when the cell is about to run;
``None`` writes no cell. With no loop running, a pushed cell waits for the
next call. A CodeAct method called from a cell leaves pushed cells to the
agent's outer loop. No queues are involved.
"""

import json

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.context_blocks.events import ToolCallEvent
from nooa.events import PythonOutput
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall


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


def _agent(*responses: LLMResponse):
    llm = FakeLLMClient(scripted_responses=list(responses), strict_exhaustion=True)

    class Worker(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def work(self) -> str:
            """Do the work."""
            ...

        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def inner(self) -> str:
            """Do a part of the work."""
            ...

    return Worker(), llm


def _events(agent):
    return [agent.events.get(tag) for tag in agent.events.keys()]


def _pushed_calls(agent) -> list[ToolCallEvent]:
    return [
        e
        for e in _events(agent)
        if isinstance(e, ToolCallEvent) and (e.metadata or {}).get("prefill_type") == "pushed"
    ]


def _request_text(llm, index: int) -> str:
    return "\n".join(str(m.get("content", "")) for m in llm.calls[index].messages)


async def test_a_cell_pushed_with_no_loop_runs_at_the_start_of_the_next_call():
    agent, llm = _agent(_finish("c1"))
    agent.push_cell("print('PUSHED-' + 'ONE')")

    assert await agent.work() == "ok"

    [call] = _pushed_calls(agent)
    assert call.arguments == {"code": "print('PUSHED-' + 'ONE')"}
    [output] = [e for e in _events(agent) if isinstance(e, PythonOutput)][:1]
    assert output.tool_call_id == call.tool_call_id
    assert output.result_of == call.id  # shown as the call's tool result
    assert "PUSHED-ONE" in _request_text(llm, 0)
    assert len(llm.calls) == 1


async def test_a_cell_pushed_during_a_cell_runs_before_the_next_model_call():
    agent, llm = _agent(
        _cell("c1", "self.push_cell(\"print('PUSHED-' + 'TWO')\")\nprint('first cell')"),
        _finish("c2"),
    )

    assert await agent.work() == "ok"

    [call] = _pushed_calls(agent)
    events = _events(agent)
    first_output = next(e for e in events if isinstance(e, PythonOutput) and e.tool_call_id == "c1")
    assert events.index(call) > events.index(first_output)
    assert "PUSHED-TWO" not in _request_text(llm, 0)
    assert "PUSHED-TWO" in _request_text(llm, 1)


async def test_a_function_is_asked_for_the_code_when_the_cell_runs():
    agent, llm = _agent(_finish("c1"))
    asked = []

    def nothing_to_show():
        asked.append("asked")
        return None

    agent.push_cell(nothing_to_show)
    assert asked == []  # not before the cell is about to run

    assert await agent.work() == "ok"

    assert asked == ["asked"]
    assert _pushed_calls(agent) == []
    assert not [e for e in _events(agent) if isinstance(e, PythonOutput) and e.tool_call_id != "c1"]


async def test_two_pushed_cells_run_in_push_order():
    agent, llm = _agent(_finish("c1"))
    agent.push_cell("first_value = 1\nprint('FIRST')")
    agent.push_cell(lambda: "print('SECOND', first_value + 1)")

    assert await agent.work() == "ok"

    calls = _pushed_calls(agent)
    assert [c.arguments["code"] for c in calls] == [
        "first_value = 1\nprint('FIRST')",
        "print('SECOND', first_value + 1)",
    ]
    text = _request_text(llm, 0)
    assert text.index("FIRST") < text.index("SECOND 2")


async def test_a_nested_codeact_method_leaves_pushed_cells_to_the_outer_loop():
    agent, llm = _agent(
        _cell("outer1", "self.push_cell(\"print('PUSHED-' + 'OUTER')\")\nawait self.inner()"),
        _finish("inner1"),  # the nested inner() call
        _finish("outer2"),
    )

    assert await agent.work() == "ok"

    [call] = _pushed_calls(agent)
    events = _events(agent)
    inner_output = next(
        e for e in events if isinstance(e, PythonOutput) and e.tool_call_id == "inner1"
    )
    assert events.index(call) > events.index(inner_output)
    assert "PUSHED-OUTER" not in _request_text(llm, 1)  # the inner loop's model call
    assert "PUSHED-OUTER" in _request_text(llm, 2)


async def test_a_raising_function_is_recorded_and_the_loop_goes_on():
    agent, llm = _agent(_finish("c1"))

    def broken():
        raise RuntimeError("no code today")

    agent.push_cell(broken)
    agent.push_cell("print('AFTER-' + 'BROKEN')")

    assert await agent.work() == "ok"

    assert "Pushed cell error: no code today" in _request_text(llm, 0)
    assert "AFTER-BROKEN" in _request_text(llm, 0)


def test_push_cell_rejects_other_values():
    agent, _ = _agent()
    try:
        agent.push_cell(42)  # type: ignore[arg-type]
    except TypeError as error:
        assert "str or a function" in str(error)
    else:
        raise AssertionError("push_cell accepted an int")
