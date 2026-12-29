# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cell finishes the call one way, whether it calls ``return_result(x)`` or ends with ``return x``.

Matrix: both forms x {pass, repaired, rejected then retried, exhausted} x both
CodeAct variants. The cell receipt keeps its text, a rejection marks it ERROR,
the cell output is recorded before an exhaustion error is raised, and the
output's value is the accepted (validated) value or nothing when rejected.
"""

import asyncio

import pytest
from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.context_blocks.events import ToolCallEvent
from nooa.errors import GenerationError
from nooa.events import PythonOutput, ResultStatus
from nooa.llm.testing import fake_llm, tool_reply
from nooa.strategies import codeact, codeact_v2
from nooa.strategy_validation import InvariantError

STRATEGIES = [codeact.CodeActStrategy, codeact_v2.CodeActV2]
FORMS = ["return {}", "return_result({})"]


class Pick(BaseModel):
    n: int


def _cell(code, n=0):
    """A scripted cell; ``_agent`` sends it through the strategy's python tool."""
    return code, f"c{n}"


def _replies(strategy_type, cells):
    """The fake LLM's replies: each cell called with the strategy's python tool."""
    name = strategy_type()._python_tool_name()
    return [tool_reply(name, {"code": code}, call_id=call_id) for code, call_id in cells]


def _must_be_even(agent, result, call):
    if result.n % 2:
        raise InvariantError("the number must be even")


def _agent(strategy_type, replies, **config):
    class Picker(Agent):
        @strategy(strategy_type(config=CodeActConfig(postconditions=[_must_be_even], **config)))
        async def pick(self) -> Pick:
            """Pick an even number."""
            ...

    return Picker(llm=fake_llm(*_replies(strategy_type, replies)))


def _cells(agent):
    """The (receipt, output) pair of each execute_python cell, in order."""
    events = list(agent.event_manager.values())
    receipts = [e for e in events if isinstance(e, ToolCallEvent) and e.name != "return_result"]
    outputs = {e.tool_call_id: e for e in events if isinstance(e, PythonOutput)}
    return [(r, outputs.get(r.tool_call_id)) for r in receipts]


def _assert_rejected(receipt, output):
    assert receipt.result.content == codeact._EXECUTE_PYTHON_RECEIPT
    assert receipt.result.result_status == ResultStatus.ERROR
    assert output is not None
    assert output.value is None
    assert output.execution_status == ResultStatus.ERROR
    assert "the number must be even" in output.stderr


def _assert_accepted(receipt, output, value):
    assert receipt.result.content == codeact._EXECUTE_PYTHON_RECEIPT
    assert receipt.result.result_status == ResultStatus.COMPLETE
    assert output.execution_status == ResultStatus.COMPLETE
    assert isinstance(output.value, Pick)
    assert output.value == value


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_accepted_value_is_recorded_unchanged(strategy_type, form):
    agent = _agent(strategy_type, [_cell(form.format("Pick(n=4)"))])
    assert await agent.pick() == Pick(n=4)
    [(receipt, output)] = _cells(agent)
    _assert_accepted(receipt, output, Pick(n=4))


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_repaired_value_records_only_the_replacement(strategy_type, form):
    # The cell gives a dict; validation replaces it with the model.
    agent = _agent(strategy_type, [_cell(form.format("{'n': 4}"))])
    assert await agent.pick() == Pick(n=4)
    [(receipt, output)] = _cells(agent)
    _assert_accepted(receipt, output, Pick(n=4))


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_rejected_value_then_retry(strategy_type, form):
    replies = [_cell(form.format("Pick(n=3)")), _cell(form.format("Pick(n=4)"), 1)]
    agent = _agent(strategy_type, replies)
    assert await agent.pick() == Pick(n=4)
    (r1, o1), (r2, o2) = _cells(agent)
    _assert_rejected(r1, o1)
    assert o1 is not None and "retry 1 of" in o1.stderr
    _assert_accepted(r2, o2, Pick(n=4))


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_exhausted_records_the_output_before_raising(strategy_type, form):
    agent = _agent(strategy_type, [_cell(form.format("Pick(n=3)"))], max_result_retries=0)
    with pytest.raises(GenerationError, match="after 1 attempts"):
        await agent.pick()
    [(receipt, output)] = _cells(agent)
    _assert_rejected(receipt, output)


@pytest.mark.parametrize("strategy_type", STRATEGIES)
async def test_mismatching_return_is_an_ordinary_cell_value(strategy_type):
    replies = [_cell("return 'not a pick'"), _cell("return Pick(n=4)", 1)]
    agent = _agent(strategy_type, replies)
    assert await agent.pick() == Pick(n=4)
    (r1, o1), (r2, o2) = _cells(agent)
    assert r1.result is not None and o1 is not None
    assert r1.result.content == codeact._EXECUTE_PYTHON_RECEIPT
    assert r1.result.result_status == ResultStatus.COMPLETE
    assert o1.value == "not a pick"
    _assert_accepted(r2, o2, Pick(n=4))


class Opaque:
    """A value that neither serializes nor renders: str() and repr() raise."""

    def __init__(self, n):
        self.n = n

    def __eq__(self, other):
        return isinstance(other, Opaque) and other.n == self.n

    __hash__ = None

    def __str__(self):
        raise RuntimeError("no str")

    def __repr__(self):
        raise RuntimeError("no repr")


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_unrenderable_value_still_completes(strategy_type, form):
    # The completion marker is observability only: a value it cannot render
    # must not turn an accepted completion into a failure.
    class Maker(Agent):
        @strategy(strategy_type())
        async def make(self) -> Opaque:
            """Make an opaque value."""
            ...

    code = form.format("Opaque(7)")
    agent = Maker(llm=fake_llm(*_replies(strategy_type, [_cell(code)])))
    assert await agent.make() == Opaque(7)
    [marker] = [
        e
        for e in agent.event_manager.values()
        if isinstance(e, ToolCallEvent) and e.name == "return_result"
    ]
    assert marker.arguments["result"] == "<unserializable Opaque>"


def _cancel(agent, result, call):
    raise asyncio.CancelledError


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_cancel_in_postcondition_keeps_the_cell_output(strategy_type, form):
    class Picker(Agent):
        @strategy(strategy_type(config=CodeActConfig(postconditions=[_cancel])))
        async def pick(self) -> Pick:
            """Pick an even number."""
            ...

    code = "print('working on it')\n" + form.format("Pick(n=4)")
    agent = Picker(llm=fake_llm(*_replies(strategy_type, [_cell(code)])))
    with pytest.raises(asyncio.CancelledError):
        await agent.pick()
    [(receipt, output)] = _cells(agent)
    assert receipt.result.content == codeact._EXECUTE_PYTHON_RECEIPT
    outputs = [
        e
        for e in agent.event_manager.values()
        if isinstance(e, PythonOutput) and e.tool_call_id == receipt.tool_call_id
    ]
    assert outputs == [output]
    assert output.execution_status == ResultStatus.CANCELLED
    assert "working on it" in output.stdout


async def _cancel_while_awaited(agent, result, call):
    await asyncio.sleep(0)
    raise asyncio.CancelledError


@pytest.mark.parametrize("strategy_type", STRATEGIES)
async def test_cancel_in_postcondition_of_return_result_tool_records_a_result(strategy_type):
    """A provider return_result call cancelled in its postcondition never keeps result=None."""

    class Picker(Agent):
        @strategy(strategy_type(config=CodeActConfig(postconditions=[_cancel_while_awaited])))
        async def pick(self) -> Pick:
            """Pick an even number."""
            ...

    reply = tool_reply("return_result", {"result": {"n": 4}}, call_id="rr")
    agent = Picker(llm=fake_llm(reply))
    with pytest.raises(asyncio.CancelledError):
        await agent.pick()
    [event] = [
        e
        for e in agent.event_manager.values()
        if isinstance(e, ToolCallEvent) and e.tool_call_id == "rr"
    ]
    assert event.result is not None
    assert event.result.result_status == ResultStatus.CANCELLED
