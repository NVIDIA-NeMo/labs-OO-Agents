# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``return value`` in a cell runs the method's postconditions, as ``return_result(value)`` does."""

from typing import Annotated

import pytest
from pydantic import AfterValidator

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.context_blocks.events import ToolCallEvent
from nooa.errors import GenerationError
from nooa.events import PythonOutput, ResultStatus
from nooa.interactive import Done, InteractiveAgent
from nooa.llm.testing import fake_llm, tool_reply
from nooa.strategies import codeact, codeact_v2
from nooa.strategy_validation import InvariantError

STRATEGIES = [codeact.CodeActStrategy, codeact_v2.CodeActV2]
FORMS = ["return {}", "return_result({})"]


def _cell(code, n=0):
    """A scripted cell; ``_agent`` sends it through the strategy's python tool."""
    return code, f"c{n}"


def _replies(strategy_type, cells):
    """The fake LLM's replies: each cell called with the strategy's python tool."""
    name = strategy_type()._python_tool_name()
    return [tool_reply(name, {"code": code}, call_id=call_id) for code, call_id in cells]


def _agent(strategy_type, condition, replies, return_type=int, **config):
    class Picker(Agent):
        @strategy(strategy_type(config=CodeActConfig(postconditions=[condition], **config)))
        async def pick(self) -> return_type:
            """Pick an even number."""
            ...

    llm = fake_llm(*_replies(strategy_type, replies))
    return Picker(llm=llm), llm


def _even(seen):
    def must_be_even(agent, result, call):
        seen.append(result)
        if result is not None and result % 2:
            raise InvariantError("the number must be even")

    return must_be_even


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_rejected_value_goes_back_to_the_model(strategy_type, form):
    seen = []
    replies = [_cell("print('work')\n" + form.format(3)), _cell(form.format(4), 1)]
    agent, llm = _agent(strategy_type, _even(seen), replies)

    assert await agent.pick() == 4
    assert seen == [3, 4]
    assert len(llm.requests) == 2
    first = next(e for e in agent.event_manager.values() if isinstance(e, PythonOutput))
    assert first.stdout == "work\n"
    assert "the number must be even" in first.stderr
    assert "retry 1 of" in first.stderr
    assert first.value is None


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("retries", [0, 1])
async def test_rejected_cell_keeps_its_receipt_and_output(strategy_type, retries):
    replies = [_cell("print('work')\nreturn 3"), _cell("return 4", 1)]
    agent, _ = _agent(strategy_type, _even([]), replies, max_result_retries=retries)
    if retries:
        assert await agent.pick() == 4
    else:
        with pytest.raises(GenerationError, match="after 1 attempts"):
            await agent.pick()

    # Nested agent calls may have seen the receipt: only its status may change.
    cell = next(e for e in agent.event_manager.values() if isinstance(e, ToolCallEvent))
    assert cell.result.content == codeact._EXECUTE_PYTHON_RECEIPT
    assert cell.result.result_status == ResultStatus.ERROR
    output = next(e for e in agent.event_manager.values() if isinstance(e, PythonOutput))
    assert output.stdout == "work\n"
    assert "the number must be even" in output.stderr


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_both_forms_share_the_retry_limit(strategy_type, form):
    replies = [_cell(form.format(3), n) for n in range(3)]
    agent, llm = _agent(strategy_type, _even([]), replies, max_result_retries=1)

    with pytest.raises(GenerationError, match="after 2 attempts"):
        await agent.pick()
    assert len(llm.requests) == 2


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_broken_postcondition_is_not_hidden(strategy_type, form):
    def broken(agent, result, call):
        raise KeyError("bug in the check")

    agent, _ = _agent(strategy_type, broken, [_cell(form.format(4))])
    with pytest.raises(RuntimeError, match="postcondition 'broken' failed"):
        await agent.pick()


def _doubled(n):
    return n * 2


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize("form", FORMS)
async def test_value_is_validated_once(strategy_type, form):
    # A validator that changes the value shows how often it ran: both forms
    # validate once, so `return 2` and `return_result(2)` both finish with 4.
    seen = []
    replies = [_cell(form.format(2))]
    return_type = Annotated[int, AfterValidator(_doubled)]
    agent, _ = _agent(strategy_type, _even(seen), replies, return_type=return_type)

    assert await agent.pick() == 4
    assert seen == [4]
    output = next(e for e in agent.event_manager.values() if isinstance(e, PythonOutput))
    assert output.value == 4


async def test_none_method_checks_state_on_return():
    def must_be_saved(agent, result, call):
        if not getattr(agent, "saved", False):
            raise InvariantError("save first")

    replies = [_cell("return None"), _cell("self.saved = True\nreturn None", 1)]
    agent, llm = _agent(codeact.CodeActStrategy, must_be_saved, replies, return_type=None)
    assert await agent.pick() is None
    assert len(llm.requests) == 2


async def test_child_session_cannot_finish_without_a_report():
    code = "from nooa.interactive import Done, TaskResult\n"
    report = (
        "TaskResult(solution_description='did it', evidence='tests pass', how_to_verify='run it')"
    )
    cells = [
        _cell(code + "return Done(explanation='finished')"),
        _cell(code + f"return Done(explanation='finished', result={report})", 1),
    ]
    llm = fake_llm(*_replies(codeact.CodeActStrategy, cells))
    done = await InteractiveAgent(llm=llm).handle_work({"task": ["write the report"]})
    assert isinstance(done, Done)
    assert done.result is not None
    assert len(llm.requests) == 2
