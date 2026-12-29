# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cell's ``return x`` is validated once: single-use values are consumed only once."""

import io

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.events import PythonOutput, ResultStatus
from nooa.llm.testing import fake_llm, tool_reply
from nooa.strategies import codeact, codeact_v2

STRATEGIES = [codeact.CodeActStrategy, codeact_v2.CodeActV2]


def _cell(strategy_type, code, n=0):
    name = strategy_type()._python_tool_name()
    return tool_reply(name, {"code": code}, call_id=f"c{n}")


def _agent(strategy_type, return_type, replies, postconditions=()):
    class Picker(Agent):
        @strategy(strategy_type(config=CodeActConfig(postconditions=list(postconditions))))
        async def pick(self) -> return_type:  # pyright: ignore[reportInvalidTypeForm]
            """Pick some numbers."""
            ...

    return Picker(llm=fake_llm(*replies))


def _outputs(agent):
    return [e for e in agent.event_manager.values() if isinstance(e, PythonOutput)]


@pytest.mark.parametrize("strategy_type", STRATEGIES)
@pytest.mark.parametrize(
    "code",
    ["return iter([1, 2])", "return (n for n in [1, 2])", "return map(int, ['1', '2'])"],
)
async def test_single_use_return_is_consumed_once(strategy_type, code):
    agent = _agent(strategy_type, list[int], [_cell(strategy_type, code)])
    assert await agent.pick() == [1, 2]
    [output] = _outputs(agent)
    assert output.execution_status == ResultStatus.COMPLETE
    assert output.value == [1, 2]


@pytest.mark.parametrize("strategy_type", STRATEGIES)
async def test_postconditions_see_the_consumed_value(strategy_type):
    seen = []

    def record(agent, result, call):
        seen.append(result)

    agent = _agent(
        strategy_type, list[int], [_cell(strategy_type, "return iter([1, 2])")], [record]
    )
    assert await agent.pick() == [1, 2]
    assert seen == [[1, 2]]


@pytest.mark.parametrize("strategy_type", STRATEGIES)
async def test_file_like_return_is_not_read(strategy_type):
    code = "import io\nf = io.StringIO('data')\nreturn f"
    agent = _agent(strategy_type, io.StringIO, [_cell(strategy_type, code)])
    result = await agent.pick()
    assert isinstance(result, io.StringIO)
    assert result.read() == "data"
