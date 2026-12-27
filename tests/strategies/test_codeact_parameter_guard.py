# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CodeAct explains protected parameter names and lets the model recover."""

from contextlib import contextmanager

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.events import PythonOutput
from nooa.llm.testing import fake_llm, tool_reply
from nooa.runtime.execution_namespace import RUNTIME_NAMES, ExecutionNamespace
from nooa.runtime.request_view import request_messages
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.strategies.pure_python import PurePythonStrategy


@pytest.mark.parametrize(
    "strategy_type, tool_name",
    [(CodeActStrategy, "execute_python"), (CodeActV2, "python_cell")],
)
@pytest.mark.parametrize("custom_namespace", [False, True], ids=["default", "legacy-enter"])
async def test_codeact_explains_parameter_names_and_recovers(
    strategy_type, tool_name, custom_namespace
):
    class LegacyNamespace(ExecutionNamespace):
        """A supported extension using the original entry signature."""

        @contextmanager
        def enter(self, values):
            with super().enter(values) as binding:
                yield binding

    namespace = LegacyNamespace(reserved=RUNTIME_NAMES | {"a"}) if custom_namespace else None
    llm = fake_llm(
        tool_reply(tool_name, {"code": "a += 1"}, call_id="cell_0"),
        tool_reply(tool_name, {"code": "result = a + 1\nreturn_result(result)"}, call_id="cell_1"),
    )

    class ParameterAgent(Agent, llm=llm):
        def execution_namespace_for(self, call):
            return namespace if custom_namespace else super().execution_namespace_for(call)

        @strategy(strategy_type(config=CodeActConfig(prefill=None, max_iterations=3)))
        async def increment(self, a: int) -> int:
            """Increment the input by one."""
            ...

    agent = ParameterAgent()
    assert await agent.increment(34) == 35
    assert len(llm.requests) == 2
    errors = [
        event.error
        for event in agent.event_manager.values()
        if isinstance(event, PythonOutput) and event.error
    ]
    assert len(errors) == 1
    assert "'a' is a task parameter and cannot be reassigned or deleted" in str(errors[0])
    assert "store the result under a new name" in str(errors[0])
    messages = request_messages(llm.requests[-1].turns)
    assert any("store the result under a new name" in str(message) for message in messages)
    instructions = " ".join(
        [str(message.get("content", "")) for message in messages if message.get("role") == "system"]
        + [tool.description for tool in llm.requests[-1].tools]
    )
    normalized = " ".join(instructions.split())
    assert "their names cannot be reassigned, so store results under new names" in normalized


async def test_namespace_override_without_binding_keeps_the_guard():
    class NoBindingNamespace(ExecutionNamespace):
        """An override that delegates to the base entry but yields nothing."""

        @contextmanager
        def enter(self, values):
            with super().enter(values):
                yield

    llm = fake_llm(
        tool_reply("execute_python", {"code": "a += 1"}, call_id="cell_0"),
        tool_reply("execute_python", {"code": "return_result(a + 1)"}, call_id="cell_1"),
    )

    class ParameterAgent(Agent, llm=llm):
        def execution_namespace_for(self, call):
            return NoBindingNamespace(reserved=RUNTIME_NAMES | frozenset(call.kwargs))

        @strategy(CodeActStrategy(config=CodeActConfig(prefill=None, max_iterations=3)))
        async def increment(self, a: int) -> int:
            """Increment the input by one."""
            ...

    agent = ParameterAgent()
    assert await agent.increment(34) == 35
    errors = [
        str(event.error)
        for event in agent.event_manager.values()
        if isinstance(event, PythonOutput) and event.error
    ]
    assert len(errors) == 1
    assert "Cannot write or delete reserved runtime global 'a'" in errors[0]


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_parameter_guidance_states_the_rule(strategy_type):
    cell_strategy = strategy_type(config=CodeActConfig())
    if isinstance(cell_strategy, CodeActV2):
        instructions = cell_strategy._build_execute_python_tool().description
    else:
        agent = Agent(llm=fake_llm())
        try:
            instructions = await cell_strategy.strategy_instructions(agent.runtime)
        finally:
            await agent.aclose()
    normalized = " ".join(instructions.split())
    assert (
        "Parameters are pre-loaded; their names cannot be reassigned, "
        "so store results under new names."
    ) in normalized
    assert "sandbox" not in normalized.lower()


async def test_pure_python_parameters_remain_reassignable_and_deletable():
    llm = fake_llm("a += 1\nresult = a\ndel a\nreturn result")

    class ParameterAgent(Agent, llm=llm):
        @strategy(PurePythonStrategy())
        async def increment(self, a: int) -> int:
            """Increment the input by one."""
            ...

    assert await ParameterAgent().increment(34) == 35
    assert len(llm.requests) == 1
