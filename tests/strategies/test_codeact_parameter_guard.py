# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CodeAct explains protected parameter names and lets the model recover."""

import json
from contextlib import contextmanager

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.events import PythonOutput
from nooa.runtime.execution_namespace import RUNTIME_NAMES, ExecutionNamespace
from nooa.runtime.sandbox.cell_core import run_cell_source
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.strategies.pure_python import PurePythonStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall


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
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id=f"cell_{index}", name=tool_name, arguments=json.dumps({"code": code})
                    )
                ],
                finish_reason="tool_calls",
            )
            for index, code in enumerate(["a += 1", "result = a + 1\nreturn_result(result)"])
        ],
        strict_exhaustion=True,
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
    assert llm.call_count == 2
    errors = [
        event.error
        for event in agent.event_manager.values()
        if isinstance(event, PythonOutput) and event.error
    ]
    assert len(errors) == 1
    assert "'a' is a task parameter and cannot be reassigned" in str(errors[0])
    assert "store the result under a new name" in str(errors[0])
    assert any("store the result under a new name" in str(message) for message in llm.last_messages)
    instructions = " ".join(
        [
            str(message.get("content", ""))
            for message in llm.last_messages
            if message.get("role") == "system"
        ]
        + [tool.description for tool in llm.last_tools or []]
    )
    normalized = " ".join(instructions.split())
    assert "In-process cells reject reassignment of parameter names" in normalized
    assert "Store results under new names." in normalized


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
@pytest.mark.parametrize("backend", ["inprocess", "sandbox"])
async def test_parameter_guidance_scopes_the_guard_to_inprocess(strategy_type, backend):
    cell_strategy = strategy_type(config=CodeActConfig(execution_backend=backend))
    if isinstance(cell_strategy, CodeActV2):
        instructions = cell_strategy._build_execute_python_tool().description
    else:
        agent = Agent(llm=FakeLLMClient())
        try:
            instructions = await cell_strategy.strategy_instructions(agent.runtime)
        finally:
            await agent.aclose()
    assert (
        "In-process cells reject reassignment of parameter names; "
        "sandbox cells do not enforce this restriction."
    ) in " ".join(instructions.split())
    assert "Store results under new names." in instructions


@pytest.mark.parametrize(
    "source, expected",
    [("a += 1\nreturn a", 35), ("del a\nreturn 'a' in globals()", False)],
)
async def test_sandbox_cell_core_does_not_enforce_the_parameter_guard(source, expected):
    namespace = {"a": 34}
    result = await run_cell_source(source, namespace)
    assert result.error is None
    assert result.returned_value == expected


async def test_pure_python_parameters_remain_reassignable_and_deletable():
    llm = FakeLLMClient.with_code_responses(["a += 1\nresult = a\ndel a\nreturn result"])

    class ParameterAgent(Agent, llm=llm):
        @strategy(PurePythonStrategy())
        async def increment(self, a: int) -> int:
            """Increment the input by one."""
            ...

    assert await ParameterAgent().increment(34) == 35
    assert llm.call_count == 1
