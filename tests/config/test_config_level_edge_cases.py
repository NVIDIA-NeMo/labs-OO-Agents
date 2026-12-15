# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Edge cases of the config levels: single models, empty overrides, subclasses, nested defaults."""

from typing import Any

import pytest
from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.agents import SummarizationAgent, TokenBudgetSummarizer
from nooa.config import FormatConfig, TruncationConfig, effective
from nooa.config.execution_config import ExecutionConfig
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.config.truncation_config import DEFAULT_TRUNCATION_CONFIG
from nooa.strategies.base import GenerationStrategy
from nooa.unifiedllm import FakeLLMClient


def test_a_single_model_as_class_configs_is_one_config():
    class Single(Agent, llm=FakeLLMClient([]), configs=ExecutionConfig(max_nesting_depth=5)):
        pass

    assert Single()._execution_config.max_nesting_depth == 5


def test_an_empty_execution_config_overrides_nothing():
    class Empty(Agent, llm=FakeLLMClient([]), execution=ExecutionConfig()):
        pass

    assert Empty()._execution_config == ExecutionConfig()


def test_an_explicit_override_keeps_the_nested_defaults_outside_an_agent():
    override = TruncationConfig(event_format=FormatConfig(max_string=20))
    seen = effective(TruncationConfig, override=override)
    assert seen.event_format.max_string == 20
    assert seen.event_format.max_length == DEFAULT_TRUNCATION_CONFIG.event_format.max_length
    assert seen.event_format.max_depth == DEFAULT_TRUNCATION_CONFIG.event_format.max_depth


def test_an_override_that_holds_the_defaults_is_returned_as_is():
    class _Plain(BaseModel):
        a: int = 1
        b: int = 2

    override = _Plain(a=5)
    assert effective(_Plain, override=override) is override


@pytest.mark.asyncio
async def test_a_method_level_nesting_depth_applies_to_its_own_guard():
    llm = FakeLLMClient.with_tool_call("return_result", {"result": "done"})

    class Guarded(Agent, llm=llm, execution=ExecutionConfig(max_nesting_depth=1)):
        async def outer(self) -> str:
            return await self.inner()

        @strategy(configs=[ExecutionConfig(max_nesting_depth=2)])
        async def inner(self) -> str: ...

    assert await Guarded().outer() == "done"


class _Required(BaseModel):
    budget: int


@pytest.mark.asyncio
async def test_a_strategy_config_with_required_fields_is_used_as_is():
    class OwnConfigStrategy(GenerationStrategy):
        name = "OWN_CONFIG"
        traceable = False
        requires_lock = False

        def __init__(self) -> None:
            self._config = _Required(budget=3)

        @property
        def default_context_view(self) -> Any:
            from nooa.default_context_view import ManagedContextView

            return ManagedContextView()

        async def execute(self, runtime: Any, call: Any) -> Any:
            return effective(_Required).budget

    class Uses(Agent, llm=FakeLLMClient([])):
        @strategy(OwnConfigStrategy())
        async def run(self) -> int: ...

    assert await Uses().run() == 3


def _parent() -> Agent:
    class Parent(Agent, llm=FakeLLMClient([])):
        pass

    return Parent()


def test_a_subclass_config_given_to_install_is_the_config_in_force():
    class Budget(TokenBudgetConfig):
        pass

    summarizer = TokenBudgetSummarizer.install(_parent(), config=Budget(max_tokens=500))
    assert summarizer.config.max_tokens == 500
    assert isinstance(summarizer.config, Budget)


def test_a_wrong_config_type_given_to_install_is_refused():
    with pytest.raises(TypeError, match="TokenBudgetConfig"):
        TokenBudgetSummarizer.install(_parent(), config=ExecutionConfig(max_nesting_depth=2))


def test_assigning_config_keeps_the_class_level_fields_it_does_not_set():
    class ClassLevel(TokenBudgetSummarizer, configs=[TokenBudgetConfig(target_chars=1234)]):
        pass

    summarizer = ClassLevel.install(_parent())
    summarizer.config = TokenBudgetConfig(max_tokens=500)
    assert summarizer.config.max_tokens == 500
    assert summarizer.config.target_chars == 1234


def test_an_untyped_config_set_before_init_is_kept():
    class Preset(SummarizationAgent):
        def __init__(self, agent: Agent, **kwargs: Any) -> None:
            self.config = {"target_chars": 99}
            super().__init__(agent, **kwargs)

    assert Preset(_parent()).config == {"target_chars": 99}
    assert Preset(_parent(), config=None).config is None
