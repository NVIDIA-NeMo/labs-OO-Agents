# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every core config model resolves through ``nooa.config.effective`` (#698).

The same method > instance > class > defaults precedence and owner scoping as
``tests/config/test_effective.py`` checks for ``TruncationConfig`` and package
models, for the strategy, summarizer and execution configs.
"""

import warnings
from typing import Any

import pytest
from pydantic import BaseModel

from nooa import Agent, CodeActStrategy, PredictStrategy, strategy
from nooa.agents import MethodSummarizer, TokenBudgetSummarizer
from nooa.config import (
    CodeActConfig,
    ExecutionConfig,
    MethodSummarizerConfig,
    PredictConfig,
    ReflexionConfig,
    TokenBudgetConfig,
    TruncationConfig,
    effective,
    merge_config,
)
from nooa.strategies.reflexion import ReflexionStrategy
from nooa.unifiedllm import FakeLLMClient

# (model, field the class and method levels set, field the instance level sets)
# and three values: class, instance, method. None of them changes how the
# probe method below runs.
MODELS: list[tuple[type[BaseModel], str, str | None, tuple[Any, Any, Any]]] = [
    (CodeActConfig, "max_retries", "max_consecutive_text_only", (5, 6, 7)),
    (PredictConfig, "max_error_chars", "max_param_chars", (11, 22, 33)),
    (ReflexionConfig, "max_iterations", "max_tokens", (4, 55, 6)),
    (TokenBudgetConfig, "max_tokens", "preserve_recent", (1_111, 22, 3_333)),
    (MethodSummarizerConfig, "min_events", "target_chars", (4, 555, 6)),
    (ExecutionConfig, "max_nesting_depth", None, (50, 60, 70)),
]
IDS = [model.__name__ for model, *_ in MODELS]


def _read(model: type[BaseModel], a: str, b: str | None, agent: Any = None) -> tuple[Any, Any]:
    config = effective(model, agent)
    return getattr(config, a), getattr(config, b) if b else None


def _agent(model, *, cls=None, inst=None, method=None):
    llm = FakeLLMClient.with_tool_call(
        "execute_python", {"code": "return_result(probe())"}, strict_exhaustion=True
    )
    cls_kwargs: dict[str, Any] = {} if cls is None else {"configs": [cls]}
    method_kwargs: dict[str, Any] = {} if method is None else {"configs": [method]}
    inst_kwargs: dict[str, Any] = {} if inst is None else {"configs": [inst]}

    class Probe(Agent, llm=llm, **cls_kwargs):
        async def implemented(self, probe: Any) -> Any:
            return probe()

        @strategy(CodeActStrategy(), **method_kwargs)
        async def generated(self, probe: object) -> Any:
            """Call probe() and return its result."""
            ...

    return Probe(**inst_kwargs)


def _levels(model, a, b, values):
    cls_value, inst_value, method_value = values
    inst_field = b or a
    return (
        model(**{a: cls_value}),
        model(**{inst_field: inst_value}),
        model(**{a: method_value}),
    )


@pytest.mark.parametrize(("model", "a", "b", "values"), MODELS, ids=IDS)
def test_outside_any_agent_it_is_the_defaults(model, a, b, values):
    # CodeActConfig's prefill default is built per instance: compare the rest.
    assert effective(model).model_dump(exclude={"prefill"}) == model().model_dump(
        exclude={"prefill"}
    )
    assert effective(model) is effective(model)


@pytest.mark.parametrize(("model", "a", "b", "values"), MODELS, ids=IDS)
async def test_class_then_instance_then_method(model, a, b, values):
    cls, inst, method = _levels(model, a, b, values)
    agent = _agent(model, cls=cls, inst=inst, method=method)
    default = model()
    probe = lambda: _read(model, a, b)  # noqa: E731
    try:
        # Instance over class: b (or a) from the instance, a from the class.
        expected_agent = (values[0], values[1]) if b else (values[1], None)
        assert await agent.implemented(probe) == expected_agent
        assert _read(model, a, b, agent) == expected_agent
        # Method over instance, only inside that method.
        expected_method = (values[2], values[1] if b else None)
        assert await agent.generated(probe) == expected_method
        assert await agent.implemented(probe) == expected_agent
        assert _read(model, a, b) == (getattr(default, a), getattr(default, b) if b else None)
    finally:
        await agent.aclose()


@pytest.mark.parametrize(("model", "a", "b", "values"), MODELS, ids=IDS)
async def test_another_agent_inside_a_method_gets_its_own_config(model, a, b, values):
    cls, inst, method = _levels(model, a, b, values)
    parent = _agent(model, inst=inst, method=method)
    child = _agent(model, cls=cls)
    plain = _agent(model)
    default = model()
    seen: list[Any] = []

    def probe() -> Any:
        seen.extend(_read(model, a, b, agent) for agent in (child, plain))
        return _read(model, a, b, parent)

    try:
        expected_parent = (values[2], values[1] if b else None)
        assert await parent.generated(probe) == expected_parent
        assert seen == [
            (values[0], getattr(default, b) if b else None),
            (getattr(default, a), getattr(default, b) if b else None),
        ]
    finally:
        for agent in (parent, child, plain):
            await agent.aclose()


@pytest.mark.parametrize(("model", "a", "b", "values"), MODELS, ids=IDS)
def test_merge_with_is_a_deprecated_merge_config(model, a, b, values):
    base, override, _ = _levels(model, a, b, values)
    with pytest.warns(DeprecationWarning, match="merge_config"):
        merged = base.merge_with(override)
    assert merged == merge_config(base, override)


def test_truncation_merge_with_is_deprecated():
    base = TruncationConfig(placeholder_chars=10)
    with pytest.warns(DeprecationWarning, match="merge_config"):
        assert base.merge_with(None) is base


# --- strategies -------------------------------------------------------------


@pytest.mark.parametrize(
    ("make", "model"),
    [
        (CodeActStrategy, CodeActConfig),
        (PredictStrategy, PredictConfig),
        (lambda config=None: ReflexionStrategy(config=config), ReflexionConfig),
    ],
    ids=["codeact", "predict", "reflexion"],
)
def test_a_strategy_outside_any_agent_is_its_own_config_or_the_defaults(make, model):
    assert make().config is effective(model)
    own = model(max_tokens=123)
    assert make(config=own).config is own
    # A config with no explicit fields overrides nothing.
    assert make(config=model()).config is effective(model)


async def test_a_strategys_own_config_is_the_most_specific_level():
    llm = FakeLLMClient.with_tool_call(
        "execute_python", {"code": "return_result(probe())"}, strict_exhaustion=True
    )
    own = CodeActStrategy(config=CodeActConfig(max_retries=9))

    class Probe(Agent, llm=llm, configs=[CodeActConfig(max_retries=4, max_tool_calls=40)]):
        @strategy(own, configs=[CodeActConfig(max_retries=8, max_consecutive_text_only=7)])
        async def generated(self, probe: object) -> Any:
            """Call probe() and return its result."""
            ...

    agent = Probe(configs=[CodeActConfig(cell_timeout=12.0)])

    def probe() -> Any:
        config = own.config
        assert config == effective(CodeActConfig)  # one config in force
        return (
            config.max_retries,
            config.max_consecutive_text_only,
            config.cell_timeout,
            config.max_tool_calls,
        )

    try:
        assert await agent.generated(probe) == (9, 7, 12.0, 40)
        assert own.config.max_retries == 9  # outside the call: own over the defaults
        assert own.config.max_tool_calls is None
    finally:
        await agent.aclose()


async def test_a_strategy_read_in_another_agents_call_skips_that_method_level():
    llm = FakeLLMClient.with_tool_call(
        "execute_python", {"code": "return_result(probe())"}, strict_exhaustion=True
    )
    predict = PredictStrategy(PredictConfig(max_retries=2))

    class Parent(Agent, llm=llm, configs=[PredictConfig(max_error_chars=5)]):
        @strategy(CodeActStrategy(), configs=[PredictConfig(max_param_chars=6)])
        async def generated(self, probe: object) -> Any:
            """Call probe() and return its result."""
            ...

    parent = Parent()

    def probe() -> Any:
        config = predict.config  # the running agent's levels, then its own
        return config.max_retries, config.max_error_chars, config.max_param_chars

    try:
        assert await parent.generated(probe) == (2, 5, 6)
    finally:
        await parent.aclose()


# --- summarizers ------------------------------------------------------------


class _Host(Agent, llm=FakeLLMClient([]), configs=[TokenBudgetConfig(max_tokens=7)]):
    pass


class _ClassBudget(TokenBudgetSummarizer, configs=[TokenBudgetConfig(preserve_recent=3)]):
    pass


async def test_a_summarizer_reads_its_own_levels_not_its_parents():
    host = _Host()
    try:
        summarizer = TokenBudgetSummarizer.install(host)
        assert summarizer.config is effective(TokenBudgetConfig)
        assert summarizer.config.max_tokens == TokenBudgetConfig().max_tokens

        configured = _ClassBudget.install(host, config=TokenBudgetConfig(max_tokens=500))
        assert (configured.config.max_tokens, configured.config.preserve_recent) == (500, 3)
        assert configured.config is effective(TokenBudgetConfig, configured)

        # Setting config replaces the instance level; the class level stays under it.
        configured.config = TokenBudgetConfig(target_chars=9)
        assert configured.config == TokenBudgetConfig(target_chars=9, preserve_recent=3)

        method = MethodSummarizer.install(host, config=MethodSummarizerConfig(min_events=5))
        assert method.config.min_events == 5
        assert method.config.exclude_root is True
    finally:
        await host.aclose()


# --- execution --------------------------------------------------------------


class _Shallow(Agent, llm=FakeLLMClient([]), execution=ExecutionConfig(max_nesting_depth=1)):
    async def outer(self) -> str:
        return await self.inner()

    async def inner(self) -> str:
        return "done"


class _ShallowChild(_Shallow):
    pass


async def test_execution_is_a_class_level_config_inherited_by_subclasses():
    agent = _ShallowChild()
    try:
        assert agent._execution_config is effective(ExecutionConfig, agent)
        assert agent._execution_config.max_nesting_depth == 1
        with pytest.raises(RuntimeError, match="maximum nesting depth"):
            await agent.outer()
    finally:
        await agent.aclose()


async def test_an_instance_configs_execution_overrides_the_class():
    agent = _Shallow(configs=[ExecutionConfig(max_nesting_depth=5)])
    try:
        assert await agent.outer() == "done"
    finally:
        await agent.aclose()


def test_execution_and_configs_execution_on_one_class_is_an_error():
    with pytest.raises(ValueError, match="twice"):

        class _Twice(
            Agent,
            llm=FakeLLMClient([]),
            execution=ExecutionConfig(max_nesting_depth=2),
            configs=[ExecutionConfig(max_nesting_depth=3)],
        ):
            pass


def test_no_deprecated_merge_with_on_the_core_paths():
    # Building agents and strategies reads configs without the deprecated API.
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        agent = _Shallow(truncation=TruncationConfig(placeholder_chars=10))
        assert agent._truncation.placeholder_chars == 10
