# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A semantic return type needs a strategy that runs its check.

Strategies that never run postconditions (PurePython, Reflexion, Template,
Decide) would skip the semantic check silently; they raise
``SemanticCheckConfigError`` where the method meets the strategy.
"""

import pytest

from nooa import Agent, SemanticCheckConfigError, SemanticType, strategy
from nooa.llm.testing import fake_llm
from nooa.strategies import (
    CodeActStrategy,
    CodeActV2,
    DecideStrategy,
    PredictStrategy,
    ReflexionStrategy,
    TemplateStrategy,
    get_default_strategy,
    set_default_strategy,
)
from nooa.strategies.pure_python import PurePythonStrategy


class Checked(SemanticType):
    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        return None


SKIPPING = [PurePythonStrategy, ReflexionStrategy, TemplateStrategy, DecideStrategy]


@pytest.mark.parametrize("strategy_type", SKIPPING)
def test_agent_method_raises_at_decoration(strategy_type):
    with pytest.raises(SemanticCheckConfigError, match=strategy_type.__name__):

        class Writer(Agent):
            @strategy(strategy_type())
            async def write(self) -> Checked:
                """Write."""
                ...


@pytest.mark.parametrize("strategy_type", SKIPPING)
def test_optional_semantic_type_raises_too(strategy_type):
    with pytest.raises(SemanticCheckConfigError, match="never runs postconditions"):

        class Writer(Agent):
            @strategy(strategy_type())
            async def write(self) -> Checked | None:
                """Write."""
                ...


def test_standalone_function_raises_at_decoration():
    with pytest.raises(SemanticCheckConfigError, match="PurePythonStrategy"):

        @strategy(PurePythonStrategy())
        async def write() -> Checked:
            """Write."""
            ...


@pytest.mark.parametrize("strategy_type", SKIPPING)
def test_plain_return_type_is_unaffected(strategy_type):
    class Writer(Agent):
        @strategy(strategy_type())
        async def write(self) -> str:
            """Write."""
            ...


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2, PredictStrategy])
def test_checking_strategies_are_accepted(strategy_type):
    class Writer(Agent):
        @strategy(strategy_type())
        async def write(self) -> Checked:
            """Write."""
            ...


async def test_default_strategy_is_checked_when_the_call_resolves_it():
    llm = fake_llm("unused")

    class Writer(Agent, llm=llm):
        async def write(self) -> Checked:
            """Write."""
            ...

    previous = get_default_strategy()
    set_default_strategy(PurePythonStrategy())
    try:
        with pytest.raises(SemanticCheckConfigError, match="PurePythonStrategy"):
            await Writer().write()
    finally:
        set_default_strategy(previous)
    assert llm.requests == []


async def test_call_site_strategy_is_checked():
    llm = fake_llm("unused")

    class Writer(Agent, llm=llm):
        @strategy(CodeActStrategy())
        async def write(self) -> Checked:
            """Write."""
            ...

    with pytest.raises(SemanticCheckConfigError, match="PurePythonStrategy"):
        await Writer().write(_strategy=PurePythonStrategy())
    assert llm.requests == []


@pytest.mark.parametrize("strategy_type", SKIPPING)
def test_malformed_semantic_annotation_raises_at_decoration(strategy_type):
    with pytest.raises(TypeError, match="not containers"):

        class Writer(Agent):
            @strategy(strategy_type())
            async def write(self) -> list[Checked]:
                """Write."""
                ...


def test_malformed_semantic_annotation_raises_for_a_standalone_function():
    with pytest.raises(TypeError, match="not containers"):

        @strategy(PurePythonStrategy())
        async def write() -> list[Checked]:
            """Write."""
            ...


async def test_malformed_semantic_annotation_raises_when_the_call_resolves_the_strategy():
    llm = fake_llm("unused")

    class Writer(Agent, llm=llm):
        async def write(self) -> dict[str, Checked]:
            """Write."""
            ...

    previous = get_default_strategy()
    set_default_strategy(PurePythonStrategy())
    try:
        with pytest.raises(TypeError, match="not containers"):
            await Writer().write()
    finally:
        set_default_strategy(previous)
    assert llm.requests == []


def test_unresolvable_forward_reference_is_left_to_the_call():
    class Writer(Agent):
        @strategy(PurePythonStrategy())
        async def write(self) -> "NotDefinedYet":  # noqa: F821  # pyright: ignore[reportUndefinedVariable]
            """Write."""
            ...
