# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Semantic types (nooa.semantic): checks, repair, backstop and type errors."""

import json
from typing import Annotated, Any

import pytest
from pydantic import BaseModel

from nooa import Agent, InvariantError, strategy
from nooa.config import CodeActConfig, PredictConfig
from nooa.errors import ResultValidationLimitExceeded
from nooa.semantic import (
    SemanticCheck,
    SemanticCheckError,
    SemanticContext,
    SemanticGenerationError,
    SemanticRejection,
    SemanticType,
    Source,
    Verdict,
    semantic_type_of,
)
from nooa.strategies import PredictStrategy
from nooa.strategies.base import GenerationStrategy
from nooa.strategies.codeact import CodeActStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

SEEN: list[Any] = []


class Positive(SemanticType):
    """An integer that must be positive; negatives are recovered to their absolute value."""

    n: int

    @classmethod
    async def validate_semantic(cls, value: "Positive", ctx: SemanticContext) -> Verdict:
        SEEN.append((value, ctx))
        if value.n == 0:
            return Verdict.reject("n must not be 0")
        if value.n < 0:
            return Verdict.recover({"n": -value.n}, "made positive")
        if value.n == 13:
            raise KeyError("bug")
        return Verdict.accept()


@pytest.fixture(autouse=True)
def _clear_seen():
    SEEN.clear()


def _ret(result: Any, call_id: str) -> LLMResponse:
    call = ToolCall(id=call_id, name="return_result", arguments=json.dumps({"result": result}))
    return LLMResponse(raw_response=None, content="", tool_calls=[call], finish_reason="tool_calls")


def _code(code: str, call_id: str) -> LLMResponse:
    call = ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))
    return LLMResponse(raw_response=None, content="", tool_calls=[call], finish_reason="tool_calls")


def _text(content: str) -> LLMResponse:
    return LLMResponse(raw_response=None, content=content, tool_calls=[], finish_reason="stop")


_LLM = FakeLLMClient()


def _post_not_seven(agent, result, call):
    if result.n == 7:
        raise InvariantError("7 is not allowed")


class Calc(Agent, llm=_LLM):
    async def real(self, n: int, doc: Annotated[str, Source] = "src") -> Positive:
        return Positive(n=n)

    async def maybe(self, n: int | None) -> Positive | None:
        return None if n is None else Positive(n=n)

    async def plain(self, n: int) -> int:
        return n

    @strategy(CodeActStrategy(config=CodeActConfig(max_result_retries=0)))
    async def gen(self, task: str) -> Positive:
        """Return a positive number."""
        ...

    @strategy(CodeActStrategy(config=CodeActConfig(postconditions=[_post_not_seven])))
    async def gen_post(self, task: str) -> Positive:
        """Return a positive number."""
        ...

    @strategy(PredictStrategy(config=PredictConfig(max_retries=1)))
    async def predict(self, task: str) -> Positive:
        """Return a positive number."""
        ...


# --- methods with real code -------------------------------------------------


@pytest.mark.asyncio
async def test_real_method_accept_and_context():
    agent = Calc()
    assert await agent.real(5, doc="evidence") == Positive(n=5)
    _, ctx = SEEN[0]
    assert ctx.agent is agent and ctx.method_name == "real"
    assert ctx.inputs == {"n": 5, "doc": "evidence"}
    assert ctx.inputs_marked_with(Source) == {"doc": "evidence"}


@pytest.mark.asyncio
async def test_real_method_reject_raises():
    with pytest.raises(SemanticRejection, match="n must not be 0"):
        await Calc().real(0)


@pytest.mark.asyncio
async def test_real_method_recover_replaces_value_and_traces():
    agent = Calc()
    assert await agent.real(-4) == Positive(n=4)
    checks = [e for e in agent.event_manager.values() if isinstance(e, SemanticCheck)]
    assert [(c.type_name, c.verdict, c.reason) for c in checks] == [
        ("Positive", "recover", "made positive")
    ]


@pytest.mark.asyncio
async def test_check_bug_is_semantic_check_error():
    with pytest.raises(SemanticCheckError) as info:
        await Calc().real(13)
    assert isinstance(info.value.__cause__, KeyError)


@pytest.mark.asyncio
async def test_optional_none_is_not_checked():
    agent = Calc()
    assert await agent.maybe(None) is None
    assert SEEN == []
    with pytest.raises(SemanticRejection):
        await agent.maybe(0)


@pytest.mark.asyncio
async def test_no_semantic_type_unchanged():
    assert await Calc().plain(0) == 0
    assert SEEN == []


# --- CodeAct repair ---------------------------------------------------------


@pytest.mark.asyncio
async def test_codeact_rejection_fed_back_then_accepted():
    # max_result_retries=0: a structural failure would end the run, so passing
    # shows that semantic retries use their own budget.
    fake = FakeLLMClient(scripted_responses=[_ret({"n": 0}, "c1"), _ret({"n": 3}, "c2")])
    agent = Calc(llm=fake)
    assert await agent.gen("t") == Positive(n=3)
    assert fake.call_count == 2
    rendered = " ".join(str(e) for e in agent.event_manager.values())
    assert "failed the semantic check of Positive: n must not be 0" in rendered
    assert len(SEEN) == 2  # the backstop did not check again


@pytest.mark.asyncio
async def test_codeact_semantic_budget_exhausted():
    fake = FakeLLMClient(scripted_responses=[_ret({"n": 0}, f"c{i}") for i in range(3)])
    with pytest.raises(SemanticGenerationError, match="after 2 semantic retries"):
        await Calc(llm=fake).gen("t")
    assert fake.call_count == 3


@pytest.mark.asyncio
async def test_codeact_structural_budget_still_applies():
    fake = FakeLLMClient(scripted_responses=[_ret({"n": "x"}, "c1"), _ret({"n": 3}, "c2")])
    with pytest.raises(ResultValidationLimitExceeded):
        await Calc(llm=fake).gen("t")


@pytest.mark.asyncio
async def test_codeact_explicit_return_is_checked():
    fake = FakeLLMClient(
        scripted_responses=[_code("return Positive(n=0)", "c1"), _ret({"n": 2}, "c2")]
    )
    agent = Calc(llm=fake)
    assert await agent.gen("t") == Positive(n=2)
    assert fake.call_count == 2


@pytest.mark.asyncio
async def test_codeact_recover():
    fake = FakeLLMClient(scripted_responses=[_ret({"n": -9}, "c1")])
    assert await Calc(llm=fake).gen("t") == Positive(n=9)


@pytest.mark.asyncio
async def test_codeact_postconditions_still_feed_back():
    fake = FakeLLMClient(scripted_responses=[_ret({"n": 7}, "c1"), _ret({"n": 8}, "c2")])
    agent = Calc(llm=fake)
    assert await agent.gen_post("t") == Positive(n=8)
    assert fake.call_count == 2
    assert "7 is not allowed" in " ".join(str(e) for e in agent.event_manager.values())


# --- Predict repair ---------------------------------------------------------


@pytest.mark.asyncio
async def test_predict_rejection_fed_back_then_accepted():
    # max_retries=1: the semantic retry is not counted as a structural attempt.
    fake = FakeLLMClient(scripted_responses=[_text('{"n": 0}'), _text('{"n": 4}')])
    agent = Calc(llm=fake)
    assert await agent.predict("t") == Positive(n=4)
    assert fake.call_count == 2


@pytest.mark.asyncio
async def test_predict_semantic_budget_exhausted():
    fake = FakeLLMClient(scripted_responses=[_text('{"n": 0}')] * 3)
    with pytest.raises(SemanticGenerationError):
        await Calc(llm=fake).predict("t")


# --- backstop for strategies that do not call accept_result ------------------


class _FixedStrategy(GenerationStrategy):
    def __init__(self, n: int) -> None:
        self.n = n

    async def execute(self, runtime, call):
        return Positive(n=self.n)


class Fixed(Agent, llm=_LLM):
    @strategy(_FixedStrategy(0))
    async def zero(self) -> Positive:
        """Zero."""
        ...

    @strategy(_FixedStrategy(-2))
    async def negative(self) -> Positive:
        """Negative."""
        ...


@pytest.mark.asyncio
async def test_backstop_checks_other_strategies():
    agent = Fixed()
    with pytest.raises(SemanticRejection):
        await agent.zero()
    assert await agent.negative() == Positive(n=2)


# --- type errors ------------------------------------------------------------


class Holder(BaseModel):
    inner: Positive


@pytest.mark.parametrize(
    "tp",
    [dict[str, Positive], list[Positive], Positive | Holder, Holder, list[Positive] | None],
)
def test_nested_semantic_type_is_type_error(tp):
    with pytest.raises(TypeError, match="nests a SemanticType"):
        semantic_type_of(tp)


def test_semantic_type_of_plain_and_optional():
    assert semantic_type_of(Positive) is Positive
    assert semantic_type_of(Positive | None) is Positive
    assert semantic_type_of(Annotated[Positive, "x"]) is Positive
    assert semantic_type_of(int) is None
    assert semantic_type_of(None) is None


def test_nested_semantic_type_fails_at_class_definition():
    with pytest.raises(TypeError, match="nests a SemanticType"):

        class Bad(Agent, llm=_LLM):
            async def items(self) -> list[Positive]:
                return []


def test_sync_semantic_method_fails_at_class_definition():
    with pytest.raises(TypeError, match="is sync"):

        class Bad(Agent, llm=_LLM):
            def value(self) -> Positive:
                return Positive(n=1)


def test_subclass_without_check_is_type_error():
    with pytest.raises(TypeError, match="does not define"):

        class NoCheck(SemanticType):
            x: int

    with pytest.raises(TypeError, match="async classmethod"):

        class SyncCheck(SemanticType):
            x: int

            @classmethod
            def validate_semantic(cls, value, ctx):
                return Verdict.accept()
