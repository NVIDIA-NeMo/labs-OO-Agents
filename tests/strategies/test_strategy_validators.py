# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Method-local strategy validators (ported from the !444 design).

Preconditions/postconditions live on the strategy *config* (method-local, not an
agent-global hook). A postcondition raises ``InvariantError`` to reject a
type-valid result — routed through the existing return_result validation-retry
channel; any other exception surfaces as an infrastructure error. Preconditions
run before generation and fail fast.
"""

from __future__ import annotations

import asyncio
import json

import pytest

from nooa import Agent, InvariantError, strategy
from nooa.config import CodeActConfig, PredictConfig
from nooa.llm import ToolCall
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.predict import PredictStrategy
from nooa.strategy_validation import normalize_conditions, run_postconditions, run_preconditions


def _return_result_call(result, call_id: str = "call_ret") -> ToolCall:
    return ToolCall(id=call_id, name="return_result", arguments=json.dumps({"result": result}))


def _resp(tool_calls: list) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=tool_calls,
        finish_reason="tool_calls",
    )


_DUMMY_LLM = fake_llm()

# --------------------------------------------------------------------------- #
# unit: strategy_validation helpers
# --------------------------------------------------------------------------- #


def test_normalize_conditions_accepts_callables():
    f = lambda *a: None  # noqa: E731
    assert normalize_conditions("postconditions", [f]) == (f,)
    assert normalize_conditions("postconditions", None) == ()


def test_normalize_conditions_rejects_non_callable():
    with pytest.raises(ValueError):
        normalize_conditions("postconditions", [123])
    with pytest.raises(ValueError):
        normalize_conditions("postconditions", "not-iterable-of-callables")


def test_invariant_error_is_valueerror():
    assert issubclass(InvariantError, ValueError)


async def test_run_postconditions_reraises_invariant_wraps_others():
    def raises_invariant(agent, result, call):
        raise InvariantError("bad")

    with pytest.raises(InvariantError):
        await run_postconditions(object(), 1, object(), [raises_invariant])

    def raises_other(agent, result, call):
        raise KeyError("boom")

    with pytest.raises(RuntimeError):  # non-InvariantError -> infra error
        await run_postconditions(object(), 1, object(), [raises_other])


def test_run_preconditions_passes_agent_and_call():
    seen = {}

    def pre(agent, call):
        seen["agent"], seen["call"] = agent, call

    a, c = object(), object()
    run_preconditions(a, c, [pre])
    assert seen == {"agent": a, "call": c}


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #


def test_config_normalizes_conditions():
    f = lambda *a: None  # noqa: E731
    cfg = CodeActConfig(preconditions=[f], postconditions=[f])
    assert cfg.preconditions == (f,) and cfg.postconditions == (f,)
    with pytest.raises(ValueError):
        CodeActConfig(postconditions=[1])


# --------------------------------------------------------------------------- #
# end-to-end through CodeActStrategy
# --------------------------------------------------------------------------- #


def _post_reject_bad(agent, result, call):
    if result == "bad":
        raise InvariantError("'bad' is not acceptable; return 'good'.")


class _ValidatedAgent(Agent, llm=_DUMMY_LLM):
    @strategy(CodeActStrategy(config=CodeActConfig(postconditions=[_post_reject_bad])))
    async def solve(self, question: str) -> str:
        """Answer {question}."""
        ...


@pytest.mark.asyncio
async def test_postcondition_rejects_then_accepts_on_retry():
    fake = fake_llm(
        _resp([_return_result_call("bad", "c1")]),  # InvariantError -> retry
        _resp([_return_result_call("good", "c2")]),
    )
    agent = _ValidatedAgent(llm=fake)
    assert await agent.solve("q") == "good"
    assert len(fake.requests) == 2  # one retry for the rejected result


@pytest.mark.asyncio
async def test_no_violation_passes_first_try():
    fake = fake_llm(_resp([_return_result_call("good")]))
    agent = _ValidatedAgent(llm=fake)
    assert await agent.solve("q") == "good"
    assert len(fake.requests) == 1


class _PlainAgent(Agent, llm=_DUMMY_LLM):
    @strategy(CodeActStrategy(config=CodeActConfig()))
    async def solve(self, question: str) -> str:
        """Answer {question}."""
        ...


@pytest.mark.asyncio
async def test_no_postconditions_configured_is_unaffected():
    fake = fake_llm(_resp([_return_result_call("bad")]))
    agent = _PlainAgent(llm=fake)
    assert await agent.solve("q") == "bad"  # no postcondition -> no rejection
    assert len(fake.requests) == 1


def _post_buggy(agent, result, call):
    raise TypeError("buggy postcondition")


class _BuggyAgent(Agent, llm=_DUMMY_LLM):
    @strategy(CodeActStrategy(config=CodeActConfig(postconditions=[_post_buggy])))
    async def solve(self, question: str) -> str:
        """Answer {question}."""
        ...


@pytest.mark.asyncio
async def test_buggy_postcondition_surfaces_as_infra_error_not_retry():
    """A postcondition that raises a non-InvariantError must not be swallowed as
    model-correctable feedback (it's an infra/programming error)."""
    fake = fake_llm(_resp([_return_result_call("anything")]))
    agent = _BuggyAgent(llm=fake)
    with pytest.raises(RuntimeError, match="postcondition"):
        await agent.solve("q")
    assert len(fake.requests) == 1  # no spurious retry loop


def _post_cancel(agent, result, call):
    raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_return_result_cancellation_is_reported_to_tool_hook() -> None:
    from nooa.runtime.hooks import set_hooks

    exceptions: list[BaseException | None] = []

    class Hooks:
        def before_tool_execution(self, **kwargs):
            return "return-result-context"

        def after_tool_execution(self, *, context, exception, **kwargs):
            assert context == "return-result-context"
            exceptions.append(exception)

    class CancellingAgent(Agent, llm=_DUMMY_LLM):
        @strategy(CodeActStrategy(config=CodeActConfig(postconditions=[_post_cancel])))
        async def solve(self) -> str:
            """Return a result."""
            ...

    set_hooks(Hooks())  # type: ignore[arg-type]
    try:
        agent = CancellingAgent(llm=fake_llm(_resp([_return_result_call("done")])))
        with pytest.raises(asyncio.CancelledError):
            await agent.solve()
    finally:
        set_hooks(None)

    assert len(exceptions) == 1
    assert isinstance(exceptions[0], asyncio.CancelledError)


async def test_ordered_sync_async_postconditions_and_false_replacement():
    seen = []

    def accept(agent, result, call):
        seen.append(result)

    async def replace(agent, result, call):
        return 0

    assert await run_postconditions(None, 4, None, [accept, replace, accept]) == 0
    assert seen == [4, 0]

    async def broken(agent, result, call):
        raise KeyError("bug")

    with pytest.raises(RuntimeError, match="postcondition") as exc:
        await run_postconditions(None, 4, None, [broken])
    assert isinstance(exc.value.__cause__, KeyError)


async def test_predict_bug_is_not_retried():
    def bug(agent, result, call):
        raise TypeError("broken check")

    fake = fake_llm('{"value": "ok"}')

    class Writer(Agent, llm=fake):
        @strategy(PredictStrategy(config=PredictConfig(postconditions=[bug])))
        async def answer(self) -> str:
            """Answer."""
            ...

    with pytest.raises(RuntimeError, match="postcondition"):
        await Writer().answer()
    assert len(fake.requests) == 1


async def test_sync_postcondition_returning_awaitable():
    async def repaired():
        return "repaired"

    def condition(agent, result, call):
        return repaired()

    assert await run_postconditions(None, "original", None, [condition]) == "repaired"


@pytest.mark.parametrize("strategy_cls", [CodeActStrategy, PredictStrategy])
async def test_async_postcondition_retry_and_replacement(strategy_cls):
    async def reject_or_repair(agent, result, call):
        if result == "bad":
            raise InvariantError("Use good instead")
        return result.strip()

    if strategy_cls is CodeActStrategy:
        config = CodeActConfig(postconditions=[reject_or_repair])
        responses = [_resp([_return_result_call(value)]) for value in ["bad", " good "]]
    else:
        config = PredictConfig(postconditions=[reject_or_repair])
        responses = [json.dumps({"value": value}) for value in ["bad", " good "]]
    fake = fake_llm(*responses)

    class Validated(Agent, llm=fake):
        @strategy(strategy_cls(config=config))
        async def solve(self) -> str:
            """Return a good result."""
            ...

    assert await Validated().solve() == "good"
    assert len(fake.requests) == 2
    assert "Use good instead" in str(fake.requests[1])
