# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model failures end a strategy's call at once: the strategy does not retry them.

The ``LLM`` class already retried the retryable ones. Only a cut-off reply
(``OutputLimit``) is handled by the loop strategy that can go on from it.
"""

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.errors import SummarizationError
from nooa.llm import (
    AuthError,
    BadRequest,
    ConfigError,
    ContextExceeded,
    LLMResponse,
    LLMUsage,
    MediaRejected,
    ModelError,
    Output,
    OutputLimit,
    RateLimited,
    Refused,
    Text,
    ToolCall,
    Transient,
)
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse as StoredTurn
from nooa.runtime.actor import REFUSED_MARKER
from nooa.strategies._llm_errors import TERMINAL_LLM_ERRORS
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.strategies.pure_python import PurePythonStrategy


def test_every_model_failure_is_terminal():
    assert TERMINAL_LLM_ERRORS == (ModelError, SummarizationError)
    for error in (
        ContextExceeded,
        AuthError,
        ConfigError,
        BadRequest,
        MediaRejected,
        Refused,
        RateLimited,
        Transient,
    ):
        assert issubclass(error, TERMINAL_LLM_ERRORS)


def _strategy(strategy_type):
    if strategy_type is PurePythonStrategy:
        return PurePythonStrategy(max_retries=3)
    return strategy_type(config=CodeActConfig(prefill=False, max_retries=3))


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2, PurePythonStrategy])
@pytest.mark.parametrize("error_type", [BadRequest, MediaRejected, Refused, AuthError])
async def test_a_terminal_failure_is_raised_after_one_request(strategy_type, error_type):
    failure = error_type("the provider rejected the request")
    llm = fake_llm(failure, "unused", "unused", "unused")

    class A(Agent):
        @strategy(_strategy(strategy_type))
        async def run(self) -> int:
            """Return 7."""
            ...

    agent = A(llm=llm)
    try:
        with pytest.raises(error_type) as caught:
            await agent.run()
        assert caught.value is failure
        assert len(llm.requests) == 1
    finally:
        await agent.aclose()


def _cut_off(text: str) -> OutputLimit:
    partial = LLMResponse(output=Output(parts=(Text(text=text),)), model_name="fake")
    return OutputLimit("the reply reached its ceiling", partial=partial)


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_codeact_keeps_a_cut_off_reply_and_asks_the_model_to_go_on(strategy_type):
    answer = Output(parts=(ToolCall(id="c1", name="return_result", arguments='{"result": 7}'),))
    llm = fake_llm(_cut_off("Part one of the plan"), answer)

    class A(Agent):
        @strategy(_strategy(strategy_type))
        async def run(self) -> int:
            """Return 7."""
            ...

    agent = A(llm=llm)
    try:
        assert await agent.run() == 7
        stored = [
            event
            for event in agent.event_manager.values()
            if isinstance(event, StoredTurn) and event.finish_reason == "length"
        ]
        assert [event.content for event in stored] == ["Part one of the plan"]
        assert len(llm.requests) == 2
        assert "Part one of the plan" in repr(llm.requests[1].turns)
    finally:
        await agent.aclose()


async def test_pure_python_ends_the_call_on_a_cut_off_reply():
    failure = _cut_off("x = ")
    llm = fake_llm(failure, "unused")

    class A(Agent):
        @strategy(_strategy(PurePythonStrategy))
        async def run(self) -> int:
            """Return 7."""
            ...

    agent = A(llm=llm)
    try:
        with pytest.raises(OutputLimit) as caught:
            await agent.run()
        assert caught.value is failure
        assert len(llm.requests) == 1
    finally:
        await agent.aclose()


async def test_a_refused_reply_is_stored_as_a_marker_with_its_usage():
    partial = LLMResponse(
        output=Output(parts=(Text(text="I can't help with that"),)),
        usage=LLMUsage(input_tokens=200, output_tokens=12),
        model_name="fake",
    )
    failure = Refused("content_filter", partial=partial)
    llm = fake_llm(failure, "unused")

    class A(Agent):
        @strategy(_strategy(CodeActV2))
        async def run(self) -> int:
            """Return 7."""
            ...

    agent = A(llm=llm)
    try:
        with pytest.raises(Refused):
            await agent.run()
        [stored] = [e for e in agent.event_manager.values() if isinstance(e, StoredTurn)]
        assert stored.finish_reason == "stop"
        assert stored.content == REFUSED_MARKER
        assert (stored.usage.input_tokens, stored.usage.output_tokens) == (200, 12)
    finally:
        await agent.aclose()
