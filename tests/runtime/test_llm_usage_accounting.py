# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token usage is counted once for every model call the runtime makes.

The ``LLM`` adds the reply's usage to the task total for the actor's call
and the summary fork alike.
"""

import contextvars

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import Message
from nooa.llm import Input, LLMRequest, LLMUsage, counting_usage
from nooa.llm.testing import fake_llm
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.runtime.middleware import LLMCallContext
from nooa.runtime.token_usage import get_task_tokens, start_task_tokens


class _A(Agent):
    async def respond(self) -> str:
        """Respond."""
        ...


async def _generate(agent, llm):
    llm_token = _current_llm_var.set(llm)
    method_token = _current_method_var.set(_A.respond)
    try:
        return await agent.runtime.generate()
    finally:
        _current_llm_var.reset(llm_token)
        _current_method_var.reset(method_token)


@pytest.mark.asyncio
async def test_a_call_through_generate_is_counted_once():
    llm = fake_llm("answer", usage=LLMUsage(input_tokens=120, output_tokens=7))
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))
    with counting_usage() as usage:
        await _generate(agent, llm)
    assert usage.as_dict() == {"input_tokens": 120, "output_tokens": 7}


@pytest.mark.asyncio
async def test_the_cached_summary_fork_is_counted():
    agent = Agent(llm=fake_llm())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    llm = fake_llm("the summary", usage=LLMUsage(input_tokens=300, output_tokens=20))
    ctx = LLMCallContext(
        request=LLMRequest(turns=(Input(parts=("facts",)),)),
        client=llm,
        event_ids=frozenset(event.id for event in agent.event_manager.values()),
    )

    async def dispatch(call):
        # The parent's own call, counted as the actor counts it.
        call.response = await fake_llm(
            "parent", usage=LLMUsage(input_tokens=100, output_tokens=1)
        ).acall(call.request)
        return call

    try:
        with counting_usage() as usage:
            await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
            await summarizer._pending_task
        assert len(llm.requests) == 1  # the summary fork went to the model
        assert usage.as_dict() == {"input_tokens": 400, "output_tokens": 21}
    finally:
        await agent.aclose()


def test_the_deprecated_task_token_helpers_still_count():
    with pytest.deprecated_call():
        start_task_tokens()
    fake_llm("a", usage=LLMUsage(input_tokens=5, output_tokens=2)).call(
        LLMRequest(turns=(Input(parts=("hi",)),))
    )
    with pytest.deprecated_call():
        assert get_task_tokens() == {"n_input_tokens": 5, "n_output_tokens": 2}


def test_the_deprecated_task_counter_keeps_the_enclosing_counters_active():
    with counting_usage() as outer:
        with pytest.deprecated_call():
            start_task_tokens()
        fake_llm("a", usage=LLMUsage(input_tokens=5, output_tokens=2)).call(
            LLMRequest(turns=(Input(parts=("hi",)),))
        )
        with pytest.deprecated_call():
            assert get_task_tokens() == {"n_input_tokens": 5, "n_output_tokens": 2}
    assert outer.as_dict() == {"input_tokens": 5, "output_tokens": 2}


def test_a_new_task_counter_replaces_the_previous_one():
    """A task counter started inside a ``counting_usage`` block outlives it and replaces the earlier one."""
    from nooa.llm.usage import _active

    def call() -> None:
        fake_llm("a", usage=LLMUsage(input_tokens=5, output_tokens=2)).call(
            LLMRequest(turns=(Input(parts=("hi",)),))
        )

    def run() -> tuple[dict[str, int | None], int, dict[str, int]]:
        with pytest.deprecated_call():
            start_task_tokens()
        with counting_usage() as block:
            with pytest.deprecated_call():
                start_task_tokens()
            call()
        with pytest.deprecated_call():
            tokens = get_task_tokens()
        return tokens, len(_active.get()), block.as_dict()

    tokens, active, block = contextvars.Context().run(run)
    assert tokens == {"n_input_tokens": 5, "n_output_tokens": 2}
    assert active == 0
    assert block == {"input_tokens": 5, "output_tokens": 2}
