# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token usage is counted once for every model call the runtime makes.

``acall_counting`` adds the reply's usage to the task total for the actor's
call and the summary fork alike.
"""

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import Message
from nooa.llm import Input, LLMRequest, LLMResponse, LLMUsage, Output, OutputLimit, Refused, Text
from nooa.llm.testing import fake_llm
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.runtime.middleware import LLMCallContext
from nooa.runtime.token_usage import acall_counting, get_task_tokens, start_task_tokens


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
    start_task_tokens()
    llm = fake_llm("answer", usage=LLMUsage(input_tokens=120, output_tokens=7))
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))
    await _generate(agent, llm)
    assert get_task_tokens() == {"n_input_tokens": 120, "n_output_tokens": 7}


@pytest.mark.asyncio
async def test_the_cached_summary_fork_is_counted():
    start_task_tokens()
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
        call.response = await acall_counting(
            fake_llm("parent", usage=LLMUsage(input_tokens=100, output_tokens=1)), call.request
        )
        return call

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        await summarizer._pending_task
        assert len(llm.requests) == 1  # the summary fork went to the model
        assert get_task_tokens() == {"n_input_tokens": 400, "n_output_tokens": 21}
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_an_unreported_count_makes_the_task_total_unknown():
    start_task_tokens()
    request = LLMRequest(turns=(Input(parts=("hi",)),))
    await acall_counting(fake_llm("a", usage=LLMUsage(input_tokens=5, output_tokens=2)), request)
    await acall_counting(fake_llm("b", usage=LLMUsage(output_tokens=1)), request)
    # The input of the second call is unknown, so the input total is too.
    assert get_task_tokens() == {"n_input_tokens": None, "n_output_tokens": 3}


class _Cut:
    """An LLM whose call ends with ``error``, the partial response carrying usage."""

    def __init__(self, error):
        self.error = error

    async def acall(self, request):
        raise self.error


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [OutputLimit, Refused])
async def test_a_cut_off_or_refused_reply_counts_its_partial_usage(error_type):
    request = LLMRequest(turns=(Input(parts=("hi",)),))
    partial = await fake_llm("so far", usage=LLMUsage(input_tokens=100, output_tokens=50)).acall(
        request
    )
    error = error_type("stopped", partial=partial)

    start_task_tokens()
    with pytest.raises(error_type) as raised:
        await acall_counting(_Cut(error), request)
    assert raised.value is error
    assert get_task_tokens() == {"n_input_tokens": 100, "n_output_tokens": 50}

    start_task_tokens()
    with pytest.raises(error_type):
        await acall_counting(_Cut(error_type("stopped")), request)  # no partial response
    assert get_task_tokens() == {"n_input_tokens": 0, "n_output_tokens": 0}


class _Replies:
    """An LLM whose call returns ``response`` as it is."""

    def __init__(self, response):
        self.response = response

    async def acall(self, request):
        return self.response


@pytest.mark.asyncio
async def test_a_reply_without_usage_makes_both_totals_unknown():
    start_task_tokens()
    request = LLMRequest(turns=(Input(parts=("hi",)),))
    await acall_counting(fake_llm("a", usage=LLMUsage(input_tokens=5, output_tokens=2)), request)
    reply = LLMResponse(output=Output(parts=(Text(text="b"),)), usage=None, model_name="m")
    await acall_counting(_Replies(reply), request)
    assert get_task_tokens() == {"n_input_tokens": None, "n_output_tokens": None}
