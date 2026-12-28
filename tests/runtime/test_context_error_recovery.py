# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context-window error recovery: the oldest events are archived and the call is retried once.

When the model refuses a request as too long (``ContextExceeded``), the
runtime collapses the oldest events into one placeholder ``Summary`` (no
model call), rebuilds the request and sends it again, once. This works for
every agent, with or without an installed summarizer.
"""

import pytest
from pydantic import BaseModel

from nooa import Agent
from nooa.events import Message, Summary
from nooa.interactive import SummarizationConfig, install_summarizer
from nooa.llm import BadRequest, ContextExceeded, LLMRequest, LLMUsage, Tool
from nooa.llm.estimate import default_estimate
from nooa.llm.testing import FAKE_CAPABILITIES, fake_llm
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.runtime.harness_metrics import harness_metrics_session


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


def _window(tokens):
    return FAKE_CAPABILITIES.model_copy(update={"context_window": tokens})


def _summaries(agent):
    return [event for event in agent.event_manager.values() if isinstance(event, Summary)]


@pytest.mark.asyncio
async def test_without_a_summarizer_the_oldest_events_are_archived_and_retried_once():
    llm = fake_llm(ContextExceeded("too long"), "answer")
    agent = _A(llm=llm)
    assert not getattr(agent, "_summarizers", None)
    for index in range(20):
        agent.event_manager.add(Message(content=f"message {index} " * 50))
    before = len(agent.event_manager.keys())

    with harness_metrics_session() as metrics:
        response, _event_id = await _generate(agent, llm)

    assert response.content == "answer"
    assert len(llm.requests) == 2
    # The archive is a placeholder summary: no model call made it.
    [summary] = _summaries(agent)
    assert summary.summary_text.startswith("context-window API error:")
    assert 1 <= len(summary.children_tags) < before
    assert metrics.context_limits_events_collapsed >= 1
    first, second = (str(request.turns) for request in llm.requests)
    assert "message 0 " in first and "message 0 " not in second


@pytest.mark.asyncio
async def test_the_archive_sheds_down_to_the_target_of_the_usable_window():
    # About 3,000 tokens of request (half of it history) against a target of
    # 60% of 70% of the usable window (10,000 less the reply reserve).
    llm = fake_llm(ContextExceeded("too long"), "answer", capabilities=_window(10_000))
    agent = _A(llm=llm)
    for index in range(30):
        agent.event_manager.add(Message(content=f"message {index} " + "x" * 200))

    await _generate(agent, llm)

    [summary] = _summaries(agent)
    # 70% of the usable window, archived down to 60% of that.
    assert "cap=" in summary.summary_text and "60% utilization" in summary.summary_text
    archived = len(summary.children_tags)
    assert 1 < archived < 30


@pytest.mark.asyncio
async def test_the_archive_is_sized_by_the_prompt_size_the_provider_stated():
    """The estimate can be far below the real prompt (digit-heavy history): the stated size wins."""
    seen = []

    def overflow(request):
        estimated = agent.runtime.estimated_prompt_tokens
        seen.append(estimated)
        raise ContextExceeded("too long", prompt_tokens=estimated * 3)

    llm = fake_llm(overflow, "answer", capabilities=_window(10_000))
    agent = _A(llm=llm)
    for index in range(30):
        agent.event_manager.add(Message(content=f"message {index} " + "x" * 200))

    response, _event_id = await _generate(agent, llm)

    assert response.content == "answer"
    [estimated] = seen
    [summary] = _summaries(agent)
    assert f"total_tokens={estimated * 3:,}" in summary.summary_text
    # Three times the estimate: the events' share is about three times as large,
    # so (nearly) all the history is archived; by the estimate alone, 20 events.
    assert len(summary.children_tags) >= 28


class _Args(BaseModel):
    query: str


def _big_tool() -> Tool:
    """A tool whose description alone is about 5,000 tokens at the default estimate."""
    return Tool(name="lookup", description="d" * 20_000, parameters_model=_Args)


async def _generate_with(agent, llm, tools):
    llm_token = _current_llm_var.set(llm)
    method_token = _current_method_var.set(_A.respond)
    try:
        return await agent.runtime.generate(tools=tools)
    finally:
        _current_llm_var.reset(llm_token)
        _current_method_var.reset(method_token)


@pytest.mark.asyncio
async def test_a_cold_start_shed_counts_the_tools_in_the_estimate():
    """With no usage yet, the shed is sized by the whole request: turns and tools."""
    seen = []

    def overflow(request):
        seen.append((request, agent.runtime.estimated_prompt_tokens))
        raise ContextExceeded("too long")

    llm = fake_llm(overflow, "answer", capabilities=_window(10_000))
    agent = _A(llm=llm)
    for index in range(30):
        agent.event_manager.add(Message(content=f"message {index} " + "x" * 200))

    await _generate_with(agent, llm, (_big_tool(),))

    [(request, estimated)] = seen
    assert request.tools
    turns_only = llm.estimate_tokens(request.turns)
    assert estimated == llm.estimate_tokens(request)
    assert estimated >= turns_only + 5_000
    [summary] = _summaries(agent)
    assert f"total_tokens={estimated:,}" in summary.summary_text


@pytest.mark.asyncio
async def test_estimated_prompt_tokens_before_and_after_a_reply():
    seen = []

    def answer(request):
        seen.append((request, agent.runtime.estimated_prompt_tokens))
        return "answer"

    llm = fake_llm(answer, usage=LLMUsage(input_tokens=1_234))
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello " * 100))
    assert agent.runtime.estimated_prompt_tokens is None  # nothing built yet

    await _generate_with(agent, llm, (_big_tool(),))

    [(request, before)] = seen
    # before the reply: the default (not yet calibrated) estimate of the whole request
    assert before == default_estimate(
        LLMRequest(turns=request.turns, tools=request.tools, output_type=request.output_type)
    )
    assert before > default_estimate(request.turns) + 5_000
    # after it: the count the provider reported
    assert agent.runtime.estimated_prompt_tokens == 1_234


@pytest.mark.asyncio
async def test_an_installed_summarizer_does_not_change_the_recovery():
    llm = fake_llm(ContextExceeded("too long"), "answer", strict=False)
    agent = _A(llm=llm)
    install_summarizer(SummarizationConfig(preserve_recent=2), agent)
    summarizer = agent._summarizers[0]
    for index in range(20):
        agent.event_manager.add(Message(content=f"message {index} " * 50))
    try:
        response, _event_id = await _generate(agent, llm)
    finally:
        await summarizer.aclose()

    assert response.content == "answer"
    assert len(llm.requests) == 2
    [summary] = _summaries(agent)
    assert summary.summary_text.startswith("context-window API error:")


@pytest.mark.asyncio
async def test_a_second_overflow_propagates():
    llm = fake_llm(ContextExceeded("too long"), ContextExceeded("still too long"), "unused")
    agent = _A(llm=llm)
    for index in range(20):
        agent.event_manager.add(Message(content=f"message {index} " * 50))

    with pytest.raises(ContextExceeded, match="still too long"):
        await _generate(agent, llm)
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_an_unknown_window_propagates_the_overflow_after_one_call():
    llm = fake_llm(ContextExceeded("too long"), "unused", capabilities=_window(None))
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))

    with pytest.raises(ContextExceeded):
        await _generate(agent, llm)
    assert len(llm.requests) == 1
    assert _summaries(agent) == []


@pytest.mark.asyncio
async def test_other_failures_are_not_recovered():
    llm = fake_llm(BadRequest("bad"), "unused")
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))

    with pytest.raises(BadRequest):
        await _generate(agent, llm)
    assert len(llm.requests) == 1
    assert _summaries(agent) == []


@pytest.mark.asyncio
async def test_with_middleware_the_window_of_the_called_llm_sizes_the_archive():
    llm = fake_llm(ContextExceeded("too long"), "answer")
    agent = _A(llm=llm)
    for index in range(20):
        agent.event_manager.add(Message(content=f"message {index} " * 50))
    seen = []

    async def record(ctx, nxt):
        seen.append(ctx.event_ids)
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", record)
    response, _event_id = await _generate(agent, llm)

    assert response.content == "answer"
    first, retry = seen
    assert retry != first
    assert len(_summaries(agent)) == 1
