# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context overflow: the summarizer compacts the history and the call is sent once more.

When the model refuses a request as too long (``ContextExceeded``), the
runtime asks the agent's summarizer for a forced compaction, rebuilds the
request from the compacted history and sends it again, once. Without a
summarizer there is no recovery: the error propagates.
"""

import asyncio
import re

import pytest

from nooa import Agent
from nooa.events import Message
from nooa.interactive import SummarizationConfig, install_summarizer
from nooa.llm import BadRequest, ContextExceeded
from nooa.llm.testing import fake_llm
from nooa.runtime.actor import _current_llm_var, _current_method_var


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


class _Summarizer:
    """Stands in for an installed summarizer: only ``compact_now`` is used."""

    def __init__(self, compact_now):
        self.compact_now = compact_now


def _text(request) -> str:
    return str(request.turns)


@pytest.mark.asyncio
async def test_without_a_summarizer_the_overflow_propagates_after_one_call():
    llm = fake_llm(ContextExceeded("too long"), "unused")
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))

    with pytest.raises(ContextExceeded):
        await _generate(agent, llm)
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_other_failures_are_not_recovered():
    llm = fake_llm(BadRequest("bad"), "unused")
    agent = _A(llm=llm)
    compactions = []

    async def compact_now():
        compactions.append(True)
        return True

    agent._summarizers = [_Summarizer(compact_now)]
    with pytest.raises(BadRequest):
        await _generate(agent, llm)
    assert compactions == []


@pytest.mark.asyncio
async def test_the_summarizer_compacts_and_the_rebuilt_request_is_sent_once_more():
    llm = fake_llm(ContextExceeded("too long"), "answer")
    agent = _A(llm=llm)
    for index in range(4):
        agent.event_manager.add(Message(content=f"old message {index}"))
    old = [key for key, _event in agent.event_manager.items()]
    agent.event_manager.add(Message(content="recent message"))

    async def compact_now():
        agent.event_manager.collapse(old[0], old[-1], "SUMMARY OF OLD MESSAGES")
        return True

    agent._summarizers = [_Summarizer(compact_now)]
    response, _event_id = await _generate(agent, llm)

    assert response.content == "answer"
    assert len(llm.requests) == 2
    first, second = (_text(request) for request in llm.requests)
    assert "old message 0" in first and "SUMMARY OF OLD MESSAGES" not in first
    assert "old message 0" not in second and "SUMMARY OF OLD MESSAGES" in second
    assert "recent message" in second


@pytest.mark.asyncio
async def test_a_second_overflow_propagates():
    llm = fake_llm(ContextExceeded("too long"), ContextExceeded("still too long"), "unused")
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))
    compactions = []

    async def compact_now():
        compactions.append(True)
        return True

    agent._summarizers = [_Summarizer(compact_now)]
    with pytest.raises(ContextExceeded, match="still too long"):
        await _generate(agent, llm)
    assert compactions == [True]
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_nothing_to_compact_propagates_the_overflow():
    llm = fake_llm(ContextExceeded("too long"), "unused")
    agent = _A(llm=llm)

    async def compact_now():
        return False

    agent._summarizers = [_Summarizer(compact_now)]
    with pytest.raises(ContextExceeded):
        await _generate(agent, llm)
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_a_real_summarizer_compacts_on_overflow():
    llm = fake_llm(ContextExceeded("too long"), '{"value": "SUMMARY OF OLD MESSAGES"}', "answer")
    agent = _A(llm=llm)
    install_summarizer(SummarizationConfig(preserve_recent=2), agent)
    summarizer = agent._summarizers[0]
    for index in range(4):
        agent.event_manager.add(Message(content=f"old message {index}"))
    agent.event_manager.add(Message(content="recent message"))
    # Kept as they are: the recent message and the live-context snapshot
    # the first request recorded.
    try:
        response, _event_id = await _generate(agent, llm)
    finally:
        await summarizer.aclose()

    assert response.content == "answer"
    assert len(llm.requests) == 3
    retried = _text(llm.requests[-1])
    assert "old message 0" not in retried
    assert "SUMMARY OF OLD MESSAGES" in retried
    assert "recent message" in retried


class _SizeLimitedAdapter:
    """A model that refuses any request longer than ``limit`` characters.

    The window it reports matches (about 4 characters a token), so the
    summarizer can size its own requests.
    """

    connection_settings = ()  # it makes no connections

    def __init__(self, limit: int, *, known_window: bool = True) -> None:
        from nooa.llm.testing import FAKE_CAPABILITIES

        self.limit = limit
        self.max_output_tokens = None
        window = limit // 4 if known_window else None
        self.capabilities = FAKE_CAPABILITIES.model_copy(update={"context_window": window})
        self.summary_texts: list[str] = []
        self.main_sizes: list[int] = []
        self.summary_sizes: list[int] = []

    async def asend(self, request):
        from nooa.llm import LLMResponse, Output, Text

        size = len(_text(request))
        summary = request.output_type is not None
        (self.summary_sizes if summary else self.main_sizes).append(size)
        if summary:
            self.summary_texts.append(_text(request))
        if size > self.limit:
            raise ContextExceeded(f"{size} characters > {self.limit}")
        if summary:
            parsed = request.output_type(value="SHORT SUMMARY")
            text = parsed.model_dump_json()
        else:
            parsed, text = None, "answer"
        return LLMResponse(
            output=Output(parts=(Text(text=text),)),
            parsed=parsed,
            model_name="size-limited",
        )

    def send(self, request):  # pragma: no cover - async only
        raise NotImplementedError


async def _overflowing_history_run(adapter):
    from nooa.llm import LLM

    llm = LLM(adapter, model="size-limited")
    agent = _A(llm=llm)
    install_summarizer(SummarizationConfig(preserve_recent=2), agent)
    summarizer = agent._summarizers[0]
    for index in range(30):
        agent.event_manager.add(Message(content=f"message {index} " + "x" * 1000))
    try:
        response, _ = await _generate(agent, llm)
    finally:
        await summarizer.aclose()
    return agent, response


@pytest.mark.asyncio
async def test_a_history_too_long_for_one_summary_is_compacted_in_passes():
    adapter = _SizeLimitedAdapter(limit=20_000)
    agent, response = await _overflowing_history_run(adapter)

    assert response.content == "answer"
    # The main call: refused once, then sent once more after the compaction.
    # The retried reply reports no usage, so its estimated size can start a
    # proactive summary that reuses the parent request (a third, larger one).
    assert len(adapter.main_sizes) in (2, 3)
    assert adapter.main_sizes[0] > adapter.limit >= adapter.main_sizes[1]
    # Several summary requests, each within the window (the whole history in
    # one request would have been refused too), and no event left out of them.
    assert len(adapter.summary_sizes) >= 2
    assert max(adapter.summary_sizes) <= adapter.limit
    assert not any("older event(s) omitted" in text for text in adapter.summary_texts)
    summarized = "".join(adapter.summary_texts)
    assert all(f"message {index} " in summarized for index in range(28))


@pytest.mark.asyncio
async def test_with_an_unknown_window_a_refused_summary_is_retried_with_half():
    adapter = _SizeLimitedAdapter(limit=20_000, known_window=False)
    _, response = await _overflowing_history_run(adapter)

    assert response.content == "answer"
    assert len(adapter.main_sizes) == 2
    # The first summary request (everything) is refused; it is split until
    # the parts fit.
    assert adapter.summary_sizes[0] > adapter.limit
    assert adapter.summary_sizes[-1] <= adapter.limit
    assert len(adapter.summary_sizes) <= 6  # bounded passes


def _stub_forced_summaries(summarizer):
    """Replace the summary requests: each summary keeps the FACT words its source had."""
    sources = []

    async def forced(text, start, end):
        sources.append((start, end, text))
        facts = sorted(set(re.findall(r"FACT[\w-]*", text)))
        return f"SUMMARY{len(sources)} " + " ".join(facts) + " " + "y" * 200

    summarizer._forced_summary = forced
    return sources


@pytest.mark.asyncio
async def test_a_forced_compaction_never_collapses_part_of_a_tool_call_turn():
    from nooa.context_blocks.events import ToolCallEvent, ToolResult
    from nooa.llm import ToolCall
    from nooa.llm_types import LLMResponse as StoredResponse

    agent = _A(llm=fake_llm("unused"))
    install_summarizer(SummarizationConfig(preserve_recent=2), agent)
    summarizer = agent._summarizers[0]
    sources = _stub_forced_summaries(summarizer)

    def add_turn(call_id):
        turn = StoredResponse(
            parts=(ToolCall(id=call_id, name="python_cell", arguments="{}"),),
            finish_reason="tool_calls",
        )
        agent.event_manager.add(turn)
        agent.event_manager.add(
            ToolCallEvent(
                tool_call_id=call_id,
                llm_response_id=turn.id,
                name="python_cell",
                arguments={},
                result=ToolResult(tool_call_id=call_id, content=f"FACT-{call_id}"),
            )
        )

    try:
        # The kept events (the last two) hold the tool call of the response
        # before them: nothing can be collapsed.
        add_turn("a")
        agent.event_manager.add(Message(content="recent"))
        before = list(agent.event_manager.keys())
        assert await summarizer.compact_now() is False
        assert list(agent.event_manager.keys()) == before and sources == []

        # A whole turn before the kept events is summarized with its result.
        agent.event_manager.add(Message(content="recent 2"))
        agent.event_manager.add(Message(content="recent 3"))
        assert await summarizer.compact_now() is True
        [(_, _, text)] = sources
        assert "FACT-a" in text
    finally:
        await summarizer.aclose()


@pytest.mark.asyncio
async def test_each_forced_summary_covers_exactly_the_events_it_replaces():
    agent = _A(llm=fake_llm("unused"))
    install_summarizer(SummarizationConfig(preserve_recent=1), agent)
    summarizer = agent._summarizers[0]
    for index in range(4):
        agent.event_manager.add(Message(content=f"FACT{index} " + "x" * 200))
    summarizer._input_token_budget = lambda: 100
    summarizer._input_token_counter = lambda: lambda text: len(text) // 4
    sources = _stub_forced_summaries(summarizer)
    try:
        await summarizer.compact_now()
    finally:
        await summarizer.aclose()

    assert sources
    assert not any("omitted" in text for _, _, text in sources)
    # A fact is gone from the history only if a summary that replaced it kept it.
    history = " ".join(str(event) for event in agent.event_manager.values())
    assert all(f"FACT{index}" in history for index in range(4))


@pytest.mark.asyncio
async def test_applying_a_finished_summary_counts_as_a_compaction():
    agent = _A(llm=fake_llm("unused"))
    install_summarizer(SummarizationConfig(preserve_recent=2), agent)
    summarizer = agent._summarizers[0]
    for index in range(3):
        agent.event_manager.add(Message(content=f"old message {index}"))
    tags = [tag for tag, _event in agent.event_manager.items()]

    async def finished():
        return None

    summarizer._pending_task = asyncio.ensure_future(finished())
    await summarizer._pending_task
    summarizer._pending_range = (tags[0], tags[1])
    summarizer._pending_summary = "SUMMARY OF OLD MESSAGES"
    if hasattr(summarizer, "_pending_source"):
        summarizer._pending_source = tuple(
            (tag, event.id) for tag, event in list(agent.event_manager.items())[:2]
        )
    try:
        # Two events are left, which the forced compaction keeps as they are.
        assert await summarizer.compact_now() is True
    finally:
        await summarizer.aclose()
    assert "SUMMARY OF OLD MESSAGES" in str(list(agent.event_manager.items()))
