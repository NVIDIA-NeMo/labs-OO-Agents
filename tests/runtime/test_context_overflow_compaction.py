# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context overflow: the summarizer compacts the history and the call is sent once more.

When the model refuses a request as too long (``ContextExceeded``), the
runtime asks the agent's summarizer for a forced compaction, rebuilds the
request from the compacted history and sends it again, once. Without a
summarizer there is no recovery: the error propagates.
"""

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
    assert len(adapter.main_sizes) == 2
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
