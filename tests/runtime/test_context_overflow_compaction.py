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

    async def compact_now(*, drop_media=False):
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

    async def compact_now(*, drop_media=False):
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

    async def compact_now(*, drop_media=False):
        compactions.append(drop_media)
        return True

    agent._summarizers = [_Summarizer(compact_now)]
    with pytest.raises(ContextExceeded, match="still too long"):
        await _generate(agent, llm)
    assert compactions == [False]  # an overflow keeps the kept attachments
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_nothing_to_compact_propagates_the_overflow():
    llm = fake_llm(ContextExceeded("too long"), "unused")
    agent = _A(llm=llm)

    async def compact_now(*, drop_media=False):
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


# --- A refused attachment (MediaRejected) takes the same path -----------------
#
# A provider that cannot read an attachment in the history (an image URL that
# expired, a file it cannot open) refuses every request that still carries it.
# The runtime treats it like an overflow: the summarizer compacts the older
# history from text, the stale attachment leaves with it, the recent events it
# keeps lose their attachments (a note in each event's text says so), and the
# request is sent once more. An overflow keeps the recent attachments.

PNG_BAD = b"\x89PNG-expired-image"
PNG_OK = b"\x89PNG-fine-image"


def _media_parts(request) -> list:
    """Every media part a request sends: in the turns and in tool results."""
    from nooa.llm import ToolResult as WireToolResult
    from nooa.media import Audio, File, Image, Video

    media = (Image, Audio, Video, File)
    found = []
    for turn in request.turns:
        for part in getattr(turn, "parts", ()):
            items = part.content if isinstance(part, WireToolResult) else (part,)
            found.extend(item for item in items if isinstance(item, media))
    return found


class _RejectsOneImageAdapter:
    """A model that refuses any request carrying the ``bad`` image, like an expired URL.

    Main requests answer ``"answer"``; summary requests (they have an output
    type) answer a summary. Every request is recorded.
    """

    connection_settings = ()  # it makes no connections

    def __init__(self, bad, *, overflow_first: bool = False) -> None:
        from nooa.llm.testing import FAKE_CAPABILITIES

        self.bad_url = bad.data_url
        self.overflow_first = overflow_first
        self.max_output_tokens = None
        self.capabilities = FAKE_CAPABILITIES
        self.main_requests: list = []
        self.summary_requests: list = []
        self.rejected = 0

    async def asend(self, request):
        from nooa.llm import LLMResponse, MediaRejected, Output, Text

        summary = request.output_type is not None
        (self.summary_requests if summary else self.main_requests).append(request)
        if not summary and self.overflow_first:
            self.overflow_first = False
            raise ContextExceeded("too long")
        if any(getattr(item, "data_url", None) == self.bad_url for item in _media_parts(request)):
            self.rejected += 1
            raise MediaRejected("failed to download image")
        if summary:
            parsed = request.output_type(value="SUMMARY OF OLD EVENTS")
            text = parsed.model_dump_json()
        else:
            parsed, text = None, "answer"
        return LLMResponse(
            output=Output(parts=(Text(text=text),)),
            parsed=parsed,
            model_name="rejects-one-image",
        )

    def send(self, request):  # pragma: no cover - async only
        raise NotImplementedError


def _image_task(prompt: str, image):
    from nooa.events import Task
    from nooa.runtime.media_capture import media_to_content_block

    return Task(prompt=prompt, images=[media_to_content_block(image)])


def _image_output(stdout: str, image):
    """A cell's output with an image from ``show()`` (a screenshot, say)."""
    from nooa.events import PythonOutput, ResultStatus
    from nooa.runtime.media_capture import media_to_content_block

    return PythonOutput(
        tool_call_id="call_1",
        execution_status=ResultStatus.COMPLETE,
        execution_count=1,
        stdout=stdout,
        images=[media_to_content_block(image)],
    )


NOTE = "[1 attachment removed: the provider could not read an attachment]"


def _rejecting_agent(preserve_recent=2, overflow_first=False, **config):
    from nooa.agents import TokenBudgetSummarizer
    from nooa.llm import LLM
    from nooa.media import Image

    bad = Image.from_bytes(PNG_BAD, media_type="image/png")
    adapter = _RejectsOneImageAdapter(bad, overflow_first=overflow_first)
    llm = LLM(adapter, model="rejects-one-image")
    agent = _A(llm=llm)
    install_summarizer(SummarizationConfig(preserve_recent=preserve_recent, **config), agent)
    summarizer = agent._summarizers[0]
    assert isinstance(summarizer, TokenBudgetSummarizer)
    return agent, llm, adapter, bad, summarizer


@pytest.mark.asyncio
async def test_an_old_rejected_image_is_compacted_away_and_the_retry_succeeds():
    agent, llm, adapter, bad, summarizer = _rejecting_agent()
    agent.event_manager.add(_image_task("look at this old picture", bad))
    for index in range(3):
        agent.event_manager.add(Message(content=f"old message {index}"))
    agent.event_manager.add(Message(content="recent message"))
    try:
        response, _event_id = await _generate(agent, llm)
    finally:
        await summarizer.aclose()

    assert response.content == "answer"
    # Refused once with the image; compacted; sent once more without it.
    assert len(adapter.main_requests) == 2
    assert adapter.rejected == 1
    first, retried = adapter.main_requests
    assert [item.data_url for item in _media_parts(first)] == [bad.data_url]
    assert _media_parts(retried) == []
    assert "SUMMARY OF OLD EVENTS" in _text(retried)
    assert "recent message" in _text(retried)
    assert "old message 0" not in _text(retried)
    # The image is gone from the stored history, not only from the request.
    assert not any(getattr(event, "images", None) for event in agent.event_manager.values())


@pytest.mark.asyncio
async def test_the_summary_request_carries_text_only():
    agent, llm, adapter, bad, summarizer = _rejecting_agent()
    agent.event_manager.add(_image_task("look at this old picture", bad))
    for index in range(3):
        agent.event_manager.add(Message(content=f"old message {index}"))
    agent.event_manager.add(Message(content="recent message"))
    try:
        await _generate(agent, llm)
    finally:
        await summarizer.aclose()

    from nooa.llm import Text

    assert adapter.summary_requests
    for request in adapter.summary_requests:
        assert _media_parts(request) == []
        parts = [part for turn in request.turns for part in getattr(turn, "parts", ())]
        assert parts and all(isinstance(part, (str, Text)) for part in parts)
    # The summarized source still names the task the image came with.
    assert "look at this old picture" in _text(adapter.summary_requests[0])


def _assert_heals_in_one_retry(agent, adapter, bad, event_text):
    """The first request carries the bad image and is refused; the retry has none, and the note."""
    assert len(adapter.main_requests) == 2
    assert adapter.rejected == 1
    first, retried = adapter.main_requests
    assert bad.data_url in [item.data_url for item in _media_parts(first)]
    assert _media_parts(retried) == []
    assert NOTE in _text(retried)
    assert event_text in _text(retried)
    # The stored event lost its image and carries the note instead.
    [event] = [event for event in agent.event_manager.values() if event_text in str(event)]
    assert event.images == []
    assert NOTE in str(event)


@pytest.mark.asyncio
async def test_a_rejected_image_in_the_newest_message_of_a_new_session_heals_in_the_same_turn():
    agent, llm, adapter, bad, summarizer = _rejecting_agent(preserve_recent=10)
    agent.event_manager.add(_image_task("what is in this picture?", bad))
    try:
        response, _ = await _generate(agent, llm)
    finally:
        await summarizer.aclose()

    # Nothing older to summarize: only the kept message's image is dropped.
    assert response.content == "answer"
    assert adapter.summary_requests == []
    _assert_heals_in_one_retry(agent, adapter, bad, "what is in this picture?")
    [task] = [event for event in agent.event_manager.values() if hasattr(event, "prompt")]
    assert task.prompt == "what is in this picture?\n" + NOTE


@pytest.mark.asyncio
async def test_a_rejected_image_in_an_older_kept_event_heals_in_the_same_turn():
    agent, llm, adapter, bad, summarizer = _rejecting_agent(preserve_recent=10)
    agent.event_manager.add(_image_task("look at this earlier picture", bad))
    for index in range(3):
        agent.event_manager.add(Message(content=f"message {index}"))
    try:
        response, _ = await _generate(agent, llm)
        assert response.content == "answer"
        _assert_heals_in_one_retry(agent, adapter, bad, "look at this earlier picture")
        assert "message 2" in _text(adapter.main_requests[-1])

        # The next turn sends one request, accepted.
        agent.event_manager.add(Message(content="next question"))
        response, _ = await _generate(agent, llm)
        assert response.content == "answer"
        assert len(adapter.main_requests) == 3
        assert adapter.rejected == 1
    finally:
        await summarizer.aclose()


@pytest.mark.asyncio
async def test_a_rejected_image_in_a_cell_output_heals_in_the_same_turn():
    """A screenshot from ``show()`` in a cell's output is dropped the same way."""
    agent, llm, adapter, bad, summarizer = _rejecting_agent(preserve_recent=10)
    agent.event_manager.add(Message(content="take a screenshot"))
    agent.event_manager.add(_image_output("screenshot taken", bad))
    try:
        response, _ = await _generate(agent, llm)
    finally:
        await summarizer.aclose()

    assert response.content == "answer"
    _assert_heals_in_one_retry(agent, adapter, bad, "screenshot taken")
    [output] = [event for event in agent.event_manager.values() if hasattr(event, "stdout")]
    assert output.stdout == "screenshot taken\n" + NOTE


@pytest.mark.asyncio
async def test_an_overflow_keeps_the_images_of_the_kept_events():
    from nooa.media import Image

    agent, llm, adapter, _bad, summarizer = _rejecting_agent(preserve_recent=3, overflow_first=True)
    fine = Image.from_bytes(PNG_OK, media_type="image/png")
    for index in range(3):
        agent.event_manager.add(Message(content=f"old message {index}"))
    agent.event_manager.add(_image_task("a picture that is fine", fine))
    agent.event_manager.add(Message(content="recent message"))
    try:
        response, _ = await _generate(agent, llm)
    finally:
        await summarizer.aclose()

    assert response.content == "answer"
    assert len(adapter.main_requests) == 2  # too long, compacted, sent once more
    assert adapter.rejected == 0
    assert "SUMMARY OF OLD EVENTS" in _text(adapter.main_requests[-1])
    for request in adapter.main_requests:
        assert [item.data_url for item in _media_parts(request)] == [fine.data_url]
    assert NOTE not in _text(adapter.main_requests[-1])
    [task] = [event for event in agent.event_manager.values() if getattr(event, "images", None)]
    assert task.prompt == "a picture that is fine"


@pytest.mark.asyncio
async def test_compact_now_drops_kept_attachments_only_when_asked():
    agent, _llm, _adapter, bad, summarizer = _rejecting_agent(preserve_recent=10)
    agent.event_manager.add(_image_task("what is in this picture?", bad))
    try:
        assert await summarizer.compact_now() is False
        [task] = agent.event_manager.values()
        assert len(task.images) == 1
        assert await summarizer.compact_now(drop_media=True) is True
        assert task.images == [] and task.prompt.endswith(NOTE)
        assert await summarizer.compact_now(drop_media=True) is False  # nothing left
    finally:
        await summarizer.aclose()


@pytest.mark.asyncio
async def test_without_a_summarizer_a_rejected_image_propagates_after_one_call():
    from nooa.llm import MediaRejected

    llm = fake_llm(MediaRejected("failed to download image"), "unused")
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))

    with pytest.raises(MediaRejected):
        await _generate(agent, llm)
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_a_rejected_image_compacts_and_the_rebuilt_request_is_sent_once_more():
    from nooa.llm import MediaRejected

    llm = fake_llm(MediaRejected("failed to download image"), "answer")
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))
    compactions = []

    async def compact_now(*, drop_media=False):
        compactions.append(drop_media)
        return True

    agent._summarizers = [_Summarizer(compact_now)]
    response, _ = await _generate(agent, llm)
    assert response.content == "answer"
    assert compactions == [True]  # asked to drop the kept attachments
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_a_second_rejection_propagates():
    from nooa.llm import MediaRejected

    llm = fake_llm(MediaRejected("first"), MediaRejected("again"), "unused")
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))
    compactions = []

    async def compact_now(*, drop_media=False):
        compactions.append(True)
        return True

    agent._summarizers = [_Summarizer(compact_now)]
    with pytest.raises(MediaRejected, match="again"):
        await _generate(agent, llm)
    assert compactions == [True]
    assert len(llm.requests) == 2


@pytest.mark.asyncio
@pytest.mark.parametrize("order", ["overflow-then-media", "media-then-overflow"])
async def test_an_overflow_and_a_rejection_share_one_compaction(order):
    from nooa.llm import MediaRejected

    failures = [ContextExceeded("too long"), MediaRejected("failed to download image")]
    if order == "media-then-overflow":
        failures.reverse()
    llm = fake_llm(*failures, "unused")
    agent = _A(llm=llm)
    agent.event_manager.add(Message(content="hello"))
    compactions = []

    async def compact_now(*, drop_media=False):
        compactions.append(True)
        return True

    agent._summarizers = [_Summarizer(compact_now)]
    with pytest.raises(type(failures[1])):
        await _generate(agent, llm)
    assert compactions == [True]
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_nothing_to_compact_propagates_the_rejection():
    from nooa.llm import MediaRejected

    llm = fake_llm(MediaRejected("failed to download image"), "unused")
    agent = _A(llm=llm)

    async def compact_now(*, drop_media=False):
        return False

    agent._summarizers = [_Summarizer(compact_now)]
    with pytest.raises(MediaRejected):
        await _generate(agent, llm)
    assert len(llm.requests) == 1
