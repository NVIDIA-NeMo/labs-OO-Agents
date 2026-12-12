# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A provider's per-request image limit collapses the oldest image events, then retries."""

import json

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.events import PythonOutput, Summary
from nooa.llm import LLMRequest, MediaLimit, Output, ToolCall, ToolResult
from nooa.llm.testing import fake_llm
from nooa.media import Image
from nooa.runtime.harness_metrics import HarnessMetrics
from nooa.runtime.media_recovery import (
    ImageLimitRecovery,
    _stated_image_limit,
    record_unsendable_media,
)
from nooa.strategies.codeact import CodeActStrategy
from nooa.unifiedllm.media_inputs import explicitly_rejected, image_limit


class _TooManyImages(Exception):
    status_code = 400


def _images(request: LLMRequest) -> int:
    """The images a request sends: in inputs and in tool results."""
    count = 0
    for turn in request.turns:
        for part in getattr(turn, "parts", ()):
            content = part.content if isinstance(part, ToolResult) else (part,)
            count += sum(1 for item in content if isinstance(item, Image))
    return count


def limited_llm(*replies: Output, limit: int = 1):
    """An LLM that refuses a request with more than ``limit`` images, like the GLM 5.3 hub."""
    pending = list(replies)
    sent: list[int] = []

    def answer(request: LLMRequest):
        sent.append(_images(request))
        if sent[-1] > limit:
            return MediaLimit(f"Too many images: {sent[-1]} (max {limit})")
        return pending.pop(0)

    llm = fake_llm(*[answer] * (2 * len(replies)), strict=False)
    llm.sent_images = sent
    return llm


def response(code, call_id):
    return Output(
        parts=(ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code})),)
    )


class ImageAgent(Agent, llm=fake_llm()):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=6)))
    async def look(self) -> str:
        """Look at images with show()."""
        ...


@pytest.mark.parametrize(
    "text,limit",
    [
        ("Too many images: 7 (max 5)", 5),
        ("too many images in request (7), max 5", 5),
        ("You can send at most 3 images per request", 3),
        ("Maximum of 10 images allowed", 10),
        ("request exceeds the maximum of 20 images", 20),
        ("Exceeded maximum number of images (50) allowed in the request.", 50),
        ("Invalid image", None),
        ("context length exceeded", None),
    ],
)
def test_image_limit_is_read_from_the_provider_error(text, limit):
    assert image_limit(_TooManyImages(text)) == limit
    assert _stated_image_limit(MediaLimit(text)) == limit  # the runtime's own copy


@pytest.mark.parametrize(
    "text",
    [
        "image exceeds 5 MB maximum size",
        "Image limit is 5 MB",
        "image limit is 20MB",
        "max image size: 8000 px",
        "images per request limit is 1500 tokens",
    ],
)
def test_a_size_in_the_provider_error_is_not_an_image_count(text):
    assert _stated_image_limit(MediaLimit(text)) is None


def test_the_stated_limit_is_read_from_the_provider_error_behind_an_llm_media_limit():
    try:
        try:
            raise _TooManyImages("Too many images: 7 (max 5)")
        except _TooManyImages as provider:
            raise MediaLimit("the request has too much media") from provider
    except MediaLimit as exc:
        assert _stated_image_limit(exc) == 5


def test_an_image_limit_is_not_a_rejection_of_one_image():
    assert not explicitly_rejected(_TooManyImages("Too many images: 7 (max 5)"), "image")


async def test_the_oldest_images_are_collapsed_and_can_be_shown_again(monkeypatch):
    flushed: list[dict] = []
    real_flush = HarnessMetrics.flush_to_span

    def flush(self):
        flushed.append(self.to_span_attributes())
        real_flush(self)

    monkeypatch.setattr(HarnessMetrics, "flush_to_span", flush)
    client = limited_llm(
        response("show(self.first)", "c1"),
        response("show(self.second)", "c2"),  # the next request has 2 images: limit 1
        response(  # the summary's own recipe shows the collapsed image again
            "[t] = [t for t in self.events.keys() if '..' in t]\n"
            "tag = t.split('..')[0]\n"
            'show(Image.from_url(self.events[tag].images[0]["image_url"]["url"]))',
            "c3",
        ),
        response("return_result('done')", "c4"),
    )
    agent = ImageAgent(llm=client)
    agent.first = Image.from_bytes(b"first-png", media_type="image/png")
    agent.second = Image.from_bytes(b"second-png", media_type="image/png")
    assert await agent.look() == "done"
    # Rejected once with 2 images; every later request stays under the remembered limit.
    assert client.sent_images[client.sent_images.index(2) + 1 :] == [1] * (
        len(client.sent_images) - client.sent_images.index(2) - 1
    )
    assert client.sent_images.count(2) == 1
    em = agent.event_manager
    # Only the newest image (c3 showed the first one again) is active; the
    # remembered limit collapsed the second before the next request.
    [newest] = [e for e in em.values() if isinstance(e, PythonOutput) and e.images]
    assert newest.images[0]["image_url"]["url"] == agent.first.data_url
    summary_tag, second_tag = [k for k in em.keys() if ".." in k]
    tag = summary_tag.split("..")[0]
    assert em[second_tag.split("..")[0]].images[0]["image_url"]["url"] == agent.second.data_url
    assert summary_tag == f"{tag}..{tag}" and tag not in em.keys()  # collapsed on its own ...
    summary = em[summary_tag]
    assert isinstance(summary, Summary)
    assert summary.summary_text.endswith(
        f'[image collapsed (request image limit 1); original: self.events["{tag}"]; '
        f'show it again: show(Image.from_url(self.events["{tag}"].images[0]["image_url"]["url"]))]'
    )
    # ... and the original is still there, with an image that can be shown again.
    original = em[tag]
    again = Image.from_url(original.images[0]["image_url"]["url"])
    assert again.data_url == agent.first.data_url
    [attrs] = [a for a in flushed if "harness.media.image_limit_collapsed.count" in a]
    assert attrs["harness.media.image_limit_collapsed.count"] == 2  # the retry, then proactive
    assert attrs["harness.media.image_limit_collapsed.limits"] == [1, 1]
    assert attrs["harness.media.image_limit_collapsed.events"] == 2


async def test_a_collapsed_cell_keeps_its_printed_output_and_tool_pairing():
    client = limited_llm(
        response("print('CELL-ONE-STDOUT-KEEP-ME'); show(self.first)", "c1"),
        response("show(self.second)", "c2"),
        response("return_result('done')", "c3"),
    )
    agent = ImageAgent(llm=client)
    agent.first = Image.from_bytes(b"first-png", media_type="image/png")
    agent.second = Image.from_bytes(b"second-png", media_type="image/png")
    assert await agent.look() == "done"
    last = client.requests[-1]
    assert _images(last) == 1
    text = repr(last.turns)
    assert "CELL-ONE-STDOUT-KEEP-ME" in text  # only the image was collapsed
    assert "[image collapsed (request image limit 1)" in text
    calls = {
        part.id
        for turn in last.turns
        if isinstance(turn, Output)
        for part in turn.parts
        if isinstance(part, ToolCall)
    }
    results = {
        part.tool_call_id
        for turn in last.turns
        for part in getattr(turn, "parts", ())
        if isinstance(part, ToolResult)
    }
    assert calls == results == {"c1", "c2"}


async def test_the_context_window_retry_is_covered_by_image_recovery():
    from nooa.llm import ContextExceeded
    from nooa.runtime.actor import ActorRuntime

    class ImageRecovery:
        def recover(self, exc):
            return True if isinstance(exc, _TooManyImages) else None

    class Runtime:
        def __init__(self, compacted):
            self._request_recoveries = [ImageRecovery()]
            self.compacted = compacted

        async def _compact_for_overflow(self):
            seen.append("compact")
            return self.compacted

    window = ContextExceeded("context length exceeded")
    errors = [window, _TooManyImages("Too many images: 2 (max 1)")]
    seen = []

    async def call():
        if errors:
            raise errors.pop(0)
        return "ok"

    async def rebuild():
        seen.append("rebuild")

    run = ActorRuntime._call_with_recovery
    assert await run(Runtime(True), call, rebuild) == "ok"
    assert seen == ["compact", "rebuild", "rebuild"]
    # Each recovery runs once: a second context-window error is raised.
    errors[:] = [window, window]
    with pytest.raises(ContextExceeded):
        await run(Runtime(True), call, rebuild)
    # A context window that cannot be recovered is raised as is.
    errors[:] = [window]
    with pytest.raises(ContextExceeded):
        await run(Runtime(False), call, rebuild)


async def test_only_the_events_the_request_includes_count_toward_the_limit():
    from nooa.events import ResultStatus
    from nooa.runtime.actor import _current_context_view_var

    done = ResultStatus.COMPLETE

    def image(n: int) -> dict:
        return {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{n}"}}

    agent = ImageAgent()
    em = agent.event_manager
    em.add(
        PythonOutput(
            tool_call_id="old", execution_count=1, execution_status=done, images=[image(1)]
        )
    )
    em.add(
        PythonOutput(
            tool_call_id="new", execution_count=2, execution_status=done, images=[image(2)]
        )
    )
    newest = list(em.values())[-1]

    class NewestOnly:
        """A view whose requests carry only the newest event."""

        async def assemble(self, owner, call):
            yield newest

    token = _current_context_view_var.set(NewestOnly())
    try:
        await agent.runtime._build_messages(ImageAgent.look)
    finally:
        _current_context_view_var.reset(token)
    assert ImageLimitRecovery(agent.runtime).collapse(1) == 0  # one included image: fits

    await agent.runtime._build_messages(ImageAgent.look)  # the default view sends both
    assert ImageLimitRecovery(agent.runtime).collapse(1) == 1


async def _three_image_events() -> ImageAgent:
    """An agent whose next request carries three image events, oldest first."""
    from nooa.events import ResultStatus

    agent = ImageAgent()
    for n in (1, 2, 3):
        image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{n}"}}
        agent.event_manager.add(
            PythonOutput(
                tool_call_id=f"c{n}",
                execution_count=n,
                execution_status=ResultStatus.COMPLETE,
                images=[image],
            )
        )
    await agent.runtime._build_messages(ImageAgent.look)
    return agent


@pytest.mark.parametrize(
    "message,kept,session_limit",
    [
        ("Too many images: 3 (max 2)", 2, 2),  # the stated count, kept for the session
        ("the request has too much media", 1, None),  # no count: the newest half, once
        ("image exceeds 5 MB maximum size", 1, None),  # a size, not a count
    ],
)
async def test_the_recovery_keeps_the_stated_limit_else_the_newest_half(
    message, kept, session_limit
):
    agent = await _three_image_events()
    recovery = ImageLimitRecovery(agent.runtime)
    assert recovery.recover(MediaLimit(message)) is True
    assert recovery.limit == session_limit
    em = agent.event_manager
    active = [e for e in em.values() if isinstance(e, PythonOutput) and e.images]
    assert [e.tool_call_id for e in active] == ["c1", "c2", "c3"][3 - kept :]  # the newest
    assert len([k for k in em.keys() if ".." in k]) == 3 - kept


def test_a_note_in_place_of_media_counts_as_unsendable_once():
    from nooa.llm import Capabilities, Input
    from nooa.runtime.harness_metrics import harness_metrics_session
    from nooa.runtime.media_recovery import MediaHarnessMetrics

    svg = Image.from_bytes(b"<svg/>", media_type="image/svg+xml")
    png = Image.from_bytes(b"png", media_type="image/png")
    turns = (
        Input(parts=("look", svg)),
        Input(parts=(ToolResult(tool_call_id="c1", content=(png,)),)),
    )
    no_images = Capabilities(tools=True)  # takes no media: both get a note
    reported: set = set()
    with harness_metrics_session() as metrics:
        record_unsendable_media(turns, no_images, reported)
        record_unsendable_media(turns, no_images, reported)  # the next request repeats it
        record_unsendable_media(turns, None, set())  # capabilities not known: not counted
    media = metrics.extension(MediaHarnessMetrics)
    assert media.unsendable_total == 2
    assert media.unsendable_replaced == ["image:image/svg+xml", "image:image/png"]


async def test_the_runtime_counts_media_a_nooa_llm_model_gets_a_note_for(monkeypatch):
    from nooa.llm import Capabilities
    from nooa.llm.testing import FAKE_CAPABILITIES

    flushed: list[dict] = []
    real_flush = HarnessMetrics.flush_to_span

    def flush(self):
        flushed.append(self.to_span_attributes())
        real_flush(self)

    monkeypatch.setattr(HarnessMetrics, "flush_to_span", flush)
    blind = FAKE_CAPABILITIES.model_copy(update={"media": Capabilities().media})
    client = fake_llm(
        response("show(self.first)", "c1"),
        response("print('again')", "c2"),  # the image is in this request's history too
        response("return_result('done')", "c3"),
        capabilities=blind,
        strict=False,
    )
    agent = ImageAgent(llm=client)
    agent.first = Image.from_bytes(b"first-png", media_type="image/png")
    assert await agent.look() == "done"
    [attrs] = [a for a in flushed if "harness.media.unsendable_replaced.count" in a]
    assert attrs["harness.media.unsendable_replaced.count"] == 1  # once, not per request
    assert attrs["harness.media.unsendable_replaced.reasons"] == ["image:image/png"]
