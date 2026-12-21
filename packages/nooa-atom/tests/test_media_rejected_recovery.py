# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An attachment the provider refuses does not break an Atom session for good.

A provider that cannot read an image in the history (an expired URL, say)
refuses every request that still carries it. The runtime then compacts the
older history like after a context overflow and sends the request once more.
A picture the user just sent stays among the recent events, so that turn
fails; the next turn summarizes it away and the session goes on.
"""

import asyncio

import pytest
from atom_test_agents import PUBLIC_ATOM_SPEC, AtomModels, _CellAdapter, reply
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.session import TurnFailedError
from nooa_atom.session.store import SessionStore

from nooa.llm import LLMRequest, MediaRejected, ToolResult
from nooa.llm.testing import FakeLLM
from nooa.media import Audio, File, Image, Video

TIMEOUT = 60
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)
BAD = Image.from_bytes(_PNG, media_type="image/png")


def _media(request: LLMRequest) -> list:
    found = []
    for turn in request.turns:
        for part in getattr(turn, "parts", ()):
            items = part.content if isinstance(part, ToolResult) else (part,)
            found.extend(item for item in items if isinstance(item, (Image, Audio, Video, File)))
    return found


def _has_bad_image(request: LLMRequest) -> bool:
    return any(getattr(item, "data_url", None) == BAD.data_url for item in _media(request))


class _RejectingAdapter(_CellAdapter):
    """Plays the turn script, refuses any request with ``BAD``, answers summaries itself."""

    def __init__(self, *script):
        super().__init__(*script)
        self.main: list[LLMRequest] = []
        self.summaries: list[LLMRequest] = []
        self.rejected = 0

    def _next(self, request: LLMRequest):
        if request.output_type is not None:
            self.summaries.append(request)
            self._script.appendleft('{"value": "SUMMARY: the user once sent a picture"}')
            return super()._next(request)
        self.main.append(request)
        if _has_bad_image(request):
            self.requests.append(request)
            self.rejected += 1
            raise MediaRejected("failed to download image")
        return super()._next(request)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("preserve_recent", "first_turn_requests", "failed_turns"),
    [(None, 1, 2), (2, 2, 1)],
    ids=["atom-default-keep", "keep-2"],
)
async def test_a_refused_picture_fails_its_turn_and_a_later_turn_recovers(
    tmp_path, preserve_recent, first_turn_requests, failed_turns
):
    adapter = _RejectingAdapter(
        reply("first good answer", "good-1"),
        reply("second good answer", "good-2"),
        reply("third good answer", "good-3"),
    )
    models = AtomModels()
    registry = SessionRegistry(SessionStore(tmp_path / "sessions"), agent_factory=models)
    try:
        session = await registry.create(
            SessionOptions(workspace=tmp_path, agent_spec=PUBLIC_ATOM_SPEC, llm=FakeLLM(adapter))
        )
        [summarizer] = session._agent._summarizers
        if preserve_recent is not None:
            summarizer.config = summarizer.config.model_copy(
                update={"preserve_recent": preserve_recent}
            )

        # Turn 1: the picture the user just sent is among the newest events,
        # which a compaction keeps. With Atom's 10 kept events a new session
        # has nothing older, so nothing is compacted and there is no retry;
        # with 2 kept the session's first records are compacted and the one
        # retry, still with the picture, is refused too.
        with pytest.raises(TurnFailedError, match="MediaRejected"):
            await asyncio.wait_for(session.prompt("What is in this picture?", media=[BAD]), TIMEOUT)
        assert len(adapter.main) == first_turn_requests == adapter.rejected
        assert all(_has_bad_image(request) for request in adapter.main)
        assert all(_media(request) == [] for request in adapter.summaries)

        # Atom keeps its newest 10 events (all kinds, turn records included):
        # on turn 2 the compaction runs but the picture is still among them,
        # so its one retry is refused too. With 2 kept, turn 2 recovers.
        for turn in range(2, 2 + failed_turns - 1):
            before = len(adapter.main)
            with pytest.raises(TurnFailedError, match="MediaRejected"):
                await asyncio.wait_for(session.prompt(f"try again {turn}"), TIMEOUT)
            assert len(adapter.main) == before + 2  # sent and retried once, no more
            assert all(_has_bad_image(request) for request in adapter.main[before:])

        # The recovering turn: refused once, the compaction summarizes the
        # picture away, and the retry succeeds.
        before, rejected = len(adapter.main), adapter.rejected
        outcome = await asyncio.wait_for(session.prompt("never mind, say hello"), TIMEOUT)
        assert outcome.explanation == "good-1"
        assert adapter.rejected == rejected + 1
        assert _has_bad_image(adapter.main[before])
        assert _media(adapter.main[-1]) == []
        assert adapter.summaries
        assert all(_media(request) == [] for request in adapter.summaries)
        assert not any(
            getattr(event, "images", None) for event in session._agent.event_manager.values()
        )

        # Later turns: one request each, none refused.
        settled = len(adapter.main)
        for text, explanation in (("again", "good-2"), ("once more", "good-3")):
            outcome = await asyncio.wait_for(session.prompt(text), TIMEOUT)
            assert outcome.explanation == explanation
        assert adapter.rejected == rejected + 1
        assert len(adapter.main) == settled + 2
    finally:
        await registry.close_all()
