# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An attachment the provider refuses does not break an Atom session for good.

A provider that cannot read an image (an expired URL, say) refuses every
request that carries it. The adapter remembers the refused attachment, sends
the request once more with a note in its place, and leaves it out of every
later request; the session's stored history keeps the picture.
"""

import asyncio

import pytest
from atom_test_agents import PUBLIC_ATOM_SPEC, AtomModels, _CellAdapter, reply
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import SessionRegistry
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
GOOD = Image.from_url("https://example.com/good.png")
NOTE = "[image/png not shown: the provider could not read it earlier]"


def _media(request: LLMRequest) -> list:
    found = []
    for turn in request.turns:
        for part in getattr(turn, "parts", ()):
            items = part.content if isinstance(part, ToolResult) else (part,)
            found.extend(item for item in items if isinstance(item, (Image, Audio, Video, File)))
    return found


def _urls(request: LLMRequest) -> list[str]:
    return [item.data_url for item in _media(request)]


class _RejectingAdapter(_CellAdapter):
    """Plays the turn script and refuses any request that carries ``BAD``."""

    def __init__(self, *script):
        super().__init__(*script)
        self.main: list[LLMRequest] = []
        self.rejected = 0

    def _next(self, request: LLMRequest):
        if request.output_type is not None:  # a summary: answered, not counted
            self._script.appendleft('{"value": "SUMMARY"}')
            return super()._next(request)
        self.main.append(request)
        if BAD.data_url in _urls(request):
            self.requests.append(request)
            self.rejected += 1
            raise MediaRejected("failed to download image")
        return super()._next(request)


@pytest.mark.asyncio
async def test_a_refused_picture_is_masked_in_requests_and_kept_in_the_history(tmp_path):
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

        # Turn 1: the picture is refused; the one retry, with a note, succeeds.
        outcome = await asyncio.wait_for(
            session.prompt("What is in this picture?", media=[BAD]), TIMEOUT
        )
        assert outcome.explanation == "good-1"
        assert len(adapter.main) == 2 and adapter.rejected == 1
        assert _urls(adapter.main[0]) == [BAD.data_url]
        assert _urls(adapter.main[1]) == [] and NOTE in str(adapter.main[1].turns)

        # Turn 2: one request; the refused picture stays masked, a new one goes out.
        outcome = await asyncio.wait_for(session.prompt("And this one?", media=[GOOD]), TIMEOUT)
        assert outcome.explanation == "good-2"
        assert len(adapter.main) == 3
        assert _urls(adapter.main[2]) == [GOOD.data_url]
        assert NOTE in str(adapter.main[2].turns)

        # Turn 3: one request, nothing refused.
        outcome = await asyncio.wait_for(session.prompt("once more"), TIMEOUT)
        assert outcome.explanation == "good-3"
        assert len(adapter.main) == 4 and adapter.rejected == 1
        assert BAD.data_url not in _urls(adapter.main[3])

        # The stored history still holds the original picture.
        stored = [
            image["image_url"]["url"]
            for event in session._agent.event_manager.values()
            for image in getattr(event, "images", None) or ()
        ]
        assert stored == [BAD.data_url, GOOD.data_url]
    finally:
        await registry.close_all()
