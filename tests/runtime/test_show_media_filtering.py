# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""show() always works; the next request replaces media the model cannot receive."""

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.events import PythonOutput, ResultStatus
from nooa.llm import Capabilities, Input, MediaSupport, ToolResult
from nooa.llm.testing import fake_llm, tool_reply
from nooa.media import Audio, File, Image, Media, Video
from nooa.runtime.media_capture import _media_buffer_var
from nooa.strategies.codeact import CodeActStrategy

ALL = ("image", "audio", "video", "pdf")
MEDIA = [
    Image.from_bytes(b"image", media_type="image/png"),
    Audio.from_bytes(b"audio", media_type="audio/wav"),
    Video.from_bytes(b"video", media_type="video/mp4"),
    File.from_bytes(b"pdf", media_type="application/pdf"),
]


class MediaAgent(Agent, llm=fake_llm()):
    @strategy(CodeActStrategy(config=CodeActConfig(max_iterations=4)))
    async def inspect(self) -> str:
        """Inspect self.attachment using show()."""
        ...


def code_reply(code):
    return tool_reply("execute_python", {"code": code}, call_id="cell")


def sent_content(request):
    """Every media item and note string in the request's input turns, tool results included."""
    items = []
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            if isinstance(part, ToolResult):
                items.extend(part.content if isinstance(part.content, tuple) else ())
            else:
                items.append(part)
    return items


@pytest.mark.parametrize("kind,obj", list(zip(ALL, MEDIA, strict=True)))
@pytest.mark.parametrize("enabled", [False, True])
async def test_show_succeeds_and_the_next_request_has_the_media_or_a_notice(kind, obj, enabled):
    media = {obj.media_type: MediaSupport()} if enabled else {}
    llm = fake_llm(
        code_reply("show(self.attachment)\nprint('after-show')"),
        code_reply("return_result('done')"),
        capabilities=Capabilities(tools=True, media_input=media),
    )
    agent = MediaAgent(llm=llm)
    agent.attachment = obj
    assert await agent.inspect() == "done"
    output = next(
        e
        for e in agent.event_manager.values()
        if isinstance(e, PythonOutput) and e.tool_call_id == "cell"
    )
    # The cell never fails because of the model's media setting.
    assert output.execution_status is ResultStatus.COMPLETE
    assert "after-show" in output.stdout
    # show() says what the model gets: the media, or the note in its place.
    assert ("[shown:" if enabled else "[attached:") in output.stdout
    sent = sent_content(llm.requests[1])
    shown = [item for item in sent if isinstance(item, Media)]
    note = f"[{obj.media_type} not shown: this model doesn't take this media type]"
    notes = [item for item in sent if isinstance(item, str) and item == note]
    if enabled:
        assert [item.media_type for item in shown] == [obj.media_type]
        assert notes == []
    else:
        assert shown == []
        assert notes == [note]
    assert _media_buffer_var.get() is None


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://example.com/a.png", "image/png"),
        ("https://example.com/a.JPG?x=1#y", "image/jpeg"),
        ("https://example.com/a.svg", "image/svg+xml"),
        ("https://example.com/render?id=7", ""),
        ("https://example.com/notes.txt", ""),
        ("data:image/png;base64,iVBO", "image/png"),
        ("data:image/svg+xml;base64,PHN2Zy8+", "image/svg+xml"),
        ("data:text/plain;base64,aGk=", ""),
    ],
)
def test_image_from_url_guesses_its_type_and_never_invents_jpeg(url, expected):
    from nooa.runtime.media_capture import media_to_content_block

    image = Image.from_url(url)
    assert image.media_type == expected
    block = media_to_content_block(image)
    assert block["image_url"].get("format", "") == expected


def test_image_from_url_keeps_an_explicit_type():
    assert Image.from_url("https://example.com/a", media_type="image/webp").media_type == (
        "image/webp"
    )
