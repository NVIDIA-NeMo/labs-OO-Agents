# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Golden tests: the same context rendered as OpenAI messages and as ``nooa.llm`` turns."""

from __future__ import annotations

import base64

import pytest

import nooa.llm as llm
from nooa.context_blocks import (
    OpenAIProviderFormatter,
    RenderedMessage,
    Role,
    TurnsProviderFormatter,
    UnsupportedContextLayout,
    XMLBlockFormatter,
    render_context,
)
from nooa.context_blocks.events import ToolCallEvent, ToolResult, stored_call_id
from nooa.context_blocks.models import ToolCallInfo
from nooa.context_view import Block, CacheBoundary
from nooa.events import Message, Task
from nooa.llm_types import LLMResponse
from nooa.media import Audio, File, Image, Video
from nooa.runtime.media_capture import content_block_to_media, media_to_content_block
from nooa.storage.sqlite import assign_stored_call_ids

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)


def render(items):
    """Render ``items`` both ways: (OpenAI messages, nooa.llm turns)."""
    openai = render_context(
        items, block_formatter=XMLBlockFormatter(), provider_formatter=OpenAIProviderFormatter()
    ).output
    turns = render_context(
        items, block_formatter=XMLBlockFormatter(), provider_formatter=TurnsProviderFormatter()
    ).output
    return openai, turns


def system(key: str, text: str) -> Block:
    return Block(key=key, content=text, role=Role.SYSTEM)


def task(prompt: str, tag: str, **kwargs) -> Task:
    return Task(prompt=prompt, tag=tag, **kwargs)


def test_text_turns():
    reply = LLMResponse(
        parts=(llm.Reasoning(text="thinking", native={"sig": "s1"}), llm.Text(text="done")),
        replay_scope="adapter:model",
        tag="2",
    )
    openai, turns = render([system("rules", "Be brief."), task("Say hi", "1"), reply])

    assert openai[0] == {"role": "system", "content": "<rules>\nBe brief.\n</rules>"}
    assert openai[1]["role"] == "user"
    assert openai[2] is reply
    assert turns == (
        llm.Instructions(text="<rules>\nBe brief.\n</rules>"),
        llm.Input(parts=(openai[1]["content"],)),
        llm.Output(
            parts=(llm.Reasoning(text="thinking", native={"sig": "s1"}), llm.Text(text="done")),
            replay_scope="adapter:model",
        ),
    )
    assert openai[1]["content"].startswith('<sys tag="1">')


def test_tool_call_and_results():
    reply = LLMResponse(
        parts=(
            llm.Text(text="Running both."),
            llm.ToolCall(id="c1", name="run", arguments='{"x": 1}', native={"n": 1}),
            llm.ToolCall(id="c2", name="run", arguments='{"x": 2}'),
        ),
        finish_reason="tool_calls",
        replay_scope="adapter:model",
        tag="2",
    )
    executions = [
        ToolCallEvent(
            tool_call_id=call_id,
            name="run",
            arguments={"x": n},
            llm_response_id=reply.id,
            result=ToolResult(tool_call_id=call_id, content=f"result {n}"),
            tag=str(2 + n),
        )
        for n, call_id in ((1, "c1"), (2, "c2"))
    ]
    openai, turns = render([task("Go", "1"), reply, *executions])

    assert openai[1] is reply
    assert openai[2:] == [
        {"role": "tool", "tool_call_id": "c1", "content": "result 1"},
        {"role": "tool", "tool_call_id": "c2", "content": "result 2"},
    ]
    assert turns[1] == reply.output
    assert turns[1].parts[1].native["n"] == 1  # provider data kept
    assert turns[2] == llm.Input(
        parts=(
            llm.ToolResult(tool_call_id="c1", content="result 1"),
            llm.ToolResult(tool_call_id="c2", content="result 2"),
        )
    )
    assert len(turns) == 3
    llm.LLMRequest(turns=turns)


def test_media_becomes_nooa_media():
    image = Image.from_bytes(PNG, media_type="image/png", detail="high")
    audio = Audio.from_bytes(b"RIFF....WAVE", media_type="audio/wav")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    video = Video.from_url("https://example.com/clip.mp4")
    blocks = [media_to_content_block(m) for m in (image, audio, pdf, video)]
    openai, turns = render([task("Look", "1", images=blocks)])

    assert openai[0]["content"][1:] == blocks
    (turn,) = turns
    text, *media = turn.parts
    assert text == openai[0]["content"][0]["text"]
    assert [type(m) for m in media] == [Image, Audio, File, Video]
    assert media[0].data_url == image.data_url
    assert media[0].media_type == "image/png"
    assert media[0].vendor_metadata == {"detail": "high"}
    assert media[1].data_url == audio.data_url
    assert media[1].media_type == "audio/wav"
    assert media[2].data_url == pdf.data_url
    assert media[2].media_type == "application/pdf"
    assert media[3].data_url == "https://example.com/clip.mp4"
    assert media[3].media_type == "video/mp4"


@pytest.mark.parametrize(
    ("block", "expected"),
    [
        ({"type": "image_url", "image_url": "https://example.com/a.png"}, ("image", "image/png")),
        (
            {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "mp3"}},
            ("audio", "audio/mpeg"),
        ),
        (
            {"type": "file", "file": {"file_data": "data:application/pdf;base64,AA"}},
            ("file", "application/pdf"),
        ),
        # A media_type key (vendor metadata) is not passed twice.
        (
            {
                "type": "image_url",
                "image_url": {"url": "https://example.com/a.png", "media_type": "image/png"},
            },
            ("image", "image/png"),
        ),
        (
            {
                "type": "video_url",
                "video_url": {"url": "https://example.com/a.mp4", "media_type": "video/mp4"},
            },
            ("video", "video/mp4"),
        ),
        # A video's type comes from its stored hint or its URL, mp4 only as the last resort.
        ({"type": "video_url", "video_url": "https://example.com/a.webm"}, ("video", "video/webm")),
        (
            {"type": "video_url", "video_url": {"url": "https://x/v", "format": "video/webm"}},
            ("video", "video/webm"),
        ),
        ({"type": "video_url", "video_url": "data:video/webm;base64,AA"}, ("video", "video/webm")),
        ({"type": "video_url", "video_url": "https://example.com/clip"}, ("video", "video/mp4")),
        ({"type": "text", "text": "plain"}, "plain"),
        ({"type": "mystery"}, "[attachment that can't be shown: mystery block]"),
    ],
)
def test_content_block_to_media(block, expected):
    got = content_block_to_media(block)
    if isinstance(expected, str):
        assert got == expected
    else:
        assert (got.modality, got.media_type) == expected


def test_cache_boundary_and_late_instructions():
    items = [
        system("rules", "Rules."),
        task("First", "1"),
        CacheBoundary(),
        system("live", "Now: 12:00"),
        task("Second", "2"),
    ]
    openai, turns = render(items)
    assert openai[2] == CacheBoundary()
    assert [type(turn) for turn in turns] == [
        llm.Instructions,
        llm.Input,
        llm.CacheBoundary,
        llm.Instructions,
        llm.Input,
    ]
    assert turns[3] == llm.Instructions(text="<live>\nNow: 12:00\n</live>")
    assert openai[3] == {"role": "system", "content": "<live>\nNow: 12:00\n</live>"}


def test_synthetic_assistant_turns_have_no_replay_scope():
    message = Message(content="Hello from code", tag="2")
    # A turn whose calls are not replayed (it did not finish with tool calls)
    # renders as a new message without them: no provider data goes with it.
    unfinished = LLMResponse(
        parts=(
            llm.Reasoning(text="r", native={"sig": "secret"}),
            llm.Text(text="partial"),
            llm.ToolCall(id="c1", name="run", arguments="{"),
        ),
        finish_reason="length",
        replay_scope="adapter:model",
        tag="3",
    )
    openai, turns = render([task("Go", "1"), message, unfinished])

    assert openai[1] == {"role": "assistant", "content": "Hello from code"}
    assert openai[2] == {"role": "assistant", "content": "partial", "reasoning_content": "r"}
    assert turns[1] == llm.Output(parts=(llm.Text(text="Hello from code"),), replay_scope=None)
    assert turns[2] == llm.Output(
        parts=(llm.Reasoning(text="r"), llm.Text(text="partial")), replay_scope=None
    )


def test_calls_stored_without_ids_get_matching_ids():
    # Rows of an old session: a reply with an id-less call, its execution, and
    # a call recorded without a reply. Storage gives them ids when it loads them.
    reply_row = {
        "event_type": "LLMResponse",
        "id": "0123456789abcdef-reply",
        "tag": "2",
        "finish_reason": "tool_calls",
        "parts": [{"kind": "tool_call", "id": "", "name": "run", "arguments": "{}"}],
    }
    linked_row = {
        "event_type": "ToolCallEvent",
        "id": "fedcba9876543210-linked",
        "tag": "3",
        "tool_call_id": "",
        "name": "run",
        "arguments": {},
        "llm_response_id": reply_row["id"],
        "result": {"tool_call_id": "", "content": "linked result"},
    }
    loose_row = {
        "event_type": "ToolCallEvent",
        "id": "aaaabbbbccccdddd-loose",
        "tag": "4",
        "tool_call_id": "",
        "name": "python",
        "arguments": {"code": "1"},
        "result": {"tool_call_id": "", "content": "loose result"},
    }
    assign_stored_call_ids([reply_row, linked_row, loose_row])
    reply = LLMResponse.model_validate(reply_row)
    linked = ToolCallEvent.model_validate(linked_row)
    loose = ToolCallEvent.model_validate(loose_row)
    linked_id = stored_call_id(reply.id, 0)
    loose_id = stored_call_id(loose.id)
    assert reply.tool_calls[0].id == linked.tool_call_id == linked.result.tool_call_id == linked_id
    assert loose.tool_call_id == loose.result.tool_call_id == loose_id
    openai, turns = render([task("Go", "1"), reply, linked, loose])

    assert openai[2] == {"role": "tool", "tool_call_id": linked_id, "content": "linked result"}
    assert turns[1].parts == (llm.ToolCall(id=linked_id, name="run", arguments="{}"),)
    assert turns[2] == llm.Input(
        parts=(llm.ToolResult(tool_call_id=linked_id, content="linked result"),)
    )
    assert turns[3] == llm.Output(
        parts=(llm.ToolCall(id=loose_id, name="python", arguments='{"code": "1"}'),),
        replay_scope=None,
    )
    assert turns[4] == llm.Input(
        parts=(llm.ToolResult(tool_call_id=loose_id, content="loose result"),)
    )
    llm.LLMRequest(turns=turns)


def test_a_reply_with_some_call_ids_numbers_the_missing_one_like_its_execution():
    # An old reply whose first call kept its id: the second call and its
    # execution both count by their place among all the reply's calls.
    reply_row = {
        "event_type": "LLMResponse",
        "id": "0123456789abcdef-mixed",
        "tag": "2",
        "finish_reason": "tool_calls",
        "parts": [
            {"kind": "tool_call", "id": "kept", "name": "run", "arguments": "{}"},
            {"kind": "tool_call", "id": "", "name": "run", "arguments": "{}"},
        ],
    }
    rows = [reply_row]
    for n, call_id in enumerate(("kept", "")):
        rows.append(
            {
                "event_type": "ToolCallEvent",
                "id": f"fedcba987654321{n}-exec",
                "tag": str(3 + n),
                "tool_call_id": call_id,
                "name": "run",
                "arguments": {},
                "llm_response_id": reply_row["id"],
                "result": {"tool_call_id": call_id, "content": f"result {n}"},
            }
        )
    assign_stored_call_ids(rows)
    reply = LLMResponse.model_validate(reply_row)
    second = ToolCallEvent.model_validate(rows[2])
    assert [c.id for c in reply.tool_calls] == ["kept", stored_call_id(reply.id, 1)]
    assert second.tool_call_id == second.result.tool_call_id == stored_call_id(reply.id, 1)


def call(call_id):
    return ToolCallInfo(id=call_id, name="f", arguments="{}")


@pytest.mark.parametrize(
    "message",
    [
        RenderedMessage(role=Role.ASSISTANT, tool_calls=(call(""),)),
        RenderedMessage(role=Role.TOOL, tool_call_id="", content="missing"),
    ],
)
def test_a_call_or_result_without_an_id_is_refused(message):
    with pytest.raises(UnsupportedContextLayout, match="no tool call id|has no id"):
        TurnsProviderFormatter().format([message])


def test_roles_the_turns_cannot_carry():
    with pytest.raises(UnsupportedContextLayout, match="runtime_event"):
        TurnsProviderFormatter().format([RenderedMessage(role=Role.RUNTIME_EVENT, content="x")])
