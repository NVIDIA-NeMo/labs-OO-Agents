# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Relay seam on request turns: what crosses the JSON boundary and what comes back.

Relay sees OpenAI-shaped JSON messages without provider data. Only unchanged
messages give back the request's turns; changed ones become plain turns.
"""

import json

from nooa.llm import (
    CacheBoundary,
    Input,
    Instructions,
    Output,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.nemo_relay_middleware import _project, _reconcile_turns

SECRET = "fake-opaque-provider-state"


def _turns():
    model_turn = Output(
        parts=(
            Reasoning(text="think", native={"signature": SECRET}),
            Text(text="calling"),
            ToolCall(id="call_1", name="python_cell", arguments='{"code": "1"}'),
        ),
        replay_scope="scope",
    )
    return (
        Instructions(text="stable"),
        CacheBoundary(),
        Input(parts=("question",)),
        model_turn,
        Input(parts=(ToolResult(tool_call_id="call_1", content="1"),)),
    )


def _public(turns):
    messages, _sources = _project(turns)
    return json.loads(json.dumps(messages))


def test_no_provider_data_crosses_the_relay_boundary():
    public = _public(_turns())
    assert SECRET not in json.dumps(public)
    assert "nooa_cache_boundary" not in json.dumps(public)
    assert [message["role"] for message in public] == [
        "system",
        "user",
        "assistant",
        "tool",
    ]


def test_unchanged_messages_give_back_the_same_turns():
    turns = _turns()
    assert _reconcile_turns(turns, _public(turns)) is turns


def test_an_edited_model_turn_loses_its_provider_data():
    turns = _turns()
    public = _public(turns)
    public[2]["content"] = "changed"
    resolved = _reconcile_turns(turns, public)
    edited = next(turn for turn in resolved if isinstance(turn, Output))
    assert edited is not turns[3]
    assert edited.replay_scope is None
    assert all(getattr(part, "native", None) is None for part in edited.parts)
    assert "changed" in [part.text for part in edited.parts if isinstance(part, Text)]
    # A changed request drops the cache boundary (a hint only).
    assert not any(isinstance(turn, CacheBoundary) for turn in resolved)


def test_an_unchanged_model_turn_keeps_its_data_when_a_later_message_changes():
    turns = _turns()
    public = _public(turns)
    public[-1]["content"] = "2"
    resolved = _reconcile_turns(turns, public)
    assert turns[3] in resolved
    assert resolved[-1] == Input(parts=(ToolResult(tool_call_id="call_1", content="2"),))


def test_an_insertion_does_not_attach_provider_data_to_shifted_messages():
    turns = _turns()
    public = _public(turns)
    public.insert(1, {"role": "user", "content": "inserted"})
    resolved = _reconcile_turns(turns, public)
    outputs = [turn for turn in resolved if isinstance(turn, Output)]
    assert len(outputs) == 1 and outputs[0] is not turns[3]
    assert outputs[0].replay_scope is None


def test_a_deletion_conservatively_discards_shifted_provider_data():
    turns = _turns()
    public = _public(turns)
    del public[1]
    resolved = _reconcile_turns(turns, public)
    outputs = [turn for turn in resolved if isinstance(turn, Output)]
    assert len(outputs) == 1 and outputs[0].replay_scope is None


def test_tool_result_media_follow_the_tool_messages_and_come_back():
    from nooa.media import Image

    image = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64, media_type="image/png")
    turns = (
        Input(
            parts=(
                ToolResult(tool_call_id="c1", content=["see", image]),
                ToolResult(tool_call_id="c2", content="plain"),
            )
        ),
    )
    public = _public(turns)
    assert [message["role"] for message in public] == ["tool", "tool", "user"]
    assert public[0]["content"] == "see"
    assert [block["type"] for block in public[2]["content"]] == ["image_url"]
    # Unchanged: the same turns. Changed: the media stay in the input.
    assert _reconcile_turns(turns, public) == turns
    public[1]["content"] = "edited"
    (changed,) = _reconcile_turns(turns, public)
    assert [type(part).__name__ for part in changed.parts] == [
        "ToolResult",
        "ToolResult",
        "Image",
    ]
