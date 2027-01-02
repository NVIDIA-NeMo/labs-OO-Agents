# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed request turns cross Relay transparently, including opaque native JSON."""
# ruff: noqa: E402

import json

import pytest

relay = pytest.importorskip("nemo_relay")

from nooa._relay_codec import LocalValues, decode_request, encode_request
from nooa.llm import (
    CacheBoundary,
    Input,
    Instructions,
    LLMRequest,
    Output,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)

SECRET = "opaque-provider-state"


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


def _roundtrip(turns, edit=None):
    with LocalValues() as values:
        wire = relay.LLMRequest({}, encode_request(LLMRequest(turns=turns), values)).content
        if edit is not None:
            edit(wire["turns"])
        return decode_request(wire, values).turns


def test_typed_turn_order_cache_marker_and_opaque_provider_data_cross_boundary():
    turns = _turns()
    with LocalValues() as values:
        wire = relay.LLMRequest({}, encode_request(LLMRequest(turns=turns), values)).content
        assert SECRET in json.dumps(wire)
        assert [turn["kind"] for turn in wire["turns"]] == [
            "instructions",
            "cache_boundary",
            "input",
            "output",
            "input",
        ]
        assert decode_request(wire, values).turns == turns


def test_unchanged_turns_roundtrip_without_equality_repair():
    assert _roundtrip(_turns()) == _turns()


def test_edited_model_text_keeps_native_data_and_cache_marker_transparently():
    turns = _turns()

    def edit(wire):
        wire[3]["parts"][1]["text"] = "changed"

    resolved = _roundtrip(turns, edit)
    assert resolved[3].parts[1].text == "changed"
    assert resolved[3].parts[0].native == turns[3].parts[0].native
    assert resolved[3].replay_scope == "scope"
    assert isinstance(resolved[1], CacheBoundary)
    assert turns[3].parts[1].text == "calling"


def test_explicitly_removed_native_data_is_not_restored():
    def edit(wire):
        del wire[3]["parts"][0]["native"]
        del wire[3]["replay_scope"]

    output = _roundtrip(_turns(), edit)[3]
    assert output.parts[0].native is None
    assert output.replay_scope is None


def test_tool_result_edit_preserves_other_turns():
    turns = _turns()

    def edit(wire):
        wire[-1]["parts"][0]["content"] = "2"

    resolved = _roundtrip(turns, edit)
    assert resolved[:-1] == turns[:-1]
    assert resolved[-1] == Input(parts=(ToolResult(tool_call_id="call_1", content="2"),))


def test_insertion_keeps_provider_data_on_its_explicit_output_turn():
    turns = _turns()
    resolved = _roundtrip(
        turns, lambda wire: wire.insert(2, {"kind": "input", "parts": ["inserted"]})
    )
    assert resolved[2] == Input(parts=("inserted",))
    assert resolved[4] == turns[3]
    assert isinstance(resolved[1], CacheBoundary)


def test_deletion_only_removes_the_selected_turn():
    turns = _turns()
    resolved = _roundtrip(turns, lambda wire: wire.pop(2))
    assert resolved == turns[:2] + turns[3:]
    assert resolved[2].replay_scope == "scope"


def test_tool_result_media_stays_with_its_typed_result_after_edit():
    from nooa.media import Image

    image = Image.from_url("https://example.invalid/image.png")
    turns = (
        Input(
            parts=(
                ToolResult(tool_call_id="c1", content=("see", image)),
                ToolResult(tool_call_id="c2", content="plain"),
            )
        ),
    )

    def edit(wire):
        wire[0]["parts"][1]["content"] = "edited"

    (restored,) = _roundtrip(turns, edit)
    assert restored.parts[0].tool_call_id == "c1"
    assert restored.parts[0].content[0] == "see"
    assert restored.parts[0].content[1] is image
    assert restored.parts[1] == ToolResult(tool_call_id="c2", content="edited")
