# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rendered assistant messages and generic events keep provider state private."""

from nooa.context_blocks.events import EventBase
from nooa.context_blocks.formatter import OpenAIProviderFormatter
from nooa.context_blocks.models import RenderedMessage, Role, ToolCallInfo
from nooa.llm_types import LLMResponse, ToolCall


def test_rendered_message_serialization_excludes_private_transport_fields() -> None:
    message = RenderedMessage(
        role=Role.ASSISTANT,
        content="public",
        replay_message=LLMResponse(parts=()),
        reasoning="private reasoning",
    )
    dumped = message.model_dump()
    assert "llm_state" not in dumped
    assert "reasoning" not in dumped
    assert "cache_boundary_before" not in dumped
    assert "opaque" not in message.model_dump_json()


def test_hand_built_null_content_call_uses_the_same_public_builder():
    arguments = ' { "x": 1 } '
    turn = LLMResponse(parts=(ToolCall(id="c", name="run", arguments=arguments),))
    message = RenderedMessage(
        role=Role.ASSISTANT,
        tool_calls=(ToolCallInfo(id="c", name="run", arguments=arguments),),
        replay_message=turn,
    )
    message = message.model_copy(update={"content": ""})
    public = OpenAIProviderFormatter().format([message])
    assert public[0] is turn
    assert public[0]["tool_calls"][0]["function"]["arguments"] is arguments


def test_generic_events_do_not_expose_assistant_replay_hooks():
    for name in ("is_replay_turn", "replay_tool_calls", "render_message", "replay_content"):
        assert not hasattr(EventBase(), name)
