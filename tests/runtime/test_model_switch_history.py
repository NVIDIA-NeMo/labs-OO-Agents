# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Switching an agent's model applies the history rule to what it sends, not to what is stored.

Model A sees everything and wrote the stored turn (replay scope ``fake-a``);
model B takes no media and no tools and has another replay scope. After
``set_llm(B)`` the next request shows the image as a note, the tool call and
its result as text and leaves A's reasoning out. Switching back to A sends
everything again: the stored history never changed.
"""

from __future__ import annotations

import base64
import json

import nooa.llm as llm
from nooa import Agent, strategy
from nooa.context_blocks.events import ToolCallEvent, ToolResult
from nooa.events import Task
from nooa.llm import Capabilities
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.media import Image
from nooa.runtime.media_capture import media_to_content_block
from nooa.strategies.predict import PredictStrategy

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGAAAAAEAAH2FzhVAAAAAElFTkSuQmCC"
)
TEXT_ONLY = Capabilities()
# The replay scope an LLM gives a FakeAdapter for model "fake-a" at the default endpoint.
SCOPE_A = "nooa.llm.testing.FakeAdapter|default|fake-a"
REASONING = llm.Reasoning(text="let me look", native={"signature": "from-a"})
CALL = llm.ToolCall(id="c1", name="shell", arguments='{"cmd": "ls"}')


class Answerer(Agent):
    """Answers questions."""

    @strategy(PredictStrategy())
    async def answer(self, question: str) -> str:
        """Answer the question."""
        ...


def _answer(text: str) -> str:
    return json.dumps({"value": text})


def _history_turns(request: llm.LLMRequest) -> tuple:
    """The turns for the seeded history: the image input, A's reply and the tool result."""
    turns = [t for t in request.turns if not isinstance(t, (llm.Instructions, llm.CacheBoundary))]
    return tuple(turns[:3])


def _seed(agent: Agent) -> LLMResponse:
    """Stored history written by model A: an image, its reasoning, a tool call and the result."""
    image = Image.from_bytes(PNG, media_type="image/png")
    agent.event_manager.add(Task(prompt="Look at this", images=[media_to_content_block(image)]))
    reply = LLMResponse(parts=(REASONING, CALL), finish_reason="tool_calls", replay_scope=SCOPE_A)
    agent.event_manager.add(reply)
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="c1",
            name="shell",
            arguments={"cmd": "ls"},
            llm_response_id=reply.id,
            result=ToolResult(tool_call_id="c1", content="file.txt"),
        )
    )
    return reply


async def test_a_model_switch_masks_what_the_new_model_cant_take_and_switching_back_restores_it():
    model_a = fake_llm(_answer("one"), _answer("three"), model="fake-a")
    model_b = fake_llm(_answer("two"), capabilities=TEXT_ONLY, model="fake-b")
    agent = Answerer(llm=model_a)
    reply = _seed(agent)
    stored_parts = reply.output.parts

    assert await agent.answer("first") == "one"
    image_in, output_a, result_in = _history_turns(model_a.requests[0])
    assert isinstance(image_in.parts[1], Image)
    assert output_a.parts == (REASONING, CALL)
    assert result_in.parts == (llm.ToolResult(tool_call_id="c1", content="file.txt"),)

    agent.set_llm(model_b)
    assert await agent.answer("second") == "two"
    image_in, output_b, result_in = _history_turns(model_b.requests[0])
    assert image_in.parts[1] == "[image/png not shown: this model doesn't take this media type]"
    # The tool call and its result as text; A's reasoning (another scope) is left out.
    assert output_b.parts == (llm.Text(text='[tool call c1: shell({"cmd": "ls"})]'),)
    assert result_in.parts == ("[tool result of shell call c1]\nfile.txt",)
    assert not any(
        isinstance(part, (llm.Reasoning, llm.ToolCall))
        for turn in model_b.requests[0].turns
        if isinstance(turn, llm.Output)
        for part in turn.parts
    )
    assert reply.output.parts == stored_parts, "the stored turn is unchanged"

    agent.set_llm(model_a)
    assert await agent.answer("third") == "three"
    image_in, output_a, result_in = _history_turns(model_a.requests[1])
    assert isinstance(image_in.parts[1], Image)
    assert output_a.parts == (REASONING, CALL)
    assert dict(output_a.parts[0].native) == {"signature": "from-a"}
    assert result_in.parts == (llm.ToolResult(tool_call_id="c1", content="file.txt"),)
    # B's own reply is replayed to A as plain text.
    outputs = [t for t in model_a.requests[1].turns if isinstance(t, llm.Output)]
    assert outputs[-1].parts == (llm.Text(text=_answer("two")),)
