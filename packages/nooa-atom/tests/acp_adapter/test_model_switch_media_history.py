# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom keeps durable media while each model receives only compatible history."""

import base64

import pytest
from acp import text_block
from acp.schema import ImageContentBlock
from atom_test_agents import PUBLIC_ATOM_SPEC, python_cell
from nooa_atom.agent.factory import create_session_agent

from nooa.llm import Capabilities, Input, MediaSupport, Output, Reasoning, ToolCall
from nooa.llm.testing import fake_llm
from nooa.media import Image

PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


def _parts(request):
    return [
        part for turn in request.turns if isinstance(turn, (Input, Output)) for part in turn.parts
    ]


@pytest.mark.parametrize("switch_path", ["session", "config"])
async def test_vision_history_survives_model_switch_and_fresh_adapter(
    make_adapter, workspace, switch_path
):
    made = []
    vision = Capabilities(tools=True, media_input={"image/png": MediaSupport()})

    def factory(alias, workspace, **settings):
        cell = python_cell(
            "self.message('MANGO-42')\nreturn_result(Done(explanation='answered'))",
            f"answer-{len(made)}",
        )
        parts = cell.output.parts
        if alias == "vision":
            parts = (
                Reasoning(text="private reasoning", native={"signature": "only-vision"}),
                *parts,
            )
        model = fake_llm(
            Output(parts=parts),
            Output(parts=parts),
            Output(parts=parts),
            model=alias,
            capabilities=vision if alias == "vision" else Capabilities(tools=True),
        )
        made.append(model)
        return model

    async def change(adapter, session_id, alias):
        if switch_path == "session":
            await adapter.session(session_id).set_model(alias)
        else:
            await adapter.set_config_option("model", session_id, alias)
        assert adapter.session(session_id).info.model == alias

    adapter = await make_adapter(
        create_session_agent, agent_spec=PUBLIC_ATOM_SPEC, llm_factory=factory, model="vision"
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    picture = ImageContentBlock(
        type="image", data=base64.b64encode(PNG).decode(), mimeType="image/png"
    )
    assert (
        await adapter.prompt(session_id, [text_block("Remember MANGO-42."), picture])
    ).stop_reason == "end_turn"
    original = made[0].requests[0]
    assert any(isinstance(p, Image) for p in _parts(original))

    await change(adapter, session_id, "text")
    assert (
        await adapter.prompt(session_id, [text_block("Continue the conversation.")])
    ).stop_reason == "end_turn"
    text_request = made[-1].requests[0]
    assert not any(isinstance(p, (Image, Reasoning)) for p in _parts(text_request))
    assert "image/png not shown" in str(text_request.turns)
    assert "MANGO-42" in str(text_request.turns)
    assert any(isinstance(p, ToolCall) for p in _parts(text_request)), "Atom still supports tools"
    assert any(isinstance(p, Image) for p in _parts(original)), (
        "projection must not mutate the source"
    )

    # A new ACP adapter owns a new registry and opens SQLite again.
    await adapter.close()
    restored = await make_adapter(
        create_session_agent, agent_spec=PUBLIC_ATOM_SPEC, llm_factory=factory, model="vision"
    )
    await restored.load_session(str(workspace), session_id)
    assert restored.session(session_id).info.model == "text"
    assert (
        await restored.prompt(session_id, [text_block("Continue after restart.")])
    ).stop_reason == "end_turn"
    assert not any(isinstance(p, (Image, Reasoning)) for p in _parts(made[-1].requests[0]))

    await change(restored, session_id, "vision")
    assert (
        await restored.prompt(session_id, [text_block("Look again.")])
    ).stop_reason == "end_turn"
    back = _parts(made[-1].requests[0])
    assert any(
        isinstance(p, Image)
        and p.data_url == Image.from_bytes(PNG, media_type="image/png").data_url
        for p in back
    )
    assert any(
        isinstance(p, Reasoning)
        and p.native is not None
        and dict(p.native) == {"signature": "only-vision"}
        for p in back
    )
