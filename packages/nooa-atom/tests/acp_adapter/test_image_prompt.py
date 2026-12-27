# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An editor's image block reaches the session as part of the prompt's one user_messages item."""

import asyncio
import base64

import pytest
from acp import RequestError, text_block
from acp.schema import ImageContentBlock
from atom_test_agents import ATOM_SPEC, AtomModels, CellLLM, ScriptedModels, reply
from nooa_atom.acp.protocol import initialize_response

from nooa.llm import Capabilities, MediaSupport

TIMEOUT = 30
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


def _image_block() -> ImageContentBlock:
    return ImageContentBlock(
        type="image", data=base64.b64encode(_PNG).decode(), mimeType="image/png"
    )


def test_the_agent_tells_the_editor_that_it_takes_image_prompts():
    assert initialize_response(1).agent_capabilities.prompt_capabilities.image is True


async def test_a_prompt_with_an_image_block_is_sent_as_one_message(make_adapter, workspace):
    models = ScriptedModels({None: [reply("A white pixel.")]})
    adapter = await make_adapter(models)
    session_id = (await adapter.new_session(str(workspace))).session_id
    response = await asyncio.wait_for(
        adapter.prompt(session_id, [text_block("What is this?"), _image_block()]), TIMEOUT
    )
    assert response.stop_reason == "end_turn"
    assert len(models.llms[None].calls) == 1  # one turn took the message
    assert [e.content for e in adapter.session(session_id).transcript() if e.role == "user"] == [
        "What is this? [image image/png]"
    ]


def _content_parts(message: dict) -> list[dict]:
    """A message's content as parts: a text-only message has one string."""
    content = message.get("content")
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    return list(content or ())


class _AtomWithModel(AtomModels):
    """The real Atom agent, with a scripted model that takes the given media."""

    def __init__(self, scripts, media_inputs):
        super().__init__(scripts)
        self.media_inputs = media_inputs

    def __call__(self, options, storage):
        media = {"image/*": MediaSupport(url=True)} if "image" in self.media_inputs else {}
        llm = CellLLM(
            list(self.scripts.get(options.name, [])),
            capabilities=Capabilities(tools=True, media_input=media),
        )
        return super().__call__(options.model_copy(update={"llm": llm}), storage)


@pytest.mark.parametrize("media_inputs", [("image",), ()], ids=["model-takes-images", "text-only"])
async def test_the_atom_agents_model_gets_the_picture_with_the_text(
    make_adapter, workspace, media_inputs
):
    models = _AtomWithModel({None: [reply("It is a white pixel.")]}, media_inputs)
    adapter = await make_adapter(models, agent_spec=ATOM_SPEC)
    session_id = (await adapter.new_session(str(workspace))).session_id
    response = await asyncio.wait_for(
        adapter.prompt(session_id, [text_block("What is this?"), _image_block()]), TIMEOUT
    )
    assert response.stop_reason == "end_turn"
    # The first cell prints what arrived and shows the picture, so the model reads the text and
    # gets the picture in the same message. A model that takes no images gets NOOA's note.
    [arrival] = [
        _content_parts(message)
        for message in models.llms[None].calls[0].messages
        if any("What is this?" in part.get("text", "") for part in _content_parts(message))
    ]
    text = " ".join(part.get("text", "") for part in arrival)
    kinds = [part.get("type") for part in arrival]
    assert "Image(image/png" in text
    if media_inputs:
        assert kinds.count("image_url") == 1
    else:
        assert "image_url" not in kinds and "image/png not shown" in text


async def test_a_prompt_that_is_only_a_picture_is_taken(make_adapter, workspace):
    models = ScriptedModels({None: [reply("A white pixel.")]})
    adapter = await make_adapter(models)
    session_id = (await adapter.new_session(str(workspace))).session_id
    response = await asyncio.wait_for(adapter.prompt(session_id, [_image_block()]), TIMEOUT)
    assert response.stop_reason == "end_turn"
    assert [e.content for e in adapter.session(session_id).transcript() if e.role == "user"] == [
        "[image image/png]"
    ]


async def test_an_image_block_without_data_is_refused(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels({None: []}))
    session_id = (await adapter.new_session(str(workspace))).session_id
    broken = ImageContentBlock(type="image", data="", mimeType="image/png")
    with pytest.raises(RequestError):
        await adapter.prompt(session_id, [text_block("look"), broken])
    assert adapter.session(session_id).transcript() == []


async def test_an_oversized_image_is_refused_before_the_title_request_is_admitted(
    make_adapter, workspace
):
    from nooa_atom.session.media_items import MAX_MEDIA_BYTES

    adapter = await make_adapter(ScriptedModels({None: []}))
    session_id = (await adapter.new_session(str(workspace))).session_id
    payload = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * (MAX_MEDIA_BYTES + 1)).decode()
    big = ImageContentBlock(type="image", data=payload, mimeType="image/png")
    with pytest.raises(RequestError):
        await adapter.prompt(session_id, [text_block("look"), big])
    session = adapter.session(session_id)
    # Nothing was admitted on any channel: no title request, no picture, no text.
    assert all(channel.qsize() == 0 for channel in session._agent.queue_manager.channels().values())


async def test_stop_takes_back_a_queued_prompt_with_its_picture(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels({None: []}))
    session_id = (await adapter.new_session(str(workspace))).session_id
    session = adapter.session(session_id)
    session.pause_dispatch()  # the prompt stays queued, as behind a running turn
    pending = asyncio.ensure_future(
        adapter.prompt(session_id, [text_block("What is this?"), _image_block()])
    )
    for _ in range(200):
        if session._agent.queue_manager.get_channel("user_messages").qsize() == 1:
            break
        await asyncio.sleep(0.01)
    await adapter.cancel(session_id)
    response = await asyncio.wait_for(pending, TIMEOUT)
    assert response.stop_reason == "cancelled"
    assert session._agent.queue_manager.get_channel("user_messages").qsize() == 0


async def test_stop_can_be_repeated_after_a_withdrawal_that_could_not_be_recorded(
    make_adapter, workspace, monkeypatch
):
    adapter = await make_adapter(ScriptedModels({None: []}))
    session_id = (await adapter.new_session(str(workspace))).session_id
    session = adapter.session(session_id)
    session.pause_dispatch()
    pending = asyncio.ensure_future(
        adapter.prompt(session_id, [text_block("What is this?"), _image_block()])
    )
    queue = session._agent.queue_manager.get_channel("user_messages")
    for _ in range(200):
        if queue.qsize() == 1:
            break
        await asyncio.sleep(0.01)
    original = session.handle.events.add

    def failing(event, *args, **kwargs):
        if type(event).__name__ == "ItemWithdrawn":
            raise OSError("disk full")
        return original(event, *args, **kwargs)

    monkeypatch.setattr(session.handle.events, "add", failing)
    await adapter.cancel(session_id)  # does not raise; the prompt stays queued and tracked
    assert queue.qsize() == 1 and not pending.done()
    monkeypatch.setattr(session.handle.events, "add", original)
    await adapter.cancel(session_id)  # the second Stop takes the whole prompt back
    response = await asyncio.wait_for(pending, TIMEOUT)
    assert response.stop_reason == "cancelled" and queue.qsize() == 0


async def test_stop_takes_back_a_prompt_whose_request_ended_after_a_failed_withdrawal(
    make_adapter, workspace, monkeypatch
):
    adapter = await make_adapter(ScriptedModels({None: []}))
    session_id = (await adapter.new_session(str(workspace))).session_id
    session = adapter.session(session_id)
    session.pause_dispatch()
    pending = asyncio.ensure_future(
        adapter.prompt(session_id, [text_block("What is this?"), _image_block()])
    )
    queue = session._agent.queue_manager.get_channel("user_messages")
    for _ in range(200):
        if queue.qsize() == 1:
            break
        await asyncio.sleep(0.01)
    original = session.handle.events.add

    def failing(event, *args, **kwargs):
        if type(event).__name__ == "ItemWithdrawn":
            raise OSError("disk full")
        return original(event, *args, **kwargs)

    monkeypatch.setattr(session.handle.events, "add", failing)
    await adapter.cancel(session_id)
    # The prompt request ends while its message is still queued; it no longer tracks the receipt.
    pending.cancel()
    with pytest.raises(asyncio.CancelledError):
        await pending
    assert queue.qsize() == 1 and not adapter._prompts.get(session_id)
    monkeypatch.setattr(session.handle.events, "add", original)
    await adapter.cancel(session_id)  # a later Stop still takes the prompt back
    assert queue.qsize() == 0 and not adapter._unwithdrawn.get(session_id)
