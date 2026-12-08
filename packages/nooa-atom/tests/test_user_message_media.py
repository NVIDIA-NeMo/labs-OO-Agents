# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A picture is sent to a session as an item of its own, next to the text it belongs to."""

import asyncio
import json

import pytest
from atom_test_agents import reply
from nooa_atom.session.loader import load_typed
from nooa_atom.session.media_items import MAX_MEDIA_BYTES, media_marker
from nooa_atom.session.session import _preview, item_to_json, type_name
from nooa_atom.session.store import SessionStore, _item_text

from nooa.media import File, Image
from nooa.unifiedllm import FakeLLMClient

TIMEOUT = 20
_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


def _image() -> Image:
    return Image.from_bytes(_PNG, media_type="image/png")


@pytest.mark.parametrize(
    "medium",
    [_image(), File.from_bytes(b"%PDF-1.4", media_type="application/pdf")],
    ids=["image", "file"],
)
def test_a_medium_survives_the_session_record_as_its_own_type(medium):
    recorded = item_to_json(medium)
    loaded = load_typed(type_name(medium), recorded)
    assert type(loaded) is type(medium)
    assert (loaded.media_type, loaded.data_url) == (medium.media_type, medium.data_url)
    assert set(json.loads(recorded)) == {"media_type", "data_url"}  # plain JSON in the record


def test_previews_and_transcripts_name_a_medium_and_never_print_its_data():
    image = _image()
    shown = [
        _preview(image),
        media_marker(image),
        _item_text(item_to_json(image), type_name(image)),
    ]
    assert shown == ["[image image/png]"] * 3
    assert _item_text(json.dumps("plain text")) == "plain text"  # a plain message reads as before
    # Another item that happens to have a data_url is not taken for a medium.
    other = json.dumps({"data_url": "x"})
    assert _item_text(other, "some.module:Thing") == other


def test_a_medium_over_the_size_bound_is_refused():
    big = Image.from_bytes(
        b"\x89PNG\r\n\x1a\n" + b"0" * (MAX_MEDIA_BYTES + 1), media_type="image/png"
    )
    with pytest.raises(ValueError, match="bytes at most"):
        item_to_json(big)


async def test_pictures_and_text_are_admitted_together_and_one_turn_takes_both(make_session):
    session, llm = make_session(reply("A white pixel."), start=False)
    pending = asyncio.ensure_future(session.prompt("What is in this picture?", media=[_image()]))
    await asyncio.sleep(0)
    rows = SessionStore._read_rows(session.handle.path, event_types=frozenset({"ItemAdmitted"}))
    # Two items on user_messages, the picture first; nothing ran between their admissions.
    assert [(row["channel"], row["item_type"]) for _, row in rows] == [
        ("user_messages", "nooa.media:Image"),
        ("user_messages", "builtins:str"),
    ]
    assert session._agent.queue_manager.get_channel("user_messages").qsize() == 2
    session.start()
    outcome = await asyncio.wait_for(pending, TIMEOUT)
    assert type(outcome).__name__ == "Done"
    assert len(llm.calls) == 1  # one turn, one model call, for both items
    assert [(entry.role, entry.content) for entry in session.transcript()][:2] == [
        ("user", "[image image/png]"),
        ("user", "What is in this picture?"),
    ]


async def test_a_refused_medium_leaves_no_half_sent_message(make_session):
    session, _ = make_session(start=False)
    big = Image.from_bytes(
        b"\x89PNG\r\n\x1a\n" + b"0" * (MAX_MEDIA_BYTES + 1), media_type="image/png"
    )
    with pytest.raises(ValueError, match="bytes at most"):
        await session.prompt("look", media=[_image(), big])
    assert (
        SessionStore._read_rows(session.handle.path, event_types=frozenset({"ItemAdmitted"})) == []
    )


@pytest.mark.parametrize("media_inputs", [("image",), ()], ids=["model-takes-images", "text-only"])
async def test_the_model_sees_the_picture_with_the_text_in_its_first_request(
    make_session, media_inputs
):
    llm = FakeLLMClient(
        [reply("It is a white pixel.")], strict_exhaustion=True, media_inputs=media_inputs
    )
    session, _ = make_session(llm=llm)
    await asyncio.wait_for(session.prompt("What is in this picture?", media=[_image()]), TIMEOUT)
    # The message that prints what arrived: the picture's line, the task text, and the picture.
    [arrival] = [
        message
        for message in llm.calls[0].messages
        if isinstance(message.get("content"), (list, tuple))
        and any("What is in this picture?" in part.get("text", "") for part in message["content"])
    ]
    text = " ".join(part.get("text", "") for part in arrival["content"])
    kinds = [part.get("type") for part in arrival["content"]]
    assert "Image(image/png" in text
    if media_inputs:
        assert kinds.count("image_url") == 1  # the picture, in the same message as the text
    else:
        assert "image_url" not in kinds and "image was removed" in text  # a note, never the picture


async def test_a_picture_that_was_admitted_but_not_handled_is_there_after_a_reload(make_session):
    session, _ = make_session(start=False)
    await session.submit(_image())
    [(_, row)] = SessionStore._read_rows(
        session.handle.path, event_types=frozenset({"ItemAdmitted"})
    )
    restored = load_typed(str(row["item_type"]), str(row["item_json"]))
    assert isinstance(restored, Image) and restored.data_url == _image().data_url


async def test_taking_back_a_message_takes_back_its_pictures_too(make_session):
    session, _ = make_session(start=False)
    receipt = session.send_message("look at these", media=[_image(), _image()])
    assert session._agent.queue_manager.get_channel("user_messages").qsize() == 3
    assert session.withdraw(receipt) is True
    # No later turn can get a picture whose text was taken back.
    assert session._agent.queue_manager.get_channel("user_messages").qsize() == 0
    withdrawn = SessionStore._read_rows(
        session.handle.path, event_types=frozenset({"ItemWithdrawn"})
    )
    assert len(withdrawn) == 3


def test_a_picture_copied_for_another_session_is_still_a_picture():
    from nooa_atom.session.session import as_data

    image = _image()
    copy = as_data(image)
    assert type(copy) is Image and copy is not image and copy.data_url == image.data_url


async def test_a_message_keeps_its_pictures_after_an_outcome_that_took_nothing(make_session):
    # A failed turn start resolves everything that waits, without consuming it. The message is
    # still queued, so taking it back afterwards must take its picture too.
    session, _ = make_session(start=False)
    receipt = session.send_message("look", media=[_image()])
    session._resolve(receipt.item_id, RuntimeError("the turn could not start"))
    assert session.withdraw(receipt) is True
    assert session._agent.queue_manager.get_channel("user_messages").qsize() == 0


async def test_one_picture_object_sent_with_two_messages_is_taken_back_with_the_right_one(
    make_session,
):
    session, _ = make_session(start=False)
    image = _image()
    first = session.send_message("first", media=[image])
    second = session.send_message("second", media=[image])
    assert session.withdraw(second) is True
    queue = session._agent.queue_manager.get_channel("user_messages")
    assert queue.qsize() == 2
    # What is left is the first message, whole and in order: its picture, then its text.
    rows = SessionStore._read_rows(
        session.handle.path, event_types=frozenset({"ItemAdmitted", "ItemWithdrawn"})
    )
    admitted = [row["item_id"] for kind, row in rows if kind == "ItemAdmitted"]
    withdrawn = {row["item_id"] for kind, row in rows if kind == "ItemWithdrawn"}
    assert [item for item in admitted if item not in withdrawn] == admitted[:2]
    assert first.item_id == admitted[1]


async def test_a_failed_record_of_a_withdrawal_leaves_the_message_whole_and_retryable(
    make_session, monkeypatch
):
    session, _ = make_session(start=False)
    receipt = session.send_message("look", media=[_image(), _image()])
    queue = session._agent.queue_manager.get_channel("user_messages")
    original = session.handle.events.record_batch

    def failing(events):
        raise OSError("disk full")

    monkeypatch.setattr(session.handle.events, "record_batch", failing)
    with pytest.raises(OSError):
        session.withdraw(receipt)
    assert queue.qsize() == 3  # nothing was taken out: the message is still whole
    monkeypatch.setattr(session.handle.events, "record_batch", original)
    assert session.withdraw(receipt) is True  # and the same receipt can be used again
    assert queue.qsize() == 0


async def test_a_listener_cannot_put_its_own_message_between_a_picture_and_its_text(make_session):
    session, _ = make_session(start=False)
    sent = []

    def listener(update):
        if type(update).__name__ == "ItemAdmittedUpdate" and not sent:
            sent.append(True)
            session.admit("from the listener", channel="user_messages", source="host")

    session.subscribe(listener)
    session.send_message("the text", media=[_image()])
    rows = SessionStore._read_rows(session.handle.path, event_types=frozenset({"ItemAdmitted"}))
    assert [row["item_type"] for _, row in rows] == [
        "nooa.media:Image",
        "builtins:str",
        "builtins:str",
    ]
    assert [row["item_json"] for _, row in rows][1:] == ['"the text"', '"from the listener"']


async def test_a_listener_that_takes_the_text_back_takes_the_picture_with_it(make_session):
    from nooa_atom.session.items import Receipt

    session, _ = make_session(start=False)
    taken = []

    def listener(update):
        if type(update).__name__ == "ItemAdmittedUpdate" and update.text == "the text":
            receipt = Receipt(
                session_id=session.id,
                channel="user_messages",
                item_id=update.item_id,
                delivered="queued",
            )
            taken.append(session.withdraw(receipt))

    session.subscribe(listener)
    session.send_message("the text", media=[_image()])
    assert taken == [True]
    assert session._agent.queue_manager.get_channel("user_messages").qsize() == 0


async def test_a_message_whose_record_fails_leaves_no_picture_queued(make_session, monkeypatch):
    session, _ = make_session(start=False)
    queue = session._agent.queue_manager.get_channel("user_messages")
    turns = session.info.turn_count

    def failing(events):
        raise OSError("disk full")

    monkeypatch.setattr(session.handle.events, "record_batch", failing)
    with pytest.raises(OSError):
        session.send_message("look", media=[_image()])
    # Nothing was queued: no later turn can take the picture without its text.
    assert queue.qsize() == 0 and session.info.turn_count == turns
    assert not session._message_parts


async def test_the_parts_of_a_message_are_recorded_in_one_write(make_session, monkeypatch):
    session, _ = make_session(start=False)
    writes: list[list[str]] = []
    original = session.handle.events.record_batch

    def recording(events):
        writes.append([event.item_type for event in events])
        return original(events)

    monkeypatch.setattr(session.handle.events, "record_batch", recording)
    session.send_message("look", media=[_image()])
    assert len(writes) == 1 and len(writes[0]) == 2 and writes[0][-1].endswith("str")
