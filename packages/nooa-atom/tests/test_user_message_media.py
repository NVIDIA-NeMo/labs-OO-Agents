# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A message with pictures is sent to a session as one item: a tuple of its text and pictures."""

import asyncio
import json

import pytest
from atom_test_agents import reply
from nooa_atom.session.items import ItemAdmittedUpdate
from nooa_atom.session.loader import load_typed
from nooa_atom.session.media_items import MAX_MEDIA_BYTES, MEDIA_MESSAGE_TYPE, media_marker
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
    message = ("What is this?", image)
    assert [
        _preview(message),
        _item_text(item_to_json(message), type_name(message)),
    ] == ["What is this? [image image/png]"] * 2
    assert image.data_url not in _preview({"user_messages": [message]})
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


async def test_a_message_with_a_picture_is_one_item_and_one_turn_takes_it(make_session):
    session, llm = make_session(reply("A white pixel."), start=False)
    pending = asyncio.ensure_future(session.prompt("What is in this picture?", media=[_image()]))
    await asyncio.sleep(0)
    rows = SessionStore._read_rows(session.handle.path, event_types=frozenset({"ItemAdmitted"}))
    # One item on user_messages: the tuple of the text and the picture.
    assert [(row["channel"], row["item_type"]) for _, row in rows] == [
        ("user_messages", MEDIA_MESSAGE_TYPE)
    ]
    queue = session._agent.queue_manager.get_channel("user_messages")
    assert queue.qsize() == 1 and session.info.turn_count == 1
    session.start()
    outcome = await asyncio.wait_for(pending, TIMEOUT)
    assert type(outcome).__name__ == "Done"
    assert len(llm.calls) == 1
    assert [(entry.role, entry.content) for entry in session.transcript()][:1] == [
        ("user", "What is in this picture? [image image/png]"),
    ]


async def test_the_shape_of_a_message_follows_what_was_sent(make_session):
    session, _ = make_session(start=False)
    session.send_message("only text")
    session.send_message("", media=[_image()])
    session.send_message("", media=[_image(), _image()])
    session.send_message("two", media=[_image(), _image()])
    items = [item for item, _ in session._ids["user_messages"]]
    assert items[0] == "only text"
    assert isinstance(items[1], Image)
    assert [type(part) for part in items[2]] == [Image, Image]
    assert [type(part) for part in items[3]] == [str, Image, Image] and items[3][0] == "two"
    with pytest.raises(ValueError, match="text or media"):
        session.send_message("")


async def test_the_session_keeps_a_copy_of_the_picture_it_was_sent(make_session):
    session, _ = make_session(start=False)
    picture = _image()
    session.send_message("look", media=[picture])
    [(item, _)] = session._ids["user_messages"]
    assert item[1] is not picture and item[1].data_url == picture.data_url


async def test_a_refused_medium_leaves_nothing_recorded_or_queued(make_session):
    session, _ = make_session(start=False)
    big = Image.from_bytes(
        b"\x89PNG\r\n\x1a\n" + b"0" * (MAX_MEDIA_BYTES + 1), media_type="image/png"
    )
    with pytest.raises(ValueError, match="bytes at most"):
        await session.prompt("look", media=[_image(), big])
    assert (
        SessionStore._read_rows(session.handle.path, event_types=frozenset({"ItemAdmitted"})) == []
    )
    assert session._agent.queue_manager.get_channel("user_messages").qsize() == 0


async def test_a_message_with_pictures_is_there_after_a_reload(make_session):
    session, _ = make_session(start=False)
    session.send_message("What is this?", media=[_image()])
    [(_, row)] = SessionStore._read_rows(
        session.handle.path, event_types=frozenset({"ItemAdmitted"})
    )
    restored = load_typed(str(row["item_type"]), str(row["item_json"]))
    assert row["item_type"] == MEDIA_MESSAGE_TYPE
    assert isinstance(restored, tuple) and restored[0] == "What is this?"
    assert isinstance(restored[1], Image) and restored[1].data_url == _image().data_url


def test_a_tuple_without_media_is_recorded_and_loaded_as_before():
    assert item_to_json(("a", 1)) == '["a", 1]'
    assert load_typed("builtins:tuple", '["a", 1]') == ["a", 1]


def test_a_tuple_with_media_takes_only_text_and_media():
    with pytest.raises(TypeError, match="text and nooa.media"):
        item_to_json(("a", 1, _image()))


def test_a_recorded_part_of_an_unknown_class_is_kept_as_data():
    record = json.loads(item_to_json(("look", _image())))
    record[1]["nooa_media"] = "pathlib:Path"
    assert load_typed(MEDIA_MESSAGE_TYPE, json.dumps(record)) == record


def test_an_ordinary_tuple_that_looks_like_a_recorded_picture_stays_data():
    lookalike = json.loads(item_to_json(("look", _image())))
    lookalike[1]["answer"] = 42
    item = tuple(lookalike)  # plain JSON data: no nooa.media object in it
    assert type_name(item) == "builtins:tuple"
    recorded = item_to_json(item)
    assert load_typed(type_name(item), recorded) == lookalike  # every field is still there
    assert _item_text(recorded, type_name(item)) == recorded  # and the transcript hides nothing


class Screenshot(Image):
    """A host's own picture class."""


async def test_a_picture_of_a_host_class_is_sent_and_reloaded_as_that_class(make_session):
    session, _ = make_session(start=False)
    picture = Screenshot.from_bytes(_PNG, media_type="image/png")
    session.send_message("look", media=[picture])
    [(item, _)] = session._ids["user_messages"]
    assert item[0] == "look" and type(item[1]) is Screenshot
    [(_, row)] = SessionStore._read_rows(
        session.handle.path, event_types=frozenset({"ItemAdmitted"})
    )
    restored = load_typed(str(row["item_type"]), str(row["item_json"]))
    assert type(restored[1]) is Screenshot and restored[1].data_url == picture.data_url


async def test_taking_back_a_message_takes_back_its_pictures(make_session):
    session, _ = make_session(start=False)
    receipt = session.send_message("look at these", media=[_image(), _image()])
    queue = session._agent.queue_manager.get_channel("user_messages")
    assert queue.qsize() == 1
    assert session.withdraw(receipt) is True
    assert queue.qsize() == 0


async def test_a_message_with_pictures_reaches_a_listener_as_one_update(make_session):
    session, _ = make_session(start=False)
    seen: list[str] = []
    session.subscribe(
        lambda update: seen.append(update.text) if isinstance(update, ItemAdmittedUpdate) else None
    )
    session.send_message("look", media=[_image()])
    assert seen == ["look [image image/png]"]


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


def test_a_picture_copied_for_another_session_is_still_a_picture():
    from nooa_atom.session.session import as_data

    image = _image()
    copy = as_data(image)
    assert type(copy) is Image and copy is not image and copy.data_url == image.data_url


async def test_a_failed_record_of_a_withdrawal_leaves_a_lone_picture_queued(
    make_session, monkeypatch
):
    session, _ = make_session(start=False)
    receipt = session.send_message("", media=[_image()])
    queue = session._agent.queue_manager.get_channel("user_messages")
    original = session.handle.events.add

    def failing(event):
        raise OSError("disk full")

    monkeypatch.setattr(session.handle.events, "add", failing)
    with pytest.raises(OSError):
        session.withdraw(receipt)
    assert queue.qsize() == 1  # still queued: the write came first and failed
    monkeypatch.setattr(session.handle.events, "add", original)
    assert session.withdraw(receipt) is True and queue.qsize() == 0


async def test_a_change_to_the_senders_picture_does_not_reach_the_queued_message(make_session):
    session, _ = make_session(start=False)
    picture = Image(
        data_url=_image().data_url, media_type="image/png", vendor_metadata={"detail": "low"}
    )
    session.send_message("look", media=[picture])
    picture.vendor_metadata["detail"] = "high"
    [(item, _)] = session._ids["user_messages"]
    assert item[1].vendor_metadata == {"detail": "low"}


def test_a_lone_picture_of_a_host_class_is_never_printed_as_its_data():
    picture = Screenshot.from_bytes(_PNG, media_type="image/png")
    assert _item_text(item_to_json(picture), type_name(picture)) == "[screenshot image/png]"
    assert type(load_typed(type_name(picture), item_to_json(picture))) is Screenshot
