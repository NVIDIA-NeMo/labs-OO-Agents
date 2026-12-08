# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The first cell shows media that sit inside an argument, next to the text they belong to."""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field

from nooa import hidden
from nooa.media import Image
from nooa.strategies.current_call import CurrentCall
from nooa.strategies.prefill import InspectInputsPrefill, _nested_media_paths

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


class _Message(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    text: str
    media: tuple[Image, ...] = ()


class _Demo:
    async def handle(self, notification: dict) -> None: ...


def _image() -> Image:
    return Image.from_bytes(_PNG, media_type="image/png")


def _code(notification: dict) -> str:
    call = CurrentCall.from_method(_Demo.handle, args=(), kwargs={"notification": notification})
    return InspectInputsPrefill().get_code(call) or ""


def test_media_inside_a_message_are_shown_by_the_expression_that_reaches_them():
    notification = {
        "user_messages": ["plain text", _Message(text="see these", media=(_image(), _image()))]
    }
    code = _code(notification)
    assert "show(notification['user_messages'][1].media[0])" in code
    assert "show(notification['user_messages'][1].media[1])" in code
    # The message is printed first, then its media: the model reads the text with the picture.
    assert code.index("pprint(notification") < code.index("show(notification")
    # The expressions are real: they reach the media in the argument.
    for line in code.splitlines():
        if line.startswith("show("):
            assert isinstance(eval(line[5:-1], {"notification": notification}), Image)


def test_an_argument_without_media_gets_the_same_first_cell_as_before():
    code = _code({"user_messages": ["plain text"], "context": [{"a": [1, 2]}]})
    assert "show(" not in code


def test_the_search_for_media_is_bounded():
    many = {"items": [_image() for _ in range(50)]}
    assert len(_nested_media_paths(many, "p")) == 20
    deep: dict = {"k": _image()}
    for _ in range(10):
        deep = {"k": deep}
    assert _nested_media_paths(deep, "p") == []
    assert _nested_media_paths({("a", "b"): _image(), 1: _image()}, "p") == ["p[1]"]


def test_the_search_stops_after_a_fixed_number_of_values_when_there_is_no_medium():
    import time

    value = None
    for _ in range(6):
        value = {str(index): value for index in range(20)}  # 20**6 paths through shared dicts
    started = time.monotonic()
    assert _nested_media_paths(value, "p") == []
    assert time.monotonic() - started < 1.0


class _Record(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)
    public: Image
    unprinted: Image = Field(repr=False)
    excluded: Image = Field(exclude=True)
    private: Annotated[Image, hidden]


def test_media_in_a_field_the_model_is_not_shown_are_not_shown_either():
    record = _Record(public=_image(), unprinted=_image(), excluded=_image(), private=_image())
    assert _nested_media_paths({"record": record}, "p") == ["p['record'].public"]


def test_a_wide_container_is_not_walked_to_its_end():
    class Counted(list):
        """A list that counts how many of its items were handed out."""

        taken = 0

        def __iter__(self):
            for item in super().__iter__():
                type(self).taken += 1
                yield item

    wide = Counted([0] * 1_000_000)
    assert _nested_media_paths({"items": wide}, "p") == []
    assert Counted.taken <= 2001
    # Keys the search does not follow count too.
    skipped = {(index, index): 0 for index in range(1_000_000)}
    seen = 0

    class CountedDict(dict):
        def items(self):
            nonlocal seen
            for pair in super().items():
                seen += 1
                yield pair

    assert _nested_media_paths(CountedDict(skipped), "p") == []
    assert seen <= 2001


def test_a_key_that_is_an_enum_gives_an_expression_that_runs():
    import enum

    class Channel(str, enum.Enum):  # noqa: UP042 the mixed-in form is the case under test
        USER = "user_messages"

    class Slot(enum.IntEnum):
        FIRST = 1

    value = {Channel.USER: [_image()], Slot.FIRST: _image()}
    paths = _nested_media_paths(value, "p")
    assert paths == ["p['user_messages'][0]", "p[1]"]
    for path in paths:
        assert isinstance(eval(path, {"p": value}), Image)
