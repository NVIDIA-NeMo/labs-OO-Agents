# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom's first cell shows the pictures sent with a user's message, and nothing else."""

from types import SimpleNamespace

from nooa_atom.agent.prefill import NotificationPrefill

from nooa.media import Image
from nooa.strategies.prefill import InspectInputsPrefill

_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
)


def _image() -> Image:
    return Image.from_bytes(_PNG, media_type="image/png")


def _call(notification):
    return SimpleNamespace(
        method_name="handle",
        kwargs={"notification": notification},
        param_specs={},
        return_type=None,
    )


def _shows(notification) -> list[str]:
    code = NotificationPrefill().get_code(_call(notification))
    return [line for line in code.split("\n") if line.startswith("show(")]


def test_the_pictures_of_a_message_are_shown_by_the_expression_that_reaches_each():
    notification = {
        "user_messages": ["plain", ("What is this?", _image(), _image()), _image()],
    }
    assert _shows(notification) == [
        "show(notification['user_messages'][1][1])",
        "show(notification['user_messages'][1][2])",
        "show(notification['user_messages'][2])",
    ]
    # Each expression reaches a picture.
    for line in _shows(notification):
        assert isinstance(eval(line[5:-1], {"notification": notification}), Image)  # noqa: S307


def test_the_pictures_come_right_after_the_notification_is_printed():
    lines = NotificationPrefill().get_code(_call({"user_messages": [("look", _image())]}))
    lines = lines.split("\n")
    printed = next(i for i, line in enumerate(lines) if line.startswith("pprint(notification,"))
    assert lines[printed + 1] == "show(notification['user_messages'][0][1])"


def test_a_turn_without_pictures_gets_the_same_cell_as_before():
    call = _call({"user_messages": ["plain"], "system_messages": [{"note": "x"}]})
    assert NotificationPrefill().get_code(call) == InspectInputsPrefill().get_code(call)


def test_media_anywhere_else_is_not_searched_for():
    notification = {
        "user_messages": [{"nested": _image()}, ["in a list", _image()]],
        "delegates": [_image()],
    }
    assert _shows(notification) == []
