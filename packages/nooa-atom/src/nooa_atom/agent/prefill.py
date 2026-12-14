# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The first cell of an Atom turn: what arrived, and the pictures sent with a message."""

from __future__ import annotations

from typing import Any

from nooa.media import Media
from nooa.strategies.prefill import InspectInputsPrefill

__all__ = ["NotificationPrefill"]


def _message_media(notification: Any) -> list[str]:
    """Expressions that reach the media of ``notification["user_messages"]``.

    A message with pictures is a tuple of its text and its pictures, and a picture sent alone
    is the medium itself (``Session.send_message``). Nothing else is looked at.
    """
    if not isinstance(notification, dict):
        return []
    messages = notification.get("user_messages")
    if not isinstance(messages, list):
        return []
    found: list[str] = []
    for index, message in enumerate(messages):
        if isinstance(message, Media):
            found.append(f"notification['user_messages'][{index}]")
        elif isinstance(message, tuple):
            found.extend(
                f"notification['user_messages'][{index}][{position}]"
                for position, part in enumerate(message)
                if isinstance(part, Media)
            )
    return found


class NotificationPrefill(InspectInputsPrefill):
    """Input inspection for a turn method that takes ``notification``.

    Prints the inputs as ``InspectInputsPrefill`` does, then shows each picture that came with
    a user's message, right after the notification is printed, so the model sees the picture
    with the text it belongs to. A turn without pictures gets the same cell as before.
    """

    def get_code(self, call: Any, config: Any = None) -> str | None:
        code = super().get_code(call, config)
        shows = [f"show({path})" for path in _message_media(call.kwargs.get("notification"))]
        if not code or not shows:
            return code
        lines = code.split("\n")
        after = next(
            (i + 1 for i, line in enumerate(lines) if line.startswith("pprint(notification,")),
            len(lines),
        )
        return "\n".join([*lines[:after], *shows, *lines[after:]])
