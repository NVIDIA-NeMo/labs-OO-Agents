# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The first cell of an Atom turn: what arrived, the pictures sent with a message, and skill channel guides."""

from __future__ import annotations

import logging
from typing import Any

from nooa.media import Media
from nooa.strategies.prefill import InspectInputsPrefill

__all__ = ["NotificationPrefill"]

logger = logging.getLogger(__name__)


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


def _has_channel_guide(call: Any) -> bool:
    """True if the turn's agent has guide lines for the skill channels in its notification."""
    agent = getattr(call, "agent", None)
    guide = getattr(agent, "_channel_guide", None)
    if not callable(guide):
        return False
    try:
        return bool(guide(call.kwargs.get("notification")))
    except Exception:
        logger.debug("could not build the channel guide", exc_info=True)
        return False


class NotificationPrefill(InspectInputsPrefill):
    """Input inspection for a turn method that takes ``notification``.

    Prints the inputs as ``InspectInputsPrefill`` does, then, right after the notification is
    printed: each picture that came with a user's message, so the model sees the picture with
    the text it belongs to; and the guide for the skill-owned channels in the notification
    (``InteractiveAgent._channel_guide``), so the model learns what a skill's items are and
    where the skill says how to handle them. A turn with neither gets the same cell as before.
    """

    def get_code(self, call: Any, config: Any = None) -> str | None:
        code = super().get_code(call, config)
        extra = [f"show({path})" for path in _message_media(call.kwargs.get("notification"))]
        if _has_channel_guide(call):
            extra.append("print(self._channel_guide(notification))")
        if not code or not extra:
            return code
        lines = code.split("\n")
        after = next(
            (i + 1 for i, line in enumerate(lines) if line.startswith("pprint(notification,")),
            len(lines),
        )
        return "\n".join([*lines[:after], *extra, *lines[after:]])
