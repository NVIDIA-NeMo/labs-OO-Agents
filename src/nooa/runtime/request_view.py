# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The OpenAI-shaped JSON view of a ``nooa.llm`` request, for traces, hooks and Relay.

What is sent is the request's turns; this view only shows them as the
familiar chat messages (system, user, assistant, tool). It carries no
provider data, and a cache boundary (a hint) is not shown.
"""

from __future__ import annotations

from typing import Any

from nooa.llm.types import Input, Instructions, Output, Reasoning, Text, ToolCall, ToolResult

__all__ = ["output_message", "request_messages", "system_prompt", "turn_messages"]


def request_messages(turns: tuple[Any, ...] | list[Any]) -> list[dict[str, Any]]:
    """The OpenAI-shaped messages of ``turns``, in order."""
    return [message for turn in turns for message in turn_messages(turn)]


def system_prompt(turns: tuple[Any, ...] | list[Any]) -> str | None:
    """The text of the request's leading ``Instructions`` turn, or None."""
    if turns and isinstance(turns[0], Instructions):
        return turns[0].text
    return None


def output_message(turn: Output) -> dict[str, Any]:
    """The public OpenAI-shaped message of a model turn; no native data."""
    from nooa.llm_types import assistant_message

    text = "".join(part.text for part in turn.parts if isinstance(part, Text))
    reasoning = "".join(part.text for part in turn.parts if isinstance(part, Reasoning))
    calls = [part for part in turn.parts if isinstance(part, ToolCall)]
    return assistant_message(text, tool_calls=calls, reasoning=reasoning or None)


def turn_messages(turn: Any) -> list[dict[str, Any]]:
    """The OpenAI-shaped JSON messages of one turn.

    Media become their content blocks; the cache boundary (a hint) is not shown.
    """
    from nooa.runtime.media_capture import media_to_content_block

    if isinstance(turn, Instructions):
        return [{"role": "system", "content": turn.text}]
    if isinstance(turn, Output):
        return [output_message(turn)]
    if not isinstance(turn, Input):
        return []
    messages: list[dict[str, Any]] = []
    pending: list[Any] = []

    def flush() -> None:
        if not pending:
            return
        if all(isinstance(part, str) for part in pending):
            messages.append({"role": "user", "content": "".join(pending)})
        else:
            blocks = [
                {"type": "text", "text": part}
                if isinstance(part, str)
                else media_to_content_block(part)
                for part in pending
            ]
            messages.append({"role": "user", "content": blocks})
        pending.clear()

    # A tool message carries text only (OpenAI chat), so the media of the tool
    # results follow them in one user message (a changed request gets them
    # back as media of the input, next to the results).
    tool_media: list[Any] = []
    for part in turn.parts:
        if isinstance(part, ToolResult):
            flush()
            content = part.content
            if not isinstance(content, str):
                tool_media.extend(item for item in content if not isinstance(item, str))
                content = "".join(item for item in content if isinstance(item, str))
            messages.append({"role": "tool", "tool_call_id": part.tool_call_id, "content": content})
        else:
            if tool_media:
                pending.extend(tool_media)
                tool_media.clear()
                flush()
            pending.append(part)
    pending.extend(tool_media)
    flush()
    return messages
