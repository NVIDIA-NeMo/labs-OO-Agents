# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The history rule: fit the turns to what the current model can take.

The history may hold turns written while another model was active. Only the
request sent to the adapter changes; the stored history never does:

- media the model can't take (by media type, see ``Capabilities.media_input``)
  become a short visible note in their place, built from the media type;
- on a model without tools, tool calls and tool results become plain text;
- an earlier ``Output`` whose ``replay_scope`` is not the current adapter's
  (another adapter or model wrote it, or it has no scope) loses its provider
  data: its reasoning parts are left out, its text and tool calls keep their
  content with ``native`` cleared, and media it produced become a short
  visible note (only the adapter that produced them knows how to send them
  back). Outputs of the current scope pass unchanged.

Turns the rule doesn't change are passed on as the same objects.

Context-window overflow is not handled here: the adapter raises
``ContextExceeded`` and the caller shortens the history.
"""

from __future__ import annotations

from nooa.llm.capabilities import Capabilities, normalized_mime
from nooa.llm.types import (
    Content,
    Input,
    LLMRequest,
    Output,
    OutputPart,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.media import Media

__all__ = ["apply_history_rule"]


def _media_label(media: Media) -> str:
    """The media type to name in a note, or the media's kind when it has no type."""
    return normalized_mime(media.media_type) or media.modality


def _media_note(media: Media, capabilities: Capabilities) -> str | None:
    """The note that replaces ``media`` for this model, or ``None`` if it can take it.

    The media type is looked up in ``capabilities.media_input`` (see
    ``Capabilities.media_support``); media without a type are looked up by
    their kind (``image``, ``audio``, ``video``, ``file``).
    """
    label = _media_label(media)
    support = capabilities.media_support(label)
    if support is None:
        return f"[{label} not shown: this model doesn't take this media type]"
    inline = media.data_url[:5].lower() == "data:"
    if inline and not support.inline:
        return f"[{label} not shown: this model takes this media type only as links]"
    if not inline and not support.url:
        return f"[{label} not shown: this model takes this media type only inline]"
    return None


def _content(item: Content, capabilities: Capabilities) -> Content:
    if isinstance(item, Media):
        note = _media_note(item, capabilities)
        if note is not None:
            return note
    return item


def _tool_result_as_text(
    result: ToolResult, names: dict[str, str], capabilities: Capabilities
) -> list[Content]:
    name = names.get(result.tool_call_id)
    label = f"{name} call {result.tool_call_id}" if name else f"call {result.tool_call_id}"
    if isinstance(result.content, str):
        return [f"[tool result of {label}]\n{result.content}"]
    return [f"[tool result of {label}]", *(_content(c, capabilities) for c in result.content)]


def _tool_call_as_text(call: ToolCall) -> Text:
    return Text(text=f"[tool call {call.id}: {call.name}({call.arguments})]")


def _input(turn: Input, capabilities: Capabilities, names: dict[str, str]) -> Input:
    """Rewrite one input turn for this model: media it can't take becomes a note, and
    tool results become text if it has no tools; returns ``turn`` itself if nothing changes."""
    parts: list[Content | ToolResult] = []
    for part in turn.parts:
        if isinstance(part, ToolResult):
            if not capabilities.tools:
                parts.extend(_tool_result_as_text(part, names, capabilities))
            elif isinstance(part.content, tuple):
                content = tuple(_content(c, capabilities) for c in part.content)
                if any(a is not b for a, b in zip(content, part.content, strict=True)):
                    part = part.model_copy(update={"content": content})
                parts.append(part)
            else:
                parts.append(part)
        else:
            parts.append(_content(part, capabilities))
    if len(parts) == len(turn.parts) and all(
        a is b for a, b in zip(parts, turn.parts, strict=True)
    ):
        return turn
    return turn.model_copy(update={"parts": tuple(parts)})


def _output(turn: Output, capabilities: Capabilities, replay_scope: str) -> Output:
    """Rewrite one output turn for this model: from another model, drop its reasoning and
    provider data and replace its media with a note; tool calls become text if this model
    has no tools. Returns ``turn`` itself if nothing changes."""
    foreign = turn.replay_scope != replay_scope
    if not foreign and (capabilities.tools or not _has_tool_call(turn)):
        return turn
    parts: list[OutputPart] = []
    for part in turn.parts:
        if isinstance(part, Media):
            parts.append(_produced_media_note(part) if foreign else part)
        elif isinstance(part, Reasoning):
            if not foreign:
                parts.append(part)
        elif isinstance(part, ToolCall) and not capabilities.tools:
            parts.append(_tool_call_as_text(part))
        elif foreign and part.native is not None:
            parts.append(part.model_copy(update={"native": None}))
        else:
            parts.append(part)
    if len(parts) == len(turn.parts) and all(
        a is b for a, b in zip(parts, turn.parts, strict=True)
    ):
        return turn
    return turn.model_copy(update={"parts": tuple(parts)})


def _produced_media_note(media: Media) -> Text:
    return Text(text=f"[{_media_label(media)} produced earlier not shown]")


def _has_tool_call(turn: Output) -> bool:
    return any(isinstance(part, ToolCall) for part in turn.parts)


def apply_history_rule(
    request: LLMRequest, capabilities: Capabilities, replay_scope: str
) -> LLMRequest:
    """Return a new request whose turns this model can take; ``request`` is not changed.

    ``replay_scope`` is the current adapter's: provider data in outputs of
    another scope is left out. An output left with no parts (it held only
    another scope's reasoning) is dropped; when that leaves two inputs
    directly adjacent (one right before and one right after it), they are
    joined into one input.
    """
    names: dict[str, str] = {}  # tool name of each call id, from the calls seen so far
    turns: list = []
    dropped = False  # an output was dropped right after the last kept turn
    for turn in request.turns:
        if isinstance(turn, Input):
            turn = _input(turn, capabilities, names)
            if dropped and turns and isinstance(turns[-1], Input):
                joined = (*turns[-1].parts, *turn.parts)
                turns[-1] = turns[-1].model_copy(update={"parts": joined})
                dropped = False
                continue
        elif isinstance(turn, Output):
            if not capabilities.tools:  # a result is labelled with the latest call before it
                names.update(
                    (part.id, part.name) for part in turn.parts if isinstance(part, ToolCall)
                )
            had_parts = bool(turn.parts)
            turn = _output(turn, capabilities, replay_scope)
            if had_parts and not turn.parts:
                dropped = True
                continue
        dropped = False
        turns.append(turn)
    return request.model_copy(update={"turns": tuple(turns)})
