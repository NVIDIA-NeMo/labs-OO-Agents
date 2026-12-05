# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The history rule: fit the turns to what the current model can take.

The history may hold turns written while another model was active. Only the
request sent to the adapter changes; the stored history never does:

- media the model can't take become a short visible note in their place;
  a ``File`` that is not a PDF is always replaced, as no capability covers it;
- on a model without tools, tool calls and tool results become plain text;
- an earlier ``Output`` whose ``replay_scope`` is not the current adapter's
  (another adapter or model wrote it, or it has no scope) loses its provider
  data: its reasoning parts are left out, its text and tool calls keep their
  content with ``native`` cleared. Outputs of the current scope pass unchanged.

Turns the rule doesn't change are passed on as the same objects.

Context-window overflow is not handled here: the adapter raises
``context_window`` and the caller shortens the history.
"""

from __future__ import annotations

from collections.abc import Sequence

from nooa.llm.capabilities import Capabilities, MediaKind
from nooa.llm.types import (
    Content,
    Input,
    LLMRequest,
    Output,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

__all__ = ["apply_history_rule", "media_note"]

_PDF = "application/pdf"
_MIME_ALIASES = {"image/jpg": "image/jpeg"}
_NOUN = {"image": "image", "pdf": "PDF", "audio": "audio", "video": "video"}
_VERB = {"image": "see images", "pdf": "read PDFs", "audio": "hear audio", "video": "watch video"}


def _kind(media: Media) -> MediaKind | None:
    if isinstance(media, Image):
        return "image"
    if isinstance(media, Audio):
        return "audio"
    if isinstance(media, Video):
        return "video"
    if isinstance(media, File) and media.media_type.lower() == _PDF:
        return "pdf"
    return None


def _mime(media_type: str) -> str:
    mime = media_type.lower()
    return _MIME_ALIASES.get(mime, mime)


def media_note(media: Media, capabilities: Capabilities) -> str | None:
    """The note that replaces ``media`` for this model, or ``None`` if it can take it.

    A ``File`` that is not a PDF always gets a note: no capability covers it.
    Media types are compared ignoring case, with ``image/jpg`` read as ``image/jpeg``.
    """
    kind = _kind(media)
    if kind is None:
        return "[file not shown: this model can't read this file type]"
    noun = _NOUN[kind]
    support = capabilities.media.get(kind)
    if support is None:
        return f"[{noun} not shown: this model can't {_VERB[kind]}]"
    mime = _mime(media.media_type)
    if support.mime_types and mime and mime not in {_mime(m) for m in support.mime_types}:
        return f"[{noun} not shown: this model can't take {mime} {noun} files]"
    inline = media.data_url[:5].lower() == "data:"
    if inline and not support.inline:
        return f"[{noun} not shown: this model takes {noun} files only as links]"
    if not inline and not support.url:
        return f"[{noun} not shown: this model can't open {noun} links]"
    return None


def _content(item: Content, capabilities: Capabilities) -> Content:
    if isinstance(item, Media):
        note = media_note(item, capabilities)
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
    foreign = turn.replay_scope != replay_scope
    if not foreign and (capabilities.tools or not _has_tool_call(turn)):
        return turn
    parts: list[Text | ToolCall | Reasoning] = []
    for part in turn.parts:
        if isinstance(part, Reasoning):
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


def _has_tool_call(turn: Output) -> bool:
    return any(isinstance(part, ToolCall) for part in turn.parts)


def _tool_names(turns: Sequence[object]) -> dict[str, str]:
    return {
        part.id: part.name
        for turn in turns
        if isinstance(turn, Output)
        for part in turn.parts
        if isinstance(part, ToolCall)
    }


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
    names = {} if capabilities.tools else _tool_names(request.turns)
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
            had_parts = bool(turn.parts)
            turn = _output(turn, capabilities, replay_scope)
            if had_parts and not turn.parts:
                dropped = True
                continue
        dropped = False
        turns.append(turn)
    return request.model_copy(update={"turns": tuple(turns)})
