# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The default token estimate: characters times a calibrated ratio.

``default_estimate`` counts the characters of turns, parts or a whole request
(the text of instructions, inputs, outputs, tool calls and results, and for a
request the tools and the output type's schema) and multiplies them by a
tokens-per-character ratio. Media, files and reasoning without readable text
count a fixed allowance each, since their real size is known only to the
provider. ``calibrated`` moves the ratio towards what a reply reported.

Everything here is local and synchronous: no network call, no I/O.
"""

from __future__ import annotations

import functools
import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel

from nooa.llm.types import (
    Content,
    Input,
    Instructions,
    LLMRequest,
    LLMUsage,
    Output,
    OutputPart,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
    Turn,
)
from nooa.media import Audio, File, Image, Video

__all__ = [
    "DEFAULT_TOKENS_PER_CHAR",
    "MEDIA_CHARS",
    "REASONING_CHARS",
    "Part",
    "calibrated",
    "default_estimate",
    "estimate_text_tokens",
]

Part = Content | ToolResult | OutputPart
"""One part of a turn: input content (text or media), a tool result, or an output part."""

DEFAULT_TOKENS_PER_CHAR = 0.25
"""The ratio before any reply was seen: about four characters per token."""

MEDIA_CHARS = 4_000
"""What one image, audio, video or file counts as (about 1,000 tokens at the default ratio)."""

REASONING_CHARS = 1_000
"""What one reasoning part without readable text (encrypted or opaque) counts as."""

SMOOTHING = 0.5
"""Weight of a new reply's ratio against the current one, after the first reply."""


def default_estimate(
    items: LLMRequest | Sequence[Turn | Part], tokens_per_char: float = DEFAULT_TOKENS_PER_CHAR
) -> int:
    """The estimated input tokens of ``items``: characters times ``tokens_per_char``.

    Turns and parts are additive: each item is estimated (and rounded) on
    its own and the results are summed, with no per-message overhead, so
    ``default_estimate([a, b]) == default_estimate([a]) + default_estimate([b])``.
    A request is its turns plus its tools and output type. A bare string
    counts as one text part.
    """
    if isinstance(items, LLMRequest):
        extra = sum(
            len(tool.name) + len(tool.description) + _schema_chars(tool.parameters_model)
            for tool in items.tools
        )
        if items.output_type is not None:
            extra += _schema_chars(items.output_type)
        return default_estimate(items.turns, tokens_per_char) + round(extra * tokens_per_char)
    if isinstance(items, str):
        items = (items,)
    return sum(round(_item_chars(item) * tokens_per_char) for item in items)


def calibrated(
    tokens_per_char: float | None, request: LLMRequest, usage: LLMUsage | None
) -> float | None:
    """The ratio after a reply to ``request`` reported ``usage``.

    ``tokens_per_char`` is the current ratio, ``None`` before any reply. The
    first reported ``input_tokens`` sets the ratio to that reply's (tokens
    over the request's characters); later ones move it halfway
    (``SMOOTHING``) towards theirs. No reported count, or a request without
    characters, keeps the current ratio.
    """
    if usage is None or not usage.input_tokens:
        return tokens_per_char
    chars = default_estimate(request, 1.0)
    if chars <= 0:
        return tokens_per_char
    sample = usage.input_tokens / chars
    if tokens_per_char is None:
        return sample
    return tokens_per_char + SMOOTHING * (sample - tokens_per_char)


def estimate_text_tokens(llm: Any, text: str) -> int:
    """The estimated tokens of ``text`` as one input part, by ``llm.estimate_tokens``.

    For a client without that method (no model, or a decision model) the
    text is counted at ``DEFAULT_TOKENS_PER_CHAR``. Empty text is 0 tokens.
    """
    if not text:
        return 0
    estimate = getattr(llm, "estimate_tokens", None)
    if estimate is None:
        return default_estimate((text,))
    return estimate((text,))


def _item_chars(item: object) -> int:
    """The characters one turn or part sends."""
    if isinstance(item, str):
        return len(item)
    if isinstance(item, Instructions):
        return len(item.text)
    if isinstance(item, Input | Output):
        return sum(_item_chars(part) for part in item.parts)
    if isinstance(item, ToolResult):
        if isinstance(item.content, str):
            return len(item.content)
        return sum(_item_chars(piece) for piece in item.content)
    if isinstance(item, Text):
        return len(item.text)
    if isinstance(item, ToolCall):
        return len(item.name) + len(item.arguments)
    if isinstance(item, Reasoning):
        if item.text:
            return len(item.text)
        return REASONING_CHARS if item.native is not None else 0
    if isinstance(item, Image | Audio | Video | File):
        return MEDIA_CHARS
    return 0  # a cache boundary sends nothing


@functools.lru_cache(maxsize=256)
def _schema_chars(model: type[BaseModel]) -> int:
    """The characters of ``model``'s JSON schema (cached per class)."""
    try:
        return len(json.dumps(model.model_json_schema(), separators=(",", ":")))
    except Exception:  # a schema Pydantic can't build counts nothing; the call reports it
        return 0
