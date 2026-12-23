# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The default token estimate: characters times a calibrated ratio.

``default_estimate`` counts the characters of turns, parts or a whole request
(the text of instructions, inputs, outputs, tool calls and results, and for a
request the tools and the output type's schema) and multiplies them by a
tokens-per-character ratio. Media, files and reasoning without readable text
count a fixed allowance each, since their real size is known only to the
provider. ``calibrated`` folds a reply's reported input tokens into a
``Calibration``, whose ``ratio`` the estimate then uses.

Everything here is local and synchronous: no network call, no I/O.
"""

from __future__ import annotations

import functools
import json
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, NamedTuple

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

if TYPE_CHECKING:
    from nooa.llm.llm import LLM

__all__ = [
    "CALIBRATION_DECAY",
    "DEFAULT_TOKENS_PER_CHAR",
    "MEDIA_CHARS",
    "REASONING_CHARS",
    "Calibration",
    "Part",
    "calibrated",
    "default_estimate",
    "default_text_estimate",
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

CALIBRATION_DECAY = 0.8
"""How much of the earlier replies' sums each new reply keeps.

At 0.8 a reply's weight halves after about three more replies, so the ratio
follows a change of model or content within a few calls, while each reply
counts in proportion to its size (see ``Calibration``).
"""


class Calibration(NamedTuple):
    """Decayed sums of reported input tokens and of the estimated characters they were for.

    ``ratio`` is ``tokens / chars``: each reply weighs as much as its request
    is large, so a small call (whose fixed overhead makes its own
    tokens-per-character high) barely moves the ratio of large requests.
    The tuple is immutable: an owner keeps one and replaces it in one
    assignment, so concurrent updates never mix two states; when two land
    at once, the last writer wins (one reply's sample is lost, the ratio
    stays a valid one).
    """

    tokens: float
    chars: float

    @property
    def ratio(self) -> float:
        """Tokens per character."""
        return self.tokens / self.chars


def default_estimate(
    items: LLMRequest | Sequence[Turn | Part], tokens_per_char: float = DEFAULT_TOKENS_PER_CHAR
) -> int:
    """The estimated input tokens of ``items``: characters times ``tokens_per_char``.

    Turns and parts are additive: each item of ``items`` is estimated on its
    own and rounded up to a whole token, then the results are summed, with
    no per-message overhead, so
    ``default_estimate([a, b]) == default_estimate([a]) + default_estimate([b])``.
    Rounding is per item of the sequence: ``[Input(parts=(a, b))]`` rounds
    once, ``[a, b]`` twice, so a non-empty item is never 0 tokens and the
    sum is over by less than one token per item. A request is its turns plus
    its tools and output type (rounded up once). A ``str`` part is text
    (``Content``); a bare ``str`` given as ``items`` counts as one text part,
    not as a sequence of characters.
    """
    if isinstance(items, LLMRequest):
        extra = _request_chars(items)
        return default_estimate(items.turns, tokens_per_char) + math.ceil(extra * tokens_per_char)
    if isinstance(items, str):
        items = (items,)
    return sum(math.ceil(_item_chars(item) * tokens_per_char) for item in items)


def default_text_estimate(text: str) -> int:
    """The default estimate of ``text`` as one text part, with no model to calibrate it."""
    return default_estimate((text,))


def calibrated(
    calibration: Calibration | None, request: LLMRequest, usage: LLMUsage | None
) -> Calibration | None:
    """``calibration`` after a reply to ``request`` reported ``usage``.

    ``None`` is the state before any reply. Both sums are multiplied by
    ``CALIBRATION_DECAY`` and the reply's reported ``input_tokens`` and the
    request's characters are added. No reported count, or a request without
    characters, keeps ``calibration``.

    Media count as a fixed allowance of characters (``MEDIA_CHARS``), not by
    their real token cost. So media-heavy requests influence the ratio: when
    the provider charges more (or fewer) tokens for media than that
    allowance, the ratio, and with it the text estimates, rises (or falls).
    """
    if usage is None or not usage.input_tokens:
        return calibration
    chars = _chars(request)
    if chars <= 0:
        return calibration
    if calibration is None:
        return Calibration(float(usage.input_tokens), float(chars))
    return Calibration(
        calibration.tokens * CALIBRATION_DECAY + usage.input_tokens,
        calibration.chars * CALIBRATION_DECAY + chars,
    )


def estimate_text_tokens(llm: LLM | None, text: str) -> int:
    """The estimated tokens of ``text`` as one input part, by ``llm.estimate_tokens``.

    Without a model (``None``: an agent with only a decision model, or no
    model yet) the text is counted by ``default_text_estimate``. Empty text
    is 0 tokens.
    """
    if not text:
        return 0
    if llm is None:
        return default_text_estimate(text)
    return llm.estimate_tokens((text,))


def _chars(request: LLMRequest) -> int:
    """All the characters ``request`` sends, without rounding."""
    return sum(_item_chars(turn) for turn in request.turns) + _request_chars(request)


def _request_chars(request: LLMRequest) -> int:
    """The characters of ``request``'s tools and output type."""
    chars = sum(
        len(tool.name) + len(tool.description) + _schema_chars(tool.parameters_model)
        for tool in request.tools
    )
    if request.output_type is not None:
        chars += _schema_chars(request.output_type)
    return chars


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
