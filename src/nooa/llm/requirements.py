# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What an agent can't work without: ``Need`` flags and ``Requirements``.

Requirements are checked once, when an LLM is loaded; call sites never check
capabilities. The default is no requirements. A missing capability is a
``ConfigError`` that names every capability the model lacks.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass

from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import ConfigError

__all__ = ["Need", "Requirements", "check_requirements", "missing_requirements"]


class Need(enum.Flag):
    """Capabilities an agent may require; combine them with ``|``.

    Each flag unlocks one part of the request: ``IMAGES``, ``PDFS``,
    ``AUDIO`` and ``VIDEO`` let inputs and tool results carry that media
    (met by any type of that kind in ``Capabilities.media_input``, for example
    ``"image/png"`` or ``"image/*"``; ``PDFS`` by ``"application/pdf"``);
    ``TOOLS`` lets the request pass tools, which the model may call.
    ``IMAGE_OUTPUT``, ``AUDIO_OUTPUT`` and ``VIDEO_OUTPUT`` say the model can
    produce that media in its outputs (met by any type of that kind in
    ``Capabilities.media_output``, such as ``"image/png"`` or ``"image/*"``). Text,
    instructions, history, output types, the cache boundary and usage are
    always available, so they have no flag.
    """

    IMAGES = enum.auto()
    PDFS = enum.auto()
    AUDIO = enum.auto()
    VIDEO = enum.auto()
    TOOLS = enum.auto()
    IMAGE_OUTPUT = enum.auto()
    AUDIO_OUTPUT = enum.auto()
    VIDEO_OUTPUT = enum.auto()


# The media type each input need asks for: a bare kind (``"image"``) is met
# by any type of that kind in ``Capabilities.media_input`` (``"image/png"``,
# ``"image/*"``...), a full type only by that type or its ``<kind>/*`` key.
_MEDIA: dict[Need, str] = {
    Need.IMAGES: "image",
    Need.PDFS: "application/pdf",
    Need.AUDIO: "audio",
    Need.VIDEO: "video",
}
_LABELS = {
    Need.IMAGES: "images",
    Need.PDFS: "PDFs",
    Need.AUDIO: "audio",
    Need.VIDEO: "video",
    Need.TOOLS: "tools",
    Need.IMAGE_OUTPUT: "image output",
    Need.AUDIO_OUTPUT: "audio output",
    Need.VIDEO_OUTPUT: "video output",
}
# The kind each output need asks for, met by any type of it in ``media_output``.
_MEDIA_OUTPUT: dict[Need, str] = {
    Need.IMAGE_OUTPUT: "image",
    Need.AUDIO_OUTPUT: "audio",
    Need.VIDEO_OUTPUT: "video",
}


@dataclass(frozen=True)
class Requirements:
    """What one model slot needs: a flag set and number limits.

    ``Requirements(Need.IMAGES | Need.TOOLS, min_context=128_000)``.
    ``min_context`` is the smallest context window the slot accepts; a model
    whose window is unknown does not meet it.
    """

    need: Need = Need(0)
    min_context: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.need, Need):
            raise TypeError(f"need must be a Need flag set, got {type(self.need).__name__}")
        if self.min_context is not None and (
            isinstance(self.min_context, bool)
            or not isinstance(self.min_context, int)
            or self.min_context <= 0
        ):
            raise ValueError("min_context must be a positive int or None")


def _as_requirements(require: Requirements | Need | None) -> Requirements:
    if require is None:
        return Requirements()
    if isinstance(require, Need):
        return Requirements(require)
    if isinstance(require, Requirements):
        return require
    raise TypeError(f"require must be Requirements or Need, got {type(require).__name__}")


def missing_requirements(
    require: Requirements | Need | None, capabilities: Capabilities
) -> list[str]:
    """Describe each requirement ``capabilities`` don't meet, in a fixed order; empty if all met."""
    requirements = _as_requirements(require)
    missing: list[str] = []
    for flag in Need:
        if flag not in requirements.need:
            continue
        if flag is Need.TOOLS:
            has = capabilities.tools
        elif flag in _MEDIA_OUTPUT:
            has = capabilities.produces(_MEDIA_OUTPUT[flag])
        else:
            has = capabilities.media_support(_MEDIA[flag]) is not None
        if not has:
            missing.append(_LABELS[flag])
    wanted = requirements.min_context
    if wanted is not None:
        window = capabilities.context_window
        if window is None:
            missing.append(f"a context window of at least {wanted} tokens (the window is unknown)")
        elif window < wanted:
            missing.append(f"a context window of at least {wanted} tokens (it has {window})")
    return missing


def check_requirements(
    require: Requirements | Need | None,
    capabilities: Capabilities,
    *,
    alias: str | None = None,
    needed_by: str | None = None,
) -> None:
    """Raise a ``ConfigError`` naming every requirement ``capabilities`` don't meet.

    ``alias`` names the model and ``needed_by`` who requires it (for example
    ``"agent Researcher"``) in the message.
    """
    missing = missing_requirements(require, capabilities)
    if missing:
        subject = f"model {alias!r}" if alias else "the model"
        if needed_by:
            subject = f"{subject} for {needed_by}"
        raise ConfigError(f"{subject} lacks what is required: {', '.join(missing)}")
