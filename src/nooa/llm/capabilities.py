# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What one model at one endpoint can take: the standard ``capabilities`` keys.

Every key unlocks a part of the request. A missing fact means "not
supported": no tools, no media, no structured-output formats listed, no
reasoning levels, unknown limits.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

__all__ = ["Capabilities", "MediaCapabilities", "MediaKind", "MediaSupport"]

_FROZEN = ConfigDict(frozen=True, extra="forbid")

MediaKind = Literal["image", "pdf", "audio", "video"]
"""The kinds of media a model may take; ``pdf`` is a ``File`` of type ``application/pdf``."""


class MediaSupport(BaseModel):
    """How the model takes one kind of media.

    ``mime_types`` lists the accepted types; empty means any type of this
    kind. ``inline`` means the content may be sent with the request (for
    example base64); ``url`` means the model may be given a link to it.
    """

    model_config = _FROZEN

    mime_types: tuple[str, ...] = ()
    inline: bool = True
    url: bool = False

    @model_validator(mode="after")
    def _check_transport(self) -> MediaSupport:
        if not (self.inline or self.url):
            raise ValueError("media support needs inline or url; leave the media kind out instead")
        return self


class MediaCapabilities(BaseModel):
    """Which media kinds the model takes; a kind left out is not supported."""

    model_config = _FROZEN

    image: MediaSupport | None = None
    pdf: MediaSupport | None = None
    audio: MediaSupport | None = None
    video: MediaSupport | None = None

    def get(self, kind: MediaKind) -> MediaSupport | None:
        """The support for ``kind``, or ``None`` when the model can't take it."""
        return getattr(self, kind)


class Capabilities(BaseModel):
    """Read-only facts about one model at one endpoint.

    - ``tools``: the request may pass tools and any tool choice.
    - ``structured_output``: the formats the API offers for an output type,
      such as ``json_schema`` or ``json_object``. An output type works without
      any listed format; the adapter then uses the best way its API has.
    - ``media``: the media kinds the model takes, and how.
    - ``context_window``: the most tokens of conversation plus reply, if known.
    - ``max_output_tokens``: the highest reply ceiling an LLM may be loaded
      with, if known.
    - ``reasoning_levels``: the reasoning levels an LLM may be loaded with.
    """

    model_config = _FROZEN

    tools: bool = False
    structured_output: tuple[str, ...] = ()
    media: MediaCapabilities = Field(default_factory=MediaCapabilities)
    context_window: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    reasoning_levels: tuple[str, ...] = ()
