# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What one model at one endpoint can take: the standard ``capabilities`` keys.

Every key unlocks a part of the request or of the reply. A missing fact
means "not supported": no tools, no media, no media output, no reasoning
levels, unknown limits.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = ["Capabilities", "MediaOutputKind", "MediaSupport", "normalized_mime"]

_FROZEN = ConfigDict(frozen=True, extra="forbid")

MediaOutputKind = Literal["image", "audio", "video"]
"""The kinds of media a model may produce: ``Image``, ``Audio`` or ``Video`` output parts."""

_MIME_ALIASES = {"image/jpg": "image/jpeg"}
_TOKEN = r"[a-z0-9][a-z0-9!#$&^_.+-]*"
_MEDIA_KEY = re.compile(rf"{_TOKEN}/(?:\*|{_TOKEN})")


def normalized_mime(media_type: str) -> str:
    """``media_type`` in lower case without parameters, with ``image/jpg`` read as ``image/jpeg``.

    Capabilities, the history rule and adapters compare media types this way.
    """
    mime = media_type.split(";", 1)[0].strip().lower()
    return _MIME_ALIASES.get(mime, mime)


class MediaSupport(BaseModel):
    """How the model takes media of one type.

    ``inline`` means the content may be sent with the request (for example
    base64); ``url`` means the model may be given a link to it.
    """

    model_config = _FROZEN

    inline: bool = True
    url: bool = False

    @model_validator(mode="after")
    def _check_transport(self) -> MediaSupport:
        if not (self.inline or self.url):
            raise ValueError("media support needs inline or url; leave the media type out instead")
        return self


class Capabilities(BaseModel):
    """Read-only facts about one model at one endpoint.

    - ``tools``: the request may pass tools, and the model may call them.
    - ``media``: the media types the model takes, and how, keyed by MIME type:
      an exact type (``"image/png"``, ``"application/pdf"``) or all types of
      one kind (``"image/*"``, ``"audio/*"``). A type with no key is not
      supported. Keys are read in lower case, ``image/jpg`` as ``image/jpeg``.
    - ``media_output``: the media kinds the model produces as output parts
      (as configured: the adapter's settings turn media output on).
    - ``context_window``: the most tokens of conversation plus reply, if known.
    - ``max_output_tokens``: the highest reply ceiling an LLM may be loaded
      with, if known.
    - ``reasoning_levels``: the reasoning levels an LLM may be loaded with.
    """

    model_config = _FROZEN

    tools: bool = False
    media: Mapping[str, MediaSupport] = Field(default_factory=dict)
    media_output: tuple[MediaOutputKind, ...] = ()
    context_window: int | None = Field(default=None, gt=0)
    max_output_tokens: int | None = Field(default=None, gt=0)
    reasoning_levels: tuple[str, ...] = ()

    @field_validator("media", mode="after")
    @classmethod
    def _normalize_media(cls, media: Mapping[str, MediaSupport]) -> dict[str, MediaSupport]:
        normalized: dict[str, MediaSupport] = {}
        for key, support in media.items():
            mime = normalized_mime(key)
            if not _MEDIA_KEY.fullmatch(mime):
                raise ValueError(
                    f"media key {key!r} is not a MIME type such as image/png or image/*"
                )
            if mime in normalized:
                raise ValueError(f"media lists {mime} more than once")
            normalized[mime] = support
        return normalized

    @model_validator(mode="after")
    def _check_media_output(self) -> Capabilities:
        repeated = sorted({k for k in self.media_output if self.media_output.count(k) > 1})
        if repeated:
            raise ValueError(f"media_output lists {', '.join(repeated)} more than once")
        return self

    def media_support(self, media_type: str) -> MediaSupport | None:
        """How the model takes ``media_type``; ``None`` when it can't.

        A full type (``"image/png"``) matches its exact key first, then the
        key for its kind (``"image/*"``). A kind alone (``"image"``) asks
        whether the model takes some type of that kind: it matches any key of
        the kind, and the result allows what one of them allows.
        """
        mime = normalized_mime(media_type)
        major, slash, _ = mime.partition("/")
        if slash:
            return self.media.get(mime) or self.media.get(f"{major}/*")
        found = [support for key, support in self.media.items() if key.split("/")[0] == major]
        if not found:
            return None
        return MediaSupport(inline=any(s.inline for s in found), url=any(s.url for s in found))
