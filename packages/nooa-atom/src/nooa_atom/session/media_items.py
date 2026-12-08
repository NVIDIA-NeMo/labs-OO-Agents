# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Media as session items: how a ``nooa.media`` object is recorded, loaded and summarised.

A message with pictures is one item: a tuple of its text and its pictures
(``session.prompt(text, media=[image])`` admits ``(text, image)``). The turn that takes it gets
``{"user_messages": [("the text", Image(...))]}``, and its first cell shows the picture with the
text. A picture sent without text is the ``Image`` itself.
"""

from __future__ import annotations

from typing import Any

import nooa.media
from nooa.media import Media

__all__ = [
    "MAX_MEDIA_BYTES",
    "has_media_parts",
    "media_from_record",
    "media_marker",
    "media_to_record",
    "parts_from_record",
    "parts_to_record",
]

# The key that marks a medium inside a recorded tuple; its value is the medium's class name.
_PART_CLASS = "nooa_media"

# A safety bound on what one item may bring into a session and its record, not a limit on text
# a model reads. A larger medium is refused when it is admitted.
MAX_MEDIA_BYTES = 20_000_000


def media_to_record(media: Media) -> dict[str, Any]:
    """The JSON form of a medium in the session record: its media type and its data."""
    size = media.size_bytes or 0
    if size > MAX_MEDIA_BYTES:  # snapshot: allow reject oversized attachments; nothing is shown
        raise ValueError(
            f"a {media.modality} sent to a session may be {MAX_MEDIA_BYTES} bytes at most, got {size}"
        )
    record: dict[str, Any] = {"media_type": media.media_type, "data_url": media.data_url}
    if media.vendor_metadata:
        record["vendor_metadata"] = media.vendor_metadata
    return record


def media_from_record(cls: type[Media], record: Any) -> Media:
    """Rebuild a medium of class ``cls`` from its recorded form."""
    if not isinstance(record, dict) or not isinstance(record.get("data_url"), str):
        raise ValueError(f"not a recorded {cls.__name__}")
    return cls(
        data_url=record["data_url"],
        media_type=str(record.get("media_type", "")),
        vendor_metadata=record.get("vendor_metadata") or None,
    )


def has_media_parts(item: Any) -> bool:
    """Whether ``item`` is a message with media: a tuple that holds at least one medium."""
    return isinstance(item, tuple) and any(isinstance(part, Media) for part in item)


def parts_to_record(item: tuple[Any, ...]) -> list[Any]:
    """The JSON form of a message with media: its strings, and each medium with its class."""
    record: list[Any] = []
    for part in item:
        if isinstance(part, str):
            record.append(part)
        elif isinstance(part, Media):
            record.append({_PART_CLASS: type(part).__name__, **media_to_record(part)})
        else:
            raise TypeError(
                f"a message with media holds text and nooa.media objects, got {type(part).__name__}"
            )
    return record


def _is_recorded_part(part: Any) -> bool:
    return isinstance(part, dict) and isinstance(part.get(_PART_CLASS), str)


def parts_from_record(record: Any) -> tuple[Any, ...] | None:
    """Rebuild a message with media from its recorded form; None if ``record`` is not one."""
    if not isinstance(record, list) or not any(_is_recorded_part(part) for part in record):
        return None
    parts: list[Any] = []
    for part in record:
        if isinstance(part, str):
            parts.append(part)
            continue
        cls = getattr(nooa.media, part[_PART_CLASS], None) if _is_recorded_part(part) else None
        if not (isinstance(cls, type) and issubclass(cls, Media)):
            return None
        try:
            parts.append(media_from_record(cls, part))
        except ValueError:
            return None
    return tuple(parts)


def media_marker(item: Any, type_name: str = "") -> str | None:
    """A short line for a medium or a message with media; None if ``item`` is neither.

    Takes the item itself, or its recorded form together with the recorded type name, so that
    code reading a session record never prints a medium's data. A message with media reads as
    its text followed by one marker for each medium: ``What is this? [image image/png]``.
    """
    if isinstance(item, Media):
        return f"[{item.modality} {item.media_type}]"
    if has_media_parts(item):
        return " ".join(
            part if isinstance(part, str) else media_marker(part) or "" for part in item
        )
    if type_name.startswith("nooa.media:") and isinstance(item, dict) and "data_url" in item:
        return _recorded_marker(type_name.partition(":")[2], item)
    if isinstance(item, list) and any(_is_recorded_part(part) for part in item):
        return " ".join(
            part
            if isinstance(part, str)
            else _recorded_marker(str(part.get(_PART_CLASS, "media")), part)
            if isinstance(part, dict)
            else ""
            for part in item
        )
    return None


def _recorded_marker(class_name: str, record: dict[str, Any]) -> str:
    return f"[{class_name.lower()} {record.get('media_type', '')}]".replace(" ]", "]")
