# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Media as session items: how a ``nooa.media`` object is recorded, loaded and summarised.

A message with pictures is one item: a tuple of its text and its pictures
(``session.prompt(text, media=[image])`` admits ``(text, image)``). The turn that takes it gets
``{"user_messages": [("the text", Image(...))]}``, and its first cell shows the picture with the
text. A picture sent without text is the ``Image`` itself.
"""

from __future__ import annotations

import importlib
import json
from typing import Any

from nooa.media import Media

__all__ = [
    "MAX_MEDIA_BYTES",
    "MEDIA_MESSAGE_TYPE",
    "copy_parts",
    "has_media_parts",
    "media_from_record",
    "media_marker",
    "media_to_record",
    "parts_from_record",
    "parts_without_media",
    "parts_to_record",
]

# The type recorded for a message with media. It names no class: only a tuple that held a
# medium when it was admitted is recorded under it, so ordinary data (a tuple of dicts that
# happen to look like a recorded medium) is never taken for one when the record is read.
MEDIA_MESSAGE_TYPE = "nooa_atom.session:media_message"

# The key that marks a medium inside a recorded message; its value is ``module:qualname`` of
# the medium's class.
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


def _class_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _media_class(name: Any) -> type[Media] | None:
    if not isinstance(name, str):
        return None
    module_name, _, qualname = name.partition(":")
    try:
        target: Any = importlib.import_module(module_name)
        for part in qualname.split("."):
            target = getattr(target, part)
    except (ImportError, AttributeError, ValueError):
        return None
    return target if isinstance(target, type) and issubclass(target, Media) else None


def parts_to_record(item: tuple[Any, ...]) -> list[Any]:
    """The JSON form of a message with media: its strings, and each medium with its class."""
    record: list[Any] = []
    for part in item:
        if isinstance(part, str):
            record.append(part)
        elif isinstance(part, Media):
            record.append({_PART_CLASS: _class_name(type(part)), **media_to_record(part)})
        else:
            raise TypeError(
                f"a message with media holds text and nooa.media objects, got {type(part).__name__}"
            )
    return record


def parts_from_record(record: Any) -> tuple[Any, ...] | None:
    """Rebuild a message recorded as ``MEDIA_MESSAGE_TYPE``; None if it cannot be rebuilt."""
    if not isinstance(record, list):
        return None
    parts: list[Any] = []
    for part in record:
        if isinstance(part, str):
            parts.append(part)
            continue
        cls = _media_class(part.get(_PART_CLASS)) if isinstance(part, dict) else None
        if cls is None:
            return None
        try:
            parts.append(media_from_record(cls, part))
        except ValueError:
            return None
    return tuple(parts)


def parts_without_media(record: Any) -> tuple[str, ...]:
    """What is left of a recorded message whose media cannot be rebuilt: its text and notices.

    Each medium is replaced by a short notice, so the recorded data never reaches a model or a
    person as text.
    """
    if not isinstance(record, list):
        return ("[a message with media could not be restored]",)
    parts: list[str] = []
    for part in record:
        if isinstance(part, str):
            parts.append(part)
        elif isinstance(part, dict):
            name = str(part.get(_PART_CLASS, "media")).rpartition(":")[2].rpartition(".")[2]
            marker = _recorded_marker(name, part)
            parts.append(f"{marker[:-1]}: could not be restored]")
        else:
            parts.append("[a part of this message could not be restored]")
    return tuple(parts)


def copy_parts(item: tuple[Any, ...]) -> tuple[Any, ...]:
    """A copy of a message with media that shares nothing with the sender.

    Each medium is rebuilt as its own class from its record. Raises for a part that is neither
    text nor a medium, and for a medium over the size bound.
    """
    parts_to_record(item)  # the same checks as recording, before anything is copied
    return tuple(
        part
        if isinstance(part, str)
        # Through JSON, so nothing nested (the vendor metadata) is shared with the sender.
        else media_from_record(type(part), json.loads(json.dumps(media_to_record(part))))
        for part in item
    )


def media_marker(item: Any, type_name: str = "") -> str | None:
    """A short line for a medium or a message with media; None if ``item`` is neither.

    Takes the item itself, or its recorded form together with the recorded type name, so that
    code reading a session record never prints a medium's data. A message with media reads as
    its text followed by one marker for each medium: ``What is this? [image image/png]``.
    Recorded data is recognised by its recorded type alone, never by its shape.
    """
    if isinstance(item, Media):
        return f"[{item.modality} {item.media_type}]"
    if has_media_parts(item):
        return " ".join(
            part if isinstance(part, str) else media_marker(part) or "" for part in item
        )
    if isinstance(item, dict) and "data_url" in item:
        # A medium recorded on its own, of a ``nooa.media`` class or a host's subclass of one.
        cls = _media_class(type_name) if type_name else None
        if cls is not None:
            return _recorded_marker(cls.__name__, item)
    if type_name == MEDIA_MESSAGE_TYPE and isinstance(item, list):
        return " ".join(
            part
            if isinstance(part, str)
            else _recorded_marker(
                str(part.get(_PART_CLASS, "media")).rpartition(":")[2].rpartition(".")[2], part
            )
            if isinstance(part, dict)
            else ""
            for part in item
        )
    return None


def _recorded_marker(class_name: str, record: dict[str, Any]) -> str:
    return f"[{class_name.lower()} {record.get('media_type', '')}]".replace(" ]", "]")
