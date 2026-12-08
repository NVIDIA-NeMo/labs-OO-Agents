# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Media as session items: how a ``nooa.media`` object is recorded, loaded and summarised.

A picture is sent to a session as an item of its own, next to the text it belongs to
(``session.prompt(text, media=[image])`` admits the pictures and then the text). The turn that
takes them gets ``{"user_messages": [Image(...), "the text"]}``, and its first cell shows the
picture with the text.
"""

from __future__ import annotations

from typing import Any

from nooa.media import Media

__all__ = ["MAX_MEDIA_BYTES", "media_from_record", "media_marker", "media_to_record"]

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


def media_marker(item: Any, type_name: str = "") -> str | None:
    """A short line for a medium, for previews and transcripts; None if ``item`` is not one.

    Takes a ``nooa.media`` object, or its recorded form together with the recorded type name,
    so that code reading a session record never prints the medium's data.
    """
    if isinstance(item, Media):
        return f"[{item.modality} {item.media_type}]"
    if type_name.startswith("nooa.media:") and isinstance(item, dict) and "data_url" in item:
        kind = type_name.partition(":")[2].lower()
        return f"[{kind} {item.get('media_type', '')}]".replace(" ]", "]")
    return None
