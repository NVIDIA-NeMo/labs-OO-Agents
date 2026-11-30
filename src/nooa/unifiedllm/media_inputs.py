# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Explicit, route-local media permissions; no discovery or payload inspection."""

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from nooa.llm_types import CacheBoundary, LLMResponse
from nooa.media_inputs import MediaInput, _mime_hints, attachment_kind
from nooa.media_inputs import MediaInputs as MediaInputs
from nooa.media_inputs import validate_media_inputs as validate_media_inputs
from nooa.unifiedllm.adapters import _legacy_error_text
from nooa.unifiedllm.adapters._legacy_error_text import (
    unsupported_attachment_format as unsupported_attachment_format,
)
from nooa.unifiedllm.errors import FailureKind, LLMFailure, ReasoningReplayError

_NOTICE_SUBJECT = {
    "image": ("An image", "images"),
    "audio": ("An audio clip", "audio"),
    "video": ("A video", "video"),
    "pdf": ("A PDF", "PDF files"),
}


def removed_media_notice(kind: str) -> str:
    """The text the model sees in place of media it cannot receive."""
    if kind not in _NOTICE_SUBJECT:  # "file": any file that is not a PDF
        return "[A file was removed here. Only PDF files can be sent to a model.]"
    subject, plural = _NOTICE_SUBJECT[kind]
    return f"[{subject} was removed here because this model is not set up to receive {plural}.]"


# Inline image formats the common model APIs accept (OpenAI, Anthropic and
# Bedrock). This is a common floor, not a per-provider list (there is none
# yet): Gemini does not take GIF and OpenAI refuses animated GIF. Other types,
# such as SVG, BMP or TIFF, are refused by some providers; kept in history,
# such an image would fail every later request.
SENDABLE_IMAGE_TYPES = frozenset({"image/png", "image/jpeg", "image/gif", "image/webp"})
_IMAGE_TYPE_ALIASES = {"image/jpg": "image/jpeg"}


def _canonical_image_type(media_type: str) -> str:
    """``media_type`` in lower case without parameters, with ``image/jpg`` as ``image/jpeg``."""
    media_type = media_type.split(";", 1)[0].strip().lower()
    return _IMAGE_TYPE_ALIASES.get(media_type, media_type)


def unsendable_image_type(block: Mapping[str, Any]) -> str | None:
    """The MIME type of an inline image block models do not accept, else None.

    Every MIME hint of the block is checked (data URL, ``format``,
    ``media_type``, ``mime_type``; see ``nooa.media_inputs._mime_hints``),
    after lower-casing and dropping parameters. One hint outside
    ``SENDABLE_IMAGE_TYPES`` makes the image unsendable; two accepted hints
    that disagree do not. Only inline images are checked: for a remote URL the
    provider reads the real type from the server it downloads from, so a
    ``format`` hint next to it is not trusted to be wrong.
    """
    if attachment_kind(block) != "image" or not _is_inline(block):
        return None
    refused = sorted(
        {_canonical_image_type(hint) for hint in _mime_hints(block)} - SENDABLE_IMAGE_TYPES
    )
    return refused[0] if refused else None


def _is_inline(block: Mapping[str, Any]) -> bool:
    """True if ``block`` carries its bytes: a ``data:`` URL or a base64 ``source``."""
    nodes = [
        block,
        *(block[key] for key in ("image_url", "source") if isinstance(block.get(key), Mapping)),
    ]
    for node in nodes:
        if node.get("type") == "base64":
            return True
        for key in ("url", "image_url"):
            value = node.get(key)
            if isinstance(value, str) and value[:5].lower() == "data:":
                return True
    return False


def _sendable_image_block(block: Mapping[str, Any]) -> Mapping[str, Any]:
    """``block`` with its accepted MIME hints in canonical form, for the wire.

    ``image/JPG; q=1`` is sent as ``image/jpeg`` and ``DATA:image/PNG;...`` as
    ``data:image/png;...``. The caller's block is not modified; an unchanged
    block is returned as is.
    """

    def canonical(node: Mapping[str, Any]) -> Mapping[str, Any]:
        changed = {}
        for key in ("mime_type", "media_type", "format"):
            value = node.get(key)
            if isinstance(value, str) and "/" in value and _canonical_image_type(value) != value:
                changed[key] = _canonical_image_type(value)
        for key in ("url", "image_url"):
            value = node.get(key)
            if isinstance(value, str) and value[:5].lower() == "data:":
                end = min((i for i in (value.find(";"), value.find(",")) if i >= 0), default=5)
                url = "data:" + _canonical_image_type(value[5:end]) + value[end:]
                if url != value:
                    changed[key] = url
        return {**node, **changed} if changed else node

    result = canonical(block)
    for key in ("image_url", "source"):
        if isinstance(block.get(key), Mapping):
            node = canonical(block[key])
            if node is not block[key]:
                result = {**result, key: node}
    return result


def unsendable_image_notice(media_type: str) -> str:
    """The text the model sees in place of an image in a format models do not accept."""
    return (
        f"[An image was removed here: {media_type} images cannot be sent to a model. "
        "Only PNG, JPEG, GIF and WebP are accepted; convert it (for example render "
        "an SVG to PNG) and show it again.]"
    )


def rejected_media_notice(kind: str) -> str:
    """The text the model sees in place of media the provider could not read."""
    subject = _NOTICE_SUBJECT.get(kind, ("A file", "files"))[0]
    return f"[{subject} was removed here because the model provider could not read it.]"


def image_limit(exc: BaseException) -> int | None:
    """Typed image-count facts first; raw fallback for unmigrated clients only."""
    if isinstance(exc, LLMFailure):
        if exc.kind == FailureKind.MEDIA_LIMIT and exc.media_kind == "image":
            return exc.media_count_limit
        return None
    return _legacy_error_text.image_limit(exc)


def explicitly_rejected(exc, kind):
    """Typed kind is authoritative; never inspect a typed failure's cause."""
    if isinstance(exc, LLMFailure):
        return exc.kind == FailureKind.MEDIA_REJECTED and exc.media_kind == kind
    return _legacy_error_text.explicitly_rejected(exc, kind)


def _occurrences(messages, enabled: tuple[MediaInput, ...]):
    """Yield (message index, block index, kind, key) for each attachment a request sends.

    A message that is itself an attachment item has block index None.
    Attachments the filter replaces anyway (a kind not in ``enabled``, an
    image in a format models do not accept) are skipped, so a rejection can
    never be blamed on one of them. ``key`` names one attachment occurrence:
    its kind, its block's content and how many identical blocks came before it
    in this request.
    """
    seen: dict[tuple[str, str], int] = {}

    def occurrence(index, position, block):
        kind = attachment_kind(block)
        if kind is None or kind not in enabled or unsendable_image_type(block) is not None:
            return None
        payload = {k: v for k, v in block.items() if k != "cache_control"}
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=repr).encode()
        ).hexdigest()
        count = seen.get((kind, digest), 0)
        seen[(kind, digest)] = count + 1
        return index, position, kind, (kind, digest, count)

    for index, message in enumerate(messages):
        if isinstance(message, (LLMResponse, CacheBoundary)) or not isinstance(message, Mapping):
            continue
        if attachment_kind(message) is not None:
            found = occurrence(index, None, message)
            if found:
                yield found
            continue
        slot = "output" if message.get("type") == "function_call_output" else "content"
        content = message.get(slot)
        if not isinstance(content, (list, tuple)):
            continue
        for position, block in enumerate(content):
            found = occurrence(index, position, block) if isinstance(block, Mapping) else None
            if found:
                yield found


def media_occurrences(messages, enabled: tuple[MediaInput, ...]):
    """The attachment occurrences a request sends, oldest first, as (kind, key)."""
    return [(kind, key) for *_, kind, key in _occurrences(messages, enabled)]


def _replacement(kind, block, rejected: bool, enabled) -> str | None:
    """The notice that replaces an attachment block on the wire, or None to send it."""
    if kind not in enabled:
        return removed_media_notice(kind)
    bad_type = unsendable_image_type(block) if kind == "image" else None
    if bad_type is not None:
        return unsendable_image_notice(bad_type)
    return rejected_media_notice(kind) if rejected else None


def filter_media_messages(messages, enabled: tuple[MediaInput, ...], excluded=frozenset()):
    """Return a copy of ``messages`` with media that is not ``enabled`` replaced.

    Each disabled attachment is replaced by a short text notice (see
    ``removed_media_notice``) so the model knows something was removed. Three
    places are checked: a message that is itself an attachment item (Responses
    input allows these at the top level), an assistant ``audio`` field, and the
    blocks of a ``content`` list (``output`` for ``function_call_output`` items).
    ``excluded`` holds keys from ``media_occurrences`` that the current
    connection rejected; each such attachment becomes a ``rejected_media_notice``.
    An enabled inline image in a format models do not accept (such as SVG)
    becomes an ``unsendable_image_notice``; an accepted one is sent with its
    MIME type in canonical form (``image/jpg`` as ``image/jpeg``).
    Tool arguments, reasoning and vendor extensions are not inspected.
    ``LLMResponse`` and ``CacheBoundary`` objects are passed through unchanged;
    their native content is checked later by ``check_replayed_native_media``. The input
    list and its messages are not modified.
    """
    rejected = {
        (index, position)
        for index, position, _, key in _occurrences(messages, enabled)
        if key in excluded
    }
    result = []
    for message_index, message in enumerate(messages):
        if isinstance(message, (LLMResponse, CacheBoundary)) or not isinstance(message, Mapping):
            result.append(message)
            continue
        item = dict(message)
        kind = attachment_kind(item)
        if kind is not None:
            # The whole message is an attachment item, so there is no content
            # list to filter: replace the item with a user notice.
            notice = _replacement(kind, item, (message_index, None) in rejected, enabled)
            result.append(
                {"role": "user", "content": notice}
                if notice is not None
                else _sendable_image_block(item)
                if kind == "image"
                else item
            )
            continue
        slot = "output" if item.get("type") == "function_call_output" else "content"
        if isinstance(item.get(slot), tuple):
            # A tuple of blocks is sent like a list, so it must be filtered like one.
            item[slot] = list(item[slot])
        if (
            item.get("role") == "assistant"
            and item.get("audio") is not None
            and "audio" not in enabled
        ):
            item.pop("audio")
            notice = removed_media_notice("audio")
            if isinstance(item.get(slot), str):
                item[slot] += "\n" + notice
            elif isinstance(item.get(slot), list):
                item[slot] = [*item[slot], {"type": "text", "text": notice}]
            else:
                item[slot] = notice
        content = item.get(slot)
        if isinstance(content, list):
            blocks = []
            for position, block in enumerate(content):
                kind = attachment_kind(block) if isinstance(block, Mapping) else None
                notice = (
                    None
                    if kind is None
                    else _replacement(kind, block, (message_index, position) in rejected, enabled)
                )
                if notice is not None:
                    text_type = "input_text" if slot == "output" else "text"
                    blocks.append({"type": text_type, "text": notice})
                else:
                    blocks.append(_sendable_image_block(block) if kind == "image" else block)
            item[slot] = blocks
        result.append(item)
    return result


def check_replayed_native_media(
    native: Mapping[str, Any], enabled: tuple[MediaInput, ...] | None, *, interface: str = "chat"
) -> None:
    """Check the native content of a replayed assistant turn before it is sent.

    ``native`` is the provider's own message for an earlier assistant turn. It is
    replayed as one unit and cannot be partly edited, so media cannot be removed
    from it the way ``filter_media_messages`` removes it from ordinary messages.

    ``enabled=None`` skips both checks: direct projection helpers that do not
    apply media permissions keep their existing contract. Otherwise two checks
    run in order:

    1. If ``native`` contains a media kind that is not in ``enabled``, raise
       ``ReasoningReplayError``. The caller must replay a portable version of the
       turn instead.
    2. Raise ``ValueError`` if ``native`` contains media that ``interface`` cannot
       send (see ``nooa.media_policy``).
    """
    if enabled is None:
        return
    content = native.get("content")
    kinds = ["audio"] if native.get("audio") is not None else []
    if isinstance(content, (list, tuple)):
        kinds.extend(attachment_kind(block) for block in content if isinstance(block, Mapping))
    if any(kind is not None and kind not in enabled for kind in kinds):
        raise ReasoningReplayError(
            "Cannot remove disabled media from opaque assistant state; "
            "supply a portable assistant turn instead."
        )
    from nooa.media_interfaces import reject_unsupported_media

    reject_unsupported_media([native], interface)
