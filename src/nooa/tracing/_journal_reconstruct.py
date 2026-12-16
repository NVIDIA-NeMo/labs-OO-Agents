# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Rebuild OpenInference message attributes from journal skeletons and blocks.

Shared by the viewer (which reads journal records from SQLite) and
trace-explorer (which reads them from ``*.nooa.jsonl`` files).
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from typing import Any

log = logging.getLogger(__name__)


def _resolve_message(msg: dict[str, Any], blocks: dict[str, str]) -> dict[str, Any]:
    """Resolve a journal-skeleton message back to its v2-shape, in-line content.

    Inverse of :func:`nooa.tracing._litellm_journal._skeleton_dict_message`
    (and the same for ``_journal_builder.build_journal_payload``):

    * ``parts: [{block_hash}]`` / ``[{text}]`` -> ``content`` (string, parts joined).
    * ``tool_calls[i].function.arguments_hash`` -> ``arguments``.
    * ``reasoning_content_hash`` -> ``reasoning_content``.
    * ``image_hashes`` -> ``images`` (placeholder URLs in resolution order).

    Block hashes that don't resolve (``hash`` not in *blocks*) are kept as a
    ``<missing block: {hash}>`` placeholder so the gap is visible in the
    download rather than silently empty.

    Messages that already have ``content`` (no ``parts``) pass through
    unchanged -- the v3 protocol can carry both shapes simultaneously.
    """
    out = dict(msg)

    reasoning_hash = out.pop("reasoning_content_hash", None)
    if reasoning_hash is not None and "reasoning_content" not in out:
        out["reasoning_content"] = blocks.get(reasoning_hash, f"<missing block: {reasoning_hash}>")

    parts = out.pop("parts", None)
    if parts is not None and "content" not in out:
        text_pieces: list[str] = []
        for p in parts:
            if not isinstance(p, dict):
                continue
            if "block_hash" in p:
                h = p["block_hash"]
                resolved = blocks.get(h)
                if resolved is None:
                    text_pieces.append(f"<missing block: {h}>")
                else:
                    text_pieces.append(resolved)
            elif "text" in p:
                text_pieces.append(str(p["text"]))
        out["content"] = "".join(text_pieces) if text_pieces else None

    tcs = out.get("tool_calls")
    if tcs:
        new_tcs: list[dict[str, Any]] = []
        for tc in tcs:
            new_tc = dict(tc)
            fn = dict(new_tc.get("function") or {})
            if "arguments" not in fn and "arguments_hash" in fn:
                ah = fn.pop("arguments_hash")
                resolved = blocks.get(ah)
                fn["arguments"] = resolved if resolved is not None else f"<missing block: {ah}>"
            new_tc["function"] = fn
            new_tcs.append(new_tc)
        out["tool_calls"] = new_tcs

    img_hashes = out.pop("image_hashes", None)
    if img_hashes is not None and "images" not in out:
        out["images"] = [_resolve_image(blocks.get(h, f"<missing block: {h}>")) for h in img_hashes]

    return out


def _resolve_image(s: str) -> Any:
    """Reverse the canonical-JSON encoding ``_encode_image`` does for
    non-string images so the round-tripped ``images`` list matches what
    the runtime originally rendered.

    ``_encode_image`` is "if str: pass-through, else canonical JSON".
    Only dict/list inputs ever produce JSON output, so the inverse
    accepts only ``dict`` / ``list`` results.  Anything else (decode
    failure, or a string input that happens to be valid JSON for a
    scalar like ``"null"`` / ``"42"`` / ``"true"``) is returned
    verbatim, matching what the runtime saw.
    """
    if not isinstance(s, str):
        return s
    try:
        decoded = json.loads(s)
    except (json.JSONDecodeError, ValueError):
        return s
    if isinstance(decoded, (dict, list)):
        return decoded
    # JSON scalar (str / int / float / bool / None) decoded from a
    # string -- ``_encode_image`` of a string never produces this, so
    # the source must be a plain-text image whose contents happen to
    # parse as a JSON scalar.  Keep the original string.
    return s


def _flatten_msg_to_attrs(msg: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """Convert a message dict to OTLP-format flat attribute dicts.

    Inverse of the OpenInference ``_extract_messages`` logic::

        {"role": "user", "content": "hi"}
        → [{"key": "…role", "value": {"stringValue": "user"}},
           {"key": "…content", "value": {"stringValue": "hi"}}]

    ``content: None`` is omitted (not emitted as ``"None"``).
    """

    def _str(key: str, val: str) -> dict[str, Any]:
        return {"key": key, "value": {"stringValue": val}}

    attrs: list[dict[str, Any]] = [_str(f"{prefix}.role", msg.get("role", ""))]

    content = msg.get("content")
    if content is not None:
        attrs.append(_str(f"{prefix}.content", str(content)))

    tool_call_id = msg.get("tool_call_id")
    if tool_call_id:
        attrs.append(_str(f"{prefix}.tool_call_id", tool_call_id))

    for j, tc in enumerate(msg.get("tool_calls") or []):
        tcp = f"{prefix}.tool_calls.{j}.tool_call"
        attrs.append(_str(f"{tcp}.id", tc.get("id", "")))
        fn = tc.get("function") or {}
        attrs.append(_str(f"{tcp}.function.name", fn.get("name", "")))
        attrs.append(_str(f"{tcp}.function.arguments", fn.get("arguments", "")))

    return attrs


def _media_content_attrs(
    image_hashes: list[Any],
    blocks: dict[str, str],
    prefix: str,
    media_url: Callable[[str], str] | None,
) -> list[dict[str, Any]]:
    """Flatten a message's ``show()`` media to OpenInference ``contents`` attrs.

    One ``{prefix}.contents.{k}.message_content.*`` group per block that is a
    known media block: ``type`` (image/audio/video/file), ``media.hash``,
    ``media.mime_type``, optional ``media.filename``, and the URL as
    ``image.image.url`` (images, the OpenInference key) or ``media.url``.

    With *media_url* (the UI path) inline payloads become a reference URL
    built from the block hash, so span listings stay small and the browser
    fetches each blob from the media endpoint. Without it (the export path)
    the original data URL is inlined so a download round-trips.
    """
    from nooa.tracing._media_parts import describe_media_block, media_data_url

    def _str(key: str, val: str) -> dict[str, Any]:
        return {"key": key, "value": {"stringValue": val}}

    out: list[dict[str, Any]] = []
    k = 0
    for h in image_hashes:
        if not isinstance(h, str) or h not in blocks:
            continue
        desc = describe_media_block(_resolve_image(blocks[h]))
        if desc is None:
            continue
        if "url" in desc or media_url is None:
            url = media_data_url(desc)
        else:
            url = media_url(h)
        if not url:
            continue
        cp = f"{prefix}.contents.{k}.message_content"
        out.append(_str(f"{cp}.type", desc["kind"]))
        out.append(_str(f"{cp}.media.hash", h))
        out.append(_str(f"{cp}.media.mime_type", desc.get("mime_type", "")))
        if desc.get("filename"):
            out.append(_str(f"{cp}.media.filename", desc["filename"]))
        if desc["kind"] == "image":
            out.append(_str(f"{cp}.image.image.url", url))
        else:
            out.append(_str(f"{cp}.media.url", url))
        k += 1
    return out


def _augment_span_attrs(
    attrs: list[dict[str, Any]],
    call: dict[str, Any],
    blocks: dict[str, str] | None = None,
    media_url: Callable[[str], str] | None = None,
) -> list[dict[str, Any]]:
    """Augment LLM message attrs with journal-reconstructed content.

    Each input/output message is in v3 wire shape (``parts:
    [{block_hash}]`` / ``arguments_hash``); *blocks* is the
    ``{hash: content}`` map used to resolve those references back to
    in-line content before flattening to OTLP attributes.

    "Soft" augmentation: only the indices the journal call actually
    supplies are replaced.  If the call record is missing some
    messages (hash miss, partial delivery, downgraded skeleton from
    the no-sideband fallback path) the original ``llm.input_messages.N.*``
    attrs at indices the journal didn't cover are preserved -- a
    truncated journal must not erase content the span already had.

    ``show()`` media (``image_hashes``) become ``message.contents.*`` attrs;
    *media_url* maps a block hash to a reference URL (see
    :func:`_media_content_attrs`).
    """
    blocks = blocks or {}
    call_id = call.get("call_id", "<unknown>")

    def _augmented(prefix: str, raw_messages: list) -> tuple[list[dict], set[int]]:
        out: list[dict] = []
        covered: set[int] = set()
        idx = 0
        for raw_i, msg in enumerate(raw_messages):
            if not msg:
                log.warning(
                    "_augment_span_attrs: message at %s index %d missing for call_id=%r",
                    prefix,
                    raw_i,
                    call_id,
                )
                continue
            resolved = _resolve_message(msg, blocks)
            msg_prefix = f"{prefix}.{idx}.message"
            out.extend(_flatten_msg_to_attrs(resolved, msg_prefix))
            image_hashes = msg.get("image_hashes")
            if isinstance(image_hashes, list) and image_hashes:
                out.extend(_media_content_attrs(image_hashes, blocks, msg_prefix, media_url))
            covered.add(idx)
            idx += 1
        return out, covered

    in_attrs, in_covered = _augmented("llm.input_messages", list(call.get("input_skeleton") or []))
    out_attrs, out_covered = _augmented(
        "llm.output_messages", list(call.get("output_messages") or [])
    )

    def _index_of(key: str, prefix: str) -> int | None:
        # ``llm.input_messages.7.message.foo`` -> 7
        rest = key[len(prefix) + 1 :]  # drop "{prefix}."
        head, _, _ = rest.partition(".")
        try:
            return int(head)
        except ValueError:
            return None

    kept: list[dict[str, Any]] = []
    for a in attrs:
        k = a["key"]
        if k.startswith("llm.input_messages."):
            i = _index_of(k, "llm.input_messages")
            if i is not None and i in in_covered:
                continue  # journal supplies this index; drop the stored attr
        elif k.startswith("llm.output_messages."):
            i = _index_of(k, "llm.output_messages")
            if i is not None and i in out_covered:
                continue
        kept.append(a)

    return kept + in_attrs + out_attrs
