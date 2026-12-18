# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Storage-independent codec for NOOA's portable message journal format.

Shared by:

- ``nooa.tracing._journal_file_exporter`` (writer)
- ``nooa.trace_explorer.explorer`` (direct file reader)
- ``nooa.viewer.otlp_store`` (SQLite-backed reconstruction)
- ``nooa_cli.commands._otlp_helpers`` (CLI trace importers)

The codec owns the journal format constants, envelope validation, message
resolution (blocks, tool-call arguments, reasoning content, media), OTLP
attribute flattening, in-memory accumulation, and span reconstruction with
diagnostics.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Format constants
# ---------------------------------------------------------------------------

JOURNAL_ENVELOPE_KEY = "nooaJournal"
JOURNAL_FORMAT = "nooa.message_journal"
JOURNAL_VERSION = 1
JOURNAL_RECORD_TYPES = frozenset({"manifest", "blocks", "call"})


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class JournalFormatError(ValueError):
    """Base error for invalid or unsupported NOOA message journal records."""


class UnsupportedJournalVersionError(JournalFormatError):
    """Raised when a journal envelope uses an unsupported format or version."""


class MalformedJournalRecordError(JournalFormatError):
    """Raised when a journal envelope is structurally invalid."""


# ---------------------------------------------------------------------------
# Envelope builders & parsers
# ---------------------------------------------------------------------------


def build_manifest_envelope(session_id: str | None) -> dict[str, Any]:
    """Build a portable journal ``manifest`` envelope."""
    return {
        JOURNAL_ENVELOPE_KEY: {
            "format": JOURNAL_FORMAT,
            "version": JOURNAL_VERSION,
            "type": "manifest",
            "session_id": session_id or "",
        }
    }


def build_blocks_envelope(session_id: str, blocks: list[dict[str, str]]) -> dict[str, Any]:
    """Build a portable journal ``blocks`` envelope."""
    return {
        JOURNAL_ENVELOPE_KEY: {
            "format": JOURNAL_FORMAT,
            "version": JOURNAL_VERSION,
            "type": "blocks",
            "session_id": session_id,
            "blocks": blocks,
        }
    }


def build_call_envelope(session_id: str, call: dict[str, Any]) -> dict[str, Any]:
    """Build a portable journal ``call`` envelope."""
    return {
        JOURNAL_ENVELOPE_KEY: {
            "format": JOURNAL_FORMAT,
            "version": JOURNAL_VERSION,
            "type": "call",
            "session_id": session_id,
            "call": call,
        }
    }


def is_journal_envelope(body: Any) -> bool:
    """Return True if *body* is a dict carrying the ``nooaJournal`` envelope key."""
    return isinstance(body, dict) and JOURNAL_ENVELOPE_KEY in body


def parse_journal_envelope(body: Any) -> dict[str, Any] | None:
    """Validate and unwrap a NOOA journal envelope, or return ``None`` for other lines.

    Returns the inner ``nooaJournal`` dict for valid ``manifest``, ``blocks``,
    and ``call`` records.

    Raises:
        UnsupportedJournalVersionError: If ``format`` or ``version`` is unsupported.
        MalformedJournalRecordError: If the envelope or its payload is malformed.
    """
    if not isinstance(body, dict) or JOURNAL_ENVELOPE_KEY not in body:
        return None

    record = body[JOURNAL_ENVELOPE_KEY]
    if not isinstance(record, dict):
        raise MalformedJournalRecordError(
            f"Malformed {JOURNAL_ENVELOPE_KEY} record: expected JSON object, "
            f"got {type(record).__name__}"
        )

    fmt = record.get("format")
    if fmt != JOURNAL_FORMAT:
        raise UnsupportedJournalVersionError(
            f"Unsupported journal format {fmt!r} (expected {JOURNAL_FORMAT!r})"
        )

    version = record.get("version")
    if isinstance(version, bool) or version != JOURNAL_VERSION:
        raise UnsupportedJournalVersionError(
            f"Unsupported journal version {version!r} (supported version: {JOURNAL_VERSION})"
        )

    record_type = record.get("type")
    if not isinstance(record_type, str) or record_type not in JOURNAL_RECORD_TYPES:
        raise MalformedJournalRecordError(
            f"Unknown journal record type {record_type!r} "
            f"(expected one of: {', '.join(sorted(JOURNAL_RECORD_TYPES))})"
        )

    session_id = record.get("session_id")
    if session_id is not None and not isinstance(session_id, str):
        raise MalformedJournalRecordError(
            f"Malformed journal {record_type!r} record: 'session_id' must be a string"
        )

    if record_type == "blocks":
        blocks = record.get("blocks")
        if not isinstance(blocks, list):
            raise MalformedJournalRecordError(
                "Malformed journal 'blocks' record: 'blocks' must be a list"
            )
    elif record_type == "call":
        call = record.get("call")
        if not isinstance(call, dict):
            raise MalformedJournalRecordError(
                "Malformed journal 'call' record: 'call' must be an object"
            )
        for list_field in ("input_skeleton", "output_messages"):
            val = call.get(list_field)
            if val is not None and not isinstance(val, list):
                raise MalformedJournalRecordError(
                    f"Malformed journal 'call' record: {list_field!r} must be a list"
                )

    return record


# ---------------------------------------------------------------------------
# Message resolution & OTLP attribute flattening
# ---------------------------------------------------------------------------


def resolve_image(s: Any) -> Any:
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


def resolve_message(
    msg: dict[str, Any],
    blocks: dict[str, str],
    *,
    missing_blocks: set[str] | None = None,
) -> dict[str, Any]:
    """Resolve a journal-skeleton message back to its v2-shape, in-line content.

    Inverse of :func:`nooa.tracing._litellm_journal._skeleton_dict_message`
    (and the same for ``_journal_builder.build_journal_payload``):

    * ``parts: [{block_hash}]`` / ``[{text}]`` -> ``content`` (string, parts joined).
    * ``tool_calls[i].function.arguments_hash`` -> ``arguments``.
    * ``reasoning_content_hash`` -> ``reasoning_content``.
    * ``image_hashes`` -> ``images`` (placeholder URLs in resolution order).

    Block hashes that don't resolve (``hash`` not in *blocks*) are kept as a
    ``<missing block: {hash}>`` placeholder so the gap is visible in the
    download rather than silently empty.  When *missing_blocks* is provided,
    every unresolved block hash is also recorded in that set.

    Messages that already have ``content`` (no ``parts``) pass through
    unchanged -- the v3 protocol can carry both shapes simultaneously.
    """
    out = dict(msg)

    reasoning_hash = out.pop("reasoning_content_hash", None)
    if reasoning_hash is not None and "reasoning_content" not in out:
        resolved = blocks.get(reasoning_hash) if isinstance(reasoning_hash, str) else None
        if resolved is None:
            if missing_blocks is not None and isinstance(reasoning_hash, str):
                missing_blocks.add(reasoning_hash)
            out["reasoning_content"] = f"<missing block: {reasoning_hash}>"
        else:
            out["reasoning_content"] = resolved

    parts = out.pop("parts", None)
    if parts is not None and "content" not in out:
        text_pieces: list[str] = []
        if isinstance(parts, list):
            for p in parts:
                if not isinstance(p, dict):
                    continue
                if "block_hash" in p:
                    h = p["block_hash"]
                    resolved = blocks.get(h) if isinstance(h, str) else None
                    if resolved is None:
                        if missing_blocks is not None and isinstance(h, str):
                            missing_blocks.add(h)
                        text_pieces.append(f"<missing block: {h}>")
                    else:
                        text_pieces.append(resolved)
                elif "text" in p:
                    text_pieces.append(str(p["text"]))
        out["content"] = "".join(text_pieces) if text_pieces else None

    tcs = out.get("tool_calls")
    if isinstance(tcs, list) and tcs:
        new_tcs: list[dict[str, Any]] = []
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            new_tc = dict(tc)
            fn_raw = new_tc.get("function")
            fn = dict(fn_raw) if isinstance(fn_raw, dict) else {}
            if "arguments" not in fn and "arguments_hash" in fn:
                ah = fn.pop("arguments_hash")
                resolved = blocks.get(ah) if isinstance(ah, str) else None
                if resolved is None:
                    if missing_blocks is not None and isinstance(ah, str):
                        missing_blocks.add(ah)
                    fn["arguments"] = f"<missing block: {ah}>"
                else:
                    fn["arguments"] = resolved
            new_tc["function"] = fn
            new_tcs.append(new_tc)
        out["tool_calls"] = new_tcs

    img_hashes = out.pop("image_hashes", None)
    if isinstance(img_hashes, list) and "images" not in out:
        resolved_images: list[Any] = []
        for h in img_hashes:
            resolved = blocks.get(h) if isinstance(h, str) else None
            if resolved is None:
                if missing_blocks is not None and isinstance(h, str):
                    missing_blocks.add(h)
                resolved_images.append(resolve_image(f"<missing block: {h}>"))
            else:
                resolved_images.append(resolve_image(resolved))
        out["images"] = resolved_images

    return out


def flatten_message_to_attrs(msg: dict[str, Any], prefix: str) -> list[dict[str, Any]]:
    """Convert a message dict to OTLP-format flat attribute dicts.

    Inverse of the OpenInference ``_extract_messages`` logic::

        {"role": "user", "content": "hi"}
        -> [{"key": "...role", "value": {"stringValue": "user"}},
            {"key": "...content", "value": {"stringValue": "hi"}}]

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

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, list):
        tc_idx = 0
        for tc in tool_calls:
            if not isinstance(tc, dict):
                continue
            tcp = f"{prefix}.tool_calls.{tc_idx}.tool_call"
            attrs.append(_str(f"{tcp}.id", str(tc.get("id") or "")))
            fn_raw = tc.get("function")
            fn = fn_raw if isinstance(fn_raw, dict) else {}
            attrs.append(_str(f"{tcp}.function.name", str(fn.get("name") or "")))
            attrs.append(_str(f"{tcp}.function.arguments", str(fn.get("arguments") or "")))
            tc_idx += 1

    return attrs


def media_content_attrs(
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
        desc = describe_media_block(resolve_image(blocks[h]))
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


def augment_span_attrs(
    attrs: list[dict[str, Any]],
    call: dict[str, Any],
    blocks: dict[str, str] | None = None,
    media_url: Callable[[str], str] | None = None,
    *,
    missing_blocks: set[str] | None = None,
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
    :func:`media_content_attrs`).
    """
    blocks = blocks or {}
    call_id = call.get("call_id", "<unknown>")

    def _augmented(prefix: str, raw_messages: list[Any]) -> tuple[list[dict[str, Any]], set[int]]:
        out: list[dict[str, Any]] = []
        covered: set[int] = set()
        idx = 0
        for raw_i, msg in enumerate(raw_messages):
            if not msg or not isinstance(msg, dict):
                log.warning(
                    "augment_span_attrs: message at %s index %d missing for call_id=%r",
                    prefix,
                    raw_i,
                    call_id,
                )
                continue
            resolved = resolve_message(msg, blocks, missing_blocks=missing_blocks)
            msg_prefix = f"{prefix}.{idx}.message"
            out.extend(flatten_message_to_attrs(resolved, msg_prefix))
            image_hashes = msg.get("image_hashes")
            if isinstance(image_hashes, list) and image_hashes:
                out.extend(media_content_attrs(image_hashes, blocks, msg_prefix, media_url))
            covered.add(idx)
            idx += 1
        return out, covered

    raw_inputs = call.get("input_skeleton")
    raw_outputs = call.get("output_messages")
    in_attrs, in_covered = _augmented(
        "llm.input_messages", list(raw_inputs) if isinstance(raw_inputs, list) else []
    )
    out_attrs, out_covered = _augmented(
        "llm.output_messages", list(raw_outputs) if isinstance(raw_outputs, list) else []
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


# ---------------------------------------------------------------------------
# In-memory accumulator & span reconstruction
# ---------------------------------------------------------------------------


@dataclass
class JournalDiagnostics:
    """Diagnostics collected while reading and reconstructing a journal trace."""

    malformed_records: list[str] = field(default_factory=list)
    missing_blocks: list[tuple[str, str]] = field(default_factory=list)
    missing_calls: list[str] = field(default_factory=list)
    orphan_calls: list[str] = field(default_factory=list)

    @property
    def has_issues(self) -> bool:
        """Return True if any reconstruction or parsing issues were detected."""
        return bool(
            self.malformed_records or self.missing_blocks or self.missing_calls or self.orphan_calls
        )

    def format_warnings(self) -> list[str]:
        """Format human-readable warning lines for stderr / logs."""
        warnings: list[str] = []
        for msg in self.malformed_records:
            warnings.append(f"Warning: Malformed journal record: {msg}")
        if self.missing_blocks:
            unique_spans = sorted({sid for sid, _ in self.missing_blocks})
            preview = ", ".join(unique_spans[:3]) + ("..." if len(unique_spans) > 3 else "")
            warnings.append(
                f"Warning: {len(self.missing_blocks)} missing journal block reference(s) "
                f"across {len(unique_spans)} span(s) ({preview}); "
                "affected fields contain '<missing block: ...>' placeholders"
            )
        if self.missing_calls:
            preview = ", ".join(self.missing_calls[:3]) + (
                "..." if len(self.missing_calls) > 3 else ""
            )
            warnings.append(
                f"Warning: {len(self.missing_calls)} stripped LLM span(s) have no matching "
                f"journal call record ({preview})"
            )
        if self.orphan_calls:
            preview = ", ".join(self.orphan_calls[:3]) + (
                "..." if len(self.orphan_calls) > 3 else ""
            )
            warnings.append(
                f"Warning: {len(self.orphan_calls)} orphan journal call record(s) matched "
                f"no LLM span ({preview})"
            )
        return warnings


def _otlp_string_attr(attrs: Any, key: str) -> str:
    """Return a string attribute value from an OTLP attribute list or flat dict."""
    if isinstance(attrs, dict):
        val = attrs.get(key)
        return str(val) if val else ""
    if isinstance(attrs, list):
        for attr in attrs:
            if isinstance(attr, dict) and attr.get("key") == key:
                value = attr.get("value")
                if isinstance(value, dict) and "stringValue" in value:
                    return str(value["stringValue"])
    return ""


def _span_session_id(span: dict[str, Any]) -> str:
    """Extract ``session.id`` from span attributes or attached ``_resource``."""
    sid = _otlp_string_attr(span.get("attributes"), "session.id")
    if sid:
        return sid
    resource = span.get("_resource")
    if isinstance(resource, dict):
        return _otlp_string_attr(resource.get("attributes"), "session.id")
    return ""


def _is_llm_otlp_span(span: dict[str, Any]) -> bool:
    """Return True if an OTLP span has ``openinference.span.kind == 'LLM'``."""
    return _otlp_string_attr(span.get("attributes"), "openinference.span.kind") == "LLM"


def _has_llm_message_attrs(attrs: Any) -> bool:
    """Return True if OTLP span attributes already contain LLM message attributes."""
    if not isinstance(attrs, list):
        return False
    for attr in attrs:
        if not isinstance(attr, dict):
            continue
        key = attr.get("key", "")
        if isinstance(key, str) and (
            key.startswith("llm.input_messages.") or key.startswith("llm.output_messages.")
        ):
            return True
    return False


class JournalAccumulator:
    """In-memory accumulator for portable ``nooaJournal`` records.

    Collects ``manifest``, ``blocks``, and ``call`` records in a single pass
    indexed by session ID and span ID, then reconstructs OTLP LLM spans once
    the full stream has been read so interleaved records and span batches
    resolve reliably.
    """

    def __init__(self) -> None:
        self._has_records = False
        self._blocks_by_session: dict[str, dict[str, str]] = {}
        self._calls_by_session: dict[str, dict[str, dict[str, Any]]] = {}
        self._unlinked_calls: list[str] = []
        self._malformed_records: list[str] = []

    @property
    def has_records(self) -> bool:
        """Return True if any ``nooaJournal`` record (valid or malformed) was seen."""
        return self._has_records

    def add_malformed(self, message: str) -> None:
        """Record a malformed journal line without aborting loading."""
        self._has_records = True
        self._malformed_records.append(message)

    def add_record(self, record: dict[str, Any], *, source: str | None = None) -> None:
        """Ingest one validated ``nooaJournal`` record dict (from :func:`parse_journal_envelope`)."""
        self._has_records = True
        record_type = record.get("type")
        env_session = record.get("session_id") or ""
        loc = f"{source}: " if source else ""

        if record_type == "manifest":
            return

        if record_type == "blocks":
            session_blocks = self._blocks_by_session.setdefault(env_session, {})
            for idx, item in enumerate(record.get("blocks") or []):
                if not isinstance(item, dict):
                    self._malformed_records.append(
                        f"{loc}blocks[{idx}] expected object, got {type(item).__name__}"
                    )
                    continue
                h = item.get("hash")
                c = item.get("content")
                if not isinstance(h, str) or not h or not isinstance(c, str):
                    self._malformed_records.append(
                        f"{loc}blocks[{idx}] missing valid string 'hash'/'content'"
                    )
                    continue
                session_blocks[h] = c
            return

        if record_type == "call":
            call = record.get("call")
            if not isinstance(call, dict):
                self._malformed_records.append(f"{loc}call payload is not an object")
                return
            call_session_raw = call.get("session_id")
            call_session = env_session or (
                call_session_raw if isinstance(call_session_raw, str) else ""
            )
            span_id = call.get("span_id")
            call_id = str(call.get("call_id") or "<unknown>")
            if not isinstance(span_id, str) or not span_id:
                self._unlinked_calls.append(f"{call_id} (no span_id)")
                return
            self._calls_by_session.setdefault(call_session, {})[span_id] = call
            return

        self._malformed_records.append(f"{loc}unknown journal record type {record_type!r}")

    def _blocks_for_call(self, call_session: str, span_session: str) -> dict[str, str]:
        """Return the block map for a call, falling back to unkeyed/span-session blocks."""
        primary = self._blocks_by_session.get(call_session)
        fallback_sessions = [
            s for s in ("", span_session) if s != call_session and s in self._blocks_by_session
        ]
        if not fallback_sessions:
            return primary or {}
        merged: dict[str, str] = {}
        for sid in fallback_sessions:
            merged.update(self._blocks_by_session[sid])
        if primary:
            merged.update(primary)
        return merged

    def reconstruct_otlp_spans(
        self,
        spans: Sequence[dict[str, Any]],
        *,
        media_url: Callable[[str], str] | None = None,
    ) -> JournalDiagnostics:
        """Reconstruct stripped LLM attributes on *spans* in place.

        Returns a :class:`JournalDiagnostics` summarizing any malformed
        records, missing blocks, missing calls, or orphan calls encountered.
        """
        diagnostics = JournalDiagnostics(malformed_records=list(self._malformed_records))

        # Index span_id -> sessions containing a call for fallback lookup when
        # a span lacks session.id or uses a different session label.
        span_to_sessions: dict[str, list[str]] = {}
        for session_id, calls_map in self._calls_by_session.items():
            for span_id in calls_map:
                span_to_sessions.setdefault(span_id, []).append(session_id)

        matched_calls: set[tuple[str, str]] = set()

        for span in spans:
            if not _is_llm_otlp_span(span):
                continue

            span_id = span.get("spanId") or ""
            span_session = _span_session_id(span)

            call_session: str | None = None
            call: dict[str, Any] | None = None

            if span_id and span_id in self._calls_by_session.get(span_session, {}):
                call_session = span_session
                call = self._calls_by_session[span_session][span_id]
            elif span_id and span_id in span_to_sessions:
                candidates = span_to_sessions[span_id]
                if len(candidates) == 1:
                    call_session = candidates[0]
                    call = self._calls_by_session[call_session][span_id]
                elif "" in candidates:
                    call_session = ""
                    call = self._calls_by_session[""][span_id]

            attrs = span.get("attributes")
            if not isinstance(attrs, list):
                attrs = []

            if call is None or call_session is None:
                if self._has_records and not _has_llm_message_attrs(attrs):
                    diagnostics.missing_calls.append(span_id or "<unknown>")
                continue

            matched_calls.add((call_session, span_id))
            blocks = self._blocks_for_call(call_session, span_session)
            missing: set[str] = set()
            span["attributes"] = augment_span_attrs(
                attrs,
                call,
                blocks,
                media_url=media_url,
                missing_blocks=missing,
            )
            for h in sorted(missing):
                diagnostics.missing_blocks.append((span_id, h))

        diagnostics.orphan_calls.extend(self._unlinked_calls)
        for session_id, calls_map in self._calls_by_session.items():
            for span_id, call in calls_map.items():
                if (session_id, span_id) not in matched_calls:
                    call_id = call.get("call_id") or "<unknown>"
                    diagnostics.orphan_calls.append(f"{call_id} (span_id={span_id})")

        return diagnostics
