# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the shared portable message journal codec."""

from __future__ import annotations

import hashlib
from typing import Any

import pytest

from nooa.tracing._journal_codec import (
    JOURNAL_ENVELOPE_KEY,
    JOURNAL_FORMAT,
    JOURNAL_VERSION,
    JournalAccumulator,
    JournalFormatError,
    MalformedJournalRecordError,
    UnsupportedJournalVersionError,
    build_blocks_envelope,
    build_call_envelope,
    build_manifest_envelope,
    flatten_message_to_attrs,
    is_journal_envelope,
    parse_journal_envelope,
    resolve_message,
)


def _hash(text: str) -> str:
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def _otlp_llm_span(
    span_id: str,
    *,
    session_id: str | None = None,
    extra_attrs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    attrs: list[dict[str, Any]] = [
        {"key": "openinference.span.kind", "value": {"stringValue": "LLM"}},
        {"key": "llm.model_name", "value": {"stringValue": "test-model"}},
    ]
    if session_id:
        attrs.append({"key": "session.id", "value": {"stringValue": session_id}})
    if extra_attrs:
        attrs.extend(extra_attrs)
    resource: dict[str, Any] = {}
    if session_id:
        resource = {"attributes": [{"key": "session.id", "value": {"stringValue": session_id}}]}
    return {
        "traceId": "t1",
        "spanId": span_id,
        "name": "acompletion",
        "kind": 1,
        "startTimeUnixNano": "1000",
        "endTimeUnixNano": "2000",
        "attributes": attrs,
        "status": {"code": 1},
        "_resource": resource,
    }


def _attr_map(span: dict[str, Any]) -> dict[str, str]:
    out: dict[str, str] = {}
    for attr in span.get("attributes", []):
        val = attr.get("value", {})
        if "stringValue" in val:
            out[attr["key"]] = val["stringValue"]
    return out


class TestEnvelopeParsing:
    def test_builders_round_trip_through_parser(self):
        manifest = build_manifest_envelope("sess-1")
        blocks = build_blocks_envelope("sess-1", [{"hash": "sha256:a", "content": "hello"}])
        call = build_call_envelope(
            "sess-1",
            {"call_id": "c1", "session_id": "sess-1", "span_id": "sp1", "input_skeleton": []},
        )

        assert is_journal_envelope(manifest)
        assert parse_journal_envelope(manifest) == {
            "format": JOURNAL_FORMAT,
            "version": JOURNAL_VERSION,
            "type": "manifest",
            "session_id": "sess-1",
        }
        assert parse_journal_envelope(blocks)["type"] == "blocks"  # type: ignore[index]
        assert parse_journal_envelope(call)["type"] == "call"  # type: ignore[index]

    def test_non_journal_objects_return_none(self):
        assert parse_journal_envelope({"resourceSpans": []}) is None
        assert parse_journal_envelope({"span_id": "abc", "name": "op"}) is None
        assert parse_journal_envelope([1, 2, 3]) is None
        assert parse_journal_envelope("not a dict") is None
        assert not is_journal_envelope({"resourceSpans": []})

    @pytest.mark.parametrize("bad_version", [0, 2, 99, "1", True, False, None])
    def test_unsupported_version_raises_clear_error(self, bad_version):
        body = {
            JOURNAL_ENVELOPE_KEY: {
                "format": JOURNAL_FORMAT,
                "version": bad_version,
                "type": "manifest",
                "session_id": "s1",
            }
        }
        with pytest.raises(UnsupportedJournalVersionError) as exc_info:
            parse_journal_envelope(body)
        assert isinstance(exc_info.value, JournalFormatError)
        assert isinstance(exc_info.value, ValueError)
        assert "version" in str(exc_info.value).lower()

    def test_unsupported_format_raises_clear_error(self):
        body = {
            JOURNAL_ENVELOPE_KEY: {
                "format": "other.journal",
                "version": JOURNAL_VERSION,
                "type": "manifest",
            }
        }
        with pytest.raises(UnsupportedJournalVersionError, match="format"):
            parse_journal_envelope(body)

    @pytest.mark.parametrize(
        "payload",
        [
            "not-a-dict",
            {"format": JOURNAL_FORMAT, "version": JOURNAL_VERSION, "type": "unknown"},
            {"format": JOURNAL_FORMAT, "version": JOURNAL_VERSION, "type": []},
            {
                "format": JOURNAL_FORMAT,
                "version": JOURNAL_VERSION,
                "type": "manifest",
                "session_id": 123,
            },
            {
                "format": JOURNAL_FORMAT,
                "version": JOURNAL_VERSION,
                "type": "blocks",
                "blocks": "not-a-list",
            },
            {
                "format": JOURNAL_FORMAT,
                "version": JOURNAL_VERSION,
                "type": "call",
                "call": ["not-a-dict"],
            },
            {
                "format": JOURNAL_FORMAT,
                "version": JOURNAL_VERSION,
                "type": "call",
                "call": {"call_id": "c1", "input_skeleton": "not-a-list"},
            },
            {
                "format": JOURNAL_FORMAT,
                "version": JOURNAL_VERSION,
                "type": "call",
                "call": {"call_id": "c1", "output_messages": 42},
            },
        ],
    )
    def test_malformed_envelope_raises(self, payload):
        with pytest.raises(MalformedJournalRecordError):
            parse_journal_envelope({JOURNAL_ENVELOPE_KEY: payload})


class TestResolveMessageMissingBlocks:
    def test_tracks_all_missing_block_reference_types(self):
        missing: set[str] = set()
        msg = {
            "role": "assistant",
            "reasoning_content_hash": "sha256:miss-reason",
            "parts": [{"block_hash": "sha256:miss-body"}],
            "tool_calls": [
                {
                    "id": "tc1",
                    "type": "function",
                    "function": {
                        "name": "execute_python",
                        "arguments_hash": "sha256:miss-args",
                    },
                }
            ],
            "image_hashes": ["sha256:miss-img"],
        }

        resolved = resolve_message(msg, {}, missing_blocks=missing)

        assert missing == {
            "sha256:miss-reason",
            "sha256:miss-body",
            "sha256:miss-args",
            "sha256:miss-img",
        }
        assert resolved["reasoning_content"] == "<missing block: sha256:miss-reason>"
        assert resolved["content"] == "<missing block: sha256:miss-body>"
        assert (
            resolved["tool_calls"][0]["function"]["arguments"]
            == "<missing block: sha256:miss-args>"
        )
        assert resolved["images"] == ["<missing block: sha256:miss-img>"]

    def test_handles_non_dict_tool_call_function_without_crashing(self):
        msg = {
            "role": "assistant",
            "tool_calls": [{"id": "tc1", "function": ["not-a-dict"]}],
        }
        resolved = resolve_message(msg, {})
        assert resolved["tool_calls"][0]["function"] == {}

    @pytest.mark.parametrize("bad_tool_calls", [123, "not-a-list", {"a": 1}, True])
    def test_flatten_ignores_non_list_tool_calls_container(self, bad_tool_calls):
        msg = {"role": "assistant", "content": "hi", "tool_calls": bad_tool_calls}
        resolved = resolve_message(msg, {})
        attrs = flatten_message_to_attrs(resolved, "llm.output_messages.0.message")
        assert _attr_map({"attributes": attrs}) == {
            "llm.output_messages.0.message.role": "assistant",
            "llm.output_messages.0.message.content": "hi",
        }

    def test_flatten_densely_indexes_valid_tool_calls_after_non_dict_entry(self):
        msg = {
            "role": "assistant",
            "tool_calls": [
                "bad-entry",
                {"id": "tc1", "function": {"name": "search", "arguments": "{}"}},
            ],
        }
        attrs = flatten_message_to_attrs(msg, "llm.output_messages.0.message")
        attr_map = _attr_map({"attributes": attrs})
        assert attr_map["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == "tc1"
        assert (
            attr_map["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"]
            == "search"
        )
        assert not any("tool_calls.1" in k for k in attr_map)


class TestJournalAccumulator:
    def test_interleaved_call_before_blocks_reconstructs_span(self):
        acc = JournalAccumulator()
        h_in = _hash("hello world")
        h_args = _hash('{"code": "x = 1"}')
        h_out = _hash("done")

        # Call arrives before blocks (interleaved order)
        acc.add_record(parse_journal_envelope(build_manifest_envelope("s1")))  # type: ignore[arg-type]
        acc.add_record(
            parse_journal_envelope(
                build_call_envelope(
                    "s1",
                    {
                        "call_id": "c1",
                        "session_id": "s1",
                        "span_id": "span-1",
                        "input_skeleton": [{"role": "user", "parts": [{"block_hash": h_in}]}],
                        "output_messages": [
                            {
                                "role": "assistant",
                                "parts": [{"block_hash": h_out}],
                                "tool_calls": [
                                    {
                                        "id": "tc1",
                                        "type": "function",
                                        "function": {
                                            "name": "execute_python",
                                            "arguments_hash": h_args,
                                        },
                                    }
                                ],
                            }
                        ],
                    },
                )
            )  # type: ignore[arg-type]
        )
        acc.add_record(
            parse_journal_envelope(
                build_blocks_envelope(
                    "s1",
                    [
                        {"hash": h_in, "content": "hello world"},
                        {"hash": h_args, "content": '{"code": "x = 1"}'},
                        {"hash": h_out, "content": "done"},
                    ],
                )
            )  # type: ignore[arg-type]
        )

        span = _otlp_llm_span("span-1", session_id="s1")
        diagnostics = acc.reconstruct_otlp_spans([span])

        assert not diagnostics.has_issues
        attrs = _attr_map(span)
        assert attrs["llm.input_messages.0.message.role"] == "user"
        assert attrs["llm.input_messages.0.message.content"] == "hello world"
        assert attrs["llm.output_messages.0.message.content"] == "done"
        assert (
            attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"]
            == "execute_python"
        )
        assert (
            attrs["llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"]
            == '{"code": "x = 1"}'
        )

    def test_multi_session_isolation_for_same_span_id(self):
        acc = JournalAccumulator()
        h1, h2 = _hash("session-one-body"), _hash("session-two-body")

        for sid, h, body in [("s1", h1, "session-one-body"), ("s2", h2, "session-two-body")]:
            acc.add_record(
                parse_journal_envelope(build_blocks_envelope(sid, [{"hash": h, "content": body}]))  # type: ignore[arg-type]
            )
            acc.add_record(
                parse_journal_envelope(
                    build_call_envelope(
                        sid,
                        {
                            "call_id": f"call-{sid}",
                            "session_id": sid,
                            "span_id": "shared-span",
                            "input_skeleton": [{"role": "user", "parts": [{"block_hash": h}]}],
                            "output_messages": [],
                        },
                    )
                )  # type: ignore[arg-type]
            )

        span_s1 = _otlp_llm_span("shared-span", session_id="s1")
        span_s2 = _otlp_llm_span("shared-span", session_id="s2")
        diagnostics = acc.reconstruct_otlp_spans([span_s1, span_s2])

        assert not diagnostics.has_issues
        assert _attr_map(span_s1)["llm.input_messages.0.message.content"] == "session-one-body"
        assert _attr_map(span_s2)["llm.input_messages.0.message.content"] == "session-two-body"

    def test_fallback_matches_unique_span_id_when_span_lacks_session_id(self):
        acc = JournalAccumulator()
        h = _hash("fallback content")
        acc.add_record(
            parse_journal_envelope(
                build_blocks_envelope("unknown", [{"hash": h, "content": "fallback content"}])
            )  # type: ignore[arg-type]
        )
        acc.add_record(
            parse_journal_envelope(
                build_call_envelope(
                    "unknown",
                    {
                        "call_id": "c1",
                        "session_id": "unknown",
                        "span_id": "sp-only",
                        "input_skeleton": [{"role": "user", "parts": [{"block_hash": h}]}],
                        "output_messages": [],
                    },
                )
            )  # type: ignore[arg-type]
        )

        span = _otlp_llm_span("sp-only", session_id=None)
        diagnostics = acc.reconstruct_otlp_spans([span])

        assert not diagnostics.has_issues
        assert _attr_map(span)["llm.input_messages.0.message.content"] == "fallback content"

    def test_reports_missing_blocks_missing_calls_orphan_calls_and_malformed_items(self):
        acc = JournalAccumulator()
        acc.add_record(
            parse_journal_envelope(
                build_blocks_envelope("s1", ["bad-item", {"hash": "", "content": "nope"}])  # type: ignore[list-item]
            ),  # type: ignore[arg-type]
            source="trace.nooa.jsonl:2",
        )
        # Call referencing a missing block
        acc.add_record(
            parse_journal_envelope(
                build_call_envelope(
                    "s1",
                    {
                        "call_id": "call-missing-block",
                        "session_id": "s1",
                        "span_id": "sp-present",
                        "input_skeleton": [
                            {"role": "user", "parts": [{"block_hash": "sha256:absent"}]}
                        ],
                        "output_messages": [],
                    },
                )
            )  # type: ignore[arg-type]
        )
        # Orphan call (no span_id)
        acc.add_record(
            parse_journal_envelope(
                build_call_envelope(
                    "s1",
                    {
                        "call_id": "call-no-span",
                        "session_id": "s1",
                        "input_skeleton": [],
                        "output_messages": [],
                    },
                )
            )  # type: ignore[arg-type]
        )
        # Orphan call (span_id does not exist)
        acc.add_record(
            parse_journal_envelope(
                build_call_envelope(
                    "s1",
                    {
                        "call_id": "call-orphan",
                        "session_id": "s1",
                        "span_id": "sp-nonexistent",
                        "input_skeleton": [],
                        "output_messages": [],
                    },
                )
            )  # type: ignore[arg-type]
        )

        span_present = _otlp_llm_span("sp-present", session_id="s1")
        span_missing_call = _otlp_llm_span("sp-stripped-no-call", session_id="s1")
        span_unstripped = _otlp_llm_span(
            "sp-has-inline-msgs",
            session_id="s1",
            extra_attrs=[
                {"key": "llm.input_messages.0.message.role", "value": {"stringValue": "user"}},
                {"key": "llm.input_messages.0.message.content", "value": {"stringValue": "ok"}},
            ],
        )

        diagnostics = acc.reconstruct_otlp_spans([span_present, span_missing_call, span_unstripped])

        assert diagnostics.has_issues
        assert len(diagnostics.malformed_records) == 2
        assert diagnostics.missing_blocks == [("sp-present", "sha256:absent")]
        assert diagnostics.missing_calls == ["sp-stripped-no-call"]
        assert "call-no-span (no span_id)" in diagnostics.orphan_calls
        assert "call-orphan (span_id=sp-nonexistent)" in diagnostics.orphan_calls
        assert (
            _attr_map(span_present)["llm.input_messages.0.message.content"]
            == "<missing block: sha256:absent>"
        )
        warnings = diagnostics.format_warnings()
        assert any("missing journal block" in w for w in warnings)
        assert any("no matching journal call" in w for w in warnings)
        assert any("orphan journal call" in w for w in warnings)
        assert any("Malformed journal record" in w for w in warnings)
