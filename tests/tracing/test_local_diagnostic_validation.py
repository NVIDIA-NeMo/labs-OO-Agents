# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Local protocol fuzz cases for malformed and conflicting offline traces."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from nooa.runtime._context_observation import metadata_digest
from nooa.trace_explorer.context_diagnostics import (
    build_context_diagnostics,
    format_context_diagnostics,
)

P = "nooa.context."


def _sign(attributes):
    attributes[P + "digest"] = metadata_digest(
        {
            key: value
            for key, value in attributes.items()
            if (key.startswith(P) and key != P + "digest")
            or key in ("generation.id", "nooa.llm.turn_index")
        }
    )


def _fixture():
    attributes = {
        P + "version": 1,
        P + "capture_id": "a" * 32,
        P + "manager_id": "b" * 32,
        P + "sequence": 1,
        P + "operation": "get",
        P + "status": "ok",
        P + "ref_ids": ["event-1"],
        P + "ref_tags": ["1"],
        P + "ref_archived": [True],
        P + "ref_summaries": [False],
        P + "ref_kinds": ["Task"],
        P + "ref_count": 1,
        P + "omitted_refs": 0,
    }
    _sign(attributes)
    operation = {
        "name": "context_operation",
        "trace_id": "c" * 32,
        "span_id": "d" * 16,
        "attributes": attributes,
    }
    scope = {
        "name": "context_diagnostics",
        "trace_id": "c" * 32,
        "span_id": "e" * 16,
        "attributes": {
            P + "version": 1,
            P + "capture_id": "a" * 32,
            P + "expected_operations": 1,
            P + "recorded_operations": 1,
            P + "omitted_operations": 0,
            P + "observer_errors": 0,
        },
    }
    return [scope, operation]


@pytest.mark.parametrize("value", [None, True, 17, [], {}, ["get"]])
def test_invalid_operation_types_are_reported_as_validation_errors(value):
    spans = _fixture()
    spans[1]["attributes"][P + "operation"] = value
    _sign(spans[1]["attributes"])
    with pytest.raises(ValueError, match="Invalid context diagnostic operation"):
        build_context_diagnostics(spans)


@pytest.mark.parametrize(
    "field,value",
    [
        ("manager_id", None),
        ("manager_id", "x" * 129),
        ("manager_id", []),
        ("sequence", 0),
        ("sequence", False),
        ("sequence", -1),
        ("sequence", 1.5),
        ("ref_count", False),
        ("ref_count", -1),
        ("omitted_refs", -1),
        ("ref_ids", "not-an-array"),
        ("ref_tags", []),
        ("ref_archived", [1]),
        ("ref_summaries", ["False"]),
        ("ref_kinds", ["Unknown"]),
        ("ref_kinds", [True]),
        ("status", []),
        ("status", {}),
        ("status", None),
    ],
)
def test_malformed_identity_count_or_reference_metadata_is_rejected(field, value):
    spans = _fixture()
    spans[1]["attributes"][P + field] = value
    _sign(spans[1]["attributes"])
    with pytest.raises(ValueError):
        build_context_diagnostics(spans)


def test_two_scope_records_cannot_both_claim_one_capture():
    spans = _fixture()
    duplicate = copy.deepcopy(spans[0])
    duplicate["span_id"] = "f" * 16
    with pytest.raises(ValueError, match="Conflicting context diagnostic capture scopes"):
        build_context_diagnostics([*spans, duplicate])


def test_distinct_span_exports_cannot_duplicate_a_capture_sequence():
    spans = _fixture()
    duplicate = copy.deepcopy(spans[1])
    duplicate["span_id"] = "f" * 16
    with pytest.raises(ValueError, match="Conflicting context diagnostic sequences"):
        build_context_diagnostics([*spans, duplicate])


def test_conflicting_logical_call_records_do_not_produce_a_guessed_join():
    spans = _fixture()
    attributes = spans[1]["attributes"]
    attributes.update(
        {P + "operation": "request", "generation.id": "generation-A", "nooa.llm.turn_index": 1}
    )
    _sign(attributes)
    call = {
        "name": "llm_call",
        "trace_id": "c" * 32,
        "span_id": "f" * 16,
        "attributes": {
            "generation.id": "generation-A",
            "nooa.llm.turn_index": 1,
            "nooa.llm.success": True,
        },
    }
    conflict = copy.deepcopy(call)
    conflict["attributes"]["nooa.llm.success"] = False
    with pytest.raises(ValueError, match="Conflicting logical-call metadata"):
        build_context_diagnostics([*spans, call, conflict])


def test_report_and_terminal_output_exclude_private_source_values_and_escape_sequences():
    spans = _fixture()
    secret = "PRIVATE-QUERY-AND-MODEL-TEXT-NEVER-BELONGS-IN-DIAGNOSTICS"
    attributes = spans[1]["attributes"]
    attributes["input.value"] = secret
    attributes["output.value"] = secret
    attributes[P + "ref_tags"] = ["\x1b[31mnot-a-numeric-tag"]
    _sign(attributes)
    report = build_context_diagnostics(spans)
    rendered = format_context_diagnostics(report)
    assert secret not in json.dumps(report)
    assert secret not in rendered
    assert "\x1b" not in rendered


def _any_value(value):
    """Encode the exact malformed value through the real OTLP file reader."""
    if type(value) is bool:
        return {"boolValue": value}
    if type(value) is int:
        return {"intValue": str(value)}
    if isinstance(value, list):
        return {"arrayValue": {"values": [_any_value(item) for item in value]}}
    if isinstance(value, dict):
        return {
            "kvlistValue": {
                "values": [{"key": key, "value": _any_value(item)} for key, item in value.items()]
            }
        }
    return {"stringValue": value}


@pytest.mark.parametrize("value", [[], {}, ["get"]])
@pytest.mark.parametrize("json_output", [False, True])
def test_actual_cli_rejects_unhashable_operation_without_traceback(tmp_path, value, json_output):
    """Both installed CLI reports return a concise validation error for corrupt metadata."""
    spans = _fixture()
    spans[1]["attributes"][P + "operation"] = value
    _sign(spans[1]["attributes"])
    path = tmp_path / "malformed-operation.jsonl"
    path.write_text(
        "\n".join(
            json.dumps(
                {
                    "name": span["name"],
                    "traceId": span["trace_id"],
                    "spanId": span["span_id"],
                    "attributes": [
                        {"key": key, "value": _any_value(item)}
                        for key, item in span["attributes"].items()
                    ],
                }
            )
            for span in spans
        )
        + "\n"
    )
    result = subprocess.run(
        [
            str(Path(sys.executable).parent / "trace-explorer"),
            str(path),
            "--context-diagnostics",
            *(["--json"] if json_output else []),
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "Error: Invalid context diagnostic operation" in result.stderr
    assert "Traceback" not in result.stderr
