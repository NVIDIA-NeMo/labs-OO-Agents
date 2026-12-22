# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bounded diagnostics over Trace Explorer's existing normalized OTLP records."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict, deque
from itertools import islice
from typing import Any

from nooa.config import TruncationConfig, effective
from nooa.config.truncation_config import _MAX_TRACE_CONTEXT_REFS
from nooa.runtime._context_observation import metadata_digest

_PREFIX = "nooa.context."
_OPERATIONS = frozenset({"get", "getitem", "query", "collapse", "request"})
# Parser/graph work caps, not display limits. Collection and report sizes use
# TruncationConfig. Trace Explorer's file loader remains an in-memory reader.
_MAX_INPUT_SPANS = 100_000
_MAX_REFERENCE_ITEMS = _MAX_TRACE_CONTEXT_REFS


def _identity(value: Any, *, hex_length: int | None = None) -> str:
    """Reject missing, cut or unbounded identities rather than guessing joins."""
    if not isinstance(value, str) or not 0 < len(value) <= 128:
        raise ValueError("Invalid context diagnostic identity")
    if hex_length is not None and re.fullmatch(rf"[0-9a-fA-F]{{{hex_length}}}", value) is None:
        raise ValueError("Invalid or truncated context diagnostic identity")
    return value.lower() if hex_length is not None else value


def _count(value: Any) -> int:
    """Validate protocol counters without accepting booleans or negative values."""
    if type(value) is not int or value < 0:
        raise ValueError("Invalid context diagnostic counter")
    return value


def _number(attrs: dict[str, Any], name: str, *, latency: bool = False) -> int | float | None:
    """Keep explicit nonnegative counts; do not manufacture missing usage."""
    value = attrs.get(name)
    if type(value) is int and value >= 0:
        return value
    if latency and type(value) is float and math.isfinite(value) and value >= 0:
        return value
    return None


def _display(value: Any) -> str:
    """Distinguish a recorded zero from an unavailable measurement."""
    return "unknown" if value is None else str(value)


def _tag(value: str) -> str:
    """Show numeric range tags, never arbitrary terminal/Markdown content."""
    return value if re.fullmatch(r"\d+(?:\.\.\d+)?", value) else "opaque tag"


def _operation(span: dict[str, Any], config: TruncationConfig) -> dict[str, Any]:
    """Validate metadata and retain only identities, counts and logical links."""
    attrs = span["attributes"]
    metadata = {
        key: value
        for key, value in attrs.items()
        if (key.startswith(_PREFIX) and key != _PREFIX + "digest")
        or key in ("generation.id", "nooa.llm.turn_index")
    }
    ids = metadata.get(_PREFIX + "ref_ids", [])
    if not isinstance(ids, (list, tuple)) or len(ids) > _MAX_REFERENCE_ITEMS:
        raise ValueError("Context diagnostic reference work limit exceeded")
    if attrs.get(_PREFIX + "digest") != metadata_digest(metadata):
        raise ValueError(
            "Incomplete or modified context diagnostic metadata (possibly SDK attribute truncation)"
        )
    if type(attrs.get(_PREFIX + "version")) is not int or attrs[_PREFIX + "version"] != 1:
        raise ValueError("Unsupported context diagnostic version")
    kind = attrs.get(_PREFIX + "operation")
    if (
        type(kind) is not str
        or kind not in _OPERATIONS
        or attrs.get(_PREFIX + "status") not in ("ok", "error")
    ):
        raise ValueError("Invalid context diagnostic operation")
    tags, archived, summaries = (
        attrs.get(_PREFIX + key, []) for key in ("ref_tags", "ref_archived", "ref_summaries")
    )
    if not all(
        isinstance(values, (list, tuple)) and len(values) == len(ids)
        for values in (tags, archived, summaries)
    ):
        raise ValueError("Incomplete context diagnostic reference arrays")
    count = _count(attrs.get(_PREFIX + "ref_count"))
    omitted = _count(attrs.get(_PREFIX + "omitted_refs"))
    if count != len(ids) + omitted:
        raise ValueError("Inconsistent context diagnostic reference counts")
    refs = []
    for event_id, tag, is_archived, is_summary in zip(ids, tags, archived, summaries, strict=True):
        _identity(event_id)
        _identity(tag)
        if type(is_archived) is not bool or type(is_summary) is not bool:
            raise ValueError("Invalid context diagnostic reference status")
        if (
            len(refs) < config.trace_context_max_refs
        ):  # snapshot: allow semantic report reference pagination; omissions are counted
            refs.append(
                {"id": event_id, "tag": tag, "archived": is_archived, "summary": is_summary}
            )
    row = {
        "sequence": _count(attrs.get(_PREFIX + "sequence")),
        "manager_id": _identity(attrs.get(_PREFIX + "manager_id"), hex_length=32),
        "operation": kind,
        "status": attrs[_PREFIX + "status"],
        "refs": refs,
        "returned_or_child_count": count,
        "omitted_refs": count - len(refs),
        "span_id": _identity(span.get("span_id"), hex_length=16),
    }
    if row["sequence"] == 0:
        raise ValueError("Invalid context diagnostic sequence")
    if _PREFIX + "requested_count" in attrs:
        row["requested_count"] = _count(attrs[_PREFIX + "requested_count"])
    if kind == "collapse":
        action = attrs.get(_PREFIX + "action")
        if action not in ("create", "rewrite", "noop"):
            raise ValueError("Invalid context diagnostic compaction action")
        row.update(
            action=action,
            summary_id=_identity(attrs.get(_PREFIX + "summary_id")),
            summary_tag=_identity(attrs.get(_PREFIX + "summary_tag")),
        )
    if kind == "request":
        generation_id = attrs.get("generation.id")
        row["generation_id"] = _identity(generation_id) if generation_id not in (None, "") else None
        turn = attrs.get("nooa.llm.turn_index")
        row["turn_number"] = turn if type(turn) is int and turn > 0 else None
    return row


def _relate(capture: dict[str, Any]) -> None:
    """Link same-archive summary ancestry and next requests using recorded order."""
    rows = capture["operations"]
    rows.sort(key=lambda row: row["sequence"])
    if len({row["sequence"] for row in rows}) != len(rows):
        raise ValueError("Conflicting context diagnostic sequences")
    parents: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    nodes: set[tuple[str, str]] = set()
    summary_children: set[tuple[str, str]] = set()
    compactions: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    refs_complete = True
    for row in rows:
        refs_complete &= row["omitted_refs"] == 0
        if row["operation"] == "collapse":
            node = (row["manager_id"], row["summary_id"])
            nodes.add(node)
            compactions[node].append(row)
            row["later_original_read_operations"] = 0
            for ref in row["refs"]:
                child = (row["manager_id"], ref["id"])
                parents[child].add(node)
                if ref["summary"]:
                    summary_children.add(child)
    # A missing summary link or a cycle makes negative relationship claims unsafe.
    summary_edges: dict[tuple[str, str], set[tuple[str, str]]] = defaultdict(set)
    for child in nodes:
        for parent in parents[child]:
            summary_edges[parent].add(child)
    degrees = {node: len(parents[node]) for node in nodes}
    queue = deque(node for node, degree in degrees.items() if degree == 0)
    seen = 0
    while queue:
        node = queue.popleft()
        seen += 1
        for child in summary_edges[node]:
            degrees[child] -= 1
            if degrees[child] == 0:
                queue.append(child)
    capture["references_complete"] = (
        refs_complete and summary_children <= nodes and seen == len(nodes)
    )
    repeated: Counter[tuple[str, str]] = Counter()
    for row in rows:
        if row["operation"] not in ("get", "getitem", "query"):
            continue
        originals = {
            (row["manager_id"], ref["id"])
            for ref in row["refs"]
            if ref["archived"] and not ref["summary"]
        }
        row["observed_archived_originals"] = len(originals)
        repeated.update(originals)
        pending, ancestors = list(originals), set()
        while pending:
            node = pending.pop()
            for parent in parents[node] - ancestors:
                ancestors.add(parent)
                pending.append(parent)
        for node in ancestors:
            for compaction in compactions[node]:
                if compaction["sequence"] < row["sequence"]:
                    compaction["later_original_read_operations"] += 1
    capture["repeated_original_returns"] = sum(max(0, count - 1) for count in repeated.values())
    next_request: dict[str, dict[str, Any]] = {}
    following_sequence = None
    for row in reversed(rows):
        if following_sequence is not None and row["sequence"] + 1 != following_sequence:
            # A missing operation could be an earlier request for any archive.
            next_request.clear()
        following_sequence = row["sequence"]
        if row["operation"] == "request":
            row["next_request_sequence"] = row["sequence"]
            row["next_logical_turn"] = row["turn_number"]
            row["next_call_span_id"] = row.get("logical_call_span_id")
            next_request[row["manager_id"]] = row
        else:
            after = next_request.get(row["manager_id"], {})
            row["next_request_sequence"] = after.get("sequence")
            row["next_logical_turn"] = after.get("turn_number")
            row["next_call_span_id"] = after.get("logical_call_span_id")
    expected = capture.get("expected_operations")
    capture["metadata_complete"] = (
        expected is not None
        and expected == capture.get("recorded_operations") == len(rows)
        and capture.get("observer_errors") == 0
        and capture.get("omitted_operations") == 0
        and {row["sequence"] for row in rows} == set(range(1, len(rows) + 1))
    )


def build_context_diagnostics(spans: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a metadata-only report from Explorer-normalized spans.

    Identical exports count once; conflicting diagnostic records fail explicitly.
    Missing scope/call records stay unknown. The report only covers collected
    public API operations, never all possible evidence paths or model intent.
    The existing Explorer file reader's loading/tolerance contract is unchanged.
    """
    config = effective(TruncationConfig)
    budget = config.trace_context_max_operations
    captures: dict[tuple[str, str], dict[str, Any]] = {}
    seen: dict[tuple[str, str], dict[str, Any]] = {}
    requests = []
    output_limited = False
    input_scan_limited = len(spans) > _MAX_INPUT_SPANS
    stored = 0
    for span in islice(spans, _MAX_INPUT_SPANS):
        if span.get("name") not in ("context_operation", "context_diagnostics"):
            continue
        attrs = span.get("attributes", {})
        if _PREFIX + "capture_id" not in attrs:
            continue
        trace_id = _identity(span.get("trace_id"), hex_length=32)
        span_id = _identity(span.get("span_id"), hex_length=16)
        capture_id = _identity(attrs[_PREFIX + "capture_id"], hex_length=32)
        record = {
            key: value
            for key, value in attrs.items()
            if key.startswith(_PREFIX) or key in ("generation.id", "nooa.llm.turn_index")
        }
        key = (trace_id, span_id)
        if key in seen:
            if seen[key] != record:
                raise ValueError("Conflicting context diagnostic span exports")
            continue
        seen[key] = record
        capture_key = (trace_id, capture_id)
        if capture_key not in captures:
            if (
                len(captures) >= budget
            ):  # snapshot: allow bounded capture selection; output_limited marks omitted captures
                output_limited = True
                continue
            captures[capture_key] = {
                "trace_id": trace_id,
                "capture_id": capture_id,
                "operations": [],
            }
        capture = captures[capture_key]
        if span["name"] == "context_diagnostics":
            if type(attrs.get(_PREFIX + "version")) is not int or attrs[_PREFIX + "version"] != 1:
                raise ValueError("Unsupported context diagnostic version")
            if capture.get("scope_span_id", span_id) != span_id:
                raise ValueError("Conflicting context diagnostic capture scopes")
            capture["scope_span_id"] = span_id
            for field in (
                "expected_operations",
                "recorded_operations",
                "omitted_operations",
                "observer_errors",
            ):
                capture[field] = _count(attrs.get(_PREFIX + field))
        elif (
            stored < budget
        ):  # snapshot: allow bounded operation selection; output_limited marks omitted rows
            row = _operation(span, config)
            capture["operations"].append(row)
            stored += 1
            if row["operation"] == "request":
                requests.append((trace_id, row))
        else:
            output_limited = True
    wanted = {
        (trace_id, row["generation_id"], row["turn_number"])
        for trace_id, row in requests
        if row["generation_id"] is not None
        and row["turn_number"] is not None
        and not input_scan_limited
    }
    calls: dict[tuple[str, str, int], dict[str, dict[str, Any]]] = defaultdict(dict)
    damaged_calls: set[tuple[str, str, int]] = set()
    for span in islice(spans, _MAX_INPUT_SPANS):
        attrs = span.get("attributes", {})
        if (
            not isinstance(span.get("trace_id"), str)
            or not isinstance(attrs.get("generation.id"), str)
            or type(attrs.get("nooa.llm.turn_index")) is not int
        ):
            continue
        try:
            call_trace_id = _identity(span.get("trace_id"), hex_length=32)
        except ValueError:
            continue
        key = (
            call_trace_id,
            str(attrs["generation.id"]),
            int(attrs["nooa.llm.turn_index"]),
        )
        if span.get("name") != "llm_call" or key not in wanted:
            continue

        try:
            call_span_id = _identity(span.get("span_id"), hex_length=16)
            if call_span_id == "0" * 16:
                raise ValueError("Invalid all-zero call span identity")
        except ValueError:
            damaged_calls.add(key)
            continue
        call = {
            "trace_id": call_trace_id,
            "span_id": call_span_id,
            "generation_id": key[1],
            "turn_number": key[2],
            "success": attrs.get("nooa.llm.success")
            if type(attrs.get("nooa.llm.success")) is bool
            else None,
            "usage_reported": attrs.get("nooa.llm.usage_reported")
            if type(attrs.get("nooa.llm.usage_reported")) is bool
            else None,
            "recorded_input_tokens": _number(attrs, "gen_ai.usage.input_tokens"),
            "recorded_output_tokens": _number(attrs, "gen_ai.usage.output_tokens"),
            "recorded_cache_read_tokens": _number(
                attrs, "llm.token_count.prompt_details.cache_read"
            ),
            "logical_call_latency_ms": _number(attrs, "nooa.llm.latency_ms", latency=True),
        }
        previous = calls[key].get(call["span_id"])
        if previous is not None and previous != call:
            raise ValueError("Conflicting logical-call metadata")
        calls[key][call["span_id"]] = call
    owners = {
        (call["trace_id"], call["span_id"]): key
        for key, matches in calls.items()
        for call in matches.values()
    }
    conflicting = set()
    # Check all bounded input calls, including keys without a request row. A
    # physical span cannot safely identify two different logical calls.
    for span in islice(spans, _MAX_INPUT_SPANS):
        try:
            identity = (
                _identity(span.get("trace_id"), hex_length=32),
                _identity(span.get("span_id"), hex_length=16),
            )
        except ValueError:
            continue
        if identity in owners:
            attrs = span.get("attributes", {})
            candidate = (identity[0], attrs.get("generation.id"), attrs.get("nooa.llm.turn_index"))
            if (
                span.get("name") != "llm_call"
                or candidate != owners[identity]
                or type(candidate[2]) is not int
            ):
                conflicting.add(identity)
    selected_calls = {}
    for trace_id, request in requests:
        request["logical_call_span_id"] = None
        if input_scan_limited or request["generation_id"] is None or request["turn_number"] is None:
            continue
        candidates = calls[(trace_id, request["generation_id"], request["turn_number"])]
        if (
            len(candidates) == 1
            and (trace_id, request["generation_id"], request["turn_number"]) not in damaged_calls
        ):
            call = next(iter(candidates.values()))
            if type(call["success"]) is bool and (trace_id, call["span_id"]) not in conflicting:
                request["logical_call_span_id"] = call["span_id"]
                selected_calls[(trace_id, call["span_id"])] = call
    for capture in captures.values():
        _relate(capture)
    return {
        "schema_version": 1,
        "captures": sorted(captures.values(), key=lambda c: (c["trace_id"], c["capture_id"])),
        "calls": sorted(
            selected_calls.values(),
            key=lambda c: (c["trace_id"], c["generation_id"], c["turn_number"]),
        ),
        "output_limited": output_limited,
        "input_scan_limited": input_scan_limited,
    }


def format_context_diagnostics(report: dict[str, Any]) -> str:
    """Format safe metadata and explicit coverage, not prompts or quality claims."""
    lines = [
        "Context compaction and archived-read diagnostics",
        "",
        "Metadata only. An API return does not prove model delivery, use or correctness.",
        "Compaction reasons and reads through other paths are not inferred.",
        "",
    ]
    if report["output_limited"] or report["input_scan_limited"]:
        lines += ["Report limits reached; this is a partial view.", ""]
    if not report["captures"]:
        lines.append(
            "No diagnostic capture recorded. Absence of metadata is not absence of compaction or retrieval."
        )
    for index, capture in enumerate(report["captures"], 1):
        complete = capture["metadata_complete"] and capture["references_complete"]
        lines += [
            f"Capture {index}: {'complete metadata within its public-API window' if complete else 'partial or unverified metadata'}.",
            f"{len(capture['operations'])} retained operations; {capture['repeated_original_returns']} repeated original returns across operations.",
            f"Capture counters: expected {_display(capture.get('expected_operations'))}; recorded {_display(capture.get('recorded_operations'))}; omitted operations {_display(capture.get('omitted_operations'))}; observer errors {_display(capture.get('observer_errors'))}.",
            "",
            "Step | Archive | Operation | Returned originals or summary | Next request / call",
            "--- | --- | --- | --- | ---",
        ]
        managers = {}
        for row in capture["operations"]:
            manager = managers.setdefault(row["manager_id"], len(managers) + 1)
            if row["operation"] == "collapse":
                tag = _tag(row["summary_tag"])
                detail = f"summary {tag}; {row['later_original_read_operations']} linked later original read operations; {row['omitted_refs']} omitted refs"
            elif row["operation"] == "request":
                detail = "logical request; metrics " + (
                    "linked" if row["logical_call_span_id"] else "unknown"
                )
            else:
                tags = sorted(
                    {
                        _tag(ref["tag"])
                        for ref in row["refs"]
                        if ref["archived"] and not ref["summary"]
                    }
                )
                summaries = sum(ref["summary"] for ref in row["refs"])
                detail = f"{row['observed_archived_originals']} archived originals [{', '.join(tags)}]; {summaries} summary markers; {row['status']}; {row['omitted_refs']} omitted refs"
            operation = row["operation"] + (" " + row["action"] if "action" in row else "")
            after = (
                f"step {row['next_request_sequence']}; turn {_display(row['next_logical_turn'])}; {row['next_call_span_id'] or 'call unknown'}"
                if row["next_request_sequence"] is not None
                else "unknown"
            )
            lines.append(f"{row['sequence']} | {manager} | {operation} | {detail} | {after}")
        lines.append("")
    if report["calls"]:
        lines += [
            "Recorded logical calls (not provider attempts)",
            "Span | Turn | Input tokens | Cache-read tokens | Round trip ms",
            "--- | --- | --- | --- | ---",
        ]
        for call in report["calls"]:
            lines.append(
                f"{call['span_id']} | {call['turn_number']} | {_display(call['recorded_input_tokens'])} | {_display(call['recorded_cache_read_tokens'])} | {_display(call['logical_call_latency_ms'])}"
            )
        lines.append("")
    lines += [
        "Call metrics are references to existing logical-call spans, not another token ledger.",
        "Missing usage stays unknown; normalized cache zeros need not mean an explicit provider-reported zero.",
        "The ordinary Explorer file reader is unchanged; capture coverage does not certify the whole file or uninstrumented work.",
    ]
    return "\n".join(lines)
