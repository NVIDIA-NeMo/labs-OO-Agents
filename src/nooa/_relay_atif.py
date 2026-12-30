# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Presentation of NOOA's sanitized Relay events as ATIF."""

from __future__ import annotations

import json
from typing import Any

from nooa.config import TruncationConfig, effective
from nooa.snapshot import Limits, Text, capture, render_output, render_trace


def _objects(value: Any) -> list[dict[str, Any]]:
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _tool_preview(value: Any) -> tuple[str, dict[str, Any]]:
    limits = Limits(max_chars=effective(TruncationConfig).relay_atif_preview_chars)
    snapshot = capture(value, limits)
    text, attributes = render_trace(snapshot, direction="output", max_chars=limits.max_chars)
    return (
        render_output(snapshot, max_chars=limits.max_chars) if isinstance(snapshot, Text) else text
    ), attributes


def _normalize_atif(trajectory: dict[str, Any]) -> dict[str, Any]:
    """Bound existing sanitized displays without changing native trajectory structure."""
    for step in _objects(trajectory.get("steps")):
        observation_group = step.get("observation")
        if not isinstance(observation_group, dict):
            continue
        for observation in _objects(observation_group.get("results")):
            # Omission is meaningful: never rebuild a missing/redacted display.
            if not isinstance(observation.get("content"), str):
                continue
            extra = observation.get("extra")
            if not isinstance(extra, dict):
                extra = {}
                observation["extra"] = extra
            annotation = extra.get("tool_result_annotation")
            payload = extra.get("tool_result")
            if isinstance(payload, dict) and payload.get("schema") == "nemo.relay.tool_result@1":
                if isinstance(payload.get("is_error"), bool):
                    extra["is_error"] = payload["is_error"]
            if isinstance(annotation, dict) and isinstance(annotation.get("is_error"), bool):
                extra["is_error"] = annotation["is_error"]
            preview_keys = tuple(
                f"nooa.output.preview.{name}"
                for name in ("version", "incomplete", "paths", "reasons", "full_output")
            )
            report = (
                payload
                if isinstance(payload, dict)
                and payload.get("nooa.output.preview.incomplete") is True
                else annotation
                if isinstance(annotation, dict)
                and annotation.get("nooa.output.preview.incomplete") is True
                else extra
            )
            original_report = (
                {key: report[key] for key in preview_keys if key in report}
                if report.get("nooa.output.preview.incomplete") is True
                else {}
            )
            observation["content"], attributes = _tool_preview(observation["content"])
            if attributes:
                for key in preview_keys:
                    extra.pop(key, None)
                extra.update(attributes)
            if original_report:
                # Re-capturing an already-cut value can be complete. Keep the
                # original standard snapshot report canonical in that case;
                # the display report describes only the second capture.
                display_metadata = {
                    key: attributes[key] for key in preview_keys if key in attributes
                }
                for key in preview_keys:
                    extra.pop(key, None)
                extra.update(original_report)
                if display_metadata:
                    extra["display_preview"] = display_metadata
            # The display is bounded; retaining its raw duplicate defeats that
            # bound and can retain operation-local reference previews.
            extra.pop("tool_result", None)
    return trajectory


async def export_nemo_relay_atif(exporter: Any) -> dict[str, Any]:
    """Flush Relay and bound existing tool displays from sanitized events.

    Native messages, reasoning, calls, observation placement/counts and ownership
    metadata remain unchanged, including upstream attribution limitations.
    Missing displays stay missing. Known raw duplicate tool results are removed
    only after formatting an existing display, retaining cut/error metadata.
    """
    import nemo_relay  # type: ignore[import]

    await nemo_relay.subscribers.flush_async()
    return _normalize_atif(json.loads(exporter.export_json()))
