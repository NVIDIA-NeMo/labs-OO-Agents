# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0
"""Relay inspection and presentation honor the active truncation configuration."""

import json

import pytest

from nooa._relay_atif import _tool_preview
from nooa._relay_telemetry import inspection_snapshot
from nooa.config import TruncationConfig
from nooa.config.effective import _current_truncation_config_var
from nooa.snapshot import Limits


def test_relay_preview_overrides_apply_at_render_time():
    config = TruncationConfig(
        relay_atif_preview_chars=160,
        relay_inspection_format=Limits(max_chars=240, max_nodes=100),
    )
    token = _current_truncation_config_var.set(config)
    try:
        value = {"large": "x" * 10000}
        data, metadata = inspection_snapshot(value)
        assert len(json.dumps(data, ensure_ascii=False)) <= 240
        assert metadata["nooa.output.preview.incomplete"] is True
        text, metadata = _tool_preview(value)
        assert len(text) <= 160
        assert metadata["nooa.output.preview.incomplete"] is True
        assert len(value["large"]) == 10000
    finally:
        _current_truncation_config_var.reset(token)
    assert len(_tool_preview(value)[0]) > 160


@pytest.mark.parametrize(
    "field", ["relay_tool_preview_chars", "relay_atif_preview_chars", "relay_demo_preview_chars"]
)
def test_relay_preview_config_rejects_unrenderable_budgets(field):
    with pytest.raises(ValueError):
        TruncationConfig(**{field: 3})


def test_export_preserves_sanitized_root_snapshot_report():
    from nooa._relay_atif import _normalize_atif

    report = {
        "nooa.output.preview.incomplete": True,
        "nooa.output.preview.paths": [""],
        "nooa.output.preview.reasons": ["max_chars"],
    }
    step = {
        "observation": {
            "results": [
                {
                    "extra": {
                        "tool_result": {
                            "schema": "nemo.relay.tool_result@1",
                            "content": "sanitized",
                            **report,
                        }
                    }
                }
            ]
        }
    }
    _normalize_atif({"steps": [step]})
    extra = step["observation"]["results"][0]["extra"]
    assert all(extra[key] == value for key, value in report.items())
    assert extra["nooa.output.preview.paths"] == [""]
