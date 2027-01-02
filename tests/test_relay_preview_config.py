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
                    "content": "sanitized",
                    "extra": {
                        "tool_result": {
                            "schema": "nemo.relay.tool_result@1",
                            "content": "sanitized",
                            **report,
                        }
                    },
                }
            ]
        }
    }
    _normalize_atif({"steps": [step]})
    extra = step["observation"]["results"][0]["extra"]
    assert all(extra[key] == value for key, value in report.items())
    assert extra["nooa.output.preview.paths"] == [""]


def test_reference_preview_retains_cut_metadata_without_changing_live_value():
    from nooa._relay_codec import LocalValues

    original = {"PRIVATE_MAPPING_KEY": "readable-" * 10000}
    with LocalValues() as values:
        wire = values.encode(original)
        metadata = wire["preview_metadata"]
        assert metadata["nooa.output.preview.incomplete"] is True
        assert metadata["nooa.output.preview.reasons"]
        assert metadata["nooa.output.preview.paths"] == [""]
        assert "PRIVATE_MAPPING_KEY" not in json.dumps(metadata)
        assert "readable-" in json.dumps(wire["preview"])
        assert values.decode(wire) is original


@pytest.mark.parametrize("budget", [4, 80, 160, 4096])
def test_atif_string_preview_includes_omission_within_budget(budget):
    token = _current_truncation_config_var.set(TruncationConfig(relay_atif_preview_chars=budget))
    try:
        text, metadata = _tool_preview("readable-" * 2000)
        assert len(text) <= budget
        assert metadata["nooa.output.preview.incomplete"] is True
        assert metadata["nooa.output.preview.reasons"]
        if budget >= 80:
            assert "readable-" in text
            assert "chars omitted; full output not kept" in text
        else:
            assert text == "…"
    finally:
        _current_truncation_config_var.reset(token)


@pytest.mark.parametrize("budget", [4, 80, 160])
@pytest.mark.parametrize(
    "text",
    ["readable-" * 2000, "é🐍" * 2000, "\udcff" * 2000],
    ids=["ascii", "unicode", "surrogate"],
)
async def test_native_tool_content_honors_final_budget_and_preserves_live_text(budget, text):
    relay = pytest.importorskip("nemo_relay")
    from uuid import uuid4

    from nooa.events import ExecutionResult
    from nooa.nemo_relay_middleware import nemo_relay_tool_middleware
    from nooa.runtime.middleware import ExecutePythonContext

    events = []
    name = uuid4().hex
    relay.subscribers.register(name, lambda event: events.append(event.to_dict()))
    token = _current_truncation_config_var.set(TruncationConfig(relay_tool_preview_chars=budget))

    async def downstream(ctx):
        return ctx.model_copy(update={"result": ExecutionResult(returned_value=text)})

    try:
        with relay.use_scope_stack(relay.create_scope_stack()):
            result = await nemo_relay_tool_middleware(
                ExecutePythonContext(code="value"), downstream
            )
        await relay.subscribers.flush_async()
        end = next(
            event
            for event in events
            if event.get("category") == "tool" and event.get("scope_category") == "end"
        )
        assert result.result.returned_value == text
        if "\udcff" in text:
            assert result.result.returned_value is text
        content = end["data"]["content"]
        assert len(content) <= budget
        content.encode("utf-8")
        assert end["data"]["nooa.output.preview.incomplete"] is True
        assert end["data"]["nooa.output.preview.paths"] == [""]
        assert end["data"]["nooa.output.preview.reasons"]
        if budget >= 80:
            assert "full output not kept" in content
    finally:
        _current_truncation_config_var.reset(token)
        relay.subscribers.deregister(name)
