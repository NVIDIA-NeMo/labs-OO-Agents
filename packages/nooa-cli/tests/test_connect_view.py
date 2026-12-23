# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connect's terminal output: check names, result lines, entry and metadata rows."""

import pytest
from nooa_cli.commands import _connect_view as view

from nooa.llm.connect import CheckResult, ModelFacts


@pytest.fixture(autouse=True)
def plain(monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    monkeypatch.setenv("COLUMNS", "80")


@pytest.mark.parametrize(
    "name, label",
    [
        ("text", "Basic reply"),
        ("tools", "Tool use"),
        ("structured_output:json_schema", "Structured output (json_schema)"),
        ("instruction_role:developer", "Instructions as developer"),
        ("media:image/png", "Media input (image/png)"),
        ("reasoning:high", "Reasoning (high)"),
        ("reasoning:encrypted", "Encrypted reasoning"),
        ("decision:yes_no", "Yes/no decision"),
        ("something:new", "something:new"),
    ],
)
def test_check_labels(name, label):
    assert view.check_label(name) == label


def test_a_failed_result_shows_its_error_class_and_detail(capsys):
    view.result_line(
        CheckResult(
            "tools", "failed", detail="answered without calling the tool", error="BadRequest"
        )
    )
    out = capsys.readouterr().out
    assert "✗ Tool use: Not supported" in out
    assert "BadRequest: answered without calling the tool" in out


def test_progress_counts_each_status(capsys):
    progress = view.CheckProgress()
    for status in ("passed", "passed", "unclear", "skipped"):
        progress.update(CheckResult("text", status, tokens=10))
    progress.finish()
    out = capsys.readouterr().out
    assert "Results · 2 passed · 1 unclear · 1 skipped · about 40 tokens" in out


def test_entry_rows_summarise_the_capabilities():
    rows = dict(
        view.entry_rows(
            {
                "adapter": "anthropic-messages",
                "model": "claude",
                "base_url": "https://api.anthropic.com",
                "api_key_env": "ANTHROPIC_API_KEY",
                "structured_outputs": True,
                "capabilities": {
                    "tools": True,
                    "reasoning_levels": ["low", "high"],
                    "media_input": {
                        "image/png": {"inline": True},
                        "image/jpeg": {"inline": True},
                        "application/pdf": {"inline": True},
                    },
                    "context_window": 200000,
                },
            }
        )
    )
    assert rows["Adapter"] == "Anthropic Messages (anthropic-messages)"
    assert rows["Key variable"] == "ANTHROPIC_API_KEY"
    assert rows["Media"] == "Images (image/png, image/jpeg), PDFs"
    assert rows["Structured output"] == "yes"
    assert rows["Context window"] == "200,000 tokens"


def test_facts_rows_name_their_source():
    facts = ModelFacts(
        context_window=131072,
        media=(),
        reasoning_levels=("low",),
        sources={"context_window": "catalogue"},
    )
    assert view.facts_rows(facts) == [
        ("Context window", "131,072 tokens · public catalogue"),
        ("Reasoning levels", "low"),
        ("Media", "text only"),
    ]
    assert view.facts_rows(None) == []


def test_budget_display():
    assert view.format_budget(None) == "unlimited"
    assert view.format_budget(12000) == "12,000"
