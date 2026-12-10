# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""merge_findings: only passed findings, joined capabilities, settings that differ from defaults."""

from __future__ import annotations

from nooa.llm.connect import CheckResult, Finding, merge_findings


def result(status, **finding):
    return CheckResult("c", status, finding=Finding(status, **finding))


SETTINGS = {"model": "m", "api_key_env": None}


def test_only_passed_findings_count():
    entry = merge_findings(
        "openai-chat",
        SETTINGS,
        {"context_window": 1000},
        [
            result("passed", capabilities={"tools": True}),
            result("failed", settings={"response_format": "json_schema"}),
            result("unclear", capabilities={"reasoning_levels": ["low"]}),
            CheckResult("skipped", "skipped"),
        ],
    )
    assert entry == {
        "adapter": "openai-chat",
        "model": "m",
        "api_key_env": None,
        "capabilities": {"context_window": 1000, "tools": True},
    }


def test_lists_and_media_join():
    image = {"inline": True, "url": False}
    entry = merge_findings(
        "openai-chat",
        SETTINGS,
        {},
        [
            result("passed", capabilities={"reasoning_levels": ["low"]}),
            result("passed", capabilities={"reasoning_levels": ["high", "low"]}),
            result("passed", capabilities={"media_input": {"image/png": image}}),
            result("passed", capabilities={"media_input": {"image/jpeg": image}}),
            result("passed", capabilities={"media_input": {"application/pdf": {"inline": True}}}),
            result(
                "passed",
                capabilities={"media_input": {"application/pdf": {"inline": True, "url": True}}},
            ),
        ],
    )
    assert entry["capabilities"] == {
        "reasoning_levels": ["low", "high"],
        "media_input": {
            "image/png": image,
            "image/jpeg": image,
            "application/pdf": {"inline": True, "url": True},
        },
    }


def test_a_later_passed_setting_wins():
    entry = merge_findings(
        "openai-chat",
        SETTINGS,
        {},
        [
            result("passed", settings={"response_format": "json_object"}),
            result("passed", settings={"response_format": "json_schema"}),
            result("failed", settings={"response_format": "json_object"}),
        ],
    )
    assert entry["response_format"] == "json_schema"


def test_found_settings_are_written_only_when_not_the_default():
    default = merge_findings(
        "openai-chat",
        SETTINGS,
        {},
        [
            result("passed", settings={"instruction_role": "developer"}),
            result("passed", settings={"instruction_role": "system"}),
        ],
    )
    assert "instruction_role" not in default
    other = merge_findings(
        "openai-chat", SETTINGS, {}, [result("passed", settings={"instruction_role": "developer"})]
    )
    assert other["instruction_role"] == "developer"


def test_reasoning_settings_only_for_listed_levels():
    on = {"extra_body": {"x": True}}
    entry = merge_findings(
        "openai-chat",
        SETTINGS,
        {},
        [
            result(
                "passed", capabilities={"reasoning_levels": ["on"]}, reasoning_settings={"on": on}
            ),
            result(
                "failed", capabilities={"reasoning_levels": ["off"]}, reasoning_settings={"off": on}
            ),
            result("passed", reasoning_settings={"stray": on}),
        ],
    )
    assert entry["capabilities"] == {"reasoning_levels": ["on"]}
    assert entry["reasoning_settings"] == {"on": on}
