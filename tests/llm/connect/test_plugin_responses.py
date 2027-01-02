# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both independent Responses plugins, without provider SDKs or network calls."""

from __future__ import annotations

from dataclasses import replace

import pytest

from nooa.llm.connect import Endpoint, Finding, ModelFacts
from nooa.llm.connect.plugins import _common
from nooa.llm.connect.plugins.litellm_responses import LiteLLMResponsesConnect
from nooa.llm.connect.plugins.openai_responses import OpenAIResponsesConnect
from nooa.llm.errors import BadRequest, ConfigError
from nooa.llm.types import Input, LLMRequest, LLMResponse, Output, Reasoning, Text

ENCRYPTED = "reasoning:encrypted"


@pytest.fixture(
    params=[OpenAIResponsesConnect(), LiteLLMResponsesConnect()], ids=lambda p: p.adapter
)
def plugin(request):
    return request.param


@pytest.mark.parametrize(
    ("levels", "expected"),
    [
        ((), "low"),  # no metadata: the default efforts
        (("none", "minimal", "high", "low"), "high"),
        (("medium", "high", "low"), "medium"),
        (("none", "minimal"), None),
        (("none",), None),
        (("minimal",), None),
    ],
)
def test_first_eligible_reasoning_check_is_reused(plugin, levels, expected):
    endpoint = Endpoint(model="m", metadata=ModelFacts(reasoning_levels=levels))
    checks = plugin.checks(endpoint, {}, {})
    encrypted = [c for c in checks if c.name == ENCRYPTED]
    if expected is None:
        assert encrypted == []
        return
    [follow_up] = encrypted
    first = next(c for c in checks if c.name == f"reasoning:{expected}")
    assert follow_up.reasoning_level == expected
    assert follow_up.request is first.request
    assert follow_up.trial is first.trial
    assert follow_up.reply_cap == first.reply_cap
    assert follow_up.token_estimate == 2 * first.token_estimate
    assert follow_up.needs == (first.name,)
    assert follow_up.follow_up is not None


@pytest.mark.parametrize("settings", [{}, {"store": False}, {"store": True}, {"store": "true"}])
def test_only_store_true_skips_the_follow_up(plugin, settings):
    checks = plugin.checks(Endpoint(model="m"), settings, {})
    assert any(c.name == ENCRYPTED for c in checks) is (settings.get("store") is not True)


@pytest.mark.parametrize("error_type", [BadRequest, ConfigError])
def test_encrypted_failure_has_the_same_store_hint_and_takes_precedence(plugin, error_type):
    # Even a LiteLLM reasoning_effort error uses the encrypted-check hint here.
    check = next(c for c in plugin.checks(Endpoint(model="m"), {}, {}) if c.name == ENCRYPTED)
    finding = plugin.failure(check, error_type("reasoning_effort refused"))
    assert finding is not None
    assert finding.status == "failed"
    assert finding.detail == (
        f"the endpoint refused earlier encrypted reasoning ({error_type.__name__}: "
        "reasoning_effort refused); with store: false multi-turn reasoning may fail, "
        "consider store: true"
    )


def test_other_failures_keep_the_adapter_specific_handling(plugin):
    checks = plugin.checks(Endpoint(model="m"), {}, {})
    level = next(c for c in checks if c.name == "reasoning:low")
    finding = plugin.failure(level, ConfigError("reasoning_effort is unsupported"))
    if plugin.adapter == "litellm-responses":
        assert finding is not None
        assert finding.status == "failed"
        assert "allowed_openai_params: [reasoning_effort]" in finding.detail
    else:
        assert finding is None
    assert plugin.failure(level, BadRequest("reasoning_effort is unsupported")) is None
    assert plugin.failure(level, ConfigError("unrelated")) is None
    assert plugin.failure(checks[0], ConfigError("reasoning_effort is unsupported")) is None


@pytest.mark.parametrize("levels", [[], [None]])
def test_no_eligible_check_means_no_follow_up(plugin, monkeypatch, levels):
    [low] = _common.reasoning_level_checks(["low"])
    monkeypatch.setattr(
        _common,
        "reasoning_level_checks",
        lambda _: [replace(low, reasoning_level=level) for level in levels],
    )
    checks = plugin.checks(Endpoint(model="m"), {}, {})
    assert all(c.name != ENCRYPTED for c in checks)


def test_selection_uses_the_check_level_and_name(plugin, monkeypatch):
    [low] = _common.reasoning_level_checks(["low"])
    selected = replace(low, name="custom-reasoning-check", reasoning_level="high")
    monkeypatch.setattr(
        _common,
        "reasoning_level_checks",
        lambda _: [replace(low, reasoning_level=None), selected, low],
    )
    checks = plugin.checks(Endpoint(model="m"), {}, {})
    [encrypted] = [c for c in checks if c.name == ENCRYPTED]
    assert encrypted.reasoning_level == "high"
    assert encrypted.needs == (selected.name,)
    assert encrypted.request is selected.request
    assert encrypted.trial is selected.trial


@pytest.mark.parametrize("native", [None, {}, {"encrypted_content": ""}])
def test_follow_up_requires_encrypted_content(plugin, native):
    check = next(c for c in plugin.checks(Endpoint(model="m"), {}, {}) if c.name == ENCRYPTED)
    response = LLMResponse(
        model_name="m", output=Output(parts=(Reasoning(native=native), Text(text="391")))
    )
    assert check.follow_up is not None
    result = check.follow_up(response)
    assert isinstance(result, Finding)
    assert result.status == "failed"
    assert "no encrypted reasoning" in result.detail


def test_follow_up_replays_encrypted_output_and_judges_second_answer(plugin):
    check = next(c for c in plugin.checks(Endpoint(model="m"), {}, {}) if c.name == ENCRYPTED)
    response = LLMResponse(
        model_name="m",
        output=Output(parts=(Reasoning(native={"encrypted_content": "opaque"}), Text(text="391"))),
    )
    assert isinstance(check.request, LLMRequest)
    assert check.follow_up is not None
    request = check.follow_up(response)
    assert isinstance(request, LLMRequest)
    assert request.turns == (
        *check.request.turns,
        response.output,
        Input(parts=("Add 1 to that number. Reply with the number only.",)),
    )
    second = LLMResponse(model_name="m", output=Output(parts=(Text(text="392"),)))
    assert check.judge(second).status == "passed"
    unexpected = LLMResponse(model_name="m", output=Output(parts=(Text(text="unknown"),)))
    assert check.judge(unexpected).status == "unclear"
