# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared Responses follow-up behavior, without provider SDKs or network calls."""

from __future__ import annotations

import pytest

from nooa.llm.connect import Endpoint, ModelFacts
from nooa.llm.connect.plugins.litellm_responses import LiteLLMResponsesConnect
from nooa.llm.connect.plugins.openai_responses import ENCRYPTED, OpenAIResponsesConnect
from nooa.llm.errors import BadRequest, ConfigError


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


def test_shared_selection_uses_the_check_level_and_handles_no_candidates():
    from dataclasses import replace

    from nooa.llm.connect.plugins import _common
    from nooa.llm.connect.plugins.openai_responses import encrypted_reasoning_checks

    [low] = _common.reasoning_level_checks(["low"])
    assert encrypted_reasoning_checks([], {}) == []
    assert encrypted_reasoning_checks([replace(low, reasoning_level=None)], {}) == []
    # Names and positions need not mirror the metadata's level list.
    selected = replace(low, name="custom-reasoning-check", reasoning_level="high")
    [encrypted] = encrypted_reasoning_checks(
        [replace(low, reasoning_level=None), selected, low], {}
    )
    assert encrypted.reasoning_level == "high"
    assert encrypted.needs == (selected.name,)
    assert encrypted.request is selected.request
    assert encrypted.trial is selected.trial
