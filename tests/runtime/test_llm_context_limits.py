# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context limits of an ``LLM``: its window less the reply reserve."""

import pytest

from nooa.llm import LLM
from nooa.llm.testing import FAKE_CAPABILITIES, FakeAdapter
from nooa.runtime.context_limits import llm_context_limits


def _llm(window, max_output_tokens=None):
    capabilities = FAKE_CAPABILITIES.model_copy(update={"context_window": window})
    return LLM(
        FakeAdapter(capabilities=capabilities),
        model="fake",
        max_output_tokens=max_output_tokens,
    )


@pytest.mark.parametrize(
    ("window", "ceiling", "fallback", "reserve", "usable"),
    [
        pytest.param(100_000, None, 0, 0, 100_000, id="no-ceiling-no-fallback"),
        pytest.param(100_000, None, 4_000, 4_000, 96_000, id="fallback-only"),
        pytest.param(100_000, 16_000, 4_000, 16_000, 84_000, id="ceiling-above-fallback"),
        pytest.param(100_000, 2_000, 4_000, 4_000, 96_000, id="fallback-above-ceiling"),
        pytest.param(10_000, 32_000, 0, 9_999, 1, id="ceiling-capped-to-the-window"),
        pytest.param(None, 16_000, 4_000, 16_000, None, id="unknown-window"),
    ],
)
def test_the_reply_reserve_is_the_loaded_ceiling_or_the_fallback(
    window, ceiling, fallback, reserve, usable
):
    limits = llm_context_limits(_llm(window, ceiling), fallback_reserve=fallback)
    assert limits.context_window == window
    assert limits.reserved_output_tokens == reserve
    assert limits.usable_input_tokens == usable


def test_the_loaded_ceiling_is_a_configured_reserve_and_a_fallback_is_not():
    assert not llm_context_limits(_llm(100_000, 16_000)).reserve_is_fallback
    assert llm_context_limits(_llm(100_000), fallback_reserve=4_000).reserve_is_fallback
