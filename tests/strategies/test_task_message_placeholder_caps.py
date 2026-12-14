# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CodeAct and PurePython insert the expanded task docstring whole.

Review of #580: ``_build_task_message`` inserted ``{original_call.docstring}``, already
expanded with each placeholder cut to ``placeholder_chars``, under the same cap again,
so two placeholders each within the limit lost text and the omitted count was wrong.
Each placeholder keeps its own cap; the task message cuts nothing more.
"""

import pytest

from nooa import Agent, strategy
from nooa.config.truncation_config import DEFAULT_TRUNCATION_CONFIG, TruncationConfig
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.pure_python import PurePythonStrategy
from nooa.unifiedllm import FakeLLMClient

STRATEGIES = [CodeActStrategy, PurePythonStrategy]


async def _task_message(monkeypatch, strategy_cls, limit, first, second, big):
    """The text ``strategy_cls._build_task_message`` returns for one call (the LLM replies nothing)."""
    captured: list[str] = []
    original = strategy_cls._build_task_message

    async def recording(self, *args, **kwargs):
        text = await original(self, *args, **kwargs)
        captured.append(text)
        return text

    monkeypatch.setattr(strategy_cls, "_build_task_message", recording)

    class Reader(Agent):
        @strategy(strategy_cls())
        async def compare(self, first: str, second: str, big: str) -> str:
            """Compare START{first}MID{second}BIG{big}END"""
            ...

    agent = Reader(llm=FakeLLMClient([]), truncation=TruncationConfig(placeholder_chars=limit))
    with pytest.raises(Exception):  # noqa: B017 - no scripted reply: the strategy gives up
        await agent.compare(first, second, big)
    assert captured, "the task message was not built"
    return captured[0]


@pytest.mark.parametrize("strategy_cls", STRATEGIES)
async def test_placeholders_each_within_the_cap_reach_the_task_whole(monkeypatch, strategy_cls):
    limit = 1_000
    first = "A" * 300 + "a" * 300
    second = "B" * 300 + "b" * 300  # together 1,200 chars: past the cap, each within it
    text = await _task_message(monkeypatch, strategy_cls, limit, first, second, "x")
    assert f"START{first}MID{second}BIGxEND" in text
    assert "omitted" not in text


@pytest.mark.parametrize("strategy_cls", STRATEGIES)
async def test_a_long_placeholder_keeps_its_own_cut_once(monkeypatch, strategy_cls):
    limit = 1_000
    first, second = "A" * 600, "B" * 600
    big = "L" * 1_500 + "M" * 1_500
    text = await _task_message(monkeypatch, strategy_cls, limit, first, second, big)
    assert f"START{first}MID{second}BIG" in text
    # The placeholder's own cut: its first and last 500 chars around one cut line.
    assert (
        "L" * 500 + "\n[... 2,000 chars omitted; full output not kept]\n" + "M" * 500 + "END"
        in text
    )
    assert text.count("omitted") == 1


@pytest.mark.parametrize("strategy_cls", STRATEGIES)
async def test_two_30k_placeholders_under_the_default_cap(monkeypatch, strategy_cls):
    # The review's scenario, at the default placeholder_chars (50,000).
    limit = DEFAULT_TRUNCATION_CONFIG.placeholder_chars
    assert limit == 50_000
    first = "A" * 15_000 + "a" * 15_000
    second = "B" * 15_000 + "b" * 15_000
    text = await _task_message(monkeypatch, strategy_cls, limit, first, second, "x")
    assert f"START{first}MID{second}BIGxEND" in text
    assert "omitted" not in text
