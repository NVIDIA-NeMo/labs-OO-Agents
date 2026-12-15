# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Predict's validation-error templates insert a bounded error text.

TemplateStrategy cuts no placeholder, so ``_format_validation_error`` bounds the
error text itself with ``TruncationConfig.event_format.max_string``.
"""

from pydantic import BaseModel, ValidationError

from nooa import Agent
from nooa.config import TruncationConfig
from nooa.config.effective import _current_truncation_config_var
from nooa.config.truncation_config import FormatConfig
from nooa.strategies.predict import PredictStrategy, _bounded_error_text
from nooa.unifiedllm import FakeLLMClient


def test_short_error_text_is_unchanged():
    assert _bounded_error_text("bad value") == "bad value"


def test_long_error_text_is_cut_to_event_format_max_string():
    limit = TruncationConfig().event_format.max_string
    text = "A" * 30_000 + "B" * 30_000
    out = _bounded_error_text(text)
    assert out.startswith(
        "A" * (limit // 2) + "\n[... 50,000 chars omitted; full output not kept]\n"
    )
    assert out.endswith("B" * (limit // 2))


def test_the_limit_in_force_applies():
    token = _current_truncation_config_var.set(
        TruncationConfig(event_format=FormatConfig(max_string=10))
    )
    try:
        out = _bounded_error_text("x" * 100)
    finally:
        _current_truncation_config_var.reset(token)
    assert out == "xxxxx\n[... 90 chars omitted; full output not kept]\nxxxxx"


async def test_many_pydantic_errors_are_bounded():
    class Rows(BaseModel):
        rows: list[int]

    try:
        Rows(rows=["x"] * 5_000)
    except ValidationError as exc:
        error = exc
    limit = TruncationConfig().event_format.max_string
    message = await PredictStrategy()._format_validation_error(
        error, Rows, Agent(llm=FakeLLMClient([])).runtime
    )
    assert "chars omitted; full output not kept" in message
    assert len(message) < limit + 1_000
