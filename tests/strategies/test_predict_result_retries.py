# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Predict retries an answer that does not fit the return type the way CodeAct does.

CodeAct's rule (``max_result_retries``; ``None``: ``max_retries - 1``): the
invalid answer stays in the conversation, the model is told what is wrong
and which retry this is, and once the retries are used up the run ends with
``ResultValidationLimitExceeded``.
"""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.config.strategy_config import CodeActConfig, PredictConfig
from nooa.errors import GenerationError, ResultValidationLimitExceeded
from nooa.llm import Output, Text
from nooa.llm.testing import fake_llm
from nooa.strategies.predict import PredictStrategy

BAD = json.dumps({"city": "Paris"})  # population missing
GOOD = json.dumps({"city": "Paris", "population": 2100000})


class City(BaseModel):
    city: str
    population: int


def _agent(llm, config: PredictConfig | None = None):
    class CityAgent(Agent, llm=llm):
        @strategy(PredictStrategy(config=config or PredictConfig()))
        async def capital(self, country: str) -> City:
            """The capital of the country and its population."""
            ...

    return CityAgent(llm=llm)


def _texts(request) -> str:
    return "\n".join(
        part.text if isinstance(part, Text) else str(part)
        for turn in request.turns
        for part in getattr(turn, "parts", ())
    )


def test_the_defaults_match_codeact():
    assert PredictConfig().max_retries == CodeActConfig().max_retries == 3
    assert PredictConfig().max_result_retries is CodeActConfig().max_result_retries is None


async def test_the_default_allows_max_retries_minus_one_retries():
    llm = fake_llm(BAD, BAD, BAD)
    with pytest.raises(ResultValidationLimitExceeded) as caught:
        await _agent(llm).capital("France")
    assert isinstance(caught.value, GenerationError)
    assert "failed after 3 attempts (2 retries allowed)" in str(caught.value)
    assert "Last error:" in str(caught.value)
    assert len(llm.fake.requests) == 3


async def test_the_model_is_told_the_error_and_the_retry_and_sees_its_answer():
    llm = fake_llm(BAD, GOOD)
    result = await _agent(llm).capital("France")
    assert result == City(city="Paris", population=2100000)
    assert len(llm.fake.requests) == 2
    retry = llm.fake.requests[1]
    # the invalid answer stays in the conversation
    assert any(isinstance(turn, Output) and BAD in _texts_of(turn) for turn in retry.turns)
    text = _texts(retry)
    assert "population" in text
    assert "fix the answer and reply again (retry 1 of 2)" in text


def _texts_of(turn) -> str:
    return "".join(part.text for part in turn.parts if isinstance(part, Text))


@pytest.mark.parametrize(("retries", "calls"), [(0, 1), (1, 2), (4, 5)])
async def test_max_result_retries_sets_the_retries(retries: int, calls: int):
    llm = fake_llm(*([BAD] * calls))
    with pytest.raises(ResultValidationLimitExceeded, match=f"\\({retries} retries allowed\\)"):
        await _agent(llm, PredictConfig(max_result_retries=retries)).capital("France")
    assert len(llm.fake.requests) == calls


async def test_max_retries_sets_the_budget_without_max_result_retries():
    llm = fake_llm(BAD, BAD)
    with pytest.raises(ResultValidationLimitExceeded, match="after 2 attempts"):
        await _agent(llm, PredictConfig(max_retries=2)).capital("France")
    assert len(llm.fake.requests) == 2
