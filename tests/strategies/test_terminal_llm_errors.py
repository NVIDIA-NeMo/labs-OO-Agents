# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model failures a strategy cannot repair by asking again end the call at once."""

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.llm import (
    AuthError,
    BadRequest,
    ConfigError,
    ContextExceeded,
    MediaRejected,
    OutputLimit,
)
from nooa.llm.testing import fake_llm
from nooa.strategies._llm_errors import TERMINAL_LLM_ERRORS
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.strategies.pure_python import PurePythonStrategy


def test_rejected_requests_and_media_are_terminal_and_the_output_limit_is_not():
    for error in (
        ContextExceeded,
        AuthError,
        ConfigError,
        BadRequest,
        MediaRejected,
    ):
        assert issubclass(error, TERMINAL_LLM_ERRORS)
    assert not issubclass(OutputLimit, TERMINAL_LLM_ERRORS)


def _strategy(strategy_type):
    if strategy_type is PurePythonStrategy:
        return PurePythonStrategy(max_retries=3)
    return strategy_type(config=CodeActConfig(prefill=False, max_retries=3))


@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2, PurePythonStrategy])
@pytest.mark.parametrize("error_type", [BadRequest, MediaRejected])
async def test_a_terminal_failure_is_raised_after_one_request(strategy_type, error_type):
    failure = error_type("the provider rejected the request")
    llm = fake_llm(failure, "unused", "unused", "unused")

    class A(Agent):
        @strategy(_strategy(strategy_type))
        async def run(self) -> int:
            """Return 7."""
            ...

    agent = A(llm=llm)
    try:
        with pytest.raises(error_type) as caught:
            await agent.run()
        assert caught.value is failure
        assert len(llm.requests) == 1
    finally:
        await agent.aclose()
