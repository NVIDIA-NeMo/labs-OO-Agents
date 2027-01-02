# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A standalone function's semantic check uses the model resolved for that call.

Same precedence as generation: call-site ``llm=``, then the decorator's, then
the calling agent's. (A semantic return type needs a strategy that runs
postconditions, so a DecideStrategy function, the only one that takes a
call-site ``decision_model=``, cannot have one.)
"""

import json

from nooa import SemanticType, strategy
from nooa.llm.testing import fake_llm
from nooa.strategies import PredictStrategy

SEEN: list[object] = []


class Witnessed(SemanticType):
    """Records the chat LLM its check sees."""

    text: str

    @classmethod
    def validate_semantic(cls, value, ctx):
        SEEN.append(ctx.agent.llm)
        return None


def answer() -> str:
    return json.dumps({"text": "ok"})


async def test_call_site_llm_reaches_the_check_of_a_function_without_a_decorator_llm():
    SEEN.clear()
    chat = fake_llm(answer())

    @strategy(PredictStrategy())
    async def write(topic: str) -> Witnessed:
        """Write about the topic."""
        ...

    assert (await write("x", llm=chat)).text == "ok"
    assert SEEN == [chat]


async def test_call_site_llm_overrides_the_decorator_llm_in_the_check():
    SEEN.clear()
    decorator, chat = fake_llm(answer()), fake_llm(answer())

    @strategy(PredictStrategy(), llm=decorator)
    async def write(topic: str) -> Witnessed:
        """Write about the topic."""
        ...

    assert (await write("x", llm=chat)).text == "ok"
    assert SEEN == [chat]
    assert decorator.requests == []


async def test_decorator_llm_reaches_the_check_without_a_call_site_llm():
    SEEN.clear()
    decorator = fake_llm(answer())

    @strategy(PredictStrategy(), llm=decorator)
    async def write(topic: str) -> Witnessed:
        """Write about the topic."""
        ...

    assert (await write("x")).text == "ok"
    assert SEEN == [decorator]
