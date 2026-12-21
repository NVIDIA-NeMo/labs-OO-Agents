# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A reply whose answer does not fit the return type is repaired, not lost.

The model layer raises ``InvalidOutput`` with the whole reply. The runtime
keeps that reply in history and counts its usage; Predict validates it and
asks the model to repair it with the validation error, as for any reply.
"""

import pytest
from pydantic import BaseModel

from nooa import Agent, PredictStrategy, strategy
from nooa.llm import InvalidOutput, LLMUsage
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.runtime.token_usage import get_task_tokens, start_task_tokens


class _Label(BaseModel):
    label: str


class _A(Agent):
    async def respond(self) -> str:
        """Respond."""
        ...


@pytest.mark.asyncio
async def test_predict_repairs_an_answer_that_does_not_fit():
    fake = fake_llm('{"wrong": "x"}', '{"label": "ok"}')

    class A(Agent, llm=fake):
        @strategy(PredictStrategy())
        async def classify(self, text: str) -> _Label:
            """Classify the text."""
            ...

    agent = A()
    assert await agent.classify("hello") == _Label(label="ok")
    assert len(fake.requests) == 2
    repair = str(fake.requests[1].turns)
    assert "Validation error" in repair and "label" in repair
    stored = [e.content for e in agent.event_manager.values() if isinstance(e, LLMResponse)]
    assert stored[0] == '{"wrong": "x"}', "the reply that did not fit was not kept"


@pytest.mark.asyncio
async def test_generate_keeps_the_invalid_reply_and_counts_its_usage():
    start_task_tokens()
    llm = fake_llm('{"wrong": "x"}', usage=LLMUsage(input_tokens=40, output_tokens=6))
    agent = _A(llm=llm)
    llm_token = _current_llm_var.set(llm)
    method_token = _current_method_var.set(_A.respond)
    try:
        with pytest.raises(InvalidOutput) as caught:
            await agent.runtime.generate(output_model=_Label)
    finally:
        _current_llm_var.reset(llm_token)
        _current_method_var.reset(method_token)
    assert "label" in caught.value.validation_error
    stored = [e for e in agent.event_manager.values() if isinstance(e, LLMResponse)]
    assert [e.content for e in stored] == ['{"wrong": "x"}']
    assert stored[0].usage is not None and stored[0].usage.output_tokens == 6
    assert get_task_tokens() == {"n_input_tokens": 40, "n_output_tokens": 6}
