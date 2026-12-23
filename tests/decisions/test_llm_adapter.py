# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import json
from enum import Enum
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel

from nooa import (
    Agent,
    BooleanDecision,
    Criteria,
    DecideStrategy,
    DecisionModel,
    DecisionModelRequiredError,
    Instructions,
    Threshold,
    decisions_from_llm,
    strategy,
)
from nooa.decisions import DecisionAttachment, DecisionRequest
from nooa.decisions.requests import BooleanQuestion
from nooa.events import DecisionRecord
from nooa.llm import BadRequest, InvalidOutput, Refused, Transient
from nooa.llm.testing import FakeLLM, fake_llm


class Team(Enum):
    BILLING = "billing"
    TECHNICAL = "technical"


TEAM_CRITERIA = Criteria(
    by_value={
        Team.BILLING: "Payments and refunds.",
        Team.TECHNICAL: "Bugs and outages.",
    }
)
TeamChoice = Annotated[Team, TEAM_CRITERIA]


Severity = Annotated[float, Criteria("Cosmetic", "Degraded", "Outage")]


class Triage(BaseModel):
    team: Annotated[TeamChoice, Instructions("Which team owns it?")]
    urgent: Annotated[bool, Instructions("Is it urgent?")]
    severity: Annotated[Severity, Instructions("How severe is it?")]


def _llm(*script) -> FakeLLM:
    return fake_llm(*script, model="chat-model")


def _user_payload(llm: FakeLLM) -> dict:
    (instructions, user) = llm.requests[0].turns
    assert "typed decision questions" in instructions.text
    return json.loads(user.parts[0])


def test_decisions_from_llm_declares_capabilities() -> None:
    model = decisions_from_llm(_llm())

    assert isinstance(model, DecisionModel)
    assert model.model == "chat-model"
    assert model.provides_probabilities is False
    assert model.decision_source == "llm"
    assert dict(model.capabilities.media_input) == {}


def test_decisions_from_llm_loads_an_alias(monkeypatch) -> None:
    llm = _llm()
    requested: list[str] = []

    def load(alias: str):
        requested.append(alias)
        return llm

    monkeypatch.setattr("nooa.llm.loader.load_llm", load)

    model = decisions_from_llm("chat")

    assert requested == ["chat"]
    assert model.model == "chat-model"


def test_decisions_from_llm_needs_an_llm() -> None:
    with pytest.raises(TypeError, match="needs a nooa.llm.LLM"):
        decisions_from_llm(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_attempts"):
        decisions_from_llm(_llm(), max_attempts=0)


@pytest.mark.asyncio
async def test_chat_backed_agent_answers_primitive_results() -> None:
    llm = _llm(
        '{"result": "TECHNICAL"}', '{"result": true}', '{"result": 2}', '{"result": "choice_1"}'
    )

    class Router(Agent, decision_model=decisions_from_llm(llm)):
        @strategy(DecideStrategy())
        async def team(self, message: str) -> TeamChoice:
            """Which team owns the message?"""
            ...

        @strategy(DecideStrategy())
        async def urgent(self, message: str) -> bool:
            """Is the message urgent?"""
            ...

        @strategy(DecideStrategy())
        async def severity(self, message: str) -> Severity:
            """How severe is the reported problem?"""
            ...

        @strategy(DecideStrategy())
        async def label(self, message: str) -> Literal["a", "b"]:
            """Pick a label."""
            ...

    agent = Router()

    assert await agent.team("The API is down") is Team.TECHNICAL
    assert await agent.urgent("The API is down") is True
    assert await agent.severity("The API is down") == 2.0
    assert await agent.label("The API is down") == "b"

    payload = _user_payload(llm)
    assert payload["state"] == {"inputs": {"message": "The API is down"}}
    assert payload["questions"]["result"]["criteria"] == {
        "BILLING": "Payments and refunds.",
        "TECHNICAL": "Bugs and outages.",
    }
    assert llm.requests[0].output_type is not None
    assert llm.requests[0].tools == ()


@pytest.mark.asyncio
async def test_chat_backed_composite_and_record() -> None:
    llm = _llm('{"team": "BILLING", "urgent": false, "severity": 0}')

    class Router(Agent, decision_model=decisions_from_llm(llm)):
        @strategy(DecideStrategy())
        async def triage(self, message: str) -> Triage:
            """Triage the message."""
            ...

    agent = Router()

    assert await agent.triage("Refund please") == Triage(
        team=Team.BILLING, urgent=False, severity=0.0
    )
    assert len(llm.requests) == 1
    record = agent.event_manager.filter(type="DecisionRecord")[0]
    assert isinstance(record, DecisionRecord)
    assert record.decision_source == "llm"
    assert record.requested_model == "chat-model"
    assert record.resolved_model == "chat-model"
    assert record.success is True


@pytest.mark.asyncio
async def test_chat_backed_model_rejects_results_that_need_probabilities() -> None:
    llm = _llm()

    class Router(Agent, decision_model=decisions_from_llm(llm)):
        @strategy(DecideStrategy())
        async def detailed(self, message: str) -> BooleanDecision:
            """Is the message urgent?"""
            ...

        @strategy(DecideStrategy())
        async def thresholded(self, message: str) -> Annotated[bool, Threshold(0.8)]:
            """Is the message urgent?"""
            ...

    agent = Router()
    for method in (agent.detailed, agent.thresholded):
        with pytest.raises(DecisionModelRequiredError, match="needs probabilities"):
            await method("The API is down")
    assert llm.requests == []


@pytest.mark.asyncio
async def test_chat_backed_model_retries_an_invalid_reply() -> None:
    llm = _llm('{"result": "SALES"}', '{"result": "BILLING"}')

    class Router(Agent, decision_model=decisions_from_llm(llm)):
        @strategy(DecideStrategy())
        async def team(self, message: str) -> TeamChoice:
            """Which team owns the message?"""
            ...

    assert await Router().team("Refund please") is Team.BILLING
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_chat_backed_model_asks_again_after_invalid_output() -> None:
    llm = _llm(InvalidOutput("the answer does not fit"), '{"result": "BILLING"}')

    class Router(Agent, decision_model=decisions_from_llm(llm)):
        @strategy(DecideStrategy())
        async def team(self, message: str) -> TeamChoice:
            """Which team owns the message?"""
            ...

    assert await Router().team("Refund please") is Team.BILLING
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_chat_backed_model_fails_after_repeated_invalid_replies() -> None:
    llm = _llm('{"result": 7}', "not json")

    class Router(Agent, decision_model=decisions_from_llm(llm)):
        @strategy(DecideStrategy())
        async def severity(self, message: str) -> Severity:
            """How severe is the reported problem?"""
            ...

    with pytest.raises(BadRequest, match="after 2 attempts"):
        await Router().severity("The API is down")
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_chat_backed_model_as_call_site_override() -> None:
    llm = _llm('{"result": true}')

    @strategy(DecideStrategy())
    async def urgent(message: str) -> bool:
        """Is the message urgent?"""
        ...

    assert await urgent("The API is down", decision_model=decisions_from_llm(llm)) is True


class _UrgentRouter(Agent):
    @strategy(DecideStrategy())
    async def urgent(self, message: str) -> bool:
        """Is the message urgent?"""
        ...


@pytest.mark.asyncio
@pytest.mark.parametrize("error", [RuntimeError("gateway down"), BadRequest("bad request")])
async def test_other_errors_propagate_without_asking_again(error: Exception) -> None:
    llm = _llm(error, '{"result": true}')

    agent = _UrgentRouter(decision_model=decisions_from_llm(llm))

    with pytest.raises(BadRequest, match=str(error)):
        await agent.urgent("The API is down")
    assert len(llm.requests) == 1


@pytest.mark.asyncio
async def test_transient_failures_are_retried_by_the_llm_only() -> None:
    llm = _llm(Transient("overloaded"), '{"result": true}')

    agent = _UrgentRouter(decision_model=decisions_from_llm(llm))

    assert await agent.urgent("The API is down") is True
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_refused_reply_raises_without_retry() -> None:
    llm = _llm(Refused("content_filter"), '{"result": true}')

    agent = _UrgentRouter(decision_model=decisions_from_llm(llm))

    with pytest.raises(Refused):
        await agent.urgent("The API is down")
    assert len(llm.requests) == 1


def test_blocking_decide_uses_the_blocking_call() -> None:
    llm = _llm('{"urgent": "x"}', '{"urgent": true}')
    model = decisions_from_llm(llm)
    request = DecisionRequest(
        state={"inputs": {"message": "The API is down"}},
        questions={"urgent": BooleanQuestion(instructions="Is it urgent?")},
    )

    response = model.decide(request)

    assert response.answers["urgent"].probability_true == 1.0
    assert response.model == "chat-model"
    assert len(llm.requests) == 2


@pytest.mark.asyncio
async def test_images_are_refused_before_any_call() -> None:
    llm = _llm('{"photo_ok": true}')
    model = decisions_from_llm(llm)
    request = DecisionRequest(
        state={"inputs": {"photo": "<decision-image-0>"}},
        questions={"photo_ok": BooleanQuestion(instructions="Is the photo fine?")},
        attachments=(
            DecisionAttachment(
                alias="<decision-image-0>",
                input_names=("photo",),
                image_url="data:image/png;base64,iVBORw0KGgo=",
                media_type="image/png",
            ),
        ),
    )

    with pytest.raises(BadRequest, match="can't take images"):
        await model.adecide(request)
    assert llm.requests == []


def _urgent_request() -> DecisionRequest:
    return DecisionRequest(
        state={"inputs": {"message": "The API is down"}},
        questions={"urgent": BooleanQuestion(instructions="Is it urgent?")},
    )


@pytest.mark.asyncio
async def test_a_decision_call_counts_toward_the_task_tokens() -> None:
    from nooa.llm import LLMUsage
    from nooa.runtime.token_usage import get_task_tokens, start_task_tokens

    llm = fake_llm(
        '{"urgent": true}', model="chat-model", usage=LLMUsage(input_tokens=11, output_tokens=3)
    )
    start_task_tokens()
    await decisions_from_llm(llm).adecide(_urgent_request())
    assert get_task_tokens() == {"n_input_tokens": 11, "n_output_tokens": 3}


def test_a_blocking_decision_call_counts_toward_the_task_tokens() -> None:
    from nooa.llm import LLMUsage
    from nooa.runtime.token_usage import get_task_tokens, start_task_tokens

    llm = fake_llm(
        '{"urgent": true}', model="chat-model", usage=LLMUsage(input_tokens=7, output_tokens=2)
    )
    start_task_tokens()
    decisions_from_llm(llm).decide(_urgent_request())
    assert get_task_tokens() == {"n_input_tokens": 7, "n_output_tokens": 2}
