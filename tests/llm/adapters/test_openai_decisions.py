# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The openai-decisions adapter: OpenAI's /v1/decisions shapes, refusals and the decision contract suite."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest
from pydantic import ValidationError

from nooa.decisions.requests import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceQuestion,
    DecisionRequest,
    ScoreAnswer,
    ScoreQuestion,
)
from nooa.llm import (
    BadRequest,
    Capabilities,
    ConfigError,
    MediaSupport,
    Refused,
)
from nooa.llm.adapters.openai_decisions import OpenAIDecisionsAdapter, OpenAIDecisionsSettings
from nooa.media import Image
from tests.llm.contract.decision_suite import (
    PNG,
    DecisionAdapterContract,
    body_of,
    image_request,
    standard_request,
)

NOTHING = Capabilities()
BASE_URL = "https://api.openai.com/v1"
ENDPOINT = f"{BASE_URL}/decisions"
IMAGES = Capabilities(
    media_input={
        "image/png": MediaSupport(url=True),
        "image/jpeg": MediaSupport(url=True),
        "image/webp": MediaSupport(url=True),
        "image/gif": MediaSupport(url=True),
    }
)


def adapter(handler, capabilities=NOTHING, **values) -> OpenAIDecisionsAdapter:
    transport = httpx.MockTransport(handler)
    return OpenAIDecisionsAdapter(
        OpenAIDecisionsSettings(model="gpt-6-luna", **values),
        capabilities,
        http_client=httpx.AsyncClient(transport=transport),
        sync_http_client=httpx.Client(transport=transport),
    )


def standard_answers() -> list[dict]:
    return [
        {"type": "predicate", "name": "urgent", "probability": 0.9},
        {
            "type": "choice",
            "name": "team",
            "choice": "billing",
            "confidence": 0.5,
            "probabilities": [
                {"value": "billing", "probability": 0.75},
                {"value": "technical", "probability": 0.25},
            ],
        },
        {
            "type": "score",
            "name": "frustration",
            "score": 1.25,
            "confidence": 0.5,
            "probabilities": [
                {"label": "0", "value": 0, "probability": 0.0},
                {"label": "1", "value": 1, "probability": 0.75},
                {"label": "2", "value": 2, "probability": 0.25},
            ],
        },
    ]


def body(answers: list[dict]) -> dict:
    return {
        "model": "gpt-6-luna-2026-10-01",
        "answers": answers,
        "usage": {"input_tokens": 120, "output_tokens": 0, "total_tokens": 120},
    }


def recorder(answers=None, seen=None, headers=None):
    def handle(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(request)
        return httpx.Response(200, json=body(answers or standard_answers()), headers=headers)

    return handle


class TestOpenAIDecisionsContract(DecisionAdapterContract):
    def make_adapter(self, handler, capabilities):
        return adapter(handler, capabilities)

    def answer_body(self, request):
        return body(standard_answers())

    def image_adapter(self, handler):
        return adapter(handler, IMAGES)

    def image_answer_body(self):
        return body([{"type": "predicate", "probability": 0.9}])

    def malformed_bodies(self):
        answers = standard_answers()
        return [
            *super().malformed_bodies(),
            body(answers[:2]),
            body([answers[1], answers[0], answers[2]]),
            # a number too large for a float (int to float conversion overflows)
            body([{**answers[0], "probability": 10**400}, answers[1], answers[2]]),
        ]


def triage_request() -> DecisionRequest:
    return DecisionRequest(
        state={"inputs": {"message": "Refund please"}, "shared_guidance": "Use only the message."},
        questions={
            "team": ChoiceQuestion(
                "Which team owns it?",
                {
                    "BILLING": {"what": "Payments and refunds", "not_for": ["outages"]},
                    "TECHNICAL": "Bugs and outages.",
                },
            ),
            "urgent": BooleanQuestion(
                "Is it urgent?", {"true": "Customers are blocked.", "false": "It can wait."}
            ),
            "severity": ScoreQuestion("How severe is it?", ["Cosmetic", "Degraded", "Outage"]),
        },
    )


def triage_answers() -> list[dict]:
    return [
        {
            "type": "choice",
            "name": "team",
            "choice": "BILLING",
            "confidence": 0.4,
            "probabilities": [
                {"value": "BILLING", "probability": 0.7},
                {"value": "TECHNICAL", "probability": 0.3},
            ],
        },
        {"type": "predicate", "name": "urgent", "probability": 0.9},
        {
            "type": "score",
            "name": "severity",
            "score": 1.2,
            "confidence": 0.5,
            "probabilities": [
                {"label": "0", "value": 0, "probability": 0.1},
                {"label": "1", "value": 1, "probability": 0.6},
                {"label": "2", "value": 2, "probability": 0.3},
            ],
        },
    ]


def test_request_uses_openai_shapes():
    seen = []
    one = adapter(recorder(triage_answers(), seen, {"x-request-id": "req_123"}))
    response = asyncio.run(one.asend(triage_request()))
    assert str(seen[0].url) == ENDPOINT
    sent = body_of(seen[0])
    assert sent["model"] == "gpt-6-luna"
    assert "state" not in sent
    assert json.loads(sent["input"]) == {
        "inputs": {"message": "Refund please"},
        "shared_guidance": "Use only the message.",
    }
    team, urgent, severity = sent["questions"]
    assert team == {
        "type": "choice",
        "name": "team",
        "instructions": "Which team owns it?",
        "choices": [
            {
                "value": "BILLING",
                "description": '{"what": "Payments and refunds", "not_for": ["outages"]}',
            },
            {"value": "TECHNICAL", "description": "Bugs and outages."},
        ],
    }
    assert urgent == {
        "type": "predicate",
        "name": "urgent",
        "instructions": "Is it urgent?\n\nTrue: Customers are blocked.\nFalse: It can wait.",
    }
    assert severity == {
        "type": "score",
        "name": "severity",
        "instructions": "How severe is it?",
        "levels": [
            {"label": "0", "description": "Cosmetic"},
            {"label": "1", "description": "Degraded"},
            {"label": "2", "description": "Outage"},
        ],
    }
    assert response.id == "req_123"  # the body has none
    assert response.model == "gpt-6-luna-2026-10-01"
    assert response.answers["urgent"] == BooleanAnswer(0.9)
    assert response.answers["severity"] == ScoreAnswer(
        score=1.2,
        probabilities={0: 0.1, 1: 0.6, 2: 0.3},
        legend={0: "Cosmetic", 1: "Degraded", 2: "Outage"},
        confidence=0.5,
    )
    assert response.usage["input_tokens"] == 120


def test_body_id_wins_over_the_request_id_header():
    def handle(request):
        return httpx.Response(
            200,
            json={**body(triage_answers()), "id": "dec_1"},
            headers={"x-request-id": "req_123"},
        )

    assert adapter(handle).send(triage_request()).id == "dec_1"


def test_base_url_trailing_slash():
    seen = []
    one = adapter(recorder(triage_answers(), seen), base_url="https://proxy.example/v1/")
    one.send(triage_request())
    assert str(seen[0].url) == "https://proxy.example/v1/decisions"


@pytest.mark.parametrize("mode", ["async", "sync"])
def test_refusal_raises_refused_naming_the_questions(mode):
    answers = triage_answers()
    answers[1] = {"type": "refusal", "name": "urgent"}
    answers[2] = {"type": "refusal", "name": "severity"}
    one = adapter(recorder(answers))
    with pytest.raises(Refused) as info:
        if mode == "async":
            asyncio.run(one.asend(triage_request()))
        else:
            one.send(triage_request())
    assert type(info.value) is Refused
    assert "'urgent'" in info.value.message
    assert "'severity'" in info.value.message
    assert "'team'" not in info.value.message


@pytest.mark.parametrize("mode", ["async", "sync"])
def test_image_request_is_one_user_message(mode):
    seen = []
    one = adapter(
        recorder([{"type": "predicate", "probability": 0.9}], seen),
        IMAGES,
    )
    image = Image.from_bytes(PNG, media_type="image/png", detail="high")
    request = image_request(image)
    if mode == "async":
        asyncio.run(one.asend(request))
    else:
        one.send(request)
    sent = body_of(seen[0])
    assert "assets" not in sent
    message = sent["input"][0]
    assert message["role"] == "user"
    blocks = message["content"]
    assert json.loads(blocks[0]["text"])["inputs"] == {"photo": "<decision-image-0>"}
    assert blocks[1] == {"type": "input_text", "text": "<decision-image-0>"}
    assert blocks[2] == {"type": "input_image", "image_url": image.data_url, "detail": "high"}
    assert len(blocks) == 3
    assert "TypeSafe-Danger-Zone-Images" not in seen[0].headers


def test_remote_image_url_is_forwarded_not_fetched():
    seen = []
    url = "https://public.example/photo.png"
    one = adapter(recorder([{"type": "predicate", "probability": 0.9}], seen), IMAGES)
    one.send(image_request(Image.from_url(url, media_type="image/png")))
    assert len(seen) == 1
    assert body_of(seen[0])["input"][0]["content"][-1] == {"type": "input_image", "image_url": url}


def test_text_only_request_keeps_the_json_contract():
    seen = []
    one = adapter(recorder([{"type": "predicate", "probability": 0.9}], seen), IMAGES)
    one.send(DecisionRequest({"text": "old"}, {"result": BooleanQuestion("?")}))
    assert seen[0].headers["content-type"] == "application/json"
    assert body_of(seen[0])["input"] == '{"text": "old"}'


def test_bearer_key_from_its_variable(monkeypatch):
    monkeypatch.setenv("OPENAI_DECISIONS_TEST_KEY", "sk-test")
    seen = []
    one = adapter(recorder(triage_answers(), seen), api_key_env="OPENAI_DECISIONS_TEST_KEY")
    one.send(triage_request())
    assert seen[0].headers["authorization"] == "Bearer sk-test"


def test_unset_key_variable_fails_the_first_request(monkeypatch):
    monkeypatch.delenv("OPENAI_DECISIONS_TEST_KEY", raising=False)
    seen = []
    one = adapter(recorder(triage_answers(), seen), api_key_env="OPENAI_DECISIONS_TEST_KEY")
    with pytest.raises(ConfigError, match="OPENAI_DECISIONS_TEST_KEY"):
        one.send(triage_request())
    assert seen == []
    monkeypatch.setenv("OPENAI_DECISIONS_TEST_KEY", "sk-later")
    one.send(triage_request())
    assert seen[0].headers["authorization"] == "Bearer sk-later"


def test_image_capabilities_take_the_four_types_and_urls():
    assert adapter(recorder(), IMAGES).capabilities == IMAGES
    bmp = Capabilities(media_input={"image/bmp": MediaSupport()})
    with pytest.raises(ConfigError, match="image/bmp"):
        adapter(recorder(), bmp)
    # Listed types compare like the history rule: any case, image/jpg as image/jpeg.
    jpg = Capabilities(media_input={"IMAGE/JPG": MediaSupport()})
    assert adapter(recorder(), jpg).capabilities == jpg


@pytest.mark.parametrize(
    "values",
    [{"endpoint": ENDPOINT}, {"api_style": "openai"}, {"timeout": -1}, {"base_url": ""}],
)
def test_settings_schema_rejects(values):
    with pytest.raises(ValidationError):
        OpenAIDecisionsSettings(**{"model": "m", **values})


NOT_REAL_NUMBERS = [True, "0.9", float("nan"), float("inf"), None]


@pytest.mark.parametrize("value", NOT_REAL_NUMBERS)
@pytest.mark.parametrize(
    ("index", "path"),
    [
        (0, ("probability",)),
        (1, ("confidence",)),
        (1, ("probabilities", 0, "probability")),
        (2, ("score",)),
        (2, ("confidence",)),
        (2, ("probabilities", 1, "probability")),
    ],
)
def test_reply_numbers_must_be_real_numbers(index, path, value):
    answers = standard_answers()
    target = answers[index]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    # nan and inf are not JSON: send the body as Python's json module writes them
    content = json.dumps(body(answers)).encode()
    handler = lambda request: httpx.Response(  # noqa: E731
        200, content=content, headers={"content-type": "application/json"}
    )
    with pytest.raises(BadRequest, match="invalid"):
        adapter(handler).send(standard_request())


@pytest.mark.parametrize("value", [1, 0, 0.25, 1.0])
def test_reply_numbers_may_be_ints_or_floats(value):
    answers = standard_answers()
    answers[0]["probability"] = value
    answers[1]["confidence"] = value
    answers[2]["score"] = value
    response = adapter(recorder(answers)).send(standard_request())
    assert response.answers["urgent"].probability_true == float(value)
    assert response.answers["team"].confidence == float(value)
    assert response.answers["frustration"].score == float(value)


def test_the_adapter_needs_no_openai_sdk() -> None:
    """It calls the API with httpx: the ``nooa[openai]`` extra is not needed."""
    import subprocess
    import sys

    code = (
        "import sys; sys.modules['openai'] = None\n"
        "from nooa.llm.registry import load_adapter_classes\n"
        "load_adapter_classes('openai-decisions')\n"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
