# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The systemone-decisions adapter: wire format, images, auth and the decision contract suite."""

from __future__ import annotations

import asyncio
import json
from email.parser import BytesParser
from email.policy import default

import httpx
import pytest
from pydantic import ValidationError

from nooa.decisions.requests import BooleanAnswer, BooleanQuestion, ChoiceQuestion, DecisionRequest
from nooa.llm import (
    BadRequest,
    Capabilities,
    ConfigError,
    MediaRejected,
    MediaSupport,
)
from nooa.llm.adapters.systemone_decisions import (
    SystemOneDecisionsAdapter,
    SystemOneDecisionsSettings,
)
from nooa.media import Image
from tests.llm.contract.decision_suite import (
    PNG,
    DecisionAdapterContract,
    body_of,
    image_request,
    standard_request,
)

NOTHING = Capabilities()
ENDPOINT = "https://decision.example/v1/decisions"
JPEG = b"\xff\xd8\xfffixture"
IMAGES = Capabilities(media_input={"image/png": MediaSupport(), "image/jpeg": MediaSupport()})
MULTIPART = {"image_transport": "typesafe_multipart", "typesafe_danger_zone_images": True}


def settings(**values) -> SystemOneDecisionsSettings:
    return SystemOneDecisionsSettings(model="decision-model", endpoint=ENDPOINT, **values)


def adapter(handler, capabilities=NOTHING, **values) -> SystemOneDecisionsAdapter:
    transport = httpx.MockTransport(handler)
    return SystemOneDecisionsAdapter(
        settings(**values),
        capabilities,
        http_client=httpx.AsyncClient(transport=transport),
        sync_http_client=httpx.Client(transport=transport),
    )


def answers_body() -> dict:
    return {
        "id": "decision-1",
        "model": "decision-model",
        "usage": {"cost": 0},
        "answers": {
            "urgent": {"noul": 0.9},
            "team": {
                "choice": "billing",
                "probabilities": {"billing": 0.75, "technical": 0.25},
                "confidence": 0.5,
            },
            "frustration": {
                "score": 1.25,
                "probabilities": {"0": 0.0, "1": 0.75, "2": 0.25},
                "legend": {"0": "calm", "1": "frustrated", "2": "angry"},
                "confidence": 0.5,
            },
        },
    }


def ok(body=None):
    return lambda request: httpx.Response(200, json=body or {"answers": {"result": {"noul": 0.9}}})


def parts(request: httpx.Request):
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {request.headers['content-type']}\r\n\r\n".encode() + request.content
    )
    return list(message.iter_parts())


class TestSystemOneDecisionsContract(DecisionAdapterContract):
    def make_adapter(self, handler, capabilities):
        return adapter(handler, capabilities)

    def answer_body(self, request):
        return answers_body()

    def image_adapter(self, handler):
        return adapter(handler, IMAGES, **MULTIPART)

    def image_answer_body(self):
        return {"model": "m", "answers": {"result": {"noul": 0.9}}}

    def malformed_bodies(self):
        good = answers_body()
        missing = {**good, "answers": {"urgent": good["answers"]["urgent"]}}
        bad_choice = {
            **good,
            "answers": {
                **good["answers"],
                "team": {**good["answers"]["team"], "probabilities": []},
            },
        }
        # a number too large for a float (int to float conversion overflows)
        huge = {**good, "answers": {**good["answers"], "urgent": {"noul": 10**400}}}
        # answers that are not an object of named answers
        not_named = {**good, "answers": []}
        return [*super().malformed_bodies(), missing, bad_choice, huge, not_named]


def test_request_body_and_normalized_answers():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json=answers_body())

    response = asyncio.run(adapter(handler).asend(standard_request()))
    body = body_of(seen[0])
    assert str(seen[0].url) == ENDPOINT
    assert body["model"] == "decision-model"
    assert body["state"] == {"message": "Payouts have failed.", "history": ["first", "second"]}
    assert body["questions"] == {
        "urgent": {"type": "noul", "instructions": "Urgent?"},
        "team": {
            "type": "choice",
            "instructions": "Which team?",
            "criteria": {"billing": "payments", "technical": "bugs"},
        },
        "frustration": {
            "type": "score",
            "instructions": "How frustrated?",
            "criteria": ["calm", "frustrated", "angry"],
        },
    }
    assert "assets" not in body
    assert response.id == "decision-1"
    assert response.model == "decision-model"
    assert response.usage == {"cost": 0}
    assert response.raw["answers"]["urgent"]["noul"] == 0.9


def test_array_state_is_kept():
    seen = []
    handler = lambda request: seen.append(body_of(request)) or ok()(request)  # noqa: E731
    asyncio.run(
        adapter(handler).asend(
            DecisionRequest(state=["First", "Second"], questions={"result": BooleanQuestion("?")})
        )
    )
    assert seen[0]["state"] == ["First", "Second"]


def test_bearer_key_from_its_variable(monkeypatch):
    monkeypatch.setenv("DECISION_TEST_KEY", "secret-key")
    seen = []
    handler = lambda request: seen.append(request) or ok()(request)  # noqa: E731
    one = adapter(handler, api_key_env="DECISION_TEST_KEY")
    one.send(DecisionRequest(state="s", questions={"result": BooleanQuestion("?")}))
    assert seen[0].headers["authorization"] == "Bearer secret-key"
    assert "secret-key" not in repr(one.settings)


def test_no_key_variable_sends_a_placeholder_key():
    seen = []
    handler = lambda request: seen.append(request) or ok()(request)  # noqa: E731
    adapter(handler).send(DecisionRequest(state="s", questions={"result": BooleanQuestion("?")}))
    assert seen[0].headers["authorization"] == "Bearer no-key"


def test_unset_key_variable_fails_the_first_request(monkeypatch):
    monkeypatch.delenv("DECISION_TEST_KEY", raising=False)
    seen = []
    handler = lambda request: seen.append(request) or ok()(request)  # noqa: E731
    one = adapter(handler, api_key_env="DECISION_TEST_KEY")  # builds without the key
    request = DecisionRequest(state="s", questions={"result": BooleanQuestion("?")})
    with pytest.raises(ConfigError, match="DECISION_TEST_KEY"):
        one.send(request)
    assert seen == []
    monkeypatch.setenv("DECISION_TEST_KEY", "set-after-the-build")
    one.send(request)
    assert seen[0].headers["authorization"] == "Bearer set-after-the-build"


def test_timeout_is_sent_per_request():
    seen = []
    handler = lambda request: seen.append(request) or ok()(request)  # noqa: E731
    adapter(handler, timeout=7.5).send(
        DecisionRequest(state="s", questions={"result": BooleanQuestion("?")})
    )
    assert seen[0].extensions["timeout"]["read"] == 7.5


@pytest.mark.parametrize("mode", ["async", "sync"])
def test_typesafe_multipart_sends_the_image_bytes(mode):
    seen = []
    handler = lambda request: seen.append(request) or ok()(request)  # noqa: E731
    one = adapter(handler, IMAGES, **MULTIPART)
    image = Image.from_bytes(PNG, media_type="image/png")
    request = image_request(image)
    response = asyncio.run(one.asend(request)) if mode == "async" else one.send(request)
    assert response.answers["result"] == BooleanAnswer(0.9)
    sent = seen[0]
    assert sent.headers["TypeSafe-Danger-Zone-Images"] == "true"
    request_part, image_part = parts(sent)
    assert request_part.get_param("name", header="content-disposition") == "request"
    assert request_part.get_content_type() == "application/json"
    assert request_part.get_filename() is None
    payload = json.loads(request_part.get_payload(decode=True))
    assert payload["assets"] == {"<decision-image-0>": {"type": "image", "part": "asset-0"}}
    assert payload["state"]["inputs"] == {"photo": "<decision-image-0>"}
    assert "data:" not in json.dumps(payload)
    assert image_part.get_param("name", header="content-disposition") == "asset-0"
    assert image_part.get_filename() == "asset-0"
    assert image_part.get_content_type() == "image/png"
    assert image_part.get_payload(decode=True) == PNG


def test_multipart_keeps_its_content_type_over_a_client_default():
    seen = []
    transport = httpx.MockTransport(lambda request: seen.append(request) or ok()(request))
    one = SystemOneDecisionsAdapter(
        settings(**MULTIPART),
        IMAGES,
        http_client=httpx.AsyncClient(
            transport=transport, headers={"Content-Type": "application/json"}
        ),
    )
    request = image_request(Image.from_bytes(JPEG, media_type="image/jpeg"))
    asyncio.run(one.asend(request))
    assert seen[0].headers["content-type"].startswith("multipart/form-data; boundary=")
    assert [p.get_content_type() for p in parts(seen[0])] == ["application/json", "image/jpeg"]


@pytest.mark.parametrize(
    ("image", "match"),
    [
        (Image.from_url("https://host/image.png", media_type="image/png"), "not fetched"),
        (Image.from_bytes(b"GIF89a", media_type="image/gif"), "PNG or JPEG"),
        (Image.from_bytes(JPEG, media_type="image/png"), "signature"),
        (Image.from_bytes(PNG, media_type="image/png", detail="high"), "detail"),
    ],
)
def test_multipart_rejects_images_it_cant_send_without_a_call(image, match):
    seen = []
    one = adapter(lambda request: seen.append(request) or ok()(request), IMAGES, **MULTIPART)
    with pytest.raises(MediaRejected, match=match):
        one.send(image_request(image))
    assert seen == []


def test_json_transport_sends_no_images():
    seen = []
    one = adapter(lambda request: seen.append(request) or ok()(request))
    with pytest.raises(BadRequest, match="JSON transport"):
        one.send(image_request())
    assert seen == []


@pytest.mark.parametrize(
    ("values", "match"),
    [
        ({}, "image_transport json"),
        ({"image_transport": "typesafe_multipart"}, "typesafe_danger_zone_images"),
    ],
)
def test_images_in_capabilities_need_the_typesafe_settings(values, match):
    with pytest.raises(ConfigError, match=match):
        adapter(ok(), IMAGES, **values)


def test_image_urls_and_other_types_are_rejected_at_build():
    urls = Capabilities(media_input={"image/png": MediaSupport(url=True)})
    with pytest.raises(ConfigError, match="URLs"):
        adapter(ok(), urls, **MULTIPART)
    webp = Capabilities(media_input={"image/webp": MediaSupport()})
    with pytest.raises(ConfigError, match="image/webp"):
        adapter(ok(), webp, **MULTIPART)


@pytest.mark.parametrize(
    "values",
    [
        {"image_transport": "auto"},
        {"typesafe_danger_zone_images": True},
        {"image_transport": "typesafe_multipart", "typesafe_danger_zone_images": "true"},
        {"endpoint": ""},
        {"timeout": 0},
        {"api_style": "systemone"},
        {"client_type": "decision"},
    ],
)
def test_settings_schema_rejects(values):
    with pytest.raises(ValidationError):
        SystemOneDecisionsSettings(**{"model": "m", "endpoint": ENDPOINT, **values})


def test_choice_question_without_criteria_key_in_body():
    seen = []
    body = {
        "answers": {
            "team": {"choice": "a", "probabilities": {"a": 1.0}, "confidence": 1.0},
        }
    }
    handler = lambda request: seen.append(body_of(request)) or httpx.Response(200, json=body)  # noqa: E731
    response = adapter(handler).send(
        DecisionRequest(state="s", questions={"team": ChoiceQuestion("Which?", {"a": None})})
    )
    assert seen[0]["questions"]["team"]["criteria"] == {"a": None}
    assert response.answers["team"].selected == "a"
    assert response.model == "" and response.id is None


NOT_REAL_NUMBERS = [True, "0.9", float("nan"), float("inf"), None]


@pytest.mark.parametrize("value", NOT_REAL_NUMBERS)
@pytest.mark.parametrize(
    "path",
    [
        ("urgent", "noul"),
        ("team", "confidence"),
        ("team", "probabilities", "billing"),
        ("frustration", "score"),
        ("frustration", "confidence"),
        ("frustration", "probabilities", "1"),
    ],
)
def test_reply_numbers_must_be_real_numbers(path, value):
    data = answers_body()
    target = data["answers"]
    for key in path[:-1]:
        target = target[key]
    target[path[-1]] = value
    # nan and inf are not JSON: send the body as Python's json module writes them
    content = json.dumps(data).encode()
    handler = lambda request: httpx.Response(  # noqa: E731
        200, content=content, headers={"content-type": "application/json"}
    )
    with pytest.raises(BadRequest, match="must be a real number"):
        adapter(handler).send(standard_request())


@pytest.mark.parametrize("value", [1, 0, 0.25, 1.0])
def test_reply_numbers_may_be_ints_or_floats(value):
    data = answers_body()
    data["answers"]["urgent"]["noul"] = value
    data["answers"]["team"]["confidence"] = value
    data["answers"]["frustration"]["score"] = value
    response = adapter(ok(data)).send(standard_request())
    assert response.answers["urgent"].probability_true == float(value)
    assert response.answers["team"].confidence == float(value)
    assert response.answers["frustration"].score == float(value)


@pytest.mark.parametrize(
    ("change", "match"),
    [
        (lambda answers: answers.update(unasked={"noul": 0.5}), r"extra=\{'unasked'\}"),
        (lambda answers: answers.pop("team"), r"missing=\{'team'\}"),
    ],
)
def test_answer_names_must_be_the_question_names(change, match):
    data = answers_body()
    change(data["answers"])
    with pytest.raises(BadRequest, match="answer names differ from request") as info:
        adapter(ok(data)).send(standard_request())
    assert info.match(match)
