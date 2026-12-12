# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Wire parity: the decision adapters' wire code matches the nooa.decisions client's.

The adapters carry copies of the request bodies and response parsing of
``nooa.decisions`` (``_openai_wire`` and ``DecisionClient``), so that module
stays untouched. These tests pin the copies to the originals, for well-formed,
refused and malformed bodies, until the old module is removed. One deliberate
difference: the adapters read reply numbers strictly (``BadRequest`` for a
boolean, a string or a non-finite value), so a body the old code rejects with
a ``ValueError`` or ``TypeError`` may be a ``BadRequest`` here. A refusal is
compared by the refused question names: the adapters raise a plain
``Refused`` that names them in its message.
"""

# TODO(remove-unifiedllm): delete this module with nooa.decisions' clients when
# the runtime switches to nooa.llm decision models.

from __future__ import annotations

import copy
import re
from typing import Any

import pytest

from nooa.decisions import _openai_wire
from nooa.decisions.client import DecisionClient, DecisionRefusedError
from nooa.decisions.requests import BooleanQuestion, ChoiceQuestion, DecisionRequest, ScoreQuestion
from nooa.llm import BadRequest, Refused
from nooa.llm.adapters import openai_decisions, systemone_decisions
from nooa.media import Image
from tests.llm.contract.decision_suite import image_request

QUESTIONS = {
    "urgent": BooleanQuestion(
        "Is the ticket urgent?", criteria={"true": "needs action today", "false": {"k": 1}}
    ),
    "plain": BooleanQuestion({"ask": "structured instructions"}),
    "team": ChoiceQuestion(
        "Which team?", criteria={"billing": "money", "technical": None, "other": {"x": [1]}}
    ),
    "frustration": ScoreQuestion("How frustrated?", criteria=["calm", None, {"level": "angry"}]),
}


def requests() -> list[DecisionRequest]:
    remote = image_request(Image.from_url("https://host/photo.png"))
    return [
        DecisionRequest(state={"ticket": "refund please", "ä": [1, 2.5]}, questions=QUESTIONS),
        DecisionRequest(state="plain text state", questions=QUESTIONS),
        image_request(),
        DecisionRequest(
            state=remote.state,
            questions=remote.questions,
            attachments=tuple(
                type(a)(a.alias, a.input_names, a.image_url, a.media_type, "low")
                for a in remote.attachments
            ),
        ),
    ]


def _outcome(parse, data: Any, request: DecisionRequest, **kwargs: Any) -> Any:
    """The parsed response, or the kind of failure, comparable across both versions."""
    try:
        response = parse(copy.deepcopy(data), request, **kwargs)
    except DecisionRefusedError as exc:
        return ("refused", tuple(exc.questions))
    except Refused as exc:  # the adapters name the refused questions in the message
        return ("refused", tuple(re.findall(r"'([^']*)'", exc.message)))
    except BadRequest:
        return ("rejected",)
    except (TypeError, ValueError, KeyError) as exc:
        return ("invalid", type(exc).__name__, str(exc))
    return (
        "ok",
        response.answers,
        response.model,
        response.id,
        response.usage,
        dict(response.raw or {}),
    )


# ---- openai-decisions ----


@pytest.mark.parametrize("request_index", range(4))
def test_openai_payload_matches_the_old_wire_code(request_index):
    request = requests()[request_index]
    assert openai_decisions._payload("gpt-6-luna", request) == _openai_wire.openai_payload(
        "gpt-6-luna", request
    )


def _openai_answers() -> list[dict[str, Any]]:
    return [
        {"type": "predicate", "name": "urgent", "probability": 0.9},
        {"type": "predicate", "name": "plain", "probability": 0},
        {
            "type": "choice",
            "name": "team",
            "choice": "billing",
            "confidence": 0.5,
            "probabilities": [
                {"value": "billing", "probability": 0.75},
                {"value": "technical", "probability": 0.25},
                {"value": "other", "probability": 0.0},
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


def _openai_bodies() -> list[Any]:
    good = {"id": "dec_1", "model": "gpt-6-luna-1", "answers": _openai_answers(), "usage": {"n": 1}}
    refused = copy.deepcopy(good)
    refused["answers"][0] = {"type": "refusal", "name": "urgent"}
    refused["answers"][2] = {"type": "refusal", "name": "team"}
    infinite = copy.deepcopy(good)
    infinite["answers"][3]["score"] = float("inf")
    missing_field = copy.deepcopy(good)
    del missing_field["answers"][2]["confidence"]
    no_id = {key: value for key, value in good.items() if key != "id"}
    return [
        good,
        no_id,
        {**good, "usage": None},
        refused,
        infinite,
        missing_field,
    ]


@pytest.mark.parametrize("body_index", range(6))
@pytest.mark.parametrize("request_id", [None, "req_9"])
def test_openai_parse_matches_the_old_wire_code(body_index, request_id):
    request = DecisionRequest(state={}, questions=QUESTIONS)
    body = _openai_bodies()[body_index]
    new = _outcome(openai_decisions._parse_response, body, request, request_id=request_id)
    old = _outcome(_openai_wire.parse_openai_response, body, request, request_id=request_id)
    assert new == old


# ---- systemone-decisions ----


@pytest.mark.parametrize("name", list(QUESTIONS))
def test_systemone_question_payload_matches_the_old_client(name):
    question = QUESTIONS[name]
    assert systemone_decisions._question_payload(question) == DecisionClient._question_payload(
        question
    )


def _systemone_bodies() -> list[Any]:
    good = {
        "id": 7,
        "model": "typesafe/jev-1.13",
        "answers": {
            "urgent": {"noul": 0.9},
            "plain": {"noul": 0},
            "team": {
                "choice": "billing",
                "probabilities": {"billing": 0.75, "technical": 0.25, "other": 0},
                "confidence": 0.5,
            },
            "frustration": {
                "score": 1.25,
                "probabilities": {"0": 0.0, "1": 0.75, "2": 0.25},
                "legend": {"0": "calm", "1": None, "2": {"level": "angry"}},
                "confidence": 0.5,
            },
        },
        "usage": {"tokens": 3},
    }
    bad_number = copy.deepcopy(good)
    bad_number["answers"]["team"]["confidence"] = "high"
    extra_name = copy.deepcopy(good)
    extra_name["answers"]["unasked"] = {"noul": 0.5}
    missing_name = copy.deepcopy(good)
    del missing_name["answers"]["plain"]
    return [
        good,
        {key: value for key, value in good.items() if key != "id"},
        bad_number,
        extra_name,
        missing_name,
        {"answers": []},
    ]


@pytest.mark.parametrize("body_index", range(6))
def test_systemone_parse_matches_the_old_client(body_index):
    request = DecisionRequest(state={}, questions=QUESTIONS)
    body = _systemone_bodies()[body_index]
    new = _outcome(systemone_decisions._parse_response, body, request)
    old = _outcome(DecisionClient._parse_response, body, request)
    if new == ("rejected",):  # the strict number check: the old code rejects it too
        assert old[0] == "invalid"
    else:
        assert new == old
