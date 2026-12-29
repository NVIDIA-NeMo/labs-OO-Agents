# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The decision Connect plugins: settings, decision checks on recorded replies, written entries."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
import pytest

from nooa.llm import load_decision_model
from nooa.llm.adapters.openai_decisions import OpenAIDecisionsSettings
from nooa.llm.adapters.systemone_decisions import SystemOneDecisionsSettings
from nooa.llm.capabilities import Capabilities
from nooa.llm.connect import ALIAS_MISSING, Endpoint, ModelFacts, merge_findings, write_entry
from nooa.llm.connect.plugins.openai_decisions import OpenAIDecisionsConnect
from nooa.llm.connect.plugins.systemone_decisions import SystemOneDecisionsConnect
from nooa.llm.loader import read_llm_config
from nooa.llm.registry import load_connect_plugin
from tests.llm.connect.plugin_http import run, served, statuses

SYSTEMONE = SystemOneDecisionsConnect()
OPENAI = OpenAIDecisionsConnect()
JEV = Endpoint(
    model="typesafe/jev-1.13",
    base_url="https://decide.example/v1/decisions",
    api_key_env="DECIDE_KEY",
)
LUNA = Endpoint(
    model="gpt-6-luna", base_url="https://api.openai.com/v1", api_key_env="OPENAI_API_KEY"
)
IMAGES = ["image/png", "image/jpeg", "image/gif", "image/webp"]


def systemone_server(*, score: bool = True) -> Any:
    """A System One server: answers each question by its type; multipart (images) says red."""

    def handle(body: dict[str, Any]) -> httpx.Response:
        if "content_type" in body:
            assert body["content_type"].startswith("multipart/")
            return httpx.Response(200, json={"answers": {"red": {"noul": 0.95}}})
        answers: dict[str, Any] = {}
        for name, question in body["questions"].items():
            kind = question["type"]
            if kind == "noul":
                answers[name] = {"noul": 0.9}
            elif kind == "choice":
                answers[name] = {
                    "choice": "billing",
                    "probabilities": {"billing": 0.8, "technical": 0.2},
                    "confidence": 0.6,
                }
            elif not score:
                return httpx.Response(400, json={"error": "score questions are not supported"})
            else:
                answers[name] = {
                    "score": 1.6,
                    "probabilities": {"0": 0.1, "1": 0.2, "2": 0.7},
                    "legend": {"0": "not urgent", "1": "urgent", "2": "very urgent"},
                    "confidence": 0.5,
                }
        return httpx.Response(200, json={"id": "d-1", "answers": answers})

    return handle


def openai_server(*, images: tuple[str, ...] = tuple(IMAGES)) -> Any:
    """An OpenAI Decisions server; images of other types are refused."""

    def handle(body: dict[str, Any]) -> httpx.Response:
        if isinstance(body["input"], list):
            content = body["input"][0]["content"]
            sent = [part["image_url"] for part in content if part.get("type") == "input_image"]
            if not all(any(url.startswith(f"data:{t};") for t in images) for url in sent):
                return httpx.Response(
                    400, json={"error": {"message": "unsupported image type", "type": "invalid"}}
                )
        answers = []
        for question in body["questions"]:
            name = question["name"]
            if question["type"] == "predicate":
                answers.append({"type": "predicate", "name": name, "probability": 0.92})
            elif question["type"] == "choice":
                answers.append(
                    {
                        "type": "choice",
                        "name": name,
                        "choice": "billing",
                        "confidence": 0.7,
                        "probabilities": [
                            {"value": "billing", "probability": 0.85},
                            {"value": "technical", "probability": 0.15},
                        ],
                    }
                )
            else:
                answers.append(
                    {
                        "type": "score",
                        "name": name,
                        "score": 1.5,
                        "confidence": 0.5,
                        "probabilities": [
                            {"label": "not urgent", "value": 0, "probability": 0.1},
                            {"label": "urgent", "value": 1, "probability": 0.3},
                            {"label": "very urgent", "value": 2, "probability": 0.6},
                        ],
                    }
                )
        usage = {"input_tokens": 90, "output_tokens": 0, "total_tokens": 90}
        return httpx.Response(
            200, json={"model": "gpt-6-luna-1", "answers": answers, "usage": usage}
        )

    return handle


def checked(plugin: Any, endpoint: Endpoint, handler: Any, answers: dict[str, Any] | None = None):
    settings = plugin.settings(endpoint, answers or {})
    known = plugin.known_capabilities(endpoint, settings)
    checks = plugin.checks(endpoint, settings, known)
    with served(plugin.adapter, handler) as bodies:
        results = run(plugin, settings, checks)
    entry = merge_findings(plugin.adapter, settings, known, results)
    return results, entry, bodies


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("DECIDE_KEY", "dk-test")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


def test_the_table_names_the_plugins():
    assert isinstance(load_connect_plugin("systemone-decisions"), SystemOneDecisionsConnect)
    assert isinstance(load_connect_plugin("openai-decisions"), OpenAIDecisionsConnect)


def test_settings_pass_the_schema():
    assert SYSTEMONE.settings(JEV, {"image_transport": "json"}) == {
        "model": "typesafe/jev-1.13",
        "endpoint": "https://decide.example/v1/decisions",
        "api_key_env": "DECIDE_KEY",
    }
    images = SYSTEMONE.settings(
        JEV, {"image_transport": "typesafe_multipart", "typesafe_danger_zone_images": True}
    )
    assert images["image_transport"] == "typesafe_multipart"
    SystemOneDecisionsSettings(**images)
    assert [q.key for q in SYSTEMONE.questions(JEV)] == [
        "image_transport",
        "typesafe_danger_zone_images",
    ]
    assert OPENAI.settings(LUNA, {}) == {
        "model": "gpt-6-luna",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
    }
    OpenAIDecisionsSettings(**OPENAI.settings(LUNA, {}))
    # a timeout kept from a saved entry stays, for both adapters
    assert SYSTEMONE.settings(JEV, {"timeout": 90.0})["timeout"] == 90.0
    assert OPENAI.settings(LUNA, {"timeout": 90.0})["timeout"] == 90.0
    SystemOneDecisionsSettings(**SYSTEMONE.settings(JEV, {"timeout": 90.0}))
    # decision entries take none of the chat metadata
    told = Endpoint(model="m", metadata=ModelFacts(context_window=1000, max_output_tokens=10))
    assert SYSTEMONE.known_capabilities(told, {}) == OPENAI.known_capabilities(told, {}) == {}


def test_check_lists():
    plain = [c.name for c in SYSTEMONE.checks(JEV, SYSTEMONE.settings(JEV, {}), {})]
    assert plain == ["decision:yes_no", "decision:choice", "decision:score"]
    assert SYSTEMONE.detect(JEV).name == "decision:yes_no"
    multipart = {"image_transport": "typesafe_multipart", "typesafe_danger_zone_images": True}
    names = [c.name for c in SYSTEMONE.checks(JEV, SYSTEMONE.settings(JEV, multipart), {})]
    assert names[3:] == ["media:image/png", "media:image/jpeg"]
    names = [c.name for c in OPENAI.checks(LUNA, OPENAI.settings(LUNA, {}), {})]
    assert names[3:] == [f"media:{t}" for t in IMAGES]
    text_only = Endpoint(model="m", metadata=ModelFacts(media=()))
    assert len(OPENAI.checks(text_only, {}, {})) == 3


def test_systemone_entry():
    results, entry, bodies = checked(SYSTEMONE, JEV, systemone_server())
    assert set(statuses(results).values()) == {"passed"}
    assert entry == {
        "adapter": "systemone-decisions",
        "model": "typesafe/jev-1.13",
        "endpoint": "https://decide.example/v1/decisions",
        "api_key_env": "DECIDE_KEY",
        "capabilities": {},
    }
    assert {body["model"] for body in bodies} == {"typesafe/jev-1.13"}


def test_systemone_images_through_multipart():
    multipart = {"image_transport": "typesafe_multipart", "typesafe_danger_zone_images": True}
    results, entry, bodies = checked(SYSTEMONE, JEV, systemone_server(), multipart)
    assert statuses(results)["media:image/jpeg"] == "passed"
    assert entry["capabilities"] == {
        "media_input": {
            "image/png": {"inline": True, "url": False},
            "image/jpeg": {"inline": True, "url": False},
        }
    }
    assert entry["typesafe_danger_zone_images"] is True
    assert sum("content_type" in body for body in bodies) == 2


def test_a_question_kind_the_endpoint_refuses_fails_that_check_only():
    results, entry, _ = checked(SYSTEMONE, JEV, systemone_server(score=False))
    assert statuses(results) == {
        "decision:yes_no": "passed",
        "decision:choice": "passed",
        "decision:score": "failed",
    }
    assert results[-1].error == "BadRequest"
    assert entry["capabilities"] == {}


def test_openai_entry_with_some_image_types():
    results, entry, _ = checked(OPENAI, LUNA, openai_server(images=("image/png", "image/jpeg")))
    found = statuses(results)
    assert (found["media:image/gif"], found["media:image/webp"]) == ("failed", "failed")
    assert results[0].model_name == "gpt-6-luna-1"
    assert results[0].tokens == 90
    assert entry["capabilities"] == {
        "media_input": {
            "image/png": {"inline": True, "url": False},
            "image/jpeg": {"inline": True, "url": False},
        }
    }


def test_nothing_answers_yes_is_unclear():
    def doubtful(body: dict[str, Any]) -> httpx.Response:
        name = body["questions"][0]["name"]
        answer = {"type": "predicate", "name": name, "probability": 0.1}
        return httpx.Response(200, json={"model": "m", "answers": [answer]})

    results, _, _ = checked(OPENAI, LUNA, doubtful)
    assert results[0].status == "unclear"
    assert {r.status for r in results[1:]} == {"skipped"}


@pytest.mark.parametrize(
    ("plugin", "endpoint", "handler"),
    [(SYSTEMONE, JEV, systemone_server()), (OPENAI, LUNA, openai_server())],
    ids=["systemone", "openai"],
)
def test_written_entry_and_every_preference_load(tmp_path, plugin, endpoint, handler):
    _, entry, _ = checked(plugin, endpoint, handler)
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    preferences = plugin.preferences(settings, Capabilities(**entry["capabilities"]))
    assert [(p.key, p.default) for p in preferences] == [("timeout", 60.0)]
    path = tmp_path / "models.yaml"
    asyncio.run(write_entry(path, "decide", entry, expected=ALIAS_MISSING, preferences=preferences))
    assert "    # timeout: 60.0" in path.read_text()
    assert read_llm_config(path)["decide"] == entry
    model = load_decision_model("decide", config=[path])
    assert model.model == endpoint.model
