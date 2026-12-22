# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The openai-responses Connect plugin: settings, checks on recorded replies, the written entry."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from nooa.llm import load_llm
from nooa.llm.adapters.openai_responses import OpenAIResponsesSettings
from nooa.llm.capabilities import Capabilities
from nooa.llm.connect import ALIAS_MISSING, Endpoint, ModelFacts, merge_findings, write_entry
from nooa.llm.connect.plugins._common import UPSTREAM_COST as UPSTREAM
from nooa.llm.connect.plugins.openai_responses import OpenAIResponsesConnect
from nooa.llm.loader import read_llm_config
from nooa.llm.registry import load_connect_plugin
from tests.llm.adapters.openai_responses_test_helpers import (
    ENCRYPTED,
    error,
    function_call,
    message,
    reasoning,
    response,
)
from tests.llm.connect.plugin_http import run, served, statuses

PLUGIN = OpenAIResponsesConnect()
GPT5 = Endpoint(
    model="gpt-5",
    base_url="https://api.openai.com/v1",
    api_key_env="OPENAI_API_KEY",
    metadata=ModelFacts(
        context_window=400_000,
        max_output_tokens=128_000,
        reasoning_levels=("minimal", "low", "medium", "high"),
        media=("image", "pdf"),
    ),
)
CITY = json.dumps({"name": "Paris", "country": "France"})
IMAGES = ["image/png", "image/jpeg", "image/gif", "image/webp"]


def answer(*items: dict[str, Any], **kwargs: Any) -> httpx.Response:
    return httpx.Response(200, json=response(*items, **kwargs)["json"])


def refuse(text: str) -> httpx.Response:
    body = error(400, text)
    return httpx.Response(body["status"], json=body["json"])


def server(
    *,
    efforts: tuple[str, ...] = ("minimal", "low", "medium", "high"),
    roles: tuple[str, ...] = ("developer", "system"),
    encrypted: bool = True,
    takes_reasoning_back: bool = True,
) -> Any:
    """A Responses API server answering by what each body asks for."""

    def handle(body: dict[str, Any]) -> httpx.Response:
        items = body["input"] if isinstance(body["input"], list) else []
        if body.get("tools"):
            return answer(function_call(name="record_city"))
        if body.get("text", {}).get("format", {}).get("type") in ("json_schema", "json_object"):
            return answer(message(CITY))
        for item in items:
            if item.get("role") in ("system", "developer"):
                if item["role"] not in roles:
                    return refuse(f"role {item['role']} is not supported")
                return answer(message("The code word is MAPLE."))
        kinds = {
            part.get("type")
            for item in items
            for part in (item.get("content") if isinstance(item.get("content"), list) else [])
        }
        if "input_image" in kinds:
            return answer(message("Red."))
        if "input_file" in kinds:
            return answer(message("MAPLE"))
        if any(item.get("type") == "reasoning" for item in items):
            if not takes_reasoning_back:
                return refuse("reasoning items are not supported")
            assert body["store"] is False
            assert all(
                i.get("encrypted_content") == ENCRYPTED
                for i in items
                if i.get("type") == "reasoning"
            )
            return answer(message("392"))
        effort = body.get("reasoning", {}).get("effort")
        if effort is not None:
            if effort not in efforts:
                return refuse(f"effort {effort} is not supported")
            if effort == "minimal":
                return answer(message("391"))
            assert "reasoning.encrypted_content" in body.get("include", [])
            item = reasoning(encrypted=ENCRYPTED if encrypted else None)
            return answer(item, message("391"), output_tokens=67, reasoning_tokens=64)
        return answer(message("OK"))

    return handle


def checked(endpoint: Endpoint, handler: Any, answers: dict[str, Any] | None = None):
    settings = PLUGIN.settings(endpoint, answers or {})
    known = PLUGIN.known_capabilities(endpoint, settings)
    checks = PLUGIN.checks(endpoint, settings, known)
    with served("openai-responses", handler) as bodies:
        results = run(PLUGIN, settings, checks)
    entry = merge_findings(PLUGIN.adapter, settings, known, results)
    return results, entry, bodies


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


def test_the_table_names_the_plugin():
    assert isinstance(load_connect_plugin("openai-responses"), OpenAIResponsesConnect)


def test_settings_pass_the_schema():
    settings = PLUGIN.settings(GPT5, {"max_output_tokens": 8000})
    assert settings == {
        "model": "gpt-5",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "max_output_tokens": 8000,
    }
    OpenAIResponsesSettings(**settings)


def test_checks_cover_images_pdf_levels_and_encrypted_reasoning():
    names = [c.name for c in PLUGIN.checks(GPT5, PLUGIN.settings(GPT5, {}), {})]
    assert names == [
        "text",
        "tools",
        "structured_output:json_object",
        "structured_output:json_schema",
        "instruction_role:system",
        "instruction_role:developer",
        *[f"media:{t}" for t in IMAGES],
        "media:application/pdf",
        "reasoning:minimal",
        "reasoning:low",
        "reasoning:medium",
        "reasoning:high",
        "reasoning:encrypted",
    ]
    stored = PLUGIN.checks(GPT5, {**PLUGIN.settings(GPT5, {}), "store": True}, {})
    assert "reasoning:encrypted" not in [c.name for c in stored]
    plain = Endpoint(model="m", base_url="https://r.example/v1")
    names = [c.name for c in PLUGIN.checks(plain, PLUGIN.settings(plain, {}), {})]
    assert not any("audio" in n or "video" in n for n in names)
    assert names[-4:] == [
        "reasoning:low",
        "reasoning:medium",
        "reasoning:high",
        "reasoning:encrypted",
    ]


def test_gpt5_entry():
    results, entry, bodies = checked(GPT5, server())
    assert set(statuses(results).values()) == {"passed"}
    assert entry == {
        "adapter": "openai-responses",
        "model": "gpt-5",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "text_format": "json_schema",
        "capabilities": {
            "context_window": 400_000,
            "max_output_tokens": 128_000,
            "tools": True,
            "media_input": {
                **{mime: {"inline": True, "url": False} for mime in IMAGES},
                "application/pdf": {"inline": True, "url": False},
            },
            "reasoning_levels": ["minimal", "low", "medium", "high"],
        },
    }
    # the encrypted check is two calls; the second carries the first reply's reasoning
    second = bodies[-1]
    assert any(item.get("type") == "reasoning" for item in second["input"])


def test_no_encrypted_reasoning_fails_that_check_only():
    results, entry, bodies = checked(GPT5, server(encrypted=False))
    found = statuses(results)
    assert found["reasoning:encrypted"] == "failed"
    assert "no encrypted reasoning" in results[-1].detail
    assert found["reasoning:low"] == "passed"
    assert entry["capabilities"]["reasoning_levels"] == ["minimal", "low", "medium", "high"]
    assert not any(
        isinstance(b["input"], list) and any(i.get("type") == "reasoning" for i in b["input"])
        for b in bodies
    )


def test_refused_reasoning_items_read_as_a_store_hint():
    results, _, _ = checked(GPT5, server(takes_reasoning_back=False))
    last = results[-1]
    assert (last.name, last.status, last.error) == ("reasoning:encrypted", "failed", "BadRequest")
    assert "store: true" in last.detail
    assert last.tokens > 0


def test_system_role_only_is_written():
    results, entry, _ = checked(GPT5, server(roles=("system",), efforts=("low",)))
    assert statuses(results)["instruction_role:developer"] == "failed"
    assert entry["instruction_role"] == "system"
    assert entry["capabilities"]["reasoning_levels"] == ["low"]
    passed = {result.name for result in results if result.status == "passed"}
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    keys = [p.key for p in PLUGIN.preferences(settings, Capabilities(), passed)]
    assert "instruction_role" not in keys


def test_written_entry_and_every_preference_load(tmp_path):
    results, entry, _ = checked(GPT5, server())
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    passed = {result.name for result in results if result.status == "passed"}
    assert "instruction_role:system" in passed
    preferences = PLUGIN.preferences(settings, Capabilities(**entry["capabilities"]), passed)
    assert [p.key for p in preferences] == [
        "reasoning_level",
        "max_output_tokens",
        "reasoning.summary",
        "instruction_role",
        "store",
        "service_tier",
        "prompt_cache_retention",
        "cache_key_header",
    ]
    path = tmp_path / "llm.yaml"
    asyncio.run(write_entry(path, "gpt-5", entry, expected=ALIAS_MISSING, preferences=preferences))
    text = path.read_text()
    assert "    # store: false" in text
    assert "    # instruction_role: developer  # or system" in text
    assert read_llm_config(path)["gpt-5"] == entry
    llm = load_llm("gpt-5", config=[path], reasoning_level="high")
    assert llm.capabilities.reasoning_levels == ("minimal", "low", "medium", "high")


@pytest.mark.parametrize(
    ("usage", "field"),
    [
        ({"cost": 0.0012}, "cost"),
        ({"cost": 0, "cost_details": {"upstream_inference_cost": 0.0034}}, UPSTREAM),
        ({}, None),
    ],
)
def test_cost_field_from_the_detect_reply(usage, field):
    base = server()

    def handle(body: dict[str, Any]) -> httpx.Response:
        answered = base(body)
        data = answered.json()
        data["usage"].update(usage)
        return httpx.Response(answered.status_code, json=data)

    results, entry, _ = checked(GPT5, handle)
    assert statuses(results)["text"] == "passed"
    assert entry.get("cost_field") == field
    OpenAIResponsesSettings(
        **{k: v for k, v in entry.items() if k not in ("adapter", "capabilities")}
    )
