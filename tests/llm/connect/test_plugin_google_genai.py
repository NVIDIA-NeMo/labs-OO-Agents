# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The google-genai Connect plugin: settings, checks on recorded replies, the written entry."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx2
import pytest

pytest.importorskip("google.genai", reason="needs the gemini extra")

from nooa.llm import load_llm
from nooa.llm.adapters.google_genai import GoogleGenAISettings
from nooa.llm.capabilities import Capabilities
from nooa.llm.connect import ALIAS_MISSING, Endpoint, ModelFacts, merge_findings, write_entry
from nooa.llm.connect.plugins.google_genai import (
    PLACEMENT_CHECK,
    GoogleGenAIConnect,
    placement_check,
    split_version,
)
from nooa.llm.loader import read_llm_config
from nooa.llm.registry import adapter_spec, load_connect_plugin
from tests.llm.adapters.google_genai_test_helpers import error, function_call, reply, text, thought
from tests.llm.connect.plugin_http import run, served, statuses

PLUGIN = GoogleGenAIConnect()
CITY = json.dumps({"name": "Paris", "country": "France"})
GEMINI = Endpoint(
    model="gemini-4-neon",
    base_url="https://generativelanguage.googleapis.com",
    api_key_env="GEMINI_API_KEY",
)
HUB = Endpoint(
    model="publishers/google/models/gcp/google/gemini-4-neon",
    base_url="https://inference-api.nvidia.com/vertex_ai",
    api_key_env=None,
)
HUB_ANSWERS = {
    "vertexai": True,
    "project": "p",
    "location": "global",
    "api_version": "v1",
    "access_token_env": "HUB_TOKEN",
}
IMAGES = ["image/png", "image/jpeg", "image/gif", "image/webp"]
MEDIA = [*IMAGES, "application/pdf", "audio/wav", "audio/mpeg", "video/mp4"]
LEVELS = ["minimal", "low", "medium", "high"]


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-gemini-key")
    monkeypatch.setenv("HUB_TOKEN", "test-hub-token")


def answer(recording: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(recording["status"], json=recording["json"])


def server(
    *,
    caches_system: bool = True,
    levels: tuple[str, ...] = ("low", "medium", "high"),
    media: tuple[str, ...] = tuple(MEDIA),
) -> Any:
    """A generateContent server answering by what each body asks for.

    ``caches_system``: a repeated long ``systemInstruction`` reports cached
    input tokens; else it never does.
    """
    seen: set[str] = set()

    def handle(body: dict[str, Any]) -> httpx2.Response:
        flat = json.dumps(body)
        config = body.get("generationConfig", {})
        if body.get("tools"):
            return answer(reply(function_call(name="record_city", city="Paris")))
        if "responseJsonSchema" in config or "response_json_schema" in config:
            return answer(reply(text(CITY)))
        system = body.get("systemInstruction")
        if system is not None:
            prompt = json.dumps(system)
            cached = 15_000 if caches_system and prompt in seen else None
            seen.add(prompt)
            return answer(reply(text("7"), prompt_tokens=17_000, cached_tokens=cached))
        for content in body["contents"]:
            for part in content["parts"]:
                data = part.get("inlineData") or part.get("inline_data")
                if data is None:
                    continue
                mime = data.get("mimeType") or data.get("mime_type")
                if mime not in media:
                    return answer(error(400, "INVALID_ARGUMENT", "Unable to process input image."))
                if mime == "application/pdf":
                    return answer(reply(text("MAPLE")))
                if mime == "audio/wav":
                    return answer(reply(text("2")))
                return answer(reply(text("Red.")))
        thinking = config.get("thinkingConfig") or config.get("thinking_config") or {}
        level = thinking.get("thinkingLevel") or thinking.get("thinking_level")
        if level is not None:
            if level.lower() not in levels:
                return answer(
                    error(400, "INVALID_ARGUMENT", f"Thinking level is unsupported: {level}")
                )
            return answer(reply(thought("17 * 23 = 391"), text("391"), thoughts_tokens=40))
        if "17 multiplied" in flat:
            return answer(reply(text("391")))
        return answer(reply(text("OK")))

    return handle


def checked(endpoint: Endpoint, handler: Any, answers: dict[str, Any] | None = None):
    settings = PLUGIN.settings(endpoint, answers or {})
    known = PLUGIN.known_capabilities(endpoint, settings)
    checks = PLUGIN.checks(endpoint, settings, known)
    with served("google-genai", handler, http=httpx2) as bodies:
        results = run(PLUGIN, settings, checks)
    entry = merge_findings(PLUGIN.adapter, settings, known, results)
    return results, entry, bodies


def test_the_table_names_the_plugin():
    assert isinstance(load_connect_plugin("google-genai"), GoogleGenAIConnect)
    spec = adapter_spec("google-genai")
    assert spec.connect_search == "native"
    assert spec.connect_label


def test_questions_use_the_adapter_setting_names_and_defaults():
    questions = PLUGIN.questions(GEMINI)
    fields = GoogleGenAISettings.model_fields
    assert [q.key for q in questions] == [
        "vertexai",
        "project",
        "location",
        "api_version",
        "access_token_env",
    ]
    for question in questions:
        assert question.key in fields
        assert question.default == fields[question.key].get_default()


def test_gemini_api_settings_pass_the_schema():
    settings = PLUGIN.settings(GEMINI, {})
    assert settings == {
        "model": "gemini-4-neon",
        "base_url": "https://generativelanguage.googleapis.com",
        "api_key_env": "GEMINI_API_KEY",
    }
    GoogleGenAISettings(**settings)
    # vertexai: false is the default and is not written
    assert "vertexai" not in PLUGIN.settings(GEMINI, {"vertexai": False})


def test_vertex_settings_with_an_access_token_drop_the_key_variable():
    gateway = Endpoint(model=HUB.model, base_url=HUB.base_url, api_key_env="GEMINI_API_KEY")
    settings = PLUGIN.settings(gateway, HUB_ANSWERS)
    assert settings == {
        "model": "publishers/google/models/gcp/google/gemini-4-neon",
        "base_url": "https://inference-api.nvidia.com/vertex_ai",
        "api_key_env": None,
        **HUB_ANSWERS,
    }
    GoogleGenAISettings(**settings)


def test_an_address_with_a_version_is_split_into_base_url_and_api_version():
    assert split_version("https://generativelanguage.googleapis.com/v1beta") == (
        "https://generativelanguage.googleapis.com",
        "v1beta",
    )
    assert split_version("https://gw.example/vertex_ai/v1beta1/") == (
        "https://gw.example/vertex_ai",
        "v1beta1",
    )
    assert split_version("https://gw.example/vertex_ai") == ("https://gw.example/vertex_ai", None)
    versioned = Endpoint(model="m", base_url="https://gw.example/v1", api_key_env="GEMINI_API_KEY")
    assert PLUGIN.settings(versioned, {})["api_version"] == "v1"
    # an answered version wins; the address is still cut to its root
    settings = PLUGIN.settings(versioned, {"api_version": "v1beta"})
    assert (settings["base_url"], settings["api_version"]) == ("https://gw.example", "v1beta")


def test_check_names_and_order():
    names = [c.name for c in PLUGIN.checks(GEMINI, PLUGIN.settings(GEMINI, {}), {})]
    assert names == [
        "text",
        "tools",
        "structured_output:structured_outputs",
        *[f"media:{t}" for t in MEDIA],
        *[f"reasoning:{level}" for level in LEVELS],
        PLACEMENT_CHECK,
    ]
    facts = ModelFacts(media=("image",), reasoning_levels=("low", "high"))
    listed = Endpoint(model="m", api_key_env="GEMINI_API_KEY", metadata=facts)
    names = [c.name for c in PLUGIN.checks(listed, {}, {})]
    assert [n for n in names if n.startswith("media:")] == [f"media:{t}" for t in IMAGES]
    assert [n for n in names if n.startswith("reasoning:")] == ["reasoning:low", "reasoning:high"]


def test_the_placement_check_is_long_repeated_and_estimated_honestly():
    check = placement_check()
    assert check.settings == {"instructions_placement": "system_instruction"}
    assert check.needs == ("text",)
    [instructions, question] = check.request.turns
    # above Gemini's 4,096-token implicit-cache minimum by a margin (about 4 characters a token)
    assert len(instructions.text) > 4 * 4_096 * 2
    assert check.follow_up is not None and check.follow_up(None) == check.request
    # both calls counted: about 17,000 input tokens each (measured at the NVIDIA hub)
    assert check.token_estimate >= 2 * 17_000
    estimate = sum(c.token_estimate for c in PLUGIN.checks(GEMINI, {}, {}))
    assert estimate > check.token_estimate


def test_an_endpoint_that_caches_system_instruction_gets_that_placement():
    results, entry, bodies = checked(GEMINI, server())
    found = statuses(results)
    assert found.pop("reasoning:minimal") == "failed"
    assert set(found.values()) == {"passed"}
    assert entry == {
        "adapter": "google-genai",
        "model": "gemini-4-neon",
        "base_url": "https://generativelanguage.googleapis.com",
        "api_key_env": "GEMINI_API_KEY",
        "structured_outputs": True,
        "instructions_placement": "system_instruction",
        "capabilities": {
            "tools": True,
            "media_input": {mime: {"inline": True, "url": False} for mime in MEDIA},
            "reasoning_levels": ["low", "medium", "high"],
        },
    }
    placement = [b for b in bodies if "systemInstruction" in b]
    assert len(placement) == 2 and placement[0] == placement[1]
    # the long prompt went as systemInstruction, not as a user content
    assert all(len(b["contents"]) == 1 for b in placement)
    assert "Register entry 599" in json.dumps(placement[0]["systemInstruction"])
    assert "Register entry" not in json.dumps(placement[0]["contents"])
    [result] = [r for r in results if r.name == PLACEMENT_CHECK]
    assert "15000 of 17000" in result.detail
    assert result.tokens == 2 * (17_000 + 4)  # both calls, as reported


def test_an_endpoint_that_does_not_cache_system_instruction_keeps_user_message(tmp_path):
    results, entry, _ = checked(HUB, server(caches_system=False), HUB_ANSWERS)
    [result] = [r for r in results if r.name == PLACEMENT_CHECK]
    assert result.status == "failed"
    assert "user_message" in result.detail
    assert "instructions_placement" not in entry  # the default, user_message
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    preferences = PLUGIN.preferences(settings, Capabilities(**entry["capabilities"]))
    assert ("instructions_placement", "user_message") in [(p.key, p.default) for p in preferences]
    path = tmp_path / "llm.yaml"
    asyncio.run(write_entry(path, "gemini", entry, expected=ALIAS_MISSING, preferences=preferences))
    assert "# instructions_placement: user_message" in path.read_text()
    assert read_llm_config(path)["gemini"] == entry
    llm = load_llm("gemini", config=[path], reasoning_level="high")
    assert llm.reasoning_level == "high"


def test_preferences_leave_out_what_the_entry_sets():
    settings = {"model": "m", "instructions_placement": "system_instruction"}
    keys = [p.key for p in PLUGIN.preferences(settings, Capabilities())]
    assert "instructions_placement" not in keys
    assert "reasoning_level" not in keys  # no levels
    keys = [p.key for p in PLUGIN.preferences({}, Capabilities(reasoning_levels=("low",)))]
    assert keys[:3] == ["max_output_tokens", "reasoning_level", "instructions_placement"]
