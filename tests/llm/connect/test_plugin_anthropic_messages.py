# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The anthropic-messages Connect plugin: settings, checks on recorded replies, the written entry."""

from __future__ import annotations

import asyncio
import dataclasses
import json
from typing import Any

import httpx2
import pytest

from nooa.llm import load_llm, registry
from nooa.llm.adapters.anthropic_messages import AnthropicMessagesSettings
from nooa.llm.capabilities import Capabilities
from nooa.llm.connect import (
    ALIAS_MISSING,
    Endpoint,
    ModelFacts,
    find_adapters,
    merge_findings,
    write_entry,
)
from nooa.llm.connect.plugins.anthropic_messages import (
    AnthropicMessagesConnect,
    api_root,
    budget_levels,
)
from nooa.llm.loader import close_llm_connections, read_llm_config
from nooa.llm.registry import load_connect_plugin
from tests.llm.adapters.anthropic_messages_test_helpers import (
    error,
    message,
    text,
    thinking,
    tool_use,
)
from tests.llm.connect.plugin_http import run, served, statuses

PLUGIN = AnthropicMessagesConnect()
IMAGES = ["image/png", "image/jpeg", "image/gif", "image/webp"]
CITY = json.dumps({"name": "Paris", "country": "France"})


def facts(**reasoning: Any) -> ModelFacts:
    """A Models API record's facts; ``reasoning`` holds its thinking and effort flags."""
    levels = ()
    if reasoning.get("effort", {}).get("supported"):
        levels = tuple(k for k, v in reasoning["effort"].items() if k != "supported" and v)
    return ModelFacts(
        context_window=200_000,
        max_output_tokens=64_000,
        media=("image", "pdf"),
        reasoning_levels=levels,
        reasoning=reasoning,
    )


OPUS = Endpoint(
    model="claude-opus-4-5",
    base_url="https://api.anthropic.com",
    api_key_env="ANTHROPIC_API_KEY",
    metadata=facts(
        thinking={"supported": True, "types": {"adaptive": {"supported": True}}},
        effort={
            "supported": True,
            "low": {"supported": True},
            "medium": {"supported": True},
            "high": {"supported": True},
            "max": {"supported": True},
        },
    ),
)
SONNET = Endpoint(
    model="claude-sonnet-4",
    base_url="https://api.anthropic.com",
    api_key_env="ANTHROPIC_API_KEY",
    metadata=facts(
        thinking={
            "supported": True,
            "types": {"enabled": {"supported": True}, "adaptive": {"supported": False}},
        },
        effort={"supported": False},
    ),
)
GATEWAY = Endpoint(model="claude-x", base_url="https://gateway.example", api_key_env=None)


def answer(*blocks: dict[str, Any], **kwargs: Any) -> httpx2.Response:
    return httpx2.Response(200, json=message(*blocks, **kwargs)["json"])


def refuse(text_: str) -> httpx2.Response:
    body = error(400, "invalid_request_error", text_)
    return httpx2.Response(body["status"], json=body["json"])


def server(
    *,
    efforts: tuple[str, ...] = ("low", "medium", "high", "max"),
    budgets: bool = True,
    adaptive: bool = True,
    effort_alone: bool = True,
    images: tuple[str, ...] = tuple(IMAGES),
    structured: bool = True,
) -> Any:
    """A Messages API server answering by what each body asks for.

    ``effort_alone``: an effort without thinking is answered (without
    thinking); else it is refused and needs adaptive thinking.
    """

    def handle(body: dict[str, Any]) -> httpx2.Response:
        if body.get("tools"):
            return answer(tool_use(name="record_city", city="Paris"))
        output = body.get("output_config", {})
        if "format" in output:
            if not structured:
                return refuse("output_config.format: Extra inputs are not permitted")
            return answer(text(CITY))
        blocks = [
            block
            for item in body["messages"]
            for block in (item["content"] if isinstance(item["content"], list) else [])
        ]
        for block in blocks:
            if block["type"] == "image":
                if block["source"]["media_type"] not in images:
                    return refuse("Could not process image")
                return answer(text("Red."))
            if block["type"] == "document":
                return answer(text("MAPLE"))
        mode = body.get("thinking", {}).get("type")
        if mode == "adaptive" and not adaptive:
            return refuse("thinking.type: adaptive is not supported for this model")
        if "effort" in output:
            if output["effort"] not in efforts:
                return refuse(f"effort {output['effort']} is not supported")
            if mode != "adaptive":
                if not effort_alone:
                    return refuse("effort needs thinking.type: adaptive for this model")
                return answer(text("391"))
            return answer(
                thinking("17 * 23 = 391"), text("391"), output_tokens=44, thinking_tokens=40
            )
        if mode == "enabled":
            if not budgets:
                return refuse("thinking is not supported for this model")
            assert body["thinking"]["budget_tokens"] < body["max_tokens"]
            return answer(
                thinking("17 * 23 = 391"), text("391"), output_tokens=84, thinking_tokens=80
            )
        return answer(text("OK"))

    return handle


def checked(endpoint: Endpoint, handler: Any, answers: dict[str, Any] | None = None):
    settings = PLUGIN.settings(endpoint, answers or {})
    known = PLUGIN.known_capabilities(endpoint, settings)
    checks = PLUGIN.checks(endpoint, settings, known)
    with served("anthropic-messages", handler, http=httpx2) as bodies:
        results = run(PLUGIN, settings, checks)
    entry = merge_findings(PLUGIN.adapter, settings, known, results)
    return results, entry, bodies


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")


def test_the_table_names_the_plugin():
    assert isinstance(load_connect_plugin("anthropic-messages"), AnthropicMessagesConnect)


def test_settings_pass_the_schema():
    settings = PLUGIN.settings(OPUS, {"max_output_tokens": 16_000})
    assert settings == {
        "model": "claude-opus-4-5",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "max_output_tokens": 16_000,
    }
    AnthropicMessagesSettings(**settings)
    # the API requires a ceiling: without an answer, the default
    assert PLUGIN.settings(GATEWAY, {})["max_output_tokens"] == 8192
    AnthropicMessagesSettings(**PLUGIN.settings(GATEWAY, {}))
    assert [q.key for q in PLUGIN.questions(OPUS)] == ["max_output_tokens"]


def test_checks_have_no_json_object_role_audio_or_video():
    names = [c.name for c in PLUGIN.checks(GATEWAY, PLUGIN.settings(GATEWAY, {}), {})]
    assert names == [
        "text",
        "reasoning:low",
        "reasoning:low:adaptive",
        "reasoning:medium",
        "reasoning:medium:adaptive",
        "reasoning:high",
        "reasoning:high:adaptive",
        "tools",
        "structured_output:structured_outputs",
        *[f"media:{t}" for t in IMAGES],
        "media:application/pdf",
        "reasoning:low:budget",
        "reasoning:medium:budget",
        "reasoning:high:budget",
    ]


def test_levels_follow_the_record():
    opus = [c.name for c in PLUGIN.checks(OPUS, PLUGIN.settings(OPUS, {}), {})]
    assert [n for n in opus if n.startswith("reasoning") and n.count(":") == 1] == [
        "reasoning:low",
        "reasoning:medium",
        "reasoning:high",
        "reasoning:max",
    ]
    assert [n for n in opus if n.endswith(":budget")] == [
        "reasoning:low:budget",
        "reasoning:medium:budget",
        "reasoning:high:budget",
    ]
    adaptive_only = Endpoint(
        model="claude-next",
        metadata=facts(
            thinking={
                "supported": True,
                "types": {"adaptive": {"supported": True}, "enabled": {"supported": False}},
            }
        ),
    )
    names = [c.name for c in PLUGIN.checks(adaptive_only, {}, {})]
    assert "reasoning:low" in names and not [n for n in names if n.endswith(":budget")]
    no_thinking = Endpoint(model="claude-haiku", metadata=facts(thinking={"supported": False}))
    names = [c.name for c in PLUGIN.checks(no_thinking, {}, {})]
    assert not [n for n in names if n.startswith("reasoning")]


def test_budget_levels_stay_below_the_ceiling():
    assert budget_levels(8192) == {
        "low": {"thinking": {"type": "enabled", "budget_tokens": 1024}},
        "medium": {"thinking": {"type": "enabled", "budget_tokens": 2048}},
        "high": {"thinking": {"type": "enabled", "budget_tokens": 4096}},
    }
    assert list(budget_levels(4096)) == ["low", "high"]
    assert budget_levels(1024) == {}


OPUS_CAPABILITIES = {
    "context_window": 200_000,
    "max_output_tokens": 64_000,
    "tools": True,
    "media_input": {
        **{mime: {"inline": True, "url": False} for mime in IMAGES},
        "application/pdf": {"inline": True, "url": False},
    },
    "reasoning_levels": ["low", "medium", "high"],
}


def efforts_sent(bodies: list[dict[str, Any]]) -> list[tuple[str, str | None]]:
    return [
        (b["output_config"]["effort"], b.get("thinking", {}).get("type"))
        for b in bodies
        if "effort" in b.get("output_config", {})
    ]


def test_opus_entry_with_effort_alone():
    results, entry, bodies = checked(OPUS, server(efforts=("low", "medium", "high")))
    found = statuses(results)
    assert found["reasoning:max"] == found["reasoning:max:adaptive"] == "failed"
    assert {found[f"reasoning:{level}:adaptive"] for level in ("low", "medium", "high")} == {
        "skipped"
    }
    assert {s for n, s in found.items() if "reasoning" not in n} == {"passed"}
    assert entry == {
        "adapter": "anthropic-messages",
        "model": "claude-opus-4-5",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "max_output_tokens": 8192,
        "structured_outputs": True,
        "capabilities": OPUS_CAPABILITIES,
    }
    # each effort alone first; adaptive thinking only for the level refused that way
    assert efforts_sent(bodies) == [
        ("low", None),
        ("medium", None),
        ("high", None),
        ("max", None),
        ("max", "adaptive"),
    ]
    assert not [b for b in bodies if "thinking" in b and "effort" not in b.get("output_config", {})]


def test_opus_entry_with_adaptive_thinking_when_effort_alone_fails():
    results, entry, bodies = checked(
        OPUS, server(efforts=("low", "medium", "high"), effort_alone=False)
    )
    found = statuses(results)
    assert {found[f"reasoning:{level}"] for level in ("low", "medium", "high", "max")} == {"failed"}
    assert [found[f"reasoning:{level}:adaptive"] for level in ("low", "medium", "high")] == [
        "passed"
    ] * 3
    assert entry == {
        "adapter": "anthropic-messages",
        "model": "claude-opus-4-5",
        "base_url": "https://api.anthropic.com",
        "api_key_env": "ANTHROPIC_API_KEY",
        "max_output_tokens": 8192,
        "structured_outputs": True,
        "reasoning_settings": {
            level: {"thinking": {"type": "adaptive"}} for level in ("low", "medium", "high")
        },
        "capabilities": OPUS_CAPABILITIES,
    }
    # the feature checks run without thinking, as the entry sends them
    features = [b for b in bodies if "effort" not in b.get("output_config", {})][1:]
    assert features and not any("thinking" in b for b in features)


def test_adaptive_thinking_is_written_only_for_the_level_that_needed_it():
    def handler(body):
        # low is answered only with adaptive thinking; high also without it
        if body.get("output_config", {}).get("effort") == "low" and "thinking" not in body:
            return refuse("effort low needs thinking.type: adaptive for this model")
        return server(efforts=("low", "high"))(body)

    results, entry, _ = checked(OPUS, handler)
    found = statuses(results)
    assert (found["reasoning:low"], found["reasoning:low:adaptive"]) == ("failed", "passed")
    assert found["reasoning:high"] == "passed"
    assert "thinking" not in entry
    assert entry["reasoning_settings"] == {"low": {"thinking": {"type": "adaptive"}}}
    assert set(entry["capabilities"]["reasoning_levels"]) == {"low", "high"}


def test_structured_outputs_are_written_only_when_the_endpoint_takes_them():
    results, entry, _ = checked(OPUS, server(structured=False))
    assert statuses(results)["structured_output:structured_outputs"] == "failed"
    assert "structured_outputs" not in entry  # output types are asked for in an instruction


def test_sonnet_entry_with_budget_levels():
    results, entry, bodies = checked(SONNET, server(adaptive=False))
    assert set(statuses(results).values()) == {"passed"}
    assert entry["capabilities"]["reasoning_levels"] == ["low", "medium", "high"]
    assert entry["reasoning_settings"] == budget_levels(8192)
    assert "thinking" not in entry
    sent = [b["thinking"]["budget_tokens"] for b in bodies if "thinking" in b]
    assert sent == [1024, 2048, 4096]
    assert {b["max_tokens"] for b in bodies if "thinking" in b} == {8192}


def test_a_ceiling_the_user_gave_sets_the_budgets():
    _, entry, _ = checked(SONNET, server(adaptive=False), {"max_output_tokens": 32_000})
    assert entry["max_output_tokens"] == 32_000
    assert entry["reasoning_settings"]["high"] == {
        "thinking": {"type": "enabled", "budget_tokens": 16_000}
    }


def test_a_gateway_without_thinking_or_some_images():
    results, entry, _ = checked(
        GATEWAY,
        server(efforts=(), adaptive=False, budgets=False, images=("image/png", "image/jpeg")),
    )
    found = statuses(results)
    assert found["media:image/gif"] == "failed"
    assert {
        found[f"reasoning:{level}{mode}"]
        for level in ("low", "medium", "high")
        for mode in ("", ":adaptive", ":budget")
    } == {"failed"}
    assert list(entry["capabilities"]["media_input"]) == [
        "image/png",
        "image/jpeg",
        "application/pdf",
    ]
    assert "reasoning_levels" not in entry["capabilities"]
    assert "thinking" not in entry
    assert entry["api_key_env"] is None


def test_without_metadata_thinking_budgets_are_the_fallback_for_effort():
    results, entry, bodies = checked(GATEWAY, server(efforts=(), adaptive=False))
    found = statuses(results)
    assert {found[f"reasoning:{level}:budget"] for level in ("low", "medium", "high")} == {"passed"}
    assert entry["capabilities"]["reasoning_levels"] == ["low", "medium", "high"]
    assert entry["reasoning_settings"] == budget_levels(8192)
    assert "thinking" not in entry and "reasoning_level" not in entry
    assert [
        b["thinking"]["budget_tokens"] for b in bodies if "budget_tokens" in b.get("thinking", {})
    ] == [1024, 2048, 4096]


def test_no_budget_checks_once_an_effort_level_passed():
    results, entry, bodies = checked(GATEWAY, server(efforts=("high",)))
    found = statuses(results)
    assert found["reasoning:high"] == "passed"
    assert {found[f"reasoning:{level}:budget"] for level in ("low", "medium", "high")} == {
        "skipped"
    }
    assert "reasoning_settings" not in entry
    assert not [b for b in bodies if "budget_tokens" in b.get("thinking", {})]


def test_written_entry_and_every_preference_load(tmp_path):
    _, entry, _ = checked(SONNET, server(adaptive=False))
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    preferences = PLUGIN.preferences(settings, Capabilities(**entry["capabilities"]))
    # the entry sets max_output_tokens (the API requires one); budget levels by name
    assert [(p.key, p.default) for p in preferences] == [
        ("reasoning_level", None),
        ("thinking", None),
        ("cache_ttl", None),
        ("automatic_cache", False),
        ("disable_parallel_tool_use", False),
    ]
    path = tmp_path / "llm.yaml"
    asyncio.run(write_entry(path, "sonnet", entry, expected=ALIAS_MISSING, preferences=preferences))
    text_ = path.read_text()
    assert "    max_output_tokens: 8192\n" in text_
    assert read_llm_config(path)["sonnet"] == entry
    llm = load_llm("sonnet", config=[path], reasoning_level="high")
    assert llm.reasoning_level == "high"


def test_preferences_follow_the_entry():
    _, entry, _ = checked(OPUS, server())
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    keys = [p.key for p in PLUGIN.preferences(settings, Capabilities(**entry["capabilities"]))]
    assert "thinking" in keys  # adaptive thinking offered as a preference
    assert "reasoning_level" in keys
    _, entry, _ = checked(OPUS, server(effort_alone=False))
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    keys = [p.key for p in PLUGIN.preferences(settings, Capabilities(**entry["capabilities"]))]
    # adaptive thinking is set per level; for every call it stays a preference
    assert "reasoning_settings" in entry and "thinking" in keys
    small = Capabilities(max_output_tokens=4096)
    prefs = {p.key: p.default for p in PLUGIN.preferences({}, small)}
    assert prefs["max_output_tokens"] == 4096
    assert "reasoning_level" not in prefs


OPENROUTER = Endpoint(
    model="anthropic/claude-sonnet-4.5",
    base_url="https://openrouter.ai/api/v1",
    api_key_env="OPENROUTER_API_KEY",
    provider="openrouter",
)


def test_an_openai_style_v1_base_is_cut_to_the_api_root():
    assert PLUGIN.settings(OPENROUTER, {})["base_url"] == "https://openrouter.ai/api"
    for given in ("https://gateway.example/v1", "https://gateway.example/v1/"):
        assert api_root(given) == "https://gateway.example"
    assert api_root("https://api.anthropic.com") == "https://api.anthropic.com"
    assert api_root("https://gateway.example/anthropic") == "https://gateway.example/anthropic"


def test_openrouter_requests_go_to_api_v1_messages(monkeypatch):
    """The OpenRouter preset's /api/v1 address: find and the entry use the /api root."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-test")
    asyncio.run(close_llm_connections())
    urls: list[str] = []

    def answer_any(request: httpx2.Request) -> httpx2.Response:
        urls.append(str(request.url))
        if request.url.path != "/api/v1/messages":
            return httpx2.Response(404, json={"error": {"message": "not found"}})
        return answer(text("OK"))

    def connections() -> dict[str, Any]:
        transport = httpx2.MockTransport(answer_any)
        return {
            "http_client": httpx2.AsyncClient(transport=transport),
            "sync_http_client": httpx2.Client(transport=transport),
        }

    original = registry._ADAPTERS["anthropic-messages"]
    monkeypatch.setitem(
        registry._ADAPTERS,
        "anthropic-messages",
        dataclasses.replace(original, connections=connections),
    )
    found = asyncio.run(find_adapters(OPENROUTER, candidates=["anthropic-messages"], fallback=()))
    assert found.adapters == ("anthropic-messages",)
    assert urls == ["https://openrouter.ai/api/v1/messages"]
    entry = merge_findings(PLUGIN.adapter, found.detections[0].settings, {}, [])
    assert entry["base_url"] == "https://openrouter.ai/api"
