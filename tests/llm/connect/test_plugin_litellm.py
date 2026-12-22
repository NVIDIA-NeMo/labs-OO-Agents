# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The LiteLLM Connect plugins: model strings, settings, checks through LiteLLM, written entries.

LiteLLM runs for real on a replaced HTTP layer (``litellm_served``). The
endpoints are OpenAI-compatible servers (``openai/`` model strings with an
``api_base``), so the recorded servers of the openai-chat and
openai-responses plugin tests answer them.
"""

from __future__ import annotations

import asyncio

import pytest

# The LiteLLM SDK is an optional extra (nooa[litellm]); without it these tests do not apply.
pytest.importorskip("litellm")

from nooa.llm import load_llm
from nooa.llm.adapters.litellm_chat import LiteLLMChatSettings
from nooa.llm.adapters.litellm_responses import LiteLLMResponsesSettings
from nooa.llm.capabilities import Capabilities
from nooa.llm.connect import ALIAS_MISSING, Endpoint, ModelFacts, merge_findings, write_entry
from nooa.llm.connect.plugins import _litellm
from nooa.llm.connect.plugins.litellm_chat import LiteLLMChatConnect
from nooa.llm.connect.plugins.litellm_responses import LiteLLMResponsesConnect
from nooa.llm.loader import read_llm_config
from nooa.llm.registry import load_connect_plugin
from tests.llm.connect import test_plugin_openai_chat as chat_server
from tests.llm.connect import test_plugin_openai_responses as responses_server
from tests.llm.connect.plugin_http import litellm_served, run, statuses

CHAT = LiteLLMChatConnect()
RESPONSES = LiteLLMResponsesConnect()
GATEWAY = Endpoint(model="qwen3", base_url="https://gw.example/v1", api_key_env="GW_KEY")
IMAGES = ["image/png", "image/jpeg", "image/gif", "image/webp"]


def checked(plugin, endpoint, handler, answers=None):
    settings = plugin.settings(endpoint, answers or {})
    known = plugin.known_capabilities(endpoint, settings)
    checks = plugin.checks(endpoint, settings, known)
    with litellm_served(handler, "gw.example") as bodies:
        results = run(plugin, settings, checks)
    entry = merge_findings(plugin.adapter, settings, known, results)
    return results, entry, bodies


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("GW_KEY", "sk-test")
    import litellm

    # other code in the process may have turned on the process-wide
    # litellm.drop_params; LiteLLM would then drop the settings these checks
    # expect it to refuse
    monkeypatch.setattr(litellm, "drop_params", False)


def test_the_table_names_the_plugins():
    assert isinstance(load_connect_plugin("litellm-chat"), LiteLLMChatConnect)
    assert isinstance(load_connect_plugin("litellm-responses"), LiteLLMResponsesConnect)


@pytest.mark.parametrize(
    ("endpoint", "model", "api_base"),
    [
        (GATEWAY, "openai/qwen3", "https://gw.example/v1"),
        (
            Endpoint(model="openai/qwen3", base_url="http://localhost:8000/v1"),
            "openai/qwen3",
            "http://localhost:8000/v1",
        ),
        (
            Endpoint(
                model="gemini-2.5-pro",
                base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                provider="google",
            ),
            "gemini/gemini-2.5-pro",
            None,
        ),
        (
            Endpoint(
                model="anthropic/claude-sonnet-4",
                base_url="https://openrouter.ai/api/v1",
                provider="openrouter",
            ),
            "openrouter/anthropic/claude-sonnet-4",
            None,
        ),
        (
            Endpoint(model="claude-sonnet-4-5", provider="anthropic"),
            "anthropic/claude-sonnet-4-5",
            None,
        ),
        (Endpoint(model="bedrock/anthropic.claude-v2"), "bedrock/anthropic.claude-v2", None),
        # An address the user gave over a preset's own is where the checks go.
        (
            Endpoint(model="qwen3", base_url="http://localhost:8000/v1", provider="openai"),
            "openai/qwen3",
            "http://localhost:8000/v1",
        ),
    ],
)
def test_the_model_string_guess(endpoint, model, api_base):
    for plugin in (CHAT, RESPONSES):
        [question] = [q for q in plugin.questions(endpoint) if q.key == "model"]
        assert question.default == model
        settings = plugin.settings(endpoint, {})
        assert settings["model"] == model
        assert settings.get("api_base") == api_base


def test_settings_pass_the_schema():
    answers = {
        "model": "vertex_ai/gemini-2.5-pro",
        "max_output_tokens": 4096,
        "litellm_params": {"vertex_project": "p"},
    }
    settings = CHAT.settings(Endpoint(model="gemini-2.5-pro"), answers)
    assert settings == {
        "model": "vertex_ai/gemini-2.5-pro",
        "api_key_env": None,
        "max_output_tokens": 4096,
        "litellm_params": {"vertex_project": "p"},
        "cache_marks": False,  # LiteLLM routes it to Vertex AI
        "response_format": None,  # until a format check passes
    }
    LiteLLMChatSettings(**settings)
    assert [q.key for q in CHAT.questions(GATEWAY)] == [
        "model",
        "max_output_tokens",
        "litellm_params",
    ]
    assert [q.key for q in RESPONSES.questions(GATEWAY)] == [
        "model",
        "max_output_tokens",
        "litellm_params",
    ]
    settings = RESPONSES.settings(GATEWAY, {"max_output_tokens": 2000, "litellm_params": {}})
    assert settings == {
        "model": "openai/qwen3",
        "api_base": "https://gw.example/v1",
        "api_key_env": "GW_KEY",
        "max_output_tokens": 2000,
    }
    LiteLLMResponsesSettings(**settings)


@pytest.mark.parametrize(
    ("model", "marks"),
    [
        ("gemini/gemini-2.5-pro", False),
        ("vertex_ai/gemini-2.5-pro", False),
        ("vertex_ai_beta/gemini-2.5-pro", False),
        ("anthropic/claude-sonnet-4-5", None),
        ("openai/qwen3", None),
        ("openrouter/google/gemini-2.5-pro", None),  # OpenRouter's route, not Gemini's
        ("not-a-route", None),  # LiteLLM can't name a provider: nothing is written
    ],
)
@pytest.mark.parametrize("plugin", [CHAT, RESPONSES])
def test_cache_marks_off_for_gemini_and_vertex_routes(plugin, model, marks):
    settings = plugin.settings(Endpoint(model="m"), {"model": model})
    assert settings.get("cache_marks") == marks
    schema = LiteLLMChatSettings if plugin is CHAT else LiteLLMResponsesSettings
    assert schema(**settings).cache_marks is (marks is not False)


def test_a_cache_marks_answer_is_kept():
    settings = CHAT.settings(Endpoint(model="m"), {"model": "gemini/x", "cache_marks": True})
    assert settings["cache_marks"] is True


def test_known_limits_from_metadata_else_the_model_table():
    import litellm

    info = litellm.get_model_info("gemini/gemini-2.5-pro")
    table = {
        "context_window": info["max_input_tokens"],
        "max_output_tokens": info["max_output_tokens"],
    }
    gemini = Endpoint(model="gemini-2.5-pro", provider="google")
    assert CHAT.known_capabilities(gemini, CHAT.settings(gemini, {})) == table
    told = Endpoint(
        model="gemini-2.5-pro", provider="google", metadata=ModelFacts(context_window=1000)
    )
    assert CHAT.known_capabilities(told, CHAT.settings(told, {})) == {
        **table,
        "context_window": 1000,
    }
    assert CHAT.known_capabilities(GATEWAY, CHAT.settings(GATEWAY, {})) == {}  # not in the table
    # the answered model string counts, not the guess from the endpoint
    answered = CHAT.settings(GATEWAY, {"model": "gemini/gemini-2.5-pro"})
    assert CHAT.known_capabilities(GATEWAY, answered) == table
    assert RESPONSES.known_capabilities(GATEWAY, answered) == table
    assert _litellm.known_capabilities(GATEWAY, "openai/not-a-model") == {}


def test_check_lists():
    chat = [c.name for c in CHAT.checks(GATEWAY, CHAT.settings(GATEWAY, {}), {})]
    assert chat[:6] == [
        "text",
        "tools",
        "structured_output:json_object",
        "structured_output:json_schema",
        "instruction_role:developer",
        "instruction_role:system",
    ]
    assert "media:audio/wav" in chat and "media:video/mp4" in chat
    # the thinking switch first; the effort levels only if it doesn't work
    assert chat[-5:] == [
        "reasoning:on",
        "reasoning:off",
        "reasoning:low",
        "reasoning:medium",
        "reasoning:high",
    ]
    assert all(
        c.unless == ("reasoning:on", "reasoning:off")
        for c in CHAT.checks(GATEWAY, CHAT.settings(GATEWAY, {}), {})[-3:]
    )
    gemini = Endpoint(model="gemini-2.5-pro", provider="google")
    assert "reasoning:on" not in [
        c.name for c in CHAT.checks(gemini, CHAT.settings(gemini, {}), {})
    ]
    responses = [c.name for c in RESPONSES.checks(GATEWAY, RESPONSES.settings(GATEWAY, {}), {})]
    assert not any("audio" in n or "video" in n for n in responses)
    assert responses[4:6] == ["instruction_role:system", "instruction_role:developer"]
    assert responses[-1] == "reasoning:encrypted"


FORCED = {"litellm_params": {"allowed_openai_params": ["reasoning_effort"]}}
"""LiteLLM's table doesn't know the gateway's model; this makes it send reasoning_effort."""


def test_chat_entry_through_litellm():
    results, entry, bodies = checked(
        CHAT, GATEWAY, chat_server.server(efforts={"low": 32, "high": 64}), FORCED
    )
    found = statuses(results)
    assert found["text"] == "passed"
    assert found["media:application/pdf"] == "failed"
    assert found["reasoning:medium"] == "failed"
    assert entry == {
        "adapter": "litellm-chat",
        "model": "openai/qwen3",
        "api_base": "https://gw.example/v1",
        "api_key_env": "GW_KEY",
        **FORCED,
        "response_format": "json_schema",
        "capabilities": {
            "tools": True,
            "media_input": {mime: {"inline": True, "url": False} for mime in IMAGES},
            "reasoning_levels": ["low", "high"],
        },
    }
    # LiteLLM sent the provider's own model id to the gateway
    assert {body["model"] for body in bodies} == {"qwen3"}


def test_a_level_litellm_will_not_send_fails_with_a_hint():
    results, entry, bodies = checked(CHAT, GATEWAY, chat_server.server(efforts={"low": 32}))
    low = next(r for r in results if r.name == "reasoning:low")
    assert (low.status, low.error) == ("failed", "ConfigError")
    assert "allowed_openai_params" in low.detail
    assert "reasoning_levels" not in entry["capabilities"]
    assert not any("reasoning_effort" in body for body in bodies)  # nothing was sent


def test_chat_switched_thinking_through_litellm():
    results, entry, _ = checked(CHAT, GATEWAY, chat_server.server(thinking=True))
    assert statuses(results)["reasoning:on"] == "passed"
    assert entry["capabilities"]["reasoning_levels"] == ["on", "off"]
    assert entry["reasoning_settings"]["off"] == {
        "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}
    }


def test_responses_entry_through_litellm():
    results, entry, bodies = checked(
        RESPONSES, GATEWAY, responses_server.server(efforts=("low", "medium", "high"))
    )
    found = statuses(results)
    assert set(found.values()) == {"passed"}, found
    assert entry["capabilities"]["reasoning_levels"] == ["low", "medium", "high"]
    assert entry["text_format"] == "json_schema"
    assert "instruction_role" not in entry
    assert any(i.get("type") == "reasoning" for i in bodies[-1]["input"])


@pytest.mark.parametrize("plugin", [CHAT, RESPONSES], ids=lambda p: p.adapter)
def test_written_entry_and_every_preference_load(tmp_path, plugin):
    handler = (
        chat_server.server(efforts={"low": 32})
        if plugin is CHAT
        else responses_server.server(efforts=("low",))
    )
    results, entry, _ = checked(plugin, GATEWAY, handler, FORCED if plugin is CHAT else None)
    settings = {k: v for k, v in entry.items() if k not in ("capabilities", "reasoning_settings")}
    capabilities = Capabilities(**entry["capabilities"])
    passed = {result.name for result in results if result.status == "passed"}
    preferences = plugin.preferences(settings, capabilities, passed)
    keys = [p.key for p in preferences]
    assert "reasoning_level" in keys
    assert "instruction_role" in keys  # both roles passed
    assert "instruction_role" not in [p.key for p in plugin.preferences(settings, capabilities)]
    assert ("litellm_params" in keys) is (plugin is RESPONSES)  # the chat entry sets it
    assert "drop_params" in keys
    path = tmp_path / "llm.yaml"
    asyncio.run(write_entry(path, "gw", entry, expected=ALIAS_MISSING, preferences=preferences))
    assert "    # reasoning_level: null" in path.read_text()
    assert read_llm_config(path)["gw"] == entry
    llm = load_llm("gw", config=[path], reasoning_level="low")
    assert llm.reasoning_level == "low"


@pytest.mark.parametrize("plugin", [CHAT, RESPONSES], ids=lambda p: p.adapter)
def test_the_litellm_rows_are_a_fallback(plugin):
    from nooa.llm.registry import adapter_spec

    assert adapter_spec(plugin.adapter).connect_search == "fallback"
