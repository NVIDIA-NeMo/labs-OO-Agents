# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The openai-chat Connect plugin: settings, checks on recorded replies, the written entry."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx
import pytest

from nooa.llm import load_llm
from nooa.llm.adapters.openai_chat import OpenAIChatSettings
from nooa.llm.capabilities import Capabilities
from nooa.llm.connect import ALIAS_MISSING, Endpoint, ModelFacts, merge_findings, write_entry
from nooa.llm.connect.plugins._common import UPSTREAM_COST as UPSTREAM
from nooa.llm.connect.plugins._common import detect_check
from nooa.llm.connect.plugins.openai_chat import OpenAIChatConnect
from nooa.llm.loader import read_llm_config
from nooa.llm.registry import load_connect_plugin
from tests.llm.adapters.openai_chat_test_helpers import completion, error
from tests.llm.connect.plugin_http import run, served, statuses

PLUGIN = OpenAIChatConnect()
VLLM = Endpoint(model="qwen3", base_url="https://vllm.example/v1", api_key_env=None)
OPENAI = Endpoint(
    model="gpt-5-mini",
    base_url="https://api.openai.com/v1",
    api_key_env="OPENAI_API_KEY",
    metadata=ModelFacts(
        context_window=400_000,
        max_output_tokens=128_000,
        reasoning_levels=("minimal", "low"),
        media=("image",),
    ),
)
OPENAI_AUDIO = Endpoint(
    model="gpt-audio",
    base_url="https://api.openai.com/v1",
    api_key_env="OPENAI_API_KEY",
    metadata=ModelFacts(media=("audio",)),
)
CITY = json.dumps({"name": "Paris", "country": "France"})
IMAGES = {
    mime: {"inline": True, "url": False}
    for mime in ("image/png", "image/jpeg", "image/gif", "image/webp")
}


def reply(content: str | None, **kwargs: Any) -> httpx.Response:
    return httpx.Response(200, json=completion(content, **kwargs)["json"])


def refuse(message: str) -> httpx.Response:
    body = error(400, message)
    return httpx.Response(body["status"], json=body["json"])


def parts_of(body: dict[str, Any]) -> set[str]:
    kinds = set()
    for message in body["messages"]:
        content = message.get("content")
        if isinstance(content, list):
            kinds.update(part.get("type") for part in content)
    return kinds


def server(
    *,
    efforts: dict[str, int] | None = None,
    thinking: bool = False,
    roles: tuple[str, ...] = ("system", "developer"),
    formats: tuple[str, ...] = ("json_schema", "json_object"),
    media: tuple[str, ...] = ("image_url",),
    image_answer: str = "Red.",
    audio_answer: str = "Two short tones.",
    ignore_effort: bool = False,
) -> Any:
    """A Chat Completions server; ``efforts`` maps each accepted level to its reasoning tokens.

    ``ignore_effort``: any ``reasoning_effort`` is accepted and ignored, as
    vLLM does for a model whose thinking only its template switches.
    """
    efforts = efforts or {}

    def handle(body: dict[str, Any]) -> httpx.Response:
        if body.get("tools"):
            call = {
                "id": "call_1",
                "type": "function",
                "function": {"name": "record_city", "arguments": json.dumps({"city": "Paris"})},
            }
            return reply(None, tool_calls=[call])
        response_format = body.get("response_format")
        if response_format is not None:
            if response_format["type"] not in formats:
                return refuse(f"response_format {response_format['type']} is not supported")
            return reply(CITY)
        for message in body["messages"]:
            if message["role"] in ("system", "developer"):
                if message["role"] not in roles:
                    return refuse(f"role {message['role']} is not supported")
                return reply("The code word is MAPLE.")
        sent = parts_of(body) - {"text"}
        if sent:
            if not sent <= set(media):
                return refuse(f"{', '.join(sorted(sent))} is not supported")
            if "image_url" in sent:
                return reply(image_answer)
            if "file" in sent:
                return reply("MAPLE")
            if "video_url" in sent:
                return reply("Red.")
            return reply(audio_answer)
        effort = body.get("reasoning_effort")
        if effort is not None and not ignore_effort:
            if effort not in efforts:
                return refuse(f"reasoning_effort {effort} is not supported")
            tokens = efforts[effort]  # the reply's output count includes its reasoning
            return reply("391", completion_tokens=tokens + 3, reasoning_tokens=tokens)
        switch = body.get("chat_template_kwargs", {}).get("enable_thinking")
        if thinking and switch is not False and "17" in json.dumps(body["messages"]):
            return reply("391", reasoning_content="17 times 23 is 391.")
        if "17" in json.dumps(body["messages"]):
            return reply("391")
        return reply("OK")

    return handle


def checked(endpoint: Endpoint, handler: Any, answers: dict[str, Any] | None = None):
    settings = PLUGIN.settings(endpoint, answers or {})
    known = PLUGIN.known_capabilities(endpoint, settings)
    checks = PLUGIN.checks(endpoint, settings, known)
    with served("openai-chat", handler) as bodies:
        results = run(PLUGIN, settings, checks)
    entry = merge_findings(PLUGIN.adapter, settings, known, results)
    return results, entry, bodies


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")


def test_the_table_names_the_plugin():
    assert isinstance(load_connect_plugin("openai-chat"), OpenAIChatConnect)


def test_settings_pass_the_schema():
    settings = PLUGIN.settings(VLLM, {"max_output_tokens": 4096, "temperature": None})
    assert settings == {
        "model": "qwen3",
        "base_url": "https://vllm.example/v1",
        "api_key_env": None,
        "max_output_tokens": 4096,
        "response_format": None,  # until a format check passes
    }
    OpenAIChatSettings(**settings)
    assert [q.key for q in PLUGIN.questions(VLLM)] == ["max_output_tokens"]
    assert PLUGIN.known_capabilities(VLLM, {}) == {}
    assert PLUGIN.known_capabilities(OPENAI, {}) == {
        "context_window": 400_000,
        "max_output_tokens": 128_000,
    }


def test_checks_follow_the_metadata():
    names = [check.name for check in PLUGIN.checks(OPENAI, PLUGIN.settings(OPENAI, {}), {})]
    assert names == [
        "text",
        "tools",
        "structured_output:json_object",
        "structured_output:json_schema",
        "instruction_role:developer",
        "instruction_role:system",
        "media:image/png",
        "media:image/jpeg",
        "media:image/gif",
        "media:image/webp",
        "reasoning:minimal",
        "reasoning:low",
    ]
    names = [check.name for check in PLUGIN.checks(VLLM, PLUGIN.settings(VLLM, {}), {})]
    assert names[6:] == [
        "media:image/png",
        "media:image/jpeg",
        "media:image/gif",
        "media:image/webp",
        "media:application/pdf",
        "media:audio/wav",
        "media:audio/mpeg",
        "media:video/mp4",
        "reasoning:on",
        "reasoning:off",
        "reasoning:low",
        "reasoning:medium",
        "reasoning:high",
    ]


def test_detect_is_one_plain_call():
    check = PLUGIN.detect(VLLM)
    with served("openai-chat", server()) as bodies:
        [result] = run(PLUGIN, PLUGIN.settings(VLLM, {}), [check])
    assert result.status == "passed"
    assert len(bodies) == 1
    assert [m["role"] for m in bodies[0]["messages"]] == ["user"]


def test_vllm_with_switched_thinking():
    results, entry, bodies = checked(VLLM, server(thinking=True))
    assert statuses(results) == {
        "text": "passed",
        "tools": "passed",
        "structured_output:json_object": "passed",
        "structured_output:json_schema": "passed",
        "instruction_role:developer": "passed",
        "instruction_role:system": "passed",
        "media:image/png": "passed",
        "media:image/jpeg": "passed",
        "media:image/gif": "passed",
        "media:image/webp": "passed",
        "media:application/pdf": "failed",
        "media:audio/wav": "failed",
        "media:audio/mpeg": "failed",
        "media:video/mp4": "failed",
        "reasoning:on": "passed",
        "reasoning:off": "passed",
        "reasoning:low": "skipped",  # not needed: the switch works
        "reasoning:medium": "skipped",
        "reasoning:high": "skipped",
    }
    on = {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}
    off = {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    assert entry == {
        "adapter": "openai-chat",
        "model": "qwen3",
        "base_url": "https://vllm.example/v1",
        "api_key_env": None,
        "response_format": "json_schema",
        # the reasoning:on reply carried its text in reasoning_content
        "reasoning_field": "reasoning_content",
        "capabilities": {
            "tools": True,
            "media_input": IMAGES,
            "reasoning_levels": ["on", "off"],
        },
        "reasoning_settings": {"on": on, "off": off},
    }
    # the switch reached the server through the adapter's extra_body
    switched = [b.get("chat_template_kwargs") for b in bodies if "chat_template_kwargs" in b]
    assert switched == [{"enable_thinking": True}, {"enable_thinking": False}]


def test_ignored_effort_levels_are_not_written():
    # thinks unless the template switch turns it off; reasoning_effort is accepted and ignored
    results, entry, bodies = checked(VLLM, server(thinking=True, ignore_effort=True))
    found = statuses(results)
    assert (found["reasoning:on"], found["reasoning:off"]) == ("passed", "passed")
    assert {found[f"reasoning:{level}"] for level in ("low", "medium", "high")} == {"skipped"}
    assert entry["capabilities"]["reasoning_levels"] == ["on", "off"]
    assert set(entry["reasoning_settings"]) == {"on", "off"}
    assert not [b for b in bodies if "reasoning_effort" in b]


def test_effort_levels_are_checked_when_the_switch_does_not_work():
    results, entry, _ = checked(VLLM, server(efforts={"low": 10, "medium": 20, "high": 30}))
    found = statuses(results)
    assert found["reasoning:on"] == "unclear"
    assert [found[f"reasoning:{level}"] for level in ("low", "medium", "high")] == ["passed"] * 3
    assert entry["capabilities"]["reasoning_levels"] == ["low", "medium", "high"]
    assert "reasoning_settings" not in entry


def test_the_wav_check_asks_how_many_tones():
    audio = ("image_url", "input_audio")
    results, entry, _ = checked(OPENAI_AUDIO, server(media=audio))
    assert statuses(results)["media:audio/wav"] == "passed"
    assert list(entry["capabilities"]["media_input"]) == ["audio/wav", "audio/mpeg"]
    results, entry, _ = checked(OPENAI_AUDIO, server(media=audio, audio_answer="One beep."))
    assert statuses(results)["media:audio/wav"] == "unclear"
    assert statuses(results)["media:audio/mpeg"] == "passed"  # silence: content not verified
    assert list(entry["capabilities"]["media_input"]) == ["audio/mpeg"]


def test_a_server_without_switched_thinking_gets_no_levels():
    results, entry, _ = checked(VLLM, server())
    assert statuses(results)["reasoning:on"] == "unclear"
    assert statuses(results)["reasoning:off"] == "skipped"
    assert "reasoning_levels" not in entry["capabilities"]
    assert "reasoning_settings" not in entry


def test_openai_with_effort_levels_and_developer_only():
    results, entry, _ = checked(
        OPENAI,
        server(efforts={"minimal": 0, "low": 64}, roles=("developer",), formats=("json_schema",)),
    )
    found = statuses(results)
    assert found["structured_output:json_object"] == "failed"
    assert found["instruction_role:system"] == "failed"
    assert found["reasoning:minimal"] == "passed"  # minimal may not reason
    assert entry == {
        "adapter": "openai-chat",
        "model": "gpt-5-mini",
        "base_url": "https://api.openai.com/v1",
        "api_key_env": "OPENAI_API_KEY",
        "instruction_role": "developer",
        "response_format": "json_schema",
        "capabilities": {
            "context_window": 400_000,
            "max_output_tokens": 128_000,
            "tools": True,
            "media_input": IMAGES,
            "reasoning_levels": ["minimal", "low"],
        },
    }


def test_json_object_is_written_when_json_schema_fails():
    results, entry, _ = checked(OPENAI, server(formats=("json_object",)))
    found = statuses(results)
    assert found["structured_output:json_object"] == "passed"
    assert found["structured_output:json_schema"] == "failed"
    assert entry["response_format"] == "json_object"
    _, entry, _ = checked(OPENAI, server(formats=()))
    # written as None, since the default json_schema failed: the type is asked for in an instruction
    assert entry["response_format"] is None


def test_an_accepted_level_without_reasoning_is_unclear():
    results, entry, _ = checked(OPENAI, server(efforts={"minimal": 0, "low": 0}))
    assert statuses(results)["reasoning:low"] == "unclear"
    assert entry["capabilities"]["reasoning_levels"] == ["minimal"]


def test_an_image_the_model_does_not_read_is_unclear():
    results, entry, _ = checked(OPENAI, server(image_answer="I see nothing."))
    assert {statuses(results)[f"media:image/{t}"] for t in ("png", "jpeg", "gif", "webp")} == {
        "unclear"
    }
    assert "media_input" not in entry["capabilities"]


def passed_names(results) -> set[str]:
    return {result.name for result in results if result.status == "passed"}


def test_written_entry_and_every_preference_load(tmp_path):
    results, entry, _ = checked(VLLM, server(thinking=True))
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    preferences = PLUGIN.preferences(
        settings, Capabilities(**entry["capabilities"]), passed_names(results)
    )
    # reasoning_level picks one of the on/off levels, sent by their reasoning_settings
    assert [p.key for p in preferences] == [
        "max_output_tokens",
        "temperature",
        "top_p",
        "reasoning_level",
        "instruction_role",
        "parallel_tool_calls",
        "prompt_cache_options",
        "cache_key_header",
        "extra_body",
    ]
    path = tmp_path / "llm.yaml"
    asyncio.run(write_entry(path, "qwen3", entry, expected=ALIAS_MISSING, preferences=preferences))
    text = path.read_text()
    assert "    # temperature: null" in text
    assert read_llm_config(path)["qwen3"] == entry
    llm = load_llm("qwen3", config=[path], reasoning_level="off")
    assert llm.capabilities.reasoning_levels == ("on", "off")


def test_preferences_leave_out_what_the_entry_sets():
    _, entry, _ = checked(OPENAI, server(efforts={"minimal": 0, "low": 64}, roles=("developer",)))
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    keys = [p.key for p in PLUGIN.preferences(settings, Capabilities(**entry["capabilities"]))]
    assert "instruction_role" not in keys
    assert "reasoning_level" in keys
    keys = [p.key for p in PLUGIN.preferences(settings, Capabilities())]
    assert "reasoning_level" not in keys


def test_the_role_preference_offers_only_a_role_that_passed():
    results, entry, _ = checked(OPENAI, server(roles=("system",)))
    assert statuses(results)["instruction_role:developer"] == "failed"
    settings = {k: v for k, v in entry.items() if k != "capabilities"}
    capabilities = Capabilities(**entry["capabilities"])
    keys = [p.key for p in PLUGIN.preferences(settings, capabilities, passed_names(results))]
    assert "instruction_role" not in keys
    results, entry, _ = checked(OPENAI, server())
    [role] = [
        p
        for p in PLUGIN.preferences(settings, capabilities, passed_names(results))
        if p.key == "instruction_role"
    ]
    assert (role.default, role.note) == ("system", "or developer")
    assert "instruction_role" not in [p.key for p in PLUGIN.preferences(settings, capabilities)]


def with_usage(response: httpx.Response, **usage: Any) -> httpx.Response:
    body = response.json()
    body["usage"].update(usage)
    return httpx.Response(response.status_code, json=body)


@pytest.mark.parametrize(
    ("usage", "field"),
    [
        ({"cost": 0.0012}, "cost"),
        ({"cost": 0}, "cost"),  # a free model: the cost is known, it is 0
        # the endpoint charged nothing itself and passed the upstream provider's cost through
        ({"cost": 0, "cost_details": {"upstream_inference_cost": 0.0034}}, UPSTREAM),
        ({"cost_details": {"upstream_inference_cost": 0.0034}}, UPSTREAM),
        ({"cost": 0.0012, "cost_details": {"upstream_inference_cost": 0.0034}}, "cost"),
        ({"cost": 0, "cost_details": {"upstream_inference_cost": 0}}, "cost"),
        ({"cost": "0.1"}, None),  # not a number
        ({}, None),
    ],
)
def test_cost_field_from_the_detect_reply(usage, field):
    base = server(thinking=True)

    def handle(body: dict[str, Any]) -> httpx.Response:
        return with_usage(base(body), **usage)

    results, entry, _ = checked(VLLM, handle)
    assert statuses(results)["text"] == "passed"
    assert entry.get("cost_field") == field
    entry_keys = ("adapter", "capabilities", "reasoning_settings")
    OpenAIChatSettings(**{k: v for k, v in entry.items() if k not in entry_keys})


@pytest.mark.parametrize(
    ("extra", "field"),
    [
        ({"reasoning_content": "17 times 23 is 391."}, "reasoning_content"),
        ({"reasoning": "17 times 23 is 391."}, "reasoning"),
        # both: the first in the plugin's order
        ({"reasoning": "a", "reasoning_content": "b"}, "reasoning_content"),
        ({"reasoning_content": "", "reasoning": "17 times 23 is 391."}, "reasoning"),
        ({"reasoning_content": "   "}, None),
        ({"reasoning_content": {"text": "391"}}, None),  # not a string
    ],
)
def test_reasoning_field_from_the_reasoning_reply(extra, field):
    def handle(body: dict[str, Any]) -> httpx.Response:
        effort = body.get("reasoning_effort")
        if effort is not None:
            return reply("391", completion_tokens=35, reasoning_tokens=32, **extra)
        return server()(body)

    results, entry, _ = checked(OPENAI, handle)
    assert statuses(results)["reasoning:low"] == "passed"
    assert entry.get("reasoning_field") == field


def test_a_failed_reasoning_check_writes_no_reasoning_field():
    def handle(body: dict[str, Any]) -> httpx.Response:
        if body.get("reasoning_effort") is not None:  # wrong answer: unclear
            return reply(
                "390", completion_tokens=35, reasoning_tokens=32, reasoning_content="guess"
            )
        return server()(body)

    results, entry, _ = checked(OPENAI, handle)
    assert statuses(results)["reasoning:low"] == "unclear"
    assert "reasoning_field" not in entry


def test_the_detect_preview_marks_a_long_reply_as_cut():
    from nooa.llm import LLMResponse, Output, Text

    reply = LLMResponse(model_name="m", output=Output(parts=(Text(text="word " * 40),)))
    finding = detect_check().judge(reply)
    assert finding.status == "passed"
    assert finding.detail.startswith("replied: word word")
    assert "omitted" in finding.detail
    short = detect_check().judge(
        LLMResponse(model_name="m", output=Output(parts=(Text(text="hi"),)))
    )
    assert short.detail == "replied: hi"
