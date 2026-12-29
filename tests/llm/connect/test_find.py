# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finding which adapters an endpoint speaks: native adapters first, LiteLLM as a fallback."""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Iterator
from typing import Any

import httpx
import httpx2
import pytest

from nooa.llm import ConfigError
from nooa.llm.connect import (
    Endpoint,
    adapter_order,
    find_adapters,
    plan,
)
from nooa.llm.connect.plugins.openai_chat import OpenAIChatConnect
from nooa.llm.registry import connect_adapters, register_adapter
from tests.llm.adapters.anthropic_messages_test_helpers import message, text
from tests.llm.adapters.openai_chat_test_helpers import completion
from tests.llm.adapters.openai_responses_test_helpers import message as output_message
from tests.llm.adapters.openai_responses_test_helpers import response
from tests.llm.connect.plugin_http import litellm_served, served
from tests.llm.loader_fakes import unregister

VLLM = Endpoint(model="qwen3", base_url="https://vllm.example/v1", api_key_env="SERVER_KEY")
NATIVE = ["openai-chat", "openai-responses", "anthropic-messages", "google-genai"]


def chat_ok(body: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=completion("OK")["json"])


def responses_ok(body: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json=response(output_message("OK"))["json"])


def anthropic_ok(body: dict[str, Any]) -> httpx2.Response:
    return httpx2.Response(200, json=message(text("OK"))["json"])


def status(code: int, http: Any = httpx) -> Any:
    def handle(body: dict[str, Any]) -> Any:
        return http.Response(code, json={"error": {"message": f"HTTP {code}", "type": "error"}})

    return handle


HTTPX2 = ("anthropic-messages", "google-genai")
"""The adapters whose SDK is built on httpx2."""
MISSING = {
    "openai-chat": status(404),
    "openai-responses": status(404),
    "anthropic-messages": status(404, httpx2),
    "google-genai": status(404, httpx2),
}


@contextlib.contextmanager
def endpoint(**handlers: Any) -> Iterator[dict[str, list]]:
    """Each native adapter answered by its handler (by adapter name, ``-`` as ``_``)."""
    chosen = {**MISSING, **{name.replace("_", "-"): h for name, h in handlers.items()}}
    with contextlib.ExitStack() as stack:
        bodies = {
            name: stack.enter_context(
                served(name, handler, http=httpx2 if name in HTTPX2 else httpx)
            )
            for name, handler in chosen.items()
        }
        yield bodies


def find(where: Endpoint, **kwargs: Any):
    return asyncio.run(find_adapters(where, **kwargs))


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("SERVER_KEY", "sk-test")


def test_native_order_and_the_preset_first():
    assert connect_adapters("llm", "native") == tuple(NATIVE)
    assert connect_adapters("llm", "fallback") == ("litellm-chat", "litellm-responses")
    assert adapter_order(VLLM) == NATIVE
    nvidia = Endpoint(model="m", provider="nvidia")
    assert adapter_order(nvidia) == NATIVE
    anthropic = Endpoint(model="m", provider="anthropic")
    assert adapter_order(anthropic) == [
        "anthropic-messages",
        "openai-chat",
        "openai-responses",
        "google-genai",
    ]
    openai = Endpoint(model="m", provider="openai")
    assert adapter_order(openai) == [
        "openai-responses",
        "openai-chat",
        "anthropic-messages",
        "google-genai",
    ]
    assert adapter_order(Endpoint(model="m", provider="custom")) == NATIVE
    assert adapter_order(VLLM, kind="decision") == ["systemone-decisions", "openai-decisions"]


class NewChatPlugin(OpenAIChatConnect):
    adapter = "connect-new"


def test_a_newly_registered_native_adapter_is_tried():
    register_adapter(
        "connect-new",
        adapter="nooa.llm.adapters.openai_chat:OpenAIChatAdapter",
        settings="nooa.llm.adapters.openai_chat:OpenAIChatSettings",
        endpoint="base_url",
        connections="nooa.llm.adapters.openai_chat:connection_options",
        connect=NewChatPlugin,
    )
    try:
        assert adapter_order(VLLM) == [*NATIVE, "connect-new"]
        with endpoint(), served("connect-new", chat_ok) as bodies:
            found = find(VLLM)
    finally:
        unregister("connect-new")
    assert [d.adapter for d in found.detections] == [*NATIVE, "connect-new"]
    assert found.adapters == ("connect-new",)
    assert not found.fallback and len(bodies) == 1


def test_a_chat_only_server_speaks_openai_chat():
    with endpoint(openai_chat=chat_ok) as bodies:
        found = find(VLLM)
    assert found.adapters == ("openai-chat",)
    assert [d.adapter for d in found.detections] == NATIVE
    assert [(d.result.status, d.result.error) for d in found.detections] == [
        ("passed", None),
        ("failed", "ConfigError"),
        ("failed", "ConfigError"),
        ("failed", "ConfigError"),
    ]
    assert "does not take this adapter's request" in found.detections[1].result.detail
    assert not found.fallback and not found.stopped
    assert [len(b) for b in bodies.values()] == [1, 1, 1, 1]  # one detect call each
    assert found.detections[0].settings == {
        "model": "qwen3",
        "base_url": "https://vllm.example/v1",
        "api_key_env": "SERVER_KEY",
        "response_format": None,
    }


def test_every_native_adapter_that_works_is_listed_preset_first():
    nvidia = Endpoint(
        model="meta/llama-3.3-70b-instruct",
        base_url="https://integrate.api.nvidia.com/v1",
        api_key_env="SERVER_KEY",
        provider="nvidia",
    )
    with endpoint(
        openai_chat=chat_ok, openai_responses=responses_ok, anthropic_messages=anthropic_ok
    ):
        found = find(nvidia)
    assert found.adapters == ("openai-chat", "openai-responses", "anthropic-messages")
    assert not found.fallback


def test_litellm_is_tried_only_when_no_native_adapter_works():
    def gateway(body: dict[str, Any]) -> httpx.Response:
        if "messages" in body:
            return chat_ok(body)
        return httpx.Response(404, json={"error": {"message": "no /responses here"}})

    with endpoint(), litellm_served(gateway, "vllm.example") as bodies:
        found = find(VLLM)
    assert found.fallback
    assert found.adapters == ("litellm-chat",)
    assert [(d.adapter, d.fallback) for d in found.detections] == [
        ("openai-chat", False),
        ("openai-responses", False),
        ("anthropic-messages", False),
        ("google-genai", False),
        ("litellm-chat", True),
        ("litellm-responses", True),
    ]
    assert found.detections[4].settings["model"] == "openai/qwen3"
    assert [body["model"] for body in bodies] == ["qwen3", "qwen3"]


def test_no_fallback_when_a_native_adapter_works_or_was_unclear():
    with endpoint(openai_chat=chat_ok), litellm_served(chat_ok, "vllm.example") as bodies:
        assert not find(VLLM).fallback
    assert bodies == []
    with endpoint(openai_chat=status(429)), litellm_served(chat_ok, "vllm.example") as bodies:
        found = find(VLLM)
    assert found.adapters == () and not found.fallback
    assert found.detections[0].result.status == "unclear"
    assert bodies == []


def test_the_fallback_can_be_turned_off():
    with endpoint(), litellm_served(chat_ok, "vllm.example") as bodies:
        found = find(VLLM, fallback=())
    assert found.adapters == () and not found.fallback
    assert bodies == []


def test_answers_reach_each_plugin():
    with endpoint(), litellm_served(chat_ok, "vllm.example") as bodies:
        found = find(
            VLLM,
            fallback=("litellm-chat",),
            answers={"litellm-chat": {"model": "hosted_vllm/qwen3"}},
        )
    assert found.adapters == ("litellm-chat",)
    assert found.detections[-1].settings["model"] == "hosted_vllm/qwen3"
    assert [body["model"] for body in bodies] == ["qwen3"]


def test_a_key_every_adapter_refuses_stops_the_search():
    refused = {
        "openai_chat": status(401),
        "openai_responses": status(401),
        "anthropic_messages": status(401, httpx2),
        "google_genai": status(401, httpx2),
    }
    with endpoint(**refused) as bodies, litellm_served(chat_ok, "vllm.example") as fallback:
        found = find(VLLM)
    assert found.stopped == "the endpoint refused the key"
    assert [(d.result.status, d.result.error) for d in found.detections] == [
        ("failed", "AuthError")
    ] * 4
    assert sum(len(b) for b in bodies.values()) == 4
    assert not found.fallback and fallback == []


def test_a_refused_key_fails_only_that_adapter():
    # an Anthropic address answers 401 to the OpenAI adapters' way of sending the key
    anthropic = Endpoint(
        model="claude-x",
        base_url="https://api.anthropic.com",
        api_key_env="SERVER_KEY",
        provider="anthropic",
    )
    gateway = Endpoint(model="claude-x", base_url="https://gw.example", api_key_env="SERVER_KEY")
    for where in (anthropic, gateway):
        with endpoint(
            openai_chat=status(401),
            openai_responses=status(401),
            anthropic_messages=anthropic_ok,
        ):
            found = find(where)
        assert found.adapters == ("anthropic-messages",)
        assert not found.stopped and not found.fallback
        assert {d.adapter: d.result.error for d in found.detections} == {
            "openai-chat": "AuthError",
            "openai-responses": "AuthError",
            "anthropic-messages": None,
            "google-genai": "ConfigError",
        }


def test_no_fallback_after_a_refused_key():
    with endpoint(openai_chat=status(401)), litellm_served(chat_ok, "vllm.example") as bodies:
        found = find(VLLM)
    assert found.adapters == () and not found.stopped and not found.fallback
    assert bodies == []


def test_the_budget_stops_the_search():
    with endpoint(openai_chat=chat_ok) as bodies:
        found = find(VLLM, budget_tokens=300)
    assert found.detections[0].result.status != "skipped"
    assert found.detections[-1].result.status == "skipped"
    assert "token budget" in found.stopped
    assert not found.fallback
    assert sum(len(b) for b in bodies.values()) == len(found.detections) - 1


def test_a_missing_key_variable_fails_before_anything_is_sent(monkeypatch):
    monkeypatch.delenv("SERVER_KEY")
    with endpoint(openai_chat=chat_ok) as bodies, pytest.raises(ConfigError, match="SERVER_KEY"):
        find(VLLM)
    assert sum(len(b) for b in bodies.values()) == 0


def test_an_adapter_whose_plugin_does_not_load_is_skipped():
    register_adapter(
        "connect-broken",
        adapter="nooa.llm.adapters.openai_chat:OpenAIChatAdapter",
        settings="nooa.llm.adapters.openai_chat:OpenAIChatSettings",
        connect="nooa.no_such_module:Plugin",
    )
    try:
        with endpoint(openai_chat=chat_ok):
            found = find(VLLM, candidates=("connect-broken", "openai-chat"))
    finally:
        unregister("connect-broken")
    broken = found.detections[0]
    assert (broken.adapter, broken.result.status) == ("connect-broken", "invalid")
    assert "no_such_module" in broken.result.detail
    assert found.adapters == ("openai-chat",)


def test_an_adapter_whose_sdk_is_not_installed_is_skipped_with_the_install_hint(monkeypatch):
    """A missing optional SDK fails only that adapter, with the command that installs it."""
    import builtins
    import sys

    real_import = builtins.__import__

    def without_anthropic(name, *args, **kwargs):
        if name == "anthropic" or name.startswith("anthropic."):
            raise ModuleNotFoundError("No module named 'anthropic'", name="anthropic")
        return real_import(name, *args, **kwargs)

    for module in [m for m in sys.modules if m.endswith("adapters.anthropic_messages")]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setattr(builtins, "__import__", without_anthropic)
    with endpoint(openai_chat=chat_ok):
        found = find(VLLM, candidates=("anthropic-messages", "openai-chat"))
    missing = found.detections[0]
    assert (missing.adapter, missing.result.status) == ("anthropic-messages", "invalid")
    assert 'uv add "nooa[anthropic]"' in missing.result.detail
    assert found.adapters == ("openai-chat",)


def test_plan_builds_settings_checks_and_estimate():
    planned = plan("openai-chat", VLLM, {"max_output_tokens": 2048})
    assert planned.settings["max_output_tokens"] == 2048
    assert planned.checks[0].name == "text"
    assert planned.token_estimate == sum(c.token_estimate for c in planned.checks)
    assert planned.plugin.adapter == "openai-chat"
    with pytest.raises(ConfigError, match="unknown adapter"):
        plan("no-such-adapter", VLLM)
    register_adapter(
        "connect-plain",
        adapter="nooa.llm.adapters.openai_chat:OpenAIChatAdapter",
        settings="nooa.llm.adapters.openai_chat:OpenAIChatSettings",
    )
    try:
        with pytest.raises(ConfigError, match="no Connect plugin"):
            plan("connect-plain", VLLM)
    finally:
        unregister("connect-plain")


def test_a_plan_refuses_an_answer_that_names_no_setting():
    with pytest.raises(ConfigError, match="has no setting max_tokens, temprature"):
        plan("openai-chat", VLLM, {"temprature": 0.2, "max_tokens": 5})
    assert plan("openai-chat", VLLM, {"temperature": 0.2}).settings["temperature"] == 0.2
