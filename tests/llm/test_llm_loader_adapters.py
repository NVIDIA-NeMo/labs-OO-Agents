# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loader with the real adapters: shared HTTP clients and the prompt cache key.

Each test needs its adapter and is skipped without it; once the adapter
imports, its test helpers must import too. Nothing contacts the network: clients are only compared, and
requests go to replaying transports.
"""

from __future__ import annotations

import asyncio
import importlib
import json
from typing import Any

import pytest

from nooa.llm import (
    LLM,
    ConcurrencyLimiter,
    ConfigError,
    Input,
    LLMRequest,
    close_llm_connections,
)
from nooa.llm.registry import load_adapter_classes
from tests.llm.loader_fakes import load_entry

KEY_ENV = "NOOA_TEST_LOADER_KEY"
CAPS = {"reasoning_levels": ["low", "high"], "max_output_tokens": 8192}
SDK_ADAPTERS = {
    "openai-chat": ("openai_chat", "gpt-4.1-mini"),
    "openai-responses": ("openai_responses", "gpt-5-mini"),
    "anthropic-messages": ("anthropic_messages", "claude-sonnet-4-6"),
}


@pytest.fixture(autouse=True)
def _key_and_fresh_connections(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(KEY_ENV, "sk-test")
    yield
    asyncio.run(close_llm_connections())


def entry(adapter: str, model: str, **extra: Any) -> dict[str, Any]:
    return {
        "adapter": adapter,
        "model": model,
        "api_key_env": KEY_ENV,
        "capabilities": CAPS,
        **extra,
    }


def sdk_clients(llm: LLM) -> tuple[Any, Any]:
    """The HTTP clients under the SDK clients of an SDK adapter."""
    adapter = llm._adapter  # noqa: SLF001 - the test looks under the LLM
    return adapter._client._client, adapter._sync_client._client  # noqa: SLF001


def ask() -> LLMRequest:
    return LLMRequest(turns=[Input(parts=["Say hello."])])


def adapter_helpers(name: str) -> Any:
    """The test helpers of adapter ``name``; the test skips when the adapter is absent.

    Only the adapter is optional: a missing helper module fails the test.
    """
    module_name = name.replace("-", "_")
    pytest.importorskip(f"nooa.llm.adapters.{module_name}")
    return importlib.import_module(f"tests.llm.adapters.{module_name}_test_helpers")


# ---- SDK adapters: shared clients ----


@pytest.mark.parametrize("name", sorted(SDK_ADAPTERS))
def test_loads_with_other_settings_share_the_sdk_clients(name: str) -> None:
    module_name, model = SDK_ADAPTERS[name]
    module = pytest.importorskip(f"nooa.llm.adapters.{module_name}")
    first = load_entry(entry(name, model), reasoning_level="low")
    second = load_entry(entry(name, model), reasoning_level="high")
    shared = sdk_clients(first)
    assert sdk_clients(second)[0] is shared[0] and sdk_clients(second)[1] is shared[1]
    defaults = module.connection_options()
    try:
        assert type(shared[0]) is type(defaults["http_client"])
        assert type(shared[1]) is type(defaults["sync_http_client"])
    finally:
        asyncio.run(defaults["http_client"].aclose())
        defaults["sync_http_client"].close()
    other = load_entry(entry(name, model, base_url="https://gateway.example/v1"))
    assert sdk_clients(other)[0] is not shared[0]
    assert sdk_clients(other)[1] is not shared[1]


@pytest.mark.parametrize("name", sorted(SDK_ADAPTERS))
def test_entries_with_other_default_headers_get_their_own_sdk_clients(name: str) -> None:
    module_name, model = SDK_ADAPTERS[name]
    pytest.importorskip(f"nooa.llm.adapters.{module_name}")
    headers = {"X-Tenant": "a", "X-Title": "t"}
    first = load_entry(entry(name, model, default_headers=headers))
    same = load_entry(entry(name, model, default_headers=dict(reversed(headers.items()))))
    other = load_entry(entry(name, model, default_headers={**headers, "X-Tenant": "b"}))
    assert sdk_clients(same) == sdk_clients(first)
    assert sdk_clients(other)[0] is not sdk_clients(first)[0]
    assert sdk_clients(other)[1] is not sdk_clients(first)[1]


ALL_ADAPTERS = (
    "openai-chat",
    "openai-responses",
    "anthropic-messages",
    "litellm-chat",
    "litellm-responses",
)


@pytest.mark.parametrize("name", ALL_ADAPTERS)
def test_each_adapter_declares_connection_settings_it_has(name: str) -> None:
    pytest.importorskip(f"nooa.llm.adapters.{name.replace('-', '_')}")
    adapter_class, settings = load_adapter_classes(name)
    declared = adapter_class.connection_settings
    assert declared and "api_key_env" in declared
    assert set(declared) <= set(settings.model_fields)


@pytest.mark.parametrize("name", ALL_ADAPTERS)
def test_a_declared_setting_separates_the_limiter_key_an_undeclared_one_does_not(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    pytest.importorskip(f"nooa.llm.adapters.{name.replace('-', '_')}")
    monkeypatch.setenv("NOOA_TEST_LOADER_OTHER_KEY", "sk-other")
    model = SDK_ADAPTERS.get(name, ("", "openai/gpt-4.1-mini"))[1]
    limiter = ConcurrencyLimiter(1)
    first = load_entry(entry(name, model), limiter=limiter)
    same = load_entry(entry(name, model, timeout=30.0), limiter=limiter)
    other = load_entry(
        entry(name, model, api_key_env="NOOA_TEST_LOADER_OTHER_KEY"), limiter=limiter
    )
    assert same._limiter_key == first._limiter_key  # noqa: SLF001
    assert other._limiter_key != first._limiter_key  # noqa: SLF001
    assert "NOOA_TEST_LOADER" not in other._limiter_key  # noqa: SLF001


@pytest.mark.parametrize("name", sorted(SDK_ADAPTERS))
def test_close_closes_the_shared_sdk_clients(name: str) -> None:
    module_name, model = SDK_ADAPTERS[name]
    pytest.importorskip(f"nooa.llm.adapters.{module_name}")
    old = sdk_clients(load_entry(entry(name, model)))
    asyncio.run(close_llm_connections())
    assert old[0].is_closed and old[1].is_closed
    new = sdk_clients(load_entry(entry(name, model)))
    assert new[0] is not old[0] and not new[0].is_closed


# ---- OpenAI adapters: the prompt cache key in the request body ----


def _openai_replay(name: str) -> tuple[Any, Any]:
    helpers = adapter_helpers(name)
    if name == "openai-chat":
        return helpers.Replay, helpers.completion
    return helpers.Replay, helpers.answer


@pytest.mark.parametrize("name", ["openai-chat", "openai-responses"])
async def test_each_adapter_sends_its_own_prompt_cache_key(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    module_name, model = SDK_ADAPTERS[name]
    module = pytest.importorskip(f"nooa.llm.adapters.{module_name}")
    replay_class, reply = _openai_replay(name)
    replay = replay_class([reply() for _ in range(4)])
    monkeypatch.setattr(
        module,
        "connection_options",
        lambda: {"http_client": replay.async_client(), "sync_http_client": replay.sync_client()},
    )
    first = load_entry(entry(name, model), reasoning_level="low")
    second = load_entry(entry(name, model), reasoning_level="high")
    named = load_entry(entry(name, model), prompt_cache_key="agent-7")
    assert sdk_clients(first) == sdk_clients(second) == sdk_clients(named)
    await first.acall(ask())
    second.call(ask())
    await named.acall(ask())
    first.call(ask())
    keys = [body["prompt_cache_key"] for body in replay.bodies]
    assert keys[0] == keys[3] and keys[0] != keys[1]
    assert keys[2] == "agent-7"


# ---- reasoning levels with the real adapters ----


async def test_openai_chat_on_off_levels_send_their_extra_body(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A vLLM-style model whose levels are chat template switches, not reasoning_effort values.
    module = pytest.importorskip("nooa.llm.adapters.openai_chat")
    replay_class, reply = _openai_replay("openai-chat")
    replay = replay_class([reply(), reply()])
    monkeypatch.setattr(
        module,
        "connection_options",
        lambda: {"http_client": replay.async_client(), "sync_http_client": replay.sync_client()},
    )
    qwen = entry(
        "openai-chat",
        "Qwen/Qwen3-32B",
        base_url="http://localhost:8000/v1",
        reasoning_settings={
            "off": {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
            "on": {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
        },
        capabilities={"reasoning_levels": ["off", "on"]},
    )
    on = load_entry(qwen, reasoning_level="on")
    off = load_entry(qwen, reasoning_level="off")
    assert (on.reasoning_level, off.reasoning_level) == ("on", "off")
    await on.acall(ask())
    await off.acall(ask())
    assert [body["chat_template_kwargs"] for body in replay.bodies] == [
        {"enable_thinking": True},
        {"enable_thinking": False},
    ]
    assert all("reasoning_effort" not in body for body in replay.bodies)


def test_anthropic_levels_are_checked_against_the_capabilities() -> None:
    pytest.importorskip("nooa.llm.adapters.anthropic_messages")
    _, model = SDK_ADAPTERS["anthropic-messages"]
    caps = {"reasoning_levels": ["low", "medium", "high"], "max_output_tokens": 8192}
    llm = load_entry(entry("anthropic-messages", model, capabilities=caps), reasoning_level="high")
    assert llm.reasoning_level == "high"
    with pytest.raises(ConfigError, match="reasoning_level 'max' is not one of low, medium, high"):
        load_entry(entry("anthropic-messages", model, capabilities=caps), reasoning_level="max")


# ---- LiteLLM adapters: no shared clients, the key where LiteLLM takes it ----


def _litellm(name: str) -> tuple[Any, Any]:
    """The adapter's test helpers and its OpenAI reply."""
    helpers = adapter_helpers(name)
    if name == "litellm-chat":
        return helpers, helpers.completion
    return helpers, helpers.response


@pytest.mark.parametrize("name", ["litellm-chat", "litellm-responses"])
async def test_litellm_loads_send_their_own_key_to_openai(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers, reply = _litellm(name)
    replay = helpers.Replay([reply(), reply()], "api.openai.com")
    helpers.install_replay(monkeypatch, replay)
    first = load_entry(entry(name, "openai/gpt-4.1-mini"))
    second = load_entry(entry(name, "openai/gpt-4.1-mini"), prompt_cache_key="agent-7")
    assert first._adapter._prompt_cache_key  # noqa: SLF001 - its own key
    await first.acall(ask())
    await second.acall(ask())
    assert replay.bodies[0]["prompt_cache_key"] == first._adapter._prompt_cache_key  # noqa: SLF001
    assert replay.bodies[1]["prompt_cache_key"] == "agent-7"


@pytest.mark.parametrize("name", ["litellm-chat", "litellm-responses"])
async def test_litellm_sends_no_key_to_anthropic(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    helpers, _ = _litellm(name)
    replay = helpers.Replay([helpers.message()], "api.anthropic.com")
    helpers.install_replay(monkeypatch, replay)
    llm = load_entry(entry(name, f"anthropic/{helpers.ANTHROPIC_MODEL}"))
    await llm.acall(ask())
    assert "prompt_cache_key" not in json.dumps(replay.bodies[0])
