# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loader with the real adapters: shared HTTP clients and the prompt cache key.

Each test needs its adapter (and its test recordings) and is skipped
without them. Nothing contacts the network: clients are only compared, and
requests go to replaying transports.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from nooa.llm import LLM, ConfigError, Input, LLMRequest, close_llm_connections
from tests.llm.loader_fakes import load_entry

KEY_ENV = "NOOA_TEST_LOADER_KEY"
CAPS = {"reasoning_levels": ["low", "high"]}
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
    if name == "openai-chat":
        recordings = pytest.importorskip("tests.llm.adapters.openai_chat_recordings")
        return recordings.Replay, recordings.completion
    recordings = pytest.importorskip("tests.llm.adapters.openai_responses_recordings")
    return recordings.Replay, recordings.answer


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


def test_anthropic_levels_go_to_effort_by_default() -> None:
    pytest.importorskip("nooa.llm.adapters.anthropic_messages")
    _, model = SDK_ADAPTERS["anthropic-messages"]
    caps = {"reasoning_levels": ["low", "medium", "high"]}
    llm = load_entry(entry("anthropic-messages", model, capabilities=caps), reasoning_level="high")
    assert llm.reasoning_level == "high"
    assert llm._adapter.settings.effort == "high"  # noqa: SLF001 - the test looks under the LLM
    # A listed level that isn't an effort value needs reasoning_settings.
    minimal = {"reasoning_levels": ["minimal", "high"]}
    with pytest.raises(ConfigError, match="reasoning level 'minimal' \\(sent as effort\\)"):
        load_entry(entry("anthropic-messages", model, capabilities=minimal))


def test_anthropic_thinking_budget_above_a_lowered_default_ceiling_fails_at_load() -> None:
    pytest.importorskip("nooa.llm.adapters.anthropic_messages")
    _, model = SDK_ADAPTERS["anthropic-messages"]
    thinking = {"type": "enabled", "budget_tokens": 6000}
    caps = {"max_output_tokens": 4096}
    with pytest.raises(ConfigError, match="budget_tokens must be below max_tokens"):
        load_entry(entry("anthropic-messages", model, thinking=thinking, capabilities=caps))


# ---- LiteLLM adapters: no shared clients, the key where LiteLLM takes it ----


def _litellm(name: str) -> tuple[Any, Any, Any]:
    pytest.importorskip(f"nooa.llm.adapters.{name.replace('-', '_')}")
    replay = pytest.importorskip("tests.llm.adapters.litellm_replay")
    chat = pytest.importorskip("tests.llm.adapters.litellm_chat_recordings")
    if name == "litellm-chat":
        return replay, chat.completion, chat
    responses = pytest.importorskip("tests.llm.adapters.litellm_responses_recordings")
    return replay, responses.response, chat


@pytest.mark.parametrize("name", ["litellm-chat", "litellm-responses"])
async def test_litellm_loads_send_their_own_key_to_openai(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    replay_module, reply, _ = _litellm(name)
    replay = replay_module.Replay([reply(), reply()], "api.openai.com")
    replay_module.install_replay(monkeypatch, replay)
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
    replay_module, _, chat = _litellm(name)
    replay = replay_module.Replay([chat.message()], "api.anthropic.com")
    replay_module.install_replay(monkeypatch, replay)
    llm = load_entry(entry(name, f"anthropic/{chat.ANTHROPIC_MODEL}"))
    await llm.acall(ask())
    assert "prompt_cache_key" not in json.dumps(replay.bodies[0])
