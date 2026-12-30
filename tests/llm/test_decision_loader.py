# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""load_decision_model: entry kinds, settings, requirements, connections and the adapter table."""

from __future__ import annotations

import asyncio

import httpx
import pytest

from nooa.decisions.requests import BooleanQuestion, DecisionRequest
from nooa.llm import (
    LLM,
    ConcurrencyLimiter,
    ConfigError,
    DecisionModel,
    MediaSupport,
    ModelError,
    Need,
    Requirements,
    RetrySettings,
    close_llm_connections,
    load_decision_model,
    load_llm,
)
from nooa.llm.adapters import openai_decisions, systemone_decisions
from nooa.llm.loader import _connections
from nooa.llm.registry import (
    adapter_names,
    adapter_settings_schema,
    adapter_spec,
    load_adapter_classes,
    load_connection_factory,
    register_adapter,
)
from tests.llm.loader_fakes import FakeAdapter, FakeSettings, unregister

ENDPOINT = "https://decision.example/v1/decisions"

JEV = {
    "adapter": "systemone-decisions",
    "model": "typesafe/jev-1.13",
    "endpoint": ENDPOINT,
}
JEV_IMAGES = {
    **JEV,
    "image_transport": "typesafe_multipart",
    "typesafe_danger_zone_images": True,
    "capabilities": {
        "media_input": {"image/png": {"url": False}, "image/jpeg": {"url": False}},
    },
}
LUNA = {"adapter": "openai-decisions", "model": "gpt-6-luna"}

DECISION_ADAPTERS = {
    "systemone-decisions": (
        systemone_decisions,
        "SystemOneDecisionsAdapter",
        "SystemOneDecisionsSettings",
        "endpoint",
    ),
    "openai-decisions": (
        openai_decisions,
        "OpenAIDecisionsAdapter",
        "OpenAIDecisionsSettings",
        "base_url",
    ),
}


@pytest.fixture(autouse=True)
def fresh_connections():
    asyncio.run(close_llm_connections())
    yield
    asyncio.run(close_llm_connections())


@pytest.fixture
def fake_llm():
    register_adapter("fake-llm", adapter=FakeAdapter, settings=FakeSettings)
    yield "fake-llm"
    unregister("fake-llm")


def load(entry, alias="jev", **kwargs) -> DecisionModel:
    return load_decision_model(alias, config={alias: entry}, **kwargs)


# ---- the adapter table ----


@pytest.mark.parametrize("name", sorted(DECISION_ADAPTERS))
def test_decision_rows_name_their_modules(name):
    module, adapter, settings, address = DECISION_ADAPTERS[name]
    spec = adapter_spec(name)
    assert spec.kind == "decision"
    assert spec.adapter == f"{module.__name__}:{adapter}"
    assert spec.settings == f"{module.__name__}:{settings}"
    assert load_adapter_classes(name) == (getattr(module, adapter), getattr(module, settings))
    fields = getattr(module, settings).model_fields
    assert spec.model in fields and spec.endpoint == address and address in fields
    assert adapter_settings_schema(name)["properties"].keys() == fields.keys()
    assert load_connection_factory(name) is module.connection_options


def test_kinds_split_the_table():
    decisions = set(adapter_names("decision"))
    assert decisions == {"systemone-decisions", "openai-decisions"}
    assert not decisions & set(adapter_names("llm"))
    assert set(adapter_names()) == decisions | set(adapter_names("llm"))
    assert adapter_spec("openai-chat").kind == "llm"


def test_register_adapter_takes_a_kind():
    spec = register_adapter(
        "fake-decisions", adapter=FakeAdapter, settings=FakeSettings, kind="decision"
    )
    try:
        assert spec.kind == "decision"
        assert "fake-decisions" in adapter_names("decision")
    finally:
        unregister("fake-decisions")
    with pytest.raises(ValueError, match="kind"):
        register_adapter("fake-x", adapter=FakeAdapter, settings=FakeSettings, kind="chat")


def test_connection_options_are_fresh_httpx_clients():
    options = systemone_decisions.connection_options()
    try:
        assert isinstance(options["http_client"], httpx.AsyncClient)
        assert isinstance(options["sync_http_client"], httpx.Client)
    finally:
        asyncio.run(options["http_client"].aclose())
        options["sync_http_client"].close()


# ---- loading ----


def test_loads_a_systemone_entry():
    model = load(JEV)
    assert isinstance(model, DecisionModel)
    assert model.model == "typesafe/jev-1.13"
    assert model.capabilities.media_input == {}
    assert model._adapter.settings.endpoint == ENDPOINT
    assert model._adapter.settings.image_transport == "json"


def test_loads_an_openai_entry_with_its_default_address():
    model = load(LUNA, alias="luna")
    assert model.model == "gpt-6-luna"
    assert model._adapter.url == "https://api.openai.com/v1/decisions"


def test_image_capabilities_come_from_the_entry():
    model = load(JEV_IMAGES, require=Need.IMAGES)
    assert list(model.capabilities.media_input) == ["image/png", "image/jpeg"]
    assert model.capabilities.media_support("image/jpeg") == MediaSupport(url=False)


def test_unmet_requirements_fail_at_load():
    with pytest.raises(ConfigError, match="images"):
        load(JEV, require=Requirements(Need.IMAGES))
    with pytest.raises(ConfigError, match="tools"):
        load(JEV_IMAGES, require=Need.TOOLS)


def test_settings_at_load_are_merged_and_checked():
    model = load(JEV, timeout=5)
    assert model._adapter.settings.timeout == 5
    with pytest.raises(ConfigError, match="unknown key 'temperature'") as info:
        load(JEV, temperature=0.2)
    assert "allowed keys" in info.value.message and "endpoint" in info.value.message
    # a setting named like the loader's own parameter is just an unknown key
    with pytest.raises(ConfigError, match="unknown key 'entry'") as info:
        load_decision_model("jev", config={"jev": JEV}, entry="x")
    assert "allowed keys" in info.value.message


@pytest.mark.parametrize(
    ("entry", "match"),
    [
        ({**JEV, "api_style": "systemone"}, "unknown key 'api_style'"),
        ({**JEV, "client_type": "decision"}, "unknown key 'client_type'"),
        ({**JEV, "decision_image_transport": "json"}, "unknown key 'decision_image_transport'"),
        ({key: value for key, value in JEV.items() if key != "endpoint"}, "endpoint"),
        ({**JEV, "typesafe_danger_zone_images": True}, "typesafe_multipart"),
        ({**JEV, "image_transport": "auto"}, "image_transport"),
        ({**JEV, "capabilities": {"tools": True}}, "tools"),
        ({**JEV, "capabilities": {"media_input": {"image/png": {}}}}, "json"),
        ({**JEV_IMAGES, "typesafe_danger_zone_images": False}, "typesafe_danger_zone_images"),
        (
            {**LUNA, "capabilities": {"media_input": {"application/pdf": {}}}},
            "media_input application/pdf",
        ),
        ({**JEV, "capabilities": {"reasoning_levels": ["low"]}}, "reasoning_levels"),
        ({**LUNA, "capabilities": {"context_window": 1000}}, "context_window"),
        ({**JEV, "capabilities": {"max_output_tokens": 10}}, "max_output_tokens"),
        ({**JEV, "reasoning_settings": {"low": {}}}, "reasoning_settings"),
        ({"model": "m", "endpoint": ENDPOINT}, "no adapter: key"),
        ({**JEV, "adapter": "nope"}, "unknown adapter 'nope'"),
    ],
)
def test_entry_problems_are_config_errors_naming_the_model(entry, match):
    with pytest.raises(ModelError) as info:
        load(entry)
    assert type(info.value) is ConfigError
    assert info.value.message.startswith("model 'jev':")
    assert match in info.value.message


@pytest.mark.parametrize("key", ["reasoning_level", "max_output_tokens"])
def test_llm_load_settings_are_not_decision_settings(key):
    with pytest.raises(ConfigError, match=f"unknown key '{key}'"):
        load(JEV, **{key: "high" if key != "max_output_tokens" else 10})


def test_unset_key_variable_fails_the_first_decision_not_the_load(monkeypatch):
    monkeypatch.delenv("JEV_TEST_KEY", raising=False)
    model = load({**JEV, "api_key_env": "JEV_TEST_KEY"})
    request = DecisionRequest(state="s", questions={"result": BooleanQuestion("?")})
    with pytest.raises(ModelError) as info:
        model.decide(request)
    assert type(info.value) is ConfigError  # not retried, not changed
    assert "JEV_TEST_KEY" in info.value.message


# ---- one loader per kind ----


def test_load_llm_refuses_a_decision_entry():
    with pytest.raises(ConfigError) as info:
        load_llm("jev", config={"jev": JEV})
    message = info.value.message
    assert "systemone-decisions is a decision adapter" in message
    assert "load_decision_model('jev')" in message


def test_load_decision_model_refuses_an_llm_entry(fake_llm):
    entry = {"adapter": fake_llm, "model": "m-1"}
    with pytest.raises(ConfigError) as info:
        load_decision_model("chat", config={"chat": entry})
    message = info.value.message
    assert "fake-llm is an LLM adapter" in message and "load_llm('chat')" in message
    assert isinstance(load_llm("chat", config={"chat": entry}), LLM)


def test_config_files_hold_both_kinds(tmp_path, fake_llm):
    path = tmp_path / "model_config.yaml"
    path.write_text(
        "models:\n"
        "  chat: {adapter: fake-llm, model: m-1}\n"
        "  jev:\n"
        "    adapter: systemone-decisions\n"
        "    model: typesafe/jev-1.13\n"
        f"    endpoint: {ENDPOINT}\n"
        "    typesafe_danger_zone_images: false\n",
        encoding="utf-8",
    )
    assert load_decision_model("jev", config=path).model == "typesafe/jev-1.13"
    assert load_llm("chat", config=path).model == "m-1"


def test_missing_alias_lists_the_configured_models():
    with pytest.raises(ConfigError, match="configured models: jev"):
        load_decision_model("other", config={"jev": JEV})


# ---- shared behavior ----


def test_retry_and_limiter_reach_the_model():
    limiter = ConcurrencyLimiter(2)
    retry = RetrySettings(max_retries=1)
    model = load(JEV, retry=retry, limiter=limiter)
    assert model._retry is retry
    assert model._limiter is limiter
    assert model._limiter_key == f"systemone-decisions|{ENDPOINT}|typesafe/jev-1.13"
    assert load(JEV)._limiter is None


def test_limiter_key_holds_no_secret(monkeypatch):
    monkeypatch.setenv("JEV_TEST_KEY", "secret")
    model = load({**JEV, "api_key_env": "JEV_TEST_KEY"}, limiter=ConcurrencyLimiter(1))
    assert "secret" not in model._limiter_key and "JEV_TEST_KEY" not in model._limiter_key


def test_an_endpoint_the_model_can_not_read_is_a_config_failure():
    with pytest.raises(ModelError) as info:
        load({**JEV, "endpoint": "https://["}, limiter=ConcurrencyLimiter(1))
    assert type(info.value) is ConfigError
    assert info.value.message.startswith("model 'jev': the decision model could not be built: ")


def test_a_keyword_given_as_none_is_not_given():
    model = load({**JEV, "timeout": 5.0}, timeout=None, api_key_env=None)
    assert model._adapter.settings.timeout == 5.0


def test_another_key_variable_gets_its_own_connections_and_limiter_key(monkeypatch):
    monkeypatch.setenv("JEV_TEST_KEY", "secret")
    limiter = ConcurrencyLimiter(1)
    first = load(JEV, limiter=limiter)
    keyed = load({**JEV, "api_key_env": "JEV_TEST_KEY"}, limiter=limiter)
    assert keyed._adapter._http_client is not first._adapter._http_client
    assert keyed._limiter_key != first._limiter_key


def test_loads_for_one_endpoint_share_connections_until_closed():
    first = load(JEV)
    again = load(JEV, timeout=3)
    other = load({**JEV, "endpoint": "https://other.example/decisions"})
    assert first._adapter._http_client is again._adapter._http_client
    assert first._adapter._sync_http_client is again._adapter._sync_http_client
    assert other._adapter._http_client is not first._adapter._http_client
    assert len(_connections) == 2
    client = first._adapter._http_client
    asyncio.run(close_llm_connections())
    assert client.is_closed and first._adapter._sync_http_client.is_closed
    assert not _connections
    assert load(JEV)._adapter._http_client is not client


def test_loading_never_contacts_the_endpoint(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("loading must not send")

    monkeypatch.setattr(httpx.AsyncClient, "send", refuse)
    monkeypatch.setattr(httpx.Client, "send", refuse)
    load(JEV_IMAGES)
    load(LUNA, alias="luna")


def test_a_loaded_model_decides_through_the_cached_clients(monkeypatch):
    seen = []

    def connections():
        transport = httpx.MockTransport(
            lambda request: (
                seen.append(request)
                or httpx.Response(200, json={"answers": {"result": {"noul": 0.25}}})
            )
        )
        return {
            "http_client": httpx.AsyncClient(transport=transport),
            "sync_http_client": httpx.Client(transport=transport),
        }

    monkeypatch.setattr(systemone_decisions, "connection_options", connections)
    from nooa.decisions.requests import BooleanAnswer, BooleanQuestion, DecisionRequest

    model = load(JEV)
    request = DecisionRequest(state="s", questions={"result": BooleanQuestion("?")})
    assert model.decide(request).answers["result"] == BooleanAnswer(0.25)
    assert asyncio.run(model.adecide(request)).answers["result"] == BooleanAnswer(0.25)
    assert [str(r.url) for r in seen] == [ENDPOINT, ENDPOINT]
