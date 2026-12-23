# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model listings and published facts: GET-only, exact ids, bounded, no key echoed."""

from __future__ import annotations

import copy
from typing import Any

import httpx
import pytest

from nooa.llm import connect
from nooa.llm.connect import ModelFacts, _fixtures, _metadata, model_facts

SOURCE = "https://catalogue.example/available"


def mock_http(monkeypatch: pytest.MonkeyPatch, handle: Any) -> None:
    """Every ``httpx.AsyncClient`` answers through ``handle``; nothing leaves the process."""
    original = httpx.AsyncClient.__init__

    def init(self: httpx.AsyncClient, **kwargs: Any) -> None:
        kwargs["transport"] = httpx.MockTransport(handle)
        kwargs["trust_env"] = False
        original(self, **kwargs)

    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)


# ---- presets and addresses ----


def test_presets_name_adapters():
    from nooa.llm.registry import adapter_spec

    for preset in connect.PROVIDERS.values():
        assert adapter_spec(preset.adapter).kind == "llm"
    assert connect.PROVIDERS["openai"].adapter == "openai-responses"
    assert connect.PROVIDERS["nvidia"].adapter == "openai-chat"


@pytest.mark.parametrize(
    "endpoint,expected",
    [
        ("https://api.test/v1/", "https://api.test/v1"),
        ("https://api.test/v1/models", "https://api.test/v1"),
        ("http://localhost:8000/v1/models/", "http://localhost:8000/v1"),
    ],
)
def test_normalize_endpoint(endpoint, expected):
    assert connect.normalize_endpoint(endpoint) == expected


@pytest.mark.parametrize(
    "endpoint",
    ["ftp://api.test", "https://user:pw@api.test", "https://api.test?x=1", "http://remote.test"],
)
def test_normalize_endpoint_rejects_unsafe_urls(endpoint):
    with pytest.raises(ValueError):
        connect.normalize_endpoint(endpoint)


# ---- discover ----


@pytest.mark.parametrize("listing", ["openai", "anthropic"])
async def test_discover_falls_back_to_v1_for_a_root_and_uses_the_given_key(monkeypatch, listing):
    requests = []

    def handle(request):
        requests.append(request)
        if request.url.path == "/models":
            return httpx.Response(404)
        assert request.url.path == "/v1/models"
        header = "x-api-key" if listing == "anthropic" else "authorization"
        assert request.headers[header].endswith("temporary-secret")
        return httpx.Response(200, json={"data": [{"id": "model-b"}, {"id": "model-a"}]})

    mock_http(monkeypatch, handle)
    found = await connect.discover("https://api.test", listing=listing, api_key="temporary-secret")
    assert found.base_url == "https://api.test/v1"
    assert [model["id"] for model in found.models] == ["model-a", "model-b"]
    assert found.request_count == len(requests) == 2
    assert "temporary-secret" not in repr(found)


async def test_discovery_auth_failure_is_structured_and_does_not_retry(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(401, text="echo-secret")

    mock_http(monkeypatch, handle)
    with pytest.raises(connect.DiscoveryError) as error:
        await connect.discover("https://api.test", api_key="echo-secret")
    assert error.value.status_code == 401
    assert "echo-secret" not in str(error.value)
    assert len(calls) == 1


async def test_discover_anthropic_pagination_and_optional_auth(monkeypatch):
    calls = []

    def handle(request):
        calls.append(request)
        assert "authorization" not in request.headers
        assert "x-api-key" not in request.headers
        assert request.headers["anthropic-version"] == "2023-06-01"
        if "after_id" not in request.url.params:
            return httpx.Response(
                200, json={"data": [{"id": "a"}], "has_more": True, "last_id": "a"}
            )
        assert request.url.params["after_id"] == "a"
        return httpx.Response(200, json={"data": [{"id": "b"}], "has_more": False})

    mock_http(monkeypatch, handle)
    found = await connect.discover("http://localhost:8000/v1/models", listing="anthropic")
    assert found.base_url == "http://localhost:8000/v1"
    assert len(found.models) == len(calls) == 2


@pytest.mark.parametrize(
    "payload,message",
    [
        ({"data": [{"id": "a"}, {"id": "a"}]}, "duplicate"),
        ({"data": [{"id": ""}, {"name": "x"}]}, "no usable model IDs"),
        ({"models": []}, "data list"),
    ],
)
async def test_discover_rejects_bad_listings(monkeypatch, payload, message):
    mock_http(monkeypatch, lambda request: httpx.Response(200, json=payload))
    with pytest.raises(connect.DiscoveryError, match=message):
        await connect.discover("https://api.test/v1")


async def test_discover_keeps_input_and_context_distinct(monkeypatch):
    listed = {"id": "model", "max_input_tokens": 100000, "context_window": 120000}
    mock_http(
        monkeypatch,
        lambda request: httpx.Response(
            200, json={"data": [{**listed, "max_output_tokens": 16000}]}
        ),
    )
    found = await connect.discover("https://models.example/v1")
    assert found.models[0]["max_input_tokens"] == 100000
    assert found.models[0]["context_window"] == 120000
    facts = model_facts("model", endpoint_model=found.models[0])
    assert facts.context_window == 100000
    assert facts.max_input_tokens == 100000
    assert facts.max_output_tokens == 16000
    assert facts.sources["context_window"] == "endpoint_input_limit"


async def test_listing_url_is_read_once_and_kept_as_the_source(monkeypatch):
    sent = []

    def handle(request):
        sent.append(request)
        assert request.method == "GET"
        assert str(request.url).split("?")[0] == SOURCE
        return httpx.Response(200, json={"data": [{"id": "model", "max_input_tokens": 12345}]})

    mock_http(monkeypatch, handle)
    found = await connect.discover("https://inference.example/v1/", models_url=SOURCE)
    assert found.models_url == SOURCE
    assert found.base_url == "https://inference.example/v1"
    assert "media_source" not in found.models[0]
    facts = model_facts("model", endpoint_model=found.models[0], source=found.models_url)
    assert facts.context_window == 12345
    assert facts.source == SOURCE
    assert len(sent) == 1


# ---- catalogue ----


async def test_catalogue_keeps_only_known_fields(monkeypatch):
    def handle(request):
        assert request.method == "GET"
        assert str(request.url).split("?")[0] == _metadata.CATALOGUE_URL
        assert request.url.params.get("output_modalities") == "text,decisions"
        assert "authorization" not in request.headers
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "vendor/model",
                        "context_length": 9876,
                        "input_modalities": ["image"],
                        "endpoint_limits": {"url": "https://forged.example/models"},
                        "limit_sources": {"context_length": "endpoint"},
                        "media_source": "https://forged.example/models",
                        "media_model_id": "neighbour",
                    }
                ]
            },
        )

    mock_http(monkeypatch, handle)
    record = (await connect.catalogue())[0]
    assert "endpoint_limits" not in record
    assert "limit_sources" not in record
    assert "media_model_id" not in record
    assert record["media_source"] == _metadata.CATALOGUE_URL
    facts = model_facts("vendor/model", catalogue=record)
    assert facts.context_window == 9876
    assert facts.sources["context_window"] == "catalogue"
    assert facts.media == ("image",)


async def test_catalogue_missing_data_is_a_contract_error(monkeypatch):
    mock_http(monkeypatch, lambda request: httpx.Response(200, json={}))
    with pytest.raises(ValueError, match="model"):
        await connect.catalogue()


# ---- matching ----


def test_match_models_prefers_exact_then_last_segment():
    listed = [{"id": "vendor/Model-1"}, {"id": "other/model.1"}, {"id": "unrelated"}]
    assert [m["id"] for m in connect.match_models("vendor/model_1", listed)] == [
        "vendor/Model-1",
        "other/model.1",
    ]


def test_fuzzy_match_finds_a_gateway_routed_model_by_its_catalogue_name():
    listed = [
        {"id": "anthropic/claude-opus-5"},
        {"id": "anthropic/claude-opus-4.5"},
        {"id": "openai/gpt-5.6"},
        {"id": "google/gemini-3-pro"},
    ]
    assert connect.match_models("aws/anthropic/bedrock-claude-opus-5", listed) == []
    ids = [
        m["id"] for m in _metadata.fuzzy_match_models("aws/anthropic/bedrock-claude-opus-5", listed)
    ]
    assert "anthropic/claude-opus-5" in ids
    assert len(ids) <= 3
    assert "openai/gpt-5.6" not in ids
    assert "google/gemini-3-pro" not in ids


def test_fuzzy_match_returns_nothing_below_the_cutoff():
    listed = [{"id": "openai/gpt-5.6"}, {"id": "google/gemini-3-pro"}]
    assert _metadata.fuzzy_match_models("totally-unrelated-vendor/made-up-model", listed) == []


# ---- facts: endpoint over catalogue, exact ids, route-scoped deployment limits ----

CATALOGUE = {
    "id": "vendor/model",
    "context_length": 200000,
    "top_provider": {"max_completion_tokens": 180000},
}


@pytest.mark.parametrize(
    "endpoint,window,ceiling,source",
    [
        (
            {"max_input_tokens": 100000, "max_output_tokens": 16000},
            100000,
            16000,
            "endpoint_input_limit",
        ),
        ({"context_window": 120000, "max_output_tokens": 24000}, 120000, 24000, "endpoint"),
        ({"max_input_tokens": 100000}, 100000, None, "endpoint_input_limit"),
        ({"max_input_tokens": True, "max_output_tokens": -1}, 200000, None, "catalogue"),
    ],
)
def test_endpoint_limits_win_over_the_catalogue(endpoint, window, ceiling, source):
    before = copy.deepcopy(CATALOGUE)
    facts = model_facts(
        "vendor/model",
        base_url="https://models.example/v1",
        catalogue=CATALOGUE,
        endpoint_model={"id": "vendor/model", **endpoint},
    )
    assert facts.context_window == window
    assert facts.max_output_tokens == ceiling
    assert facts.sources["context_window"] == source
    assert CATALOGUE == before


MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
PUBLIC = {
    "id": MODEL,
    "context_length": 262144,
    "top_provider": {"context_length": 202800, "max_completion_tokens": 182520},
    "reasoning": {"supported_efforts": ["low", "high"]},
}


@pytest.mark.parametrize(
    "base",
    [
        "https://integrate.api.nvidia.com/v1",
        "https://api.openai.com/v1",
        "https://inference-api.nvidia.com/v1",
        None,
    ],
)
def test_other_routes_use_the_general_context_not_openrouter_deployment_limits(base):
    before = copy.deepcopy(PUBLIC)
    facts = model_facts(MODEL, base_url=base, catalogue=PUBLIC)
    assert facts.context_window == 262144
    assert facts.max_output_tokens is None
    assert facts.reasoning_levels == ()
    assert PUBLIC == before


def test_the_openrouter_route_uses_its_deployment_limits_and_efforts():
    facts = model_facts(MODEL, base_url="https://openrouter.ai/api/v1/", catalogue=PUBLIC)
    assert facts.context_window == 202800
    assert facts.max_output_tokens == 182520
    assert facts.reasoning_levels == ("low", "high")
    assert facts.sources == {
        "context_window": "catalogue",
        "max_output_tokens": "catalogue",
        "reasoning_levels": "catalogue",
    }


def test_a_catalogue_record_for_another_id_keeps_openrouter_deployment_limits_out():
    facts = model_facts(
        "openrouter/alias", base_url="https://openrouter.ai/api/v1", catalogue=PUBLIC
    )
    assert facts.context_window == 262144
    assert facts.max_output_tokens is None


def test_native_reported_limits_win_on_a_native_route():
    facts = model_facts(
        MODEL,
        base_url="https://integrate.api.nvidia.com/v1",
        catalogue=PUBLIC,
        endpoint_model={"id": MODEL, "context_window": 131072, "max_output_tokens": 8192},
    )
    assert (facts.context_window, facts.max_output_tokens) == (131072, 8192)
    assert facts.model_id == MODEL


@pytest.mark.parametrize("catalogue", [None, {"id": "mapped/model", "context_length": 9876}])
def test_a_record_for_another_model_contributes_no_limits_or_media(catalogue):
    facts = model_facts(
        "requested",
        catalogue=catalogue,
        endpoint_model={
            "id": "neighbour",
            "context_window": 99999,
            "max_output_tokens": 99999,
            "input_modalities": ["image"],
        },
    )
    assert facts.context_window == (9876 if catalogue else None)
    assert facts.max_output_tokens is None
    assert facts.media is None


def test_a_record_without_an_id_is_not_trusted():
    facts = model_facts("model", endpoint_model={"context_window": 12345})
    assert facts == ModelFacts()


def test_unknown_limits_stay_unknown():
    facts = model_facts("model", endpoint_model={"id": "model"})
    assert facts.context_window is None
    assert facts.max_output_tokens is None
    assert facts.media is None
    assert facts.model_id == "model"


def test_endpoint_media_replace_the_catalogue_media():
    facts = model_facts(
        "vendor/model",
        catalogue={"id": "vendor/model", "input_modalities": ["text", "image", "audio"]},
        endpoint_model={"id": "vendor/model", "input_modalities": ["text", "file"]},
    )
    assert facts.media == ()
    assert facts.input_modalities == ("text", "file")
    assert facts.sources["media"] == "endpoint"


@pytest.mark.parametrize(
    "record,expected",
    [
        ({"id": "m"}, None),
        ({"id": "m", "input_modalities": ["text"]}, ()),
        ({"id": "m", "architecture": {"input_modalities": ["text", "image", "file"]}}, ("image",)),
        (
            {"id": "m", "input_modalities": ["image", "video", "audio"]},
            ("image", "audio", "video"),
        ),
        (
            {
                "id": "m",
                "input_modalities": ["image"],
                "capabilities": {
                    "image_input": {"supported": False},
                    "pdf_input": {"supported": True},
                },
            },
            ("pdf",),
        ),
    ],
)
def test_media_kinds(record, expected):
    assert _metadata.media_kinds(record) == expected


def test_anthropic_effort_levels_come_from_the_listing_record():
    record = {
        "id": "claude",
        "capabilities": {
            "thinking": {
                "supported": True,
                "types": {"adaptive": {"supported": True}, "disabled": {"supported": True}},
            },
            "effort": {
                "supported": True,
                "low": {"supported": True},
                "high": {"supported": True},
                "max": {"supported": False},
            },
            "ignored": {"supported": True},
        },
    }
    from nooa.llm.connect._metadata import listing_facts

    facts = model_facts("claude", endpoint_model=listing_facts(record))
    assert facts.reasoning_levels == ("low", "high")
    assert facts.reasoning["thinking"]["types"]["disabled"] == {"supported": True}
    assert "ignored" not in facts.reasoning


# ---- bound_context_window ----


@pytest.mark.parametrize(
    "server,effective,source",
    [
        ({"id": "model", "max_input_tokens": 64000}, 64000, "endpoint_input_limit"),
        ({"id": "model", "context_window": 100000}, 100000, "endpoint"),
        ({"id": "model", "context_window": 200000}, 128000, "user"),
        ({"id": "other", "context_window": 1000}, 128000, "user"),
        (None, 128000, "user"),
    ],
)
def test_bound_context_window_only_lowers_for_the_same_model(server, effective, source):
    bound = _metadata.bound_context_window(128000, model="model", endpoint_model=server)
    assert bound == {"declared": 128000, "effective": effective, "effective_source": source}


@pytest.mark.parametrize("declared", [0, -1, True, 1.5])
def test_bound_context_window_rejects_bad_values(declared):
    with pytest.raises(ValueError):
        _metadata.bound_context_window(declared, model="model")


# ---- server_details (listing, OpenRouter, LiteLLM) ----

LITELLM_MODEL = "nvidia/alexwortega/openjev-4b"
BASE = "https://inference-api.nvidia.com/v1"
SCHEMA = {
    "openapi": "3.1.0",
    "info": {"title": "LiteLLM API", "version": "1.105.1"},
    "paths": {
        "/model_group/info": {
            "get": {
                "parameters": [{"name": "model_group", "in": "query", "schema": {"type": "string"}}]
            }
        }
    },
    "servers": [{"url": "https://evil.test"}],
}
GROUP = {
    "model_group": LITELLM_MODEL,
    "mode": "chat",
    "max_input_tokens": None,
    "max_output_tokens": None,
    "supported_openai_params": [],
    "supported_reasoning_efforts": ["low", "high"],
    "supports_vision": False,
    "litellm_params": {"api_key": "private-config", "api_base": "https://evil.test"},
}


def litellm_server(monkeypatch, *, group=None, schema=None, listing=None):
    calls = []

    def handle(request):
        calls.append(request)
        assert request.method == "GET"
        if request.url.path == "/v1/models":
            assert request.headers["authorization"] == "Bearer work-key"
            return httpx.Response(
                200,
                json={
                    "data": listing
                    or [
                        {
                            "id": LITELLM_MODEL,
                            "max_input_tokens": 1048576,
                            "max_output_tokens": 128000,
                        }
                    ]
                },
            )
        if request.url.path == "/openapi.json":
            assert "authorization" not in request.headers
            return httpx.Response(200, json=SCHEMA if schema is None else schema)
        assert request.url.path == "/model_group/info"
        assert request.url.params["model_group"] == LITELLM_MODEL
        assert request.headers["authorization"] == "Bearer work-key"
        return httpx.Response(200, json={"data": [GROUP if group is None else group]})

    mock_http(monkeypatch, handle)
    return calls


async def test_server_details_reuses_the_listing_and_reads_the_litellm_group(monkeypatch):
    calls = litellm_server(monkeypatch)
    listing = await connect.discover(BASE, api_key="work-key")
    before = copy.deepcopy(listing)
    details = await connect.server_details(
        BASE, LITELLM_MODEL, listing=listing, api_key="work-key", litellm=True
    )
    assert listing == before
    assert details.requests == 2 and len(calls) == 3
    assert details.model["max_input_tokens"] == 1048576
    assert details.model["supported_reasoning_efforts"] == ["low", "high"]
    group = details.records[-1]
    assert group["source"] == "https://inference-api.nvidia.com/model_group/info"
    assert group["product"] == {"title": "LiteLLM API", "version": "1.105.1"}
    assert group["facts"]["supports_vision"] is False
    assert "private-config" not in repr(details) and "evil.test" not in repr(details)
    facts = model_facts(LITELLM_MODEL, base_url=BASE, endpoint_model=details.model)
    assert facts.context_window == 1048576
    assert facts.max_output_tokens == 128000
    assert facts.reasoning_levels == ("low", "high")


@pytest.mark.parametrize(
    "values,expected",
    [
        ({"max_input_tokens": 2000000, "max_output_tokens": 256000}, (1048576, 128000)),
        ({"max_input_tokens": 60000, "max_output_tokens": 8000}, (60000, 8000)),
        ({"max_input_tokens": 16385.0, "max_output_tokens": 4096.0}, (16385, 4096)),
        ({"max_input_tokens": True, "max_output_tokens": "123"}, (1048576, 128000)),
        ({"max_input_tokens": 0, "max_output_tokens": -1}, (1048576, 128000)),
    ],
)
async def test_group_limits_only_tighten(monkeypatch, values, expected):
    calls = litellm_server(monkeypatch, group={**GROUP, **values})
    details = await connect.server_details(BASE, LITELLM_MODEL, api_key="work-key", litellm=True)
    assert (details.model["max_input_tokens"], details.model["max_output_tokens"]) == expected
    assert len(calls) == details.requests == 3


async def test_a_server_that_is_not_litellm_sends_no_key_to_the_group(monkeypatch):
    calls = litellm_server(monkeypatch, schema={"openapi": "3.1.0", "info": {"title": "Other"}})
    details = await connect.server_details(BASE, LITELLM_MODEL, api_key="work-key", litellm=True)
    assert [request.url.path for request in calls] == ["/v1/models", "/openapi.json"]
    assert details.requests == 2
    assert "LiteLLM" in details.notices[0]


async def test_a_refused_listing_is_a_notice_and_echoes_no_key(monkeypatch):
    mock_http(monkeypatch, lambda request: httpx.Response(403, text="work-key"))
    details = await connect.server_details(BASE, "model", api_key="work-key")
    assert details.model == {"id": "model"}
    assert details.notices == ("Model discovery returned HTTP 403",)
    assert details.requests == 1


async def test_a_listing_from_another_connection_is_refused():
    listing = connect.Discovery(
        "https://other.test/v1", ({"id": "m"},), "https://other.test/v1/models"
    )
    with pytest.raises(ValueError, match="different connection"):
        await connect.server_details(BASE, "m", listing=listing)


async def test_a_listing_url_on_another_origin_needs_an_explicit_listing_key():
    with pytest.raises(ValueError, match="explicit listing key"):
        await connect.server_details(BASE, "m", api_key="work-key", models_url=SOURCE)


async def test_openrouter_details_come_from_the_public_catalogue(monkeypatch):
    def handle(request):
        assert str(request.url).split("?")[0] == _metadata.CATALOGUE_URL
        assert "authorization" not in request.headers
        return httpx.Response(200, json={"data": [PUBLIC]})

    mock_http(monkeypatch, handle)
    details = await connect.server_details(
        "https://openrouter.ai/api/v1", MODEL, api_key="router-key"
    )
    assert details.requests == 1
    assert details.model["context_window"] == 202800
    assert details.model["max_output_tokens"] == 182520
    assert details.catalogue_model is not None
    facts = model_facts(
        MODEL, base_url="https://openrouter.ai/api/v1", endpoint_model=details.model
    )
    assert (facts.context_window, facts.max_output_tokens) == (202800, 182520)
    assert facts.reasoning_levels == ("low", "high")


async def test_metadata_off_sends_nothing(monkeypatch):
    def handle(request):
        raise AssertionError("no request expected")

    mock_http(monkeypatch, handle)
    details = await connect.server_details(BASE, "model", metadata=False)
    assert details.model == {"id": "model"} and details.requests == 0


# ---- fixtures ----


@pytest.mark.parametrize(
    "kind,media_type",
    [
        *[("image", media_type) for media_type in _fixtures.IMAGE_TYPES],
        ("pdf", "application/pdf"),
        *[("audio", media_type) for media_type in _fixtures.AUDIO_TYPES],
        *[("video", media_type) for media_type in _fixtures.VIDEO_TYPES],
    ],
)
def test_every_fixture_has_its_type(kind, media_type):
    import base64

    media = connect.media_fixture(kind, media_type)
    assert media.media_type == media_type
    data = base64.b64decode(media.data_url.split(",", 1)[1])
    magic = {
        "image/png": b"\x89PNG",
        "image/jpeg": b"\xff\xd8\xff",
        "image/gif": b"GIF8",
        "image/webp": b"RIFF",
        "application/pdf": b"%PDF",
        "audio/wav": b"RIFF",
        "audio/mpeg": b"\xff\xfb",
        "video/mp4": b"\x00\x00\x00\x20ftyp",
    }[media_type]
    assert data.startswith(magic)
    assert len(data) < 64 * 1024
    assert _fixtures.png_fixture() == base64.b64decode(
        connect.media_fixture("image", "image/png").data_url.split(",", 1)[1]
    )


def test_a_type_without_fixture_is_an_error():
    with pytest.raises(ValueError):
        connect.media_fixture("image", "image/tiff")


@pytest.mark.parametrize("order", [("sk-12", "sk-12345678"), ("sk-12345678", "sk-12")])
def test_scrub_takes_out_the_longer_of_two_overlapping_secrets_whole(order):
    data = {"key sk-12345678": ["sk-12345678 and sk-12"]}
    assert connect.scrub(data, *order) == {"key [redacted]": ["[redacted] and [redacted]"]}
