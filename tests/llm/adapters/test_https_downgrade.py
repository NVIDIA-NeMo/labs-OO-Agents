# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The SDK adapters' HTTP clients refuse a redirect from https to plain http (#853).

The SDKs' default clients follow redirects with every header except
``Authorization``, so a credential header such as ``X-API-Key`` (and, on a 307,
the prompt) would otherwise reach the http server in clear text.
"""

from __future__ import annotations

import importlib

import httpx
import httpx2
import pytest

from nooa.llm import Capabilities
from nooa.llm.adapters._shared import refuse_https_downgrade

START = "https://model.test/v1/responses"


def _route(client, http, seen: list, location: str, status: int = 307):
    """Send ``client``'s requests to a mock: the first path redirects, the rest answer 200."""

    def handler(request):
        seen.append((str(request.url), request.headers.get("x-api-key")))
        if request.url.path == "/v1/responses":
            return http.Response(status, headers={"location": location})
        return http.Response(200, json={})

    client._transport = http.MockTransport(handler)
    client._mounts = {}  # no proxy from the environment
    return client


async def _post(client, url: str):
    request = client.build_request("POST", url, json={}, headers={"X-API-Key": "secret"})
    if hasattr(client, "aclose"):
        return await client.send(request)
    return client.send(request)


CLIENTS = [
    pytest.param(httpx, lambda: httpx.AsyncClient(follow_redirects=True), id="httpx-async"),
    pytest.param(httpx, lambda: httpx.Client(follow_redirects=True), id="httpx-sync"),
    pytest.param(httpx2, lambda: httpx2.AsyncClient(follow_redirects=True), id="httpx2-async"),
    pytest.param(httpx2, lambda: httpx2.Client(follow_redirects=True), id="httpx2-sync"),
]


@pytest.mark.parametrize("status", [302, 307])
@pytest.mark.parametrize(("http", "make"), CLIENTS)
async def test_a_redirect_from_https_to_http_is_refused(http, make, status, caplog):
    seen: list = []
    client = _route(refuse_https_downgrade(make()), http, seen, "http://other.test/v1/next", status)
    with pytest.raises(http.UnsupportedProtocol, match="Refusing redirect from https"):
        await _post(client, START)
    assert seen == [(START, "secret")]
    assert "Refusing redirect from https to http://other.test" in caplog.text


@pytest.mark.parametrize(
    ("start", "location"),
    [
        (START, "https://other.test/v1/next"),
        (START, "/v1/next"),
        ("http://model.test/v1/responses", "http://other.test/v1/next"),
    ],
)
@pytest.mark.parametrize(("http", "make"), CLIENTS)
async def test_other_redirects_are_still_followed(http, make, start, location):
    seen: list = []
    client = _route(refuse_https_downgrade(make()), http, seen, location)
    response = await _post(client, start)
    assert response.status_code == 200
    assert len(seen) == 2


def test_the_check_keeps_the_clients_own_hooks():
    def mine(response):
        return None

    client = refuse_https_downgrade(httpx.Client(event_hooks={"response": [mine]}))
    assert client.event_hooks["response"][0] is mine
    assert len(client.event_hooks["response"]) == 2


def _adapter_module(name: str, sdk: str):
    """The adapter module ``name``; the test is skipped when its optional ``sdk`` is missing."""
    pytest.importorskip(sdk)
    return importlib.import_module(f"nooa.llm.adapters.{name}")


def _openai_chat():
    openai_chat = _adapter_module("openai_chat", "openai")
    return openai_chat.OpenAIChatAdapter(
        openai_chat.OpenAIChatSettings(model="m", base_url="https://model.test/v1"),
        Capabilities(),
    )


def _openai_responses():
    openai_responses = _adapter_module("openai_responses", "openai")
    return openai_responses.OpenAIResponsesAdapter(
        openai_responses.OpenAIResponsesSettings(model="m", base_url="https://model.test/v1"),
        Capabilities(),
    )


def _anthropic():
    anthropic_messages = _adapter_module("anthropic_messages", "anthropic")
    return anthropic_messages.AnthropicMessagesAdapter(
        anthropic_messages.AnthropicMessagesSettings(
            model="m", base_url="https://model.test", max_output_tokens=16
        ),
        Capabilities(),
    )


@pytest.mark.parametrize(
    ("http", "make"),
    [
        pytest.param(httpx, _openai_chat, id="openai-chat"),
        pytest.param(httpx, _openai_responses, id="openai-responses"),
        pytest.param(httpx2, _anthropic, id="anthropic-messages"),
    ],
)
async def test_sdk_adapters_own_clients_refuse_the_downgrade(http, make, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    adapter = make()
    adapter._build_client()
    adapter._build_sync_client()
    for sdk in (adapter._client, adapter._sync_client):
        seen: list = []
        client = _route(sdk._client, http, seen, "http://other.test/v1/next")
        with pytest.raises(http.UnsupportedProtocol):
            await _post(client, START)
        assert seen == [(START, "secret")]


@pytest.mark.parametrize(
    ("http", "name", "sdk"),
    [
        pytest.param(httpx, "openai_chat", "openai", id="openai-chat"),
        pytest.param(httpx, "openai_responses", "openai", id="openai-responses"),
        pytest.param(httpx2, "anthropic_messages", "anthropic", id="anthropic-messages"),
    ],
)
async def test_shared_connections_refuse_the_downgrade(http, name, sdk):
    options = _adapter_module(name, sdk).connection_options()
    for client in options.values():
        seen: list = []
        _route(client, http, seen, "http://other.test/v1/next")
        with pytest.raises(http.UnsupportedProtocol):
            await _post(client, START)
        assert seen == [(START, "secret")]
