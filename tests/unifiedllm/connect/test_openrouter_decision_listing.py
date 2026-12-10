# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OpenRouter hides decision-output models unless the output filter includes them."""

import httpx
import pytest

from nooa.unifiedllm import connect
from tests.unifiedllm.connect.connect_http import mock_http

JEV = {
    "id": "typesafe/jev-1.14",
    "name": "TypeSafe: Jev 1.14",
    "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["decisions"]},
}
ROUTER = {
    "id": "typesafe/jev-router",
    "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
}


@pytest.mark.asyncio
@pytest.mark.parametrize("operation", ["catalogue", "discover", "details"])
async def test_openrouter_requests_text_and_decision_models(monkeypatch, operation):
    seen = []

    def handle(request):
        seen.append(request)
        assert request.method == "GET"
        assert request.url.path == "/api/v1/models"
        data = (
            [ROUTER, JEV]
            if request.url.params.get("output_modalities") == "text,decisions"
            else [ROUTER]
        )
        return httpx.Response(200, json={"data": data})

    mock_http(monkeypatch, handle)
    if operation == "catalogue":
        models = await connect.catalogue()
    elif operation == "discover":
        models = (await connect.discover("https://openrouter.ai/api/v1")).models
    else:
        details = await connect.server_details("https://openrouter.ai/api/v1", JEV["id"])
        models = [details.model]
        assert details.requests == 1
    assert JEV["id"] in [model["id"] for model in models]
    selected = next(model for model in models if model["id"] == JEV["id"])
    assert selected["architecture"]["output_modalities"] == ["decisions"]
    assert len(seen) == 1


@pytest.mark.asyncio
async def test_generic_model_servers_receive_no_openrouter_filter(monkeypatch):
    def handle(request):
        assert "output_modalities" not in request.url.params
        return httpx.Response(200, json={"data": [ROUTER]})

    mock_http(monkeypatch, handle)
    await connect.discover("https://gateway.test/v1")


@pytest.mark.asyncio
async def test_explicit_openrouter_shared_listing_includes_decisions(monkeypatch):
    def handle(request):
        assert request.url.params["output_modalities"] == "text,decisions"
        return httpx.Response(200, json={"data": [JEV]})

    mock_http(monkeypatch, handle)
    result = await connect.discover(
        "https://openrouter.ai/api/alpha/decisions",
        api_style="systemone",
        models_url=connect.CATALOGUE_URL,
    )
    assert result.models[0]["id"] == JEV["id"]
    assert result.api_base == "https://openrouter.ai/api/alpha/decisions"
