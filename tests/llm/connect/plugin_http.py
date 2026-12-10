# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run a built-in adapter's plugin checks against a recorded server (httpx MockTransport)."""

from __future__ import annotations

import asyncio
import contextlib
import dataclasses
import json
from collections.abc import Callable, Iterator, Sequence
from typing import Any

import httpx
import pytest

from nooa.llm import registry
from nooa.llm.connect import CheckResult, run_checks
from nooa.llm.loader import close_llm_connections


@contextlib.contextmanager
def served(
    adapter: str, handler: Callable[[dict[str, Any]], Any], *, http: Any = httpx
) -> Iterator[list]:
    """The adapter's row, with HTTP clients that answer each JSON body with ``handler``.

    ``http`` is the HTTP library the adapter's SDK is built on (``httpx``,
    or ``httpx2`` for ``anthropic``). Yields the list of request bodies
    seen. The original row is restored. Shared HTTP clients an earlier load
    cached are closed first, so the checks get the recorded server's clients.
    """
    asyncio.run(close_llm_connections())
    bodies: list[dict[str, Any]] = []

    def answer(request: Any) -> Any:
        try:
            body = json.loads(request.content or b"{}")
        except ValueError:  # a multipart request: the handler gets its content type
            body = {"content_type": request.headers.get("content-type", "")}
        bodies.append(body)
        return handler(body)

    def connections() -> dict[str, Any]:
        transport = http.MockTransport(answer)
        return {
            "http_client": http.AsyncClient(transport=transport),
            "sync_http_client": http.Client(transport=transport),
        }

    original = registry._ADAPTERS[adapter]
    registry._ADAPTERS[adapter] = dataclasses.replace(original, connections=connections)
    try:
        yield bodies
    finally:
        registry._ADAPTERS[adapter] = original


@contextlib.contextmanager
def litellm_served(handler: Callable[[dict[str, Any]], Any], host: str) -> Iterator[list]:
    """Every HTTP request of the process to ``host`` answered by ``handler``, for LiteLLM.

    LiteLLM builds and caches its own HTTP clients, so their transports'
    send methods are replaced (as in ``tests/llm/adapters/litellm_replay.py``)
    and LiteLLM's own request building runs for real. A request to another
    host fails as a connection error and is kept in ``stray``, which must
    stay empty. Yields the request bodies seen.
    """
    from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport

    bodies: list[dict[str, Any]] = []
    stray: list[str] = []

    def answer(request: httpx.Request) -> httpx.Response:
        if request.url.host != host:
            stray.append(str(request.url))
            raise httpx.ConnectError("no network in tests", request=request)
        body = json.loads(request.content or b"{}")
        bodies.append(body)
        response = handler(body)
        response.request = request
        return response

    def handle(transport: object, request: httpx.Request) -> httpx.Response:
        request.read()
        return answer(request)

    async def handle_async(transport: object, request: httpx.Request) -> httpx.Response:
        await request.aread()
        return answer(request)

    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
        patch.setattr(httpx.HTTPTransport, "handle_request", handle)
        patch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)
        patch.setattr(LiteLLMAiohttpTransport, "handle_async_request", handle_async)
        yield bodies
    assert stray == [], f"requests to another host: {stray}"


def run(plugin: Any, settings: dict[str, Any], checks: Sequence[Any]) -> list[CheckResult]:
    async def collect() -> list[CheckResult]:
        return [result async for result in run_checks(plugin, "probe", settings, checks)]

    return asyncio.run(collect())


def statuses(results: Sequence[CheckResult]) -> dict[str, str]:
    return {result.name: result.status for result in results}
