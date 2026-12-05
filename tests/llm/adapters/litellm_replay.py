# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A replaying HTTP transport for the tests of the LiteLLM adapters.

The adapters call LiteLLM, and LiteLLM calls the provider's HTTP API. The
tests replace the HTTP layer under LiteLLM (``install_replay``), so LiteLLM's
own request and response transformation runs for real; no request leaves the
process.

A recording is ``{"status", "json", "headers"}`` for an HTTP answer, or
``{"raise": "connection" | "timeout"}`` for a transport failure.
"""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from litellm.llms.custom_httpx.aiohttp_transport import LiteLLMAiohttpTransport

__all__ = ["INSTALLED", "Replay", "install_replay"]


class Replay:
    """Answers the provider's HTTP requests with recordings, in order.

    ``bodies`` holds the JSON body of every request to ``host`` (``None``
    for a request without a body, such as a GET), failed ones too;
    ``requests`` the requests themselves. A request to any other host is
    kept in ``stray``, and a request after the last recording in ``extra``;
    both are refused as a connection error, and the ``_replay_check``
    fixture fails the test for them at teardown (an error raised here
    would reach the test only as an adapter failure).
    """

    def __init__(self, recordings: list[dict[str, Any]], host: str) -> None:
        self._recordings = list(recordings)
        self.host = host
        self.bodies: list[Any] = []
        self.requests: list[httpx.Request] = []
        self.stray: list[str] = []
        self.extra: list[str] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        if request.url.host != self.host:
            self.stray.append(str(request.url))
            raise httpx.ConnectError("no network in tests", request=request)
        self.requests.append(request)
        self.bodies.append(json.loads(request.content) if request.content else None)
        if not self._recordings:
            self.extra.append(f"{request.method} {request.url}")
            raise httpx.ConnectError("more requests than recordings", request=request)
        recording = self._recordings.pop(0)
        if recording.get("raise") == "connection":
            raise httpx.ConnectError("[Errno 104] Connection reset by peer", request=request)
        if recording.get("raise") == "timeout":
            raise httpx.ReadTimeout("The read operation timed out", request=request)
        return httpx.Response(
            recording["status"],
            json=recording["json"],
            headers={"request-id": "req_0123456789abcdef", **recording.get("headers", {})},
            request=request,
        )


INSTALLED: list[Replay] = []  # the replays of the running test, for its teardown check


def install_replay(monkeypatch: pytest.MonkeyPatch, replay: Replay) -> None:
    """Route every HTTP request of the process to ``replay`` for one test.

    LiteLLM builds and caches its own HTTP clients (httpx, or aiohttp under
    httpx), so the tests replace the transports' send methods rather than
    inject a client. LiteLLM's lookup of Anthropic's remote beta-header
    config is turned off, so it reads its local copy.
    """

    def handle(transport: object, request: httpx.Request) -> httpx.Response:
        request.read()
        return replay.handle(request)

    async def handle_async(transport: object, request: httpx.Request) -> httpx.Response:
        await request.aread()
        return replay.handle(request)

    INSTALLED.append(replay)
    monkeypatch.setenv("LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS", "True")
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", handle)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle_async)
    monkeypatch.setattr(LiteLLMAiohttpTransport, "handle_async_request", handle_async)
