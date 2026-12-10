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
        body = json.loads(request.content or b"{}")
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


def run(plugin: Any, settings: dict[str, Any], checks: Sequence[Any]) -> list[CheckResult]:
    async def collect() -> list[CheckResult]:
        return [result async for result in run_checks(plugin, "probe", settings, checks)]

    return asyncio.run(collect())


def statuses(results: Sequence[CheckResult]) -> dict[str, str]:
    return {result.name: result.status for result in results}
