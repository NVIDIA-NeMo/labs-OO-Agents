# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small adapter and config schema the loader tests register; it never sends anything."""

from __future__ import annotations

import os
from typing import Any, ClassVar

from pydantic import ConfigDict, Field

from nooa.llm import (
    LLM,
    Capabilities,
    ConfigError,
    LLMAdapterBase,
    LLMRequest,
    LLMResponse,
    load_llm,
)
from nooa.llm.adapters._shared import StandardSettings, check_standard_settings
from nooa.llm.registry import _ADAPTERS


def unregister(name: str) -> None:
    """Remove the adapter ``name`` from the adapter table; a missing name is ignored."""
    _ADAPTERS.pop(name, None)


def load_entry(entry: Any, *, alias: str = "<entry>", **kwargs: Any) -> LLM:
    """``load_llm`` on one entry, given as ``config={alias: entry}``."""
    return load_llm(alias, config={alias: entry}, **kwargs)


class FakeSettings(StandardSettings):
    """The fake adapter's config schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    base_url: str = "https://fake.example/v1"
    api_key_env: str | None = None
    default_headers: dict[str, str] = Field(default_factory=dict)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    prompt_cache_key: str | None = Field(default=None, min_length=1)
    extra_body: dict[str, Any] = Field(default_factory=dict)
    reasoning_settings: dict[str, dict[str, Any]] = Field(default_factory=dict)


class FakeAdapter(LLMAdapterBase):
    """Keeps what it was built with; checks the standard settings and rejects audio."""

    built: list[FakeAdapter] = []
    connection_settings: ClassVar[tuple[str, ...]] = ("api_key_env", "default_headers")

    def __init__(self, settings: FakeSettings, capabilities: Capabilities, **options: Any) -> None:
        if capabilities.media_support("audio") is not None:
            raise ConfigError("fake can't send what is configured: audio")
        check_standard_settings("fake", settings, capabilities)
        if settings.api_key_env is not None and not os.environ.get(settings.api_key_env):
            raise ConfigError(f"fake: the API key variable {settings.api_key_env} is not set")
        self.settings = settings
        self.capabilities = capabilities
        self.max_output_tokens = settings.max_output_tokens
        self.options = options
        FakeAdapter.built.append(self)

    def send(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError("loading must never contact the endpoint")

    async def asend(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError("loading must never contact the endpoint")


class BrokenAdapter:
    """A constructor that fails without ``ModelError``."""

    def __init__(self, settings: FakeSettings, capabilities: Capabilities) -> None:
        raise ValueError("boom")


class FakeClient:
    """Stands in for an HTTP client: counts how often it was closed."""

    def __init__(self, kind: str) -> None:
        self.kind = kind
        self.closed = 0

    async def aclose(self) -> None:
        self.closed += 1


class FakeSyncClient(FakeClient):
    """A blocking client: ``close`` instead of ``aclose``."""

    aclose = None  # type: ignore[assignment]

    def close(self) -> None:
        self.closed += 1


def fake_connections() -> dict[str, Any]:
    """A connection factory for the adapter table: a new pair of fake clients."""
    fake_connections.calls += 1  # type: ignore[attr-defined]
    return {"http_client": FakeClient("async"), "sync_http_client": FakeSyncClient("sync")}


fake_connections.calls = 0  # type: ignore[attr-defined]
