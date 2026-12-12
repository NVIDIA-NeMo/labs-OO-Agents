# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small adapter and config schema the loader tests register; it never sends anything."""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from nooa.llm import LLM, Capabilities, ConfigError, LLMRequest, LLMResponse, load_llm
from nooa.llm.registry import _ADAPTERS


def unregister(name: str) -> None:
    """Remove the adapter ``name`` from the adapter table; a missing name is ignored."""
    _ADAPTERS.pop(name, None)


def load_entry(entry: Any, *, alias: str = "<entry>", **kwargs: Any) -> LLM:
    """``load_llm`` on one entry, given as ``config={alias: entry}``."""
    return load_llm(alias, config={alias: entry}, **kwargs)


class FakeSettings(BaseModel):
    """The fake adapter's config schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    base_url: str = "https://fake.example/v1"
    api_key_env: str | None = None
    reply_ceiling: int | None = Field(default=None, gt=0)
    effort: Literal["low", "medium", "high"] | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    prompt_cache_key: str | None = Field(default=None, min_length=1)
    extra_body: dict[str, Any] = Field(default_factory=dict)


class CeilingSettings(BaseModel):
    """A config schema with a default reply ceiling, like the Anthropic adapter's."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    api_key_env: str | None = None
    max_tokens: int = Field(default=8192, gt=0)
    budget_tokens: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _budget_below_ceiling(self) -> CeilingSettings:
        if self.budget_tokens is not None and self.budget_tokens >= self.max_tokens:
            raise ValueError("budget_tokens must be below max_tokens")
        return self


class FakeAdapter:
    """Keeps what it was built with; rejects audio, which it can't send."""

    built: list[FakeAdapter] = []

    def __init__(
        self, settings: FakeSettings | CeilingSettings, capabilities: Capabilities, **options: Any
    ) -> None:
        if capabilities.media_support("audio") is not None:
            raise ConfigError("fake can't send what is configured: audio")
        if settings.api_key_env is not None and not os.environ.get(settings.api_key_env):
            raise ConfigError(f"fake: the API key variable {settings.api_key_env} is not set")
        self.settings = settings
        self.capabilities = capabilities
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
