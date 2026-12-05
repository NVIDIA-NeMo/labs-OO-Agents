# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A small adapter and config schema the loader tests register; it never sends anything."""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from nooa.llm import Capabilities, LLMFailure, LLMRequest, LLMResponse


class FakeSettings(BaseModel):
    """The fake adapter's config schema."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    base_url: str = "https://fake.example/v1"
    api_key_env: str | None = None
    reply_ceiling: int | None = Field(default=None, gt=0)
    effort: Literal["low", "medium", "high"] | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)


class CeilingSettings(BaseModel):
    """A config schema with a default reply ceiling, like the Anthropic adapter's."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    api_key_env: str | None = None
    max_tokens: int = Field(default=8192, gt=0)


class FakeAdapter:
    """Keeps what it was built with; rejects audio, which it can't send."""

    built: list[FakeAdapter] = []

    def __init__(
        self, settings: FakeSettings | CeilingSettings, capabilities: Capabilities, **options: Any
    ) -> None:
        if capabilities.media.audio is not None:
            raise LLMFailure("config", "fake can't send what is configured: audio")
        if settings.api_key_env is not None and not os.environ.get(settings.api_key_env):
            raise LLMFailure(
                "config", f"fake: the API key variable {settings.api_key_env} is not set"
            )
        self.settings = settings
        self.capabilities = capabilities
        self.options = options
        self.replay_scope = f"fake:{settings.model}"
        FakeAdapter.built.append(self)

    async def send(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError("loading must never contact the endpoint")

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        raise AssertionError("loading must never contact the endpoint")


class BrokenAdapter:
    """A constructor that fails without ``LLMFailure``."""

    def __init__(self, settings: FakeSettings, capabilities: Capabilities) -> None:
        raise ValueError("boom")
