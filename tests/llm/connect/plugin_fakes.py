# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small Connect plugins the connect tests register; they never send anything."""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from typing import Any

from nooa.llm import Capabilities, Input, LLMRequest, ModelError
from nooa.llm.connect import Check, Endpoint, Finding, Preference, Question


def passed(response: Any) -> Finding:
    """A judge that passes every reply."""
    return Finding("passed", detail="replied")


class FakePlugin:
    """A plugin for the adapter ``fake-connect``: one question, one text check."""

    adapter = "fake-connect"

    def __init__(self) -> None:
        self.failures: list[tuple[str, type[ModelError]]] = []
        self.refine: Callable[[Check, ModelError], Finding | None] = lambda check, exc: None

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return [Question("temperature", "Sampling temperature", default=None)]

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
        settings: dict[str, Any] = {"model": endpoint.model}
        if endpoint.base_url is not None:
            settings["base_url"] = endpoint.base_url
        if endpoint.api_key_env is not None:
            settings["api_key_env"] = endpoint.api_key_env
        return {**settings, **answers}

    def known_capabilities(
        self, endpoint: Endpoint, settings: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        facts = endpoint.metadata
        if facts is None or facts.context_window is None:
            return {}
        return {"context_window": facts.context_window}

    def detect(self, endpoint: Endpoint) -> Check:
        return Check("text", LLMRequest(turns=[Input(parts=["Say OK."])]), passed)

    def checks(
        self, endpoint: Endpoint, settings: Mapping[str, Any], known: Mapping[str, Any]
    ) -> Sequence[Check]:
        return [self.detect(endpoint)]

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
        self.failures.append((check.name, type(exc)))
        return self.refine(check, exc)

    def preferences(
        self,
        settings: Mapping[str, Any],
        capabilities: Capabilities,
        passed: Collection[str] = (),
    ) -> Sequence[Preference]:
        return [Preference("temperature", None, "0 to 2")]


class OtherPlugin(FakePlugin):
    """A plugin that says it is for another adapter."""

    adapter = "someone-else"


class BrokenPlugin(FakePlugin):
    """A plugin class whose constructor fails."""

    def __init__(self) -> None:
        raise RuntimeError("boom")


class NotAPlugin:
    """Has an adapter name but none of the plugin methods."""

    adapter = "fake-connect"
