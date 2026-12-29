# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``openai-decisions`` (OpenAI's Decisions API and compatible servers).

The endpoint's address is the API root (``base_url``; requests go to
``{base_url}/decisions``). Checks: a yes/no question (the detect check),
a choice and a score question, and one image check per type the adapter
sends (PNG, JPEG, WebP, GIF), inline; links are written as ``url: false``
since they are not checked.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._fixtures import IMAGE_TYPES
from nooa.llm.connect._types import Check, Endpoint, Finding, Preference, Question
from nooa.llm.connect.plugins import _common, _decisions
from nooa.llm.errors import ModelError

__all__ = ["OpenAIDecisionsConnect"]


class OpenAIDecisionsConnect:
    """Connect plugin of the ``openai-decisions`` adapter."""

    adapter = "openai-decisions"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return []

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
        return _common.base_settings(endpoint, answers)

    def known_capabilities(
        self, endpoint: Endpoint, settings: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return {}

    def detect(self, endpoint: Endpoint) -> Check:
        return _decisions.detect_check()

    def checks(
        self, endpoint: Endpoint, settings: Mapping[str, Any], known: Mapping[str, Any]
    ) -> Sequence[Check]:
        facts = endpoint.metadata
        sends_images = facts is None or facts.media is None or "image" in facts.media
        return _decisions.checks(IMAGE_TYPES if sends_images else ())

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
        return None

    def preferences(
        self,
        settings: Mapping[str, Any],
        capabilities: Capabilities,
        passed: Collection[str] = (),
    ) -> Sequence[Preference]:
        return [
            preference
            for preference in (Preference("timeout", 60.0, "seconds per request"),)
            if preference.key not in settings
        ]
