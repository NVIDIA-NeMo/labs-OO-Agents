# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``systemone-decisions`` (System One decision endpoints, TypeSafe).

The endpoint's address is the complete decisions URL (``endpoint``);
other answers (such as a ``timeout`` kept from a saved entry) are written
as given.
The plugin asks for ``image_transport``: ``json`` sends no images;
``typesafe_multipart`` with the ``typesafe_danger_zone_images`` opt-in
sends PNG and JPEG images in a multipart request, for a direct TypeSafe
connection. Checks: a yes/no question (the detect check), a choice and a
score question and, with the image opt-in, one image check per type.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._types import Check, Endpoint, Finding, Preference, Question
from nooa.llm.connect.plugins import _decisions
from nooa.llm.errors import ModelError

__all__ = ["SystemOneDecisionsConnect"]

_IMAGE_TYPES = ("image/png", "image/jpeg")
_DEFAULTS = {("image_transport", "json"), ("typesafe_danger_zone_images", False)}


class SystemOneDecisionsConnect:
    """Connect plugin of the ``systemone-decisions`` adapter."""

    adapter = "systemone-decisions"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return [
            Question(
                "image_transport",
                "How images are sent: json (none) or typesafe_multipart (TypeSafe only)",
                default="json",
                choices=("json", "typesafe_multipart"),
            ),
            Question(
                "typesafe_danger_zone_images",
                "Opt in to TypeSafe's experimental images (needs typesafe_multipart)",
                default=False,
                choices=(False, True),
            ),
        ]

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
        settings: dict[str, Any] = {"model": endpoint.model}
        if endpoint.base_url:
            settings["endpoint"] = endpoint.base_url
        settings["api_key_env"] = endpoint.api_key_env
        for key, value in answers.items():
            # the image answers' defaults (json, no opt-in) are left out
            if value is None or (key, value) in _DEFAULTS:
                continue
            settings[key] = value
        return settings

    def known_capabilities(
        self, endpoint: Endpoint, settings: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return {}

    def detect(self, endpoint: Endpoint) -> Check:
        return _decisions.detect_check()

    def checks(
        self, endpoint: Endpoint, settings: Mapping[str, Any], known: Mapping[str, Any]
    ) -> Sequence[Check]:
        images = (
            settings.get("image_transport") == "typesafe_multipart"
            and settings.get("typesafe_danger_zone_images") is True
        )
        return _decisions.checks(_IMAGE_TYPES if images else ())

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
