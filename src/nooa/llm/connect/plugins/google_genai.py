# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``google-genai`` (Gemini ``generateContent``: Gemini API, Vertex AI).

Questions, in the adapter's own setting names: ``vertexai`` (the Vertex AI
API), ``project`` and ``location`` (Vertex AI), ``api_version`` and
``access_token_env`` (a variable holding an OAuth access token sent as
``Authorization: Bearer``, as gateways take; it replaces the API key, so
the entry gets ``api_key_env: null``). An empty answer keeps the adapter's
default. ``base_url`` and the key variable come from the endpoint; an
address that ends in an API version (``.../v1beta``) is split into
``base_url`` and ``api_version``, since the SDK adds the version itself.

Checks, after the detect check (``text``): tools, the API's structured
outputs (``structured_outputs: true``, written when it works), media
inline per kind and MIME type (images, PDF, audio, video; the kinds the
metadata advertises, else all), the reasoning levels (the metadata's,
else Gemini 3's ``minimal``, ``low``, ``medium`` and ``high``, sent as
``reasoning_level``, the API's ``thinking_level``), and where the
instructions go (``instructions_placement``).

The placement check (``instructions_placement:system_instruction``) sends
the same request twice on one loaded model: a fixed system prompt longer
than Gemini's implicit-cache minimum (4,096 tokens) as
``systemInstruction``, then a short question. It passes when the second
reply reports cached input tokens, and writes ``instructions_placement:
system_instruction``. Otherwise the entry keeps the default
(``user_message``: the instructions are the first user content, which
Vertex AI caches where it does not cache ``systemInstruction``). The check
is last and the most expensive one; its estimate counts both calls.
"""

from __future__ import annotations

import re
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._types import Check, Endpoint, Finding, Preference, Question
from nooa.llm.connect.plugins import _common
from nooa.llm.errors import ModelError
from nooa.llm.types import Input, Instructions, LLMRequest, LLMResponse

__all__ = ["PLACEMENT_CHECK", "GoogleGenAIConnect", "placement_check", "split_version"]

PLACEMENT = "instructions_placement"
"""The adapter setting the placement check decides (one place, to rename it easily)."""
SYSTEM_INSTRUCTION = "system_instruction"
PLACEMENT_CHECK = f"{PLACEMENT}:{SYSTEM_INSTRUCTION}"
"""The name of the placement check."""

_LEVELS = ("minimal", "low", "medium", "high")
_SENDABLE: Mapping[str, Sequence[str]] = {
    "image": _common.MEDIA_TYPES["image"],
    "pdf": _common.MEDIA_TYPES["pdf"],
    "audio": _common.MEDIA_TYPES["audio"],
    "video": _common.MEDIA_TYPES["video"],
}
_VERSION = re.compile(r"^(?P<root>.+?)/(?P<version>v\d+(?:(?:alpha|beta)\d*)?)/*$")
"""An address ending in an API version segment (``/v1``, ``/v1beta``, ``/v1beta1``)."""

_RULES = 600
_PLACEMENT_PROMPT = "\n".join(
    [
        "You are the records clerk of a city. Answer questions about its districts from "
        "the register below. Reply briefly.",
        *(
            f"Register entry {i}: district {i} has {i * 37 % 101} parks, {i * 53 % 89} schools "
            f"and {i * 17 % 61} libraries."
            for i in range(_RULES)
        ),
    ]
)
"""A fixed system prompt above Gemini's implicit-cache minimum (4,096 tokens; about 17,000 here)."""
_PLACEMENT_INPUT_TOKENS = 17_500
"""About the input tokens of one placement call (measured: 17,037 on Gemini at the NVIDIA hub)."""


def split_version(base_url: str) -> tuple[str, str | None]:
    """``base_url`` without a trailing API version segment, and that version (else ``None``).

    The SDK adds the version (``api_version``) to ``base_url`` itself, so
    ``https://generativelanguage.googleapis.com/v1beta`` becomes the root
    and ``v1beta``.
    """
    match = _VERSION.match(base_url)
    if match is None:
        return base_url, None
    return match["root"], match["version"]


def _placement_request() -> LLMRequest:
    return LLMRequest(
        turns=(
            Instructions(text=_PLACEMENT_PROMPT),
            Input(parts=("How many parks does district 7 have? Reply with the number only.",)),
        )
    )


def _cached(response: LLMResponse) -> Finding:
    usage = response.usage
    cached = None if usage is None else usage.cached_input_tokens
    total = None if usage is None else usage.input_tokens
    if cached:
        return Finding(
            "passed",
            settings={PLACEMENT: SYSTEM_INSTRUCTION},
            detail=f"systemInstruction is cached: {cached} of {total} input tokens on the repeat",
        )
    return Finding(
        "failed",
        detail=f"systemInstruction is not cached (0 of {total} input tokens on the repeat); "
        "the instructions stay the first user content (user_message)",
    )


def placement_check() -> Check:
    """Whether the endpoint caches a long ``systemInstruction``: two calls, the second judged.

    Passing writes ``instructions_placement: system_instruction``; failing
    keeps the adapter's default, ``user_message``.
    """
    request = _placement_request()
    return Check(
        PLACEMENT_CHECK,
        request,
        _cached,
        settings={PLACEMENT: SYSTEM_INSTRUCTION},
        reply_cap=1_024,
        token_estimate=2 * (_PLACEMENT_INPUT_TOKENS + 500),
        needs=(_common.TEXT,),
        follow_up=lambda first: request,
    )


class GoogleGenAIConnect:
    """Connect plugin of the ``google-genai`` adapter."""

    adapter = "google-genai"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return [
            Question(
                "vertexai",
                "Use the Vertex AI API (project and location) instead of the Gemini API?",
                default=False,
                choices=(False, True),
            ),
            Question("project", "Vertex AI project (empty: none)", default=None),
            Question("location", "Vertex AI location, such as global (empty: none)", default=None),
            Question(
                "api_version",
                "API version (empty: the SDK's, v1beta; v1beta1 on Vertex AI)",
                default=None,
            ),
            Question(
                "access_token_env",
                "Variable holding an OAuth access token, sent as Authorization: Bearer "
                "instead of an API key (empty: use the API key)",
                default=None,
            ),
        ]

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
        settings = _common.base_settings(endpoint, answers)
        if "base_url" in settings:
            root, version = split_version(str(settings["base_url"]))
            settings["base_url"] = root
            if version is not None and "api_version" not in settings:
                settings["api_version"] = version
        if settings.get("access_token_env"):
            settings["api_key_env"] = None  # the token replaces the key
        if settings.get("vertexai") is False:
            del settings["vertexai"]  # the default
        return settings

    def known_capabilities(
        self, endpoint: Endpoint, settings: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return _common.known_from_metadata(endpoint.metadata)

    def detect(self, endpoint: Endpoint) -> Check:
        return _common.detect_check()

    def checks(
        self, endpoint: Endpoint, settings: Mapping[str, Any], known: Mapping[str, Any]
    ) -> Sequence[Check]:
        facts = endpoint.metadata
        levels = tuple(facts.reasoning_levels) if facts and facts.reasoning_levels else _LEVELS
        return [
            _common.detect_check(),
            _common.tools_check(),
            *_common.structured_output_checks("structured_outputs", (True,)),
            *_common.media_checks(_common.kinds_to_check(facts, _SENDABLE)),
            *_common.reasoning_level_checks(levels),
            placement_check(),
        ]

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
        return None

    def preferences(
        self,
        settings: Mapping[str, Any],
        capabilities: Capabilities,
        passed: Collection[str] = (),
    ) -> Sequence[Preference]:
        return _common.open_preferences(
            [
                Preference("max_output_tokens", None, "reply ceiling"),
                Preference("reasoning_level", None, "one of capabilities.reasoning_levels"),
                Preference(PLACEMENT, "user_message", "or system_instruction"),
                Preference("temperature", None),
                Preference("thinking_config", None, "{include_thoughts: true} returns summaries"),
                Preference("media_resolution", None, "MEDIA_RESOLUTION_LOW | _MEDIUM | _HIGH"),
                Preference("timeout", None, "seconds per request"),
            ],
            settings,
            capabilities,
        )
