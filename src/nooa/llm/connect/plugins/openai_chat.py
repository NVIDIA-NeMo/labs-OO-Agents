# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``openai-chat`` (Chat Completions and compatible servers).

Checks, after the detect check (``text``): tools, the ``response_format``
setting for structured output (``json_object`` and ``json_schema``, each
on its own; ``json_schema`` is written when it works), both instruction
roles, media inline per kind and MIME type (images, PDF, WAV and MP3
audio, MP4 video; the kinds the metadata advertises, else all), and the
reasoning levels: the metadata's levels, else ``low``, ``medium`` and
``high`` sent as ``reasoning_effort``. On a server other than OpenAI's
that publishes no levels, the plugin first checks thinking switched by
``extra_body.chat_template_kwargs.enable_thinking`` (vLLM, SGLang), which
it writes as ``on``/``off`` levels with their ``reasoning_settings``; the
effort levels are checked only when that switch doesn't work (such a
server may accept ``reasoning_effort`` and ignore it). The context window
and reply limit come from the metadata.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._types import Check, Endpoint, Finding, Preference, Question
from nooa.llm.connect.plugins import _common
from nooa.llm.errors import ModelError

__all__ = ["OpenAIChatConnect"]

_OPENAI_HOST = "api.openai.com"
_EFFORTS = ("low", "medium", "high")
_SENDABLE: Mapping[str, Sequence[str]] = {
    "image": _common.MEDIA_TYPES["image"],
    "pdf": _common.MEDIA_TYPES["pdf"],
    "audio": _common.MEDIA_TYPES["audio"],
    "video": _common.MEDIA_TYPES["video"],
}


def _thinking(enabled: bool) -> dict[str, Any]:
    return {"extra_body": {"chat_template_kwargs": {"enable_thinking": enabled}}}


class OpenAIChatConnect:
    """Connect plugin of the ``openai-chat`` adapter."""

    adapter = "openai-chat"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return [
            Question(
                "max_completion_tokens",
                "Reply ceiling in tokens (empty: the server's default)",
                default=None,
            )
        ]

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
        return _common.base_settings(endpoint, answers)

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
        levels = tuple(facts.reasoning_levels) if facts and facts.reasoning_levels else _EFFORTS
        checks = [
            _common.detect_check(),
            _common.tools_check(),
            *_common.structured_output_checks("response_format", ("json_object", "json_schema")),
            *_common.instruction_role_checks("system", ("developer", "system")),
            *_common.media_checks(_common.kinds_to_check(facts, _SENDABLE)),
        ]
        base_url = str(settings.get("base_url") or "")
        if (
            _OPENAI_HOST not in base_url
            and "base_url" in settings
            and not (facts and facts.reasoning_levels)
        ):
            checks += _common.switched_reasoning_checks(levels, _thinking(True), _thinking(False))
        else:
            checks += _common.reasoning_level_checks(levels)
        return checks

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
                Preference("max_completion_tokens", None, "reply ceiling"),
                Preference("temperature", None),
                Preference("top_p", None),
                Preference("reasoning_effort", None, "one of capabilities.reasoning_levels"),
                *_common.role_preference("system", "developer", passed),
                Preference("parallel_tool_calls", None),
                Preference("prompt_cache_options", None, "{mode: explicit} marks each boundary"),
                Preference("extra_body", {}, "extra request fields"),
            ],
            settings,
            capabilities,
        )
