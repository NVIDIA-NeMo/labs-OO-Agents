# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``litellm-responses`` (models LiteLLM routes, in the Responses format).

Connect offers the LiteLLM adapters only when no native adapter works for
an endpoint (see ``nooa.llm.connect.find_adapters``). The plugin asks for
the LiteLLM model string with its provider prefix (a guess from the preset
or the address is the default), the reply ceiling and ``litellm_params``.

Checks, after the detect check (``text``): tools, the ``text_format``
setting for structured output (``json_object`` and ``json_schema``, each
on its own; ``json_schema`` is written when it works), both instruction
roles (``developer`` is the default), images per MIME type and PDF inline
(the Responses format takes no audio or video), the reasoning levels (the
metadata's, else ``low``, ``medium`` and ``high`` as ``reasoning_effort``)
and, with ``store: false`` (the default), encrypted reasoning carried to
the next turn, as for ``openai-responses``. The context window and reply
limit come from the metadata, else from LiteLLM's model table.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._types import Check, Endpoint, Finding, Preference, Question
from nooa.llm.connect.plugins import _common, _litellm
from nooa.llm.connect.plugins.openai_responses import ENCRYPTED, encrypted_reasoning_check
from nooa.llm.errors import ModelError

__all__ = ["LiteLLMResponsesConnect"]

_EFFORTS = ("low", "medium", "high")
_SENDABLE: Mapping[str, Sequence[str]] = {
    "image": _common.MEDIA_TYPES["image"],
    "pdf": _common.MEDIA_TYPES["pdf"],
}


class LiteLLMResponsesConnect:
    """Connect plugin of the ``litellm-responses`` adapter."""

    adapter = "litellm-responses"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return _litellm.questions(endpoint, "max_output_tokens")

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
        return _litellm.settings(endpoint, answers)

    def known_capabilities(
        self, endpoint: Endpoint, settings: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        return _litellm.known_capabilities(endpoint, settings.get("model"))

    def detect(self, endpoint: Endpoint) -> Check:
        return _common.detect_check()

    def checks(
        self, endpoint: Endpoint, settings: Mapping[str, Any], known: Mapping[str, Any]
    ) -> Sequence[Check]:
        facts = endpoint.metadata
        levels = tuple(facts.reasoning_levels) if facts and facts.reasoning_levels else _EFFORTS
        reasoning = _common.reasoning_level_checks(levels)
        checks = [
            _common.detect_check(),
            _common.tools_check(),
            *_common.structured_output_checks("text_format", ("json_object", "json_schema")),
            *_common.instruction_role_checks("developer", ("system", "developer")),
            *_common.media_checks(_common.kinds_to_check(facts, _SENDABLE)),
            *reasoning,
        ]
        reasons = [
            (level, check)
            for level, check in zip(levels, reasoning, strict=True)
            if level not in ("none", "minimal")
        ]
        if reasons and settings.get("store") is not True:
            checks.append(encrypted_reasoning_check(*reasons[0]))
        return checks

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
        if check.name == ENCRYPTED:
            return Finding(
                "failed",
                detail=f"the endpoint refused earlier encrypted reasoning ({type(exc).__name__}: "
                f"{exc.message}); with store: false multi-turn reasoning may fail, "
                "consider store: true",
            )
        return _litellm.failure(check, exc)

    def preferences(
        self,
        settings: Mapping[str, Any],
        capabilities: Capabilities,
        passed: Collection[str] = (),
    ) -> Sequence[Preference]:
        return _common.open_preferences(
            [
                Preference("max_output_tokens", None, "reply ceiling"),
                Preference("reasoning_effort", None, "one of capabilities.reasoning_levels"),
                Preference("reasoning_summary", None, "auto | concise | detailed"),
                *_common.role_preference("developer", "system", passed),
                Preference("store", False, "true lets the provider keep responses"),
                Preference("drop_params", False, "true drops parameters the provider lacks"),
                Preference("litellm_params", {}, "e.g. {use_chat_completions_api: true}"),
            ],
            settings,
            capabilities,
        )
