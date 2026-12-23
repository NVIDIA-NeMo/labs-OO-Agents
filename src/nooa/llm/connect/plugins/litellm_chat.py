# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``litellm-chat`` (any model LiteLLM routes, in the Chat Completions format).

Connect offers the LiteLLM adapters only when no native adapter works for
an endpoint (see ``nooa.llm.connect.find_adapters``). The plugin asks for
the LiteLLM model string with its provider prefix (a guess from the preset
or the address is the default), the reply ceiling and ``litellm_params``.

Checks, after the detect check (``text``): tools, the ``response_format``
setting for structured output (``json_object`` and ``json_schema``, each
on its own; ``json_schema`` is written when it works, ``None`` when
neither does), both instruction
roles (``system`` is the default), media inline per kind and MIME type
(images, PDF, WAV and MP3 audio, MP4 video; the kinds the metadata
advertises, else all), and the reasoning levels: the metadata's, else
``low``, ``medium`` and ``high`` as ``reasoning_level``, sent as ``reasoning_effort`` (LiteLLM maps
it to each provider's control). For an OpenAI-compatible server
(``openai/`` or ``hosted_vllm/`` with an ``api_base``) the plugin first
checks thinking switched by ``extra_body.chat_template_kwargs``, written
as ``on``/``off`` levels with their ``reasoning_settings``, and checks the
effort levels only when that switch doesn't work. The context
window and reply limit come from the metadata, else from LiteLLM's model
table.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._types import Check, Endpoint, Finding, Preference, Question
from nooa.llm.connect.plugins import _common, _litellm
from nooa.llm.errors import ModelError

__all__ = ["LiteLLMChatConnect"]

_EFFORTS = ("low", "medium", "high")
_SENDABLE: Mapping[str, Sequence[str]] = dict(_common.MEDIA_TYPES)
_COMPATIBLE = ("openai/", "hosted_vllm/")


def _thinking(enabled: bool) -> dict[str, Any]:
    return {"extra_body": {"chat_template_kwargs": {"enable_thinking": enabled}}}


class LiteLLMChatConnect:
    """Connect plugin of the ``litellm-chat`` adapter."""

    adapter = "litellm-chat"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return _litellm.questions(endpoint)

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]:
        result = _litellm.settings(endpoint, answers)
        # written as None (the schema in an instruction) unless a format check passes
        result.setdefault("response_format", None)
        return result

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
        checks = [
            _common.detect_check(),
            _common.tools_check(),
            *_common.structured_output_checks("response_format", ("json_object", "json_schema")),
            *_common.instruction_role_checks("system", ("developer", "system")),
            *_common.media_checks(_common.kinds_to_check(facts, _SENDABLE)),
        ]
        model = str(settings.get("model") or "")
        if (
            model.startswith(_COMPATIBLE)
            and settings.get("api_base")
            and not (facts and facts.reasoning_levels)
        ):
            checks += _common.switched_reasoning_checks(levels, _thinking(True), _thinking(False))
        else:
            checks += _common.reasoning_level_checks(levels)
        return checks

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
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
                Preference("temperature", None),
                Preference("top_p", None),
                Preference("reasoning_level", None, "one of capabilities.reasoning_levels"),
                *_common.role_preference("system", "developer", passed),
                Preference("parallel_tool_calls", None),
                Preference("drop_params", False, "true drops parameters the provider lacks"),
                Preference(
                    "litellm_params", {}, "e.g. {vertex_project: ..., vertex_location: ...}"
                ),
            ],
            settings,
            capabilities,
        )
