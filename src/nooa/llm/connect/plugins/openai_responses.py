# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``openai-responses`` (the Responses API).

Checks, after the detect check (``text``): tools, the ``text_format``
setting for structured output (``json_object`` and ``json_schema``, each
on its own; ``json_schema`` is written when it works), both instruction
roles (``developer`` is the schema's default), images per MIME type and
PDF inline (the adapter sends no audio or video), the reasoning levels
(the metadata's, else ``low``, ``medium`` and ``high`` as
``reasoning_level``, sent as ``reasoning.effort``) and encrypted reasoning: with ``store: false`` (the
default) a reasoning reply's encrypted content must go back in the next
turn, so ``reasoning:encrypted`` sends a second call with the first reply
in the history. The context window and reply limit come from the
metadata. ``cost_field`` is read from the usage of the detect check's
reply (see ``_common.cost_field``).
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._types import Check, Endpoint, Finding, Preference, Question
from nooa.llm.connect.plugins import _common
from nooa.llm.errors import ModelError
from nooa.llm.types import Input, LLMRequest, LLMResponse, Reasoning

__all__ = ["OpenAIResponsesConnect"]

_EFFORTS = ("low", "medium", "high")
_SENDABLE: Mapping[str, Sequence[str]] = {
    "image": _common.MEDIA_TYPES["image"],
    "pdf": _common.MEDIA_TYPES["pdf"],
}
ENCRYPTED = "reasoning:encrypted"


def _encrypted(response: LLMResponse) -> bool:
    return any(
        isinstance(part, Reasoning) and bool((part.native or {}).get("encrypted_content"))
        for part in response.output.parts
    )


def encrypted_reasoning_check(first: Check) -> Check:
    """Two calls at ``first.reasoning_level``: the reply's encrypted reasoning goes back in the second.

    ``first`` is the level's own check, whose request and trial it reuses.
    Without encrypted content in the first reply the check fails: later
    turns would go without the earlier reasoning.
    """

    def follow_up(response: LLMResponse) -> LLMRequest | Finding:
        if not _encrypted(response):
            return Finding(
                "failed",
                detail="the reply carried no encrypted reasoning, so with store: false "
                "later turns go without it",
            )
        assert isinstance(first.request, LLMRequest)
        return LLMRequest(
            turns=(
                *first.request.turns,
                response.output,
                Input(parts=("Add 1 to that number. Reply with the number only.",)),
            )
        )

    def judge(response: LLMResponse) -> Finding:
        if "392" in _common.reply_text(response):
            return Finding("passed", detail="encrypted reasoning went back in the next turn")
        return Finding("unclear", detail="the second reply was not the expected answer")

    return Check(
        ENCRYPTED,
        first.request,
        judge,
        trial=first.trial,
        reasoning_level=first.reasoning_level,
        reply_cap=first.reply_cap,
        token_estimate=2 * first.token_estimate,
        needs=(first.name,),
        follow_up=follow_up,
    )


def encrypted_reasoning_checks(
    reasoning: Sequence[Check], settings: Mapping[str, Any]
) -> list[Check]:
    """Follow up the first level that can carry reasoning, unless the server stores it."""
    if settings.get("store") is not True:
        for check in reasoning:
            if check.reasoning_level not in (None, "none", "minimal"):
                return [encrypted_reasoning_check(check)]
    return []


def encrypted_reasoning_failure(check: Check, exc: ModelError) -> Finding | None:
    """Explain a refused encrypted-reasoning follow-up, leaving other failures to the caller."""
    if check.name == ENCRYPTED:
        return Finding(
            "failed",
            detail=f"the endpoint refused earlier encrypted reasoning ({type(exc).__name__}: "
            f"{exc.message}); with store: false multi-turn reasoning may fail, "
            "consider store: true",
        )
    return None


class OpenAIResponsesConnect:
    """Connect plugin of the ``openai-responses`` adapter."""

    adapter = "openai-responses"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return [
            Question(
                "max_output_tokens",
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
        reasoning = _common.reasoning_level_checks(levels)
        checks = [
            _common.with_observed_settings(_common.detect_check(), _common.observed_cost),
            _common.tools_check(),
            *_common.structured_output_checks("text_format", ("json_object", "json_schema")),
            *_common.instruction_role_checks("developer", ("system", "developer")),
            *_common.media_checks(_common.kinds_to_check(facts, _SENDABLE)),
            *reasoning,
        ]
        checks.extend(encrypted_reasoning_checks(reasoning, settings))
        return checks

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
        return encrypted_reasoning_failure(check, exc)

    def preferences(
        self,
        settings: Mapping[str, Any],
        capabilities: Capabilities,
        passed: Collection[str] = (),
    ) -> Sequence[Preference]:
        return _common.open_preferences(
            [
                Preference("reasoning_level", None, "one of capabilities.reasoning_levels"),
                Preference("max_output_tokens", None, "reply ceiling"),
                Preference("reasoning.summary", None, "auto | concise | detailed"),
                *_common.role_preference("developer", "system", passed),
                Preference("store", False, "true lets the server keep responses"),
                Preference("service_tier", None),
                Preference("prompt_cache_retention", None, "in_memory | 24h"),
                Preference("cache_key_header", None, "header that also carries the cache key"),
            ],
            settings,
            capabilities,
        )
