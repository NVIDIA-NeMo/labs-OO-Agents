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
metadata's, else ``low``, ``medium`` and ``high`` as ``reasoning_level``)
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
from nooa.llm.errors import ModelError
from nooa.llm.types import Input, LLMRequest, LLMResponse, Reasoning

__all__ = ["LiteLLMResponsesConnect"]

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


def _encrypted_reasoning_check(first: Check) -> Check:
    """Two calls at the selected check's level: the reply's encrypted reasoning goes back in the second.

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


class LiteLLMResponsesConnect:
    """Connect plugin of the ``litellm-responses`` adapter."""

    adapter = "litellm-responses"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return _litellm.questions(endpoint)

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
        if settings.get("store") is not True:
            for check in reasoning:
                if check.reasoning_level not in (None, "none", "minimal"):
                    checks.append(_encrypted_reasoning_check(check))
                    break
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
                Preference("reasoning_level", None, "one of capabilities.reasoning_levels"),
                Preference("reasoning.summary", None, "auto | concise | detailed"),
                *_common.role_preference("developer", "system", passed),
                Preference("store", False, "true lets the provider keep responses"),
                Preference("drop_params", False, "true drops parameters the provider lacks"),
                Preference("litellm_params", {}, "e.g. {use_chat_completions_api: true}"),
            ],
            settings,
            capabilities,
        )
