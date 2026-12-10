# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin of ``anthropic-messages`` (the Anthropic Messages API and gateways).

Checks, after the detect check (``text``): tools, the API's structured
outputs (the adapter's ``structured_outputs: true``, written when it
works; without it the adapter asks for the output type in an
instruction), images per MIME
type and PDF inline (the API takes no audio or video), and the reasoning
levels. The instructions always go in the API's ``system`` field, so there
is no instruction-role check.

Reasoning follows what the model's record in the Models API says
(``ModelFacts.reasoning``):

- Effort (current models, and the default when the metadata says
  nothing): one check per effort level (the record's levels, else ``low``,
  ``medium`` and ``high``), sent as ``effort`` alone; a level passes when
  the reply is right, and is written in ``capabilities.reasoning_levels``.
  Only for a level the endpoint refuses that way, a second check sends it
  with ``thinking: {type: adaptive}``; when that passes, the entry gets
  ``thinking: {type: adaptive}`` as a setting, and the feature checks after
  it run with that setting too. Otherwise adaptive thinking stays a
  commented preference. A server may accept an effort it ignores, so a
  passed effort level shows the endpoint takes it, not that it changes how
  the model thinks. When no effort level passes either way, the
  token-budget checks below run as a fallback (``reasoning:<level>:budget``,
  for an older model behind a gateway that publishes no record), unless the
  record says the model has no budget thinking.
- Thinking with a token budget only (older models): ``low``, ``medium`` and
  ``high`` are budgets below the entry's ``max_tokens`` (1024, a quarter
  and half of it), each sent as ``thinking: {type: enabled,
  budget_tokens: N}`` and written in ``reasoning_settings``.
- No thinking: no reasoning checks.

The context window and reply limit come from the metadata.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Collection, Mapping, Sequence
from typing import Any

from nooa.llm.capabilities import Capabilities
from nooa.llm.connect._types import Check, Endpoint, Finding, ModelFacts, Preference, Question
from nooa.llm.connect.plugins import _common
from nooa.llm.errors import ModelError

__all__ = ["AnthropicMessagesConnect", "budget_levels"]

_EFFORTS = ("low", "medium", "high")
_DEFAULT_MAX_TOKENS = 8192
_MIN_BUDGET = 1024
_ADAPTIVE: Mapping[str, Any] = {"thinking": {"type": "adaptive"}}
_SENDABLE: Mapping[str, Sequence[str]] = {
    "image": _common.MEDIA_TYPES["image"],
    "pdf": _common.MEDIA_TYPES["pdf"],
}


def _supported(facts: ModelFacts | None, *path: str) -> bool | None:
    """The ``supported`` flag at ``path`` in the record's reasoning fields, or ``None``."""
    node: Any = facts.reasoning if facts is not None else None
    for key in path:
        if not isinstance(node, Mapping):
            return None
        node = node.get(key)
    if not isinstance(node, Mapping):
        return None
    flag = node.get("supported")
    return flag if isinstance(flag, bool) else None


def _reasoning_style(facts: ModelFacts | None) -> str:
    """``effort``, ``budget`` or ``none``: how this model's thinking is controlled."""
    if facts is not None and facts.reasoning_levels:
        return "effort"  # the record lists effort levels for adaptive thinking
    thinking = _supported(facts, "thinking")
    if thinking is None:
        return "effort"  # the metadata says nothing: assume a current model
    if thinking is False:
        return "none"
    adaptive = _supported(facts, "thinking", "types", "adaptive")
    effort = _supported(facts, "effort")
    if adaptive is not False and effort is not False:
        return "effort"
    if _supported(facts, "thinking", "types", "enabled") is False:
        return "none"
    return "budget"


def _ceiling(settings: Mapping[str, Any], known: Mapping[str, Any]) -> int:
    """The entry's ``max_tokens``: the one set, else the default lowered to the model's limit."""
    value = settings.get("max_tokens")
    if isinstance(value, int) and not isinstance(value, bool):
        return value
    limit = known.get("max_output_tokens")
    if isinstance(limit, int) and 0 < limit < _DEFAULT_MAX_TOKENS:
        return limit
    return _DEFAULT_MAX_TOKENS


def budget_levels(max_tokens: int) -> dict[str, dict[str, Any]]:
    """``low``, ``medium`` and ``high`` thinking budgets below ``max_tokens``.

    The budgets are 1024 (the API's least), a quarter and half of
    ``max_tokens``; a level whose budget isn't above the one before, or not
    below ``max_tokens``, is left out.
    """
    budgets = {"low": _MIN_BUDGET, "medium": max_tokens // 4, "high": max_tokens // 2}
    levels: dict[str, dict[str, Any]] = {}
    last = 0
    for level, budget in budgets.items():
        if budget < _MIN_BUDGET or budget <= last or budget >= max_tokens:
            continue
        levels[level] = {"thinking": {"type": "enabled", "budget_tokens": budget}}
        last = budget
    return levels


def _effort_checks(levels: Sequence[str]) -> list[Check]:
    """Per level: ``effort`` alone, then, only if that fails, ``effort`` with adaptive thinking.

    Effort alone needs no thinking, so a right answer is enough. The
    adaptive check asks for reasoning in the reply, as the shared level
    checks do, and a pass writes ``thinking: {type: adaptive}``.
    """
    checks = []
    for check in _common.reasoning_level_checks(levels):
        level = check.reasoning_level or ""

        def alone(response: Any, level: str = level) -> Finding:
            if "391" not in _common.reply_text(response):
                return Finding("unclear", detail=f"effort {level}: the answer was wrong")
            return Finding(
                "passed",
                capabilities={"reasoning_levels": [level]},
                detail=f"effort {level} accepted without thinking",
            )

        judge = check.judge

        def adaptive(response: Any, judge: Any = judge) -> Finding:
            finding: Finding = judge(response)
            if finding.status != "passed":
                return finding
            return Finding(
                "passed",
                capabilities=finding.capabilities,
                settings=_ADAPTIVE,
                detail=f"{finding.detail}, with adaptive thinking",
            )

        # thinking stays off here, also after an adaptive check passed
        checks.append(dataclasses.replace(check, judge=alone, settings={"thinking": None}))
        checks.append(
            dataclasses.replace(
                check,
                name=f"{check.name}:adaptive",
                judge=adaptive,
                settings=_ADAPTIVE,
                unless=(check.name,),
            )
        )
    return checks


def _budget_checks(
    levels: Mapping[str, Mapping[str, Any]], *, unless_any: tuple[str, ...] = ()
) -> list[Check]:
    """One check per budget level, sent through ``reasoning_settings``; no reply cap of its own.

    With ``unless_any`` (the effort checks) they are a fallback: named
    ``reasoning:<level>:budget`` and skipped when any effort check passed.
    """
    checks = []
    for level, values in levels.items():
        for check in _common.reasoning_level_checks((level,)):
            judge = check.judge

            def budget(
                response: Any, judge: Any = judge, level: str = level, values: Any = values
            ) -> Finding:
                finding = judge(response)
                if finding.status != "passed":
                    return finding
                return Finding(
                    "passed",
                    capabilities=finding.capabilities,
                    reasoning_settings={level: values},
                    detail=finding.detail,
                )

            checks.append(
                dataclasses.replace(
                    check,
                    name=f"{check.name}:budget" if unless_any else check.name,
                    judge=budget,
                    reasoning_settings={level: values},
                    reply_cap=None,
                    token_estimate=values["thinking"]["budget_tokens"] + 1_000,
                    unless_any=unless_any,
                )
            )
    return checks


class AnthropicMessagesConnect:
    """Connect plugin of the ``anthropic-messages`` adapter."""

    adapter = "anthropic-messages"

    def questions(self, endpoint: Endpoint) -> Sequence[Question]:
        return [
            Question(
                "max_tokens",
                f"Reply ceiling in tokens (empty: {_DEFAULT_MAX_TOKENS}; the API requires one)",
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
        checks = [_common.detect_check()]
        style = _reasoning_style(facts)
        efforts: list[Check] = []
        if style == "effort":
            # first, so a thinking setting they find is used by the feature checks
            levels = tuple(facts.reasoning_levels) if facts and facts.reasoning_levels else _EFFORTS
            efforts = _effort_checks(levels)
            checks += efforts
        checks += [
            _common.tools_check(),
            *_common.structured_output_checks("structured_outputs", (True,)),
            *_common.media_checks(_common.kinds_to_check(facts, _SENDABLE)),
        ]
        if style == "budget":
            checks += _budget_checks(budget_levels(_ceiling(settings, known)))
        elif efforts and _supported(facts, "thinking", "types", "enabled") is not False:
            # thinking budgets only when no effort level worked
            checks += _budget_checks(
                budget_levels(_ceiling(settings, known)),
                unless_any=tuple(check.name for check in efforts),
            )
        return checks

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
        return None

    def preferences(
        self,
        settings: Mapping[str, Any],
        capabilities: Capabilities,
        passed: Collection[str] = (),
    ) -> Sequence[Preference]:
        ceiling = _DEFAULT_MAX_TOKENS
        if capabilities.max_output_tokens is not None:
            ceiling = min(ceiling, capabilities.max_output_tokens)
        preferences = [
            Preference("max_tokens", ceiling, "reply ceiling (the API requires one)"),
            Preference("effort", None, "one of capabilities.reasoning_levels"),
            Preference("thinking", None, "{type: adaptive}: the model also thinks"),
            Preference("cache_ttl", None, "5m | 1h"),
            Preference("automatic_cache", False, "true caches the whole prompt"),
            Preference("disable_parallel_tool_use", None),
        ]
        return _common.open_preferences(preferences, settings, capabilities, level_setting="effort")
