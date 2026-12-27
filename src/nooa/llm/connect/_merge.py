# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the entry from the checks that passed.

Only passed findings are applied: a check that failed or gave no clear
answer leaves its feature out. Capability patches add up: lists (such as
``reasoning_levels``) are joined in check order, and the ``media_input`` MIME
types are joined (per type, ``inline`` and ``url`` true when any check
showed them). Settings found by checks (such as the structured-output
setting) are applied in check order, so a later passed check wins. A setting a check found is
written only when it differs from the adapter schema's default, so the
entry keeps what the user chose plus what the checks showed is needed.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Mapping
from typing import Any

from nooa.llm.connect._records import CheckResult
from nooa.llm.registry import load_adapter_classes

__all__ = ["merge_findings"]

_UNSET = object()


def _join(current: list[Any], new: Iterable[Any]) -> list[Any]:
    joined = list(current)
    for item in new:
        if item not in joined:
            joined.append(item)
    return joined


def _join_media(current: Mapping[str, Any], patch: Mapping[str, Any]) -> dict[str, Any]:
    media = {mime: dict(support) for mime, support in current.items()}
    for mime, support in patch.items():
        if support is None:
            continue
        old = media.get(mime)
        if old is None:
            media[mime] = copy.deepcopy(dict(support))
            continue
        for flag in ("inline", "url"):
            if flag in support or flag in old:
                old[flag] = bool(old.get(flag, flag == "inline")) or bool(
                    support.get(flag, flag == "inline")
                )
    return media


def _apply(capabilities: dict[str, Any], patch: Mapping[str, Any]) -> None:
    for key, value in patch.items():
        if key == "media_input":
            capabilities["media_input"] = _join_media(capabilities.get("media_input") or {}, value)
        elif isinstance(value, (list, tuple)):
            capabilities[key] = _join(capabilities.get(key) or [], value)
        else:
            capabilities[key] = value


def merge_findings(
    adapter: str,
    settings: Mapping[str, Any],
    known: Mapping[str, Any],
    results: Iterable[CheckResult],
) -> dict[str, Any]:
    """The entry for ``adapter``: ``settings``, the passed findings and ``known`` capabilities.

    ``settings`` are the plugin's settings (``ConnectPlugin.settings``),
    ``known`` its capabilities from metadata (``known_capabilities``) and
    ``results`` the runner's results in check order. The entry has
    ``adapter``, the settings, ``capabilities`` and, when a passed check
    gave any, ``reasoning_settings`` for the levels in
    ``capabilities.reasoning_levels``. ``write_entry`` checks that it loads.
    """
    _, settings_model = load_adapter_classes(adapter)
    fields = settings_model.model_fields
    capabilities: dict[str, Any] = copy.deepcopy(dict(known))
    found: dict[str, Any] = {}
    reasoning: dict[str, dict[str, Any]] = {}
    for result in results:
        finding = result.finding
        if result.status != "passed" or finding is None or finding.status != "passed":
            continue
        _apply(capabilities, finding.capabilities)
        found.update(finding.settings)
        for level, values in finding.reasoning_settings.items():
            reasoning[level] = copy.deepcopy(dict(values))
    entry: dict[str, Any] = {"adapter": adapter, **settings}
    for key, value in found.items():
        field = fields.get(key)
        default = _UNSET if field is None else field.get_default(call_default_factory=True)
        if key not in settings and value == default:
            continue
        entry[key] = value
    levels = capabilities.get("reasoning_levels") or []
    kept = {level: values for level, values in reasoning.items() if level in levels}
    entry["capabilities"] = capabilities
    if kept:
        entry["reasoning_settings"] = kept
    return entry
