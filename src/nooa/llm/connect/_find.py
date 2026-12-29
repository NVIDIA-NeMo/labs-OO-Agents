# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Find which adapters an endpoint speaks, and plan one adapter's checks.

``find_adapters`` sends each candidate plugin's detect check (one short
call) through the runner and reports which adapters it passed. Each row of
the adapter table says how Connect tries its adapter (``connect_search``):
the native adapters come first, in table order (``openai-chat``,
``openai-responses``, ``anthropic-messages``, ``google-genai``) with the provider preset's
adapter moved to the front. The fallback adapters (LiteLLM's) are tried
only when no native adapter passed, none gave an unclear answer (a rate
limit or a timeout says nothing about the API, so the user reruns
instead) and none had its key refused. A newly registered adapter with a
plugin is tried like the built-in ones. A refused key fails only the adapter that sent it; the
search stops when every adapter's key was refused. ``plan`` builds one adapter's settings, known
capabilities and checks for the second step.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

from nooa.llm.connect._metadata import PROVIDERS
from nooa.llm.connect._records import CheckResult
from nooa.llm.connect._runner import estimate_tokens, run_checks
from nooa.llm.connect._types import Check, ConnectPlugin, Endpoint, Finding
from nooa.llm.errors import ConfigError, ModelError
from nooa.llm.registry import (
    AdapterKind,
    connect_adapters,
    load_adapter_classes,
    load_connect_plugin,
)

__all__ = [
    "AdapterSearch",
    "Detection",
    "Plan",
    "adapter_order",
    "find_adapters",
    "plan",
]

_ALIAS = "connect-detect"


@dataclass(frozen=True)
class Plan:
    """What one adapter's checks need: the plugin, settings, known capabilities and checks.

    ``settings`` are the entry's adapter settings (``plugin.settings``),
    ``known`` the capabilities from metadata alone, ``checks`` the plugin's
    checks in order and ``token_estimate`` their summed estimate, to show
    before anything is sent.
    """

    adapter: str
    plugin: ConnectPlugin
    settings: dict[str, Any]
    known: dict[str, Any]
    checks: tuple[Check, ...]
    token_estimate: int


@dataclass(frozen=True)
class Detection:
    """One adapter's detect check: its result and the settings it was sent with."""

    adapter: str
    result: CheckResult
    settings: Mapping[str, Any] = field(default_factory=dict)
    fallback: bool = False

    @property
    def passed(self) -> bool:
        """Whether the endpoint answered this adapter's detect check."""
        return self.result.status == "passed"


@dataclass(frozen=True)
class AdapterSearch:
    """What ``find_adapters`` found, one ``Detection`` per adapter tried, in order.

    ``adapters`` names those that passed (the first is the one to use);
    ``fallback`` is true when the fallback adapters were tried; ``stopped``
    says why the search ended early (every adapter's key was refused, or
    the budget), else it is empty.
    """

    detections: tuple[Detection, ...]
    fallback: bool = False
    stopped: str = ""

    @property
    def adapters(self) -> tuple[str, ...]:
        return tuple(d.adapter for d in self.detections if d.passed)


def adapter_order(
    endpoint: Endpoint, candidates: Sequence[str] | None = None, *, kind: AdapterKind = "llm"
) -> list[str]:
    """``candidates`` with the provider preset's adapter first, when it is one of them.

    ``candidates`` default to the native adapters of ``kind``, in table
    order (Chat Completions comes first for a custom address: most
    self-hosted and compatible servers speak it, fewer speak Responses).
    """
    if candidates is None:
        candidates = connect_adapters(kind, "native")
    order = list(dict.fromkeys(candidates))
    preset = PROVIDERS.get(endpoint.provider or "")
    if preset is not None and preset.adapter in order:
        order.remove(preset.adapter)
        order.insert(0, preset.adapter)
    return order


def plan(adapter: str, endpoint: Endpoint, answers: Mapping[str, Any] | None = None) -> Plan:
    """The settings, known capabilities and checks of ``adapter`` for ``endpoint``.

    ``answers`` are the user's answers to the plugin's questions, by
    setting name. An adapter without a plugin, or an answer that names no
    setting of the adapter, is a ``ConfigError``.
    """
    plugin = _plugin(adapter)
    unknown = sorted(set(answers or {}) - set(load_adapter_classes(adapter)[1].model_fields))
    if unknown:
        raise ConfigError(f"adapter {adapter} has no setting {', '.join(unknown)}")
    settings = plugin.settings(endpoint, dict(answers or {}))
    known = dict(plugin.known_capabilities(endpoint, settings))
    checks = tuple(plugin.checks(endpoint, settings, known))
    return Plan(adapter, plugin, settings, known, checks, estimate_tokens(checks))


def _plugin(adapter: str) -> ConnectPlugin:
    plugin = load_connect_plugin(adapter)
    if plugin is None:
        raise ConfigError(f"adapter {adapter!r} has no Connect plugin")
    return plugin


class _Detecting:
    """The plugin, reading a ``ConfigError`` of the detect call as "not this API".

    An address that doesn't serve the adapter's API often answers 404,
    which adapters raise as ``ConfigError`` (wrong model or path); for the
    detect check that is a plain ``failed``, not a broken check.
    """

    def __init__(self, plugin: ConnectPlugin) -> None:
        self._plugin = plugin
        self.adapter = plugin.adapter

    def __getattr__(self, name: str) -> Any:
        return getattr(self._plugin, name)

    def failure(self, check: Check, exc: ModelError) -> Finding | None:
        refined = self._plugin.failure(check, exc)
        if refined is None and isinstance(exc, ConfigError):
            return Finding(
                "failed", detail=f"the endpoint does not take this adapter's request: {exc.message}"
            )
        return refined


async def _detect(
    adapter: str,
    endpoint: Endpoint,
    answers: Mapping[str, Any],
    *,
    fallback: bool,
    budget_tokens: int | None,
    api_key: str | None,
) -> Detection:
    try:
        plugin = _plugin(adapter)
        # The checks load the adapter; an adapter whose SDK is not installed fails here, with
        # the command that installs it, rather than in the middle of the checks.
        load_adapter_classes(adapter)
    except ConfigError as exc:  # for example the adapter's SDK is not installed
        return Detection(adapter, CheckResult("text", "invalid", detail=exc.message), {}, fallback)
    settings = plugin.settings(endpoint, dict(answers))
    check = plugin.detect(endpoint)
    results = [
        result
        async for result in run_checks(
            cast(ConnectPlugin, _Detecting(plugin)),
            _ALIAS,
            settings,
            [check],
            budget_tokens=budget_tokens,
            api_key=api_key,
        )
    ]
    return Detection(adapter, results[0], settings, fallback)


async def find_adapters(
    endpoint: Endpoint,
    *,
    kind: AdapterKind = "llm",
    candidates: Sequence[str] | None = None,
    fallback: Sequence[str] | None = None,
    answers: Mapping[str, Mapping[str, Any]] | None = None,
    budget_tokens: int | None = None,
    api_key: str | None = None,
) -> AdapterSearch:
    """Send each candidate's detect check and report which adapters the endpoint speaks.

    ``candidates`` (by default the native adapters of ``kind``, see
    ``connect_adapters``) are tried in ``adapter_order`` (the preset's
    adapter first); every one is tried, so the result lists all that
    passed. The ``fallback`` adapters (by default those of ``kind`` whose
    row says ``fallback``: LiteLLM's) are tried, in order, only when none
    of the candidates passed and none gave an unclear answer; pass ``()``
    to never try them. ``answers`` maps an adapter to the answers to its
    plugin's questions (such as the LiteLLM model string). An adapter whose
    call the endpoint refuses with ``AuthError`` failed, and the search goes
    on: one API's address may refuse another API's way of sending the key
    (an Anthropic address answers 401 to OpenAI's header). The search is
    ``stopped`` with "the endpoint refused the key" only when every adapter
    sent was refused. The fallback is not tried when a candidate's key was
    refused (LiteLLM would send the same key). The search also stops before
    a call that would take it over ``budget_tokens``. ``api_key`` is a typed key, as for
    ``run_checks``; without it the key variable must be set
    (``ConfigError`` before anything is sent).
    """
    answers = answers or {}
    if candidates is None:
        candidates = connect_adapters(kind, "native")
    if fallback is None:
        fallback = connect_adapters(kind, "fallback")
    detections: list[Detection] = []
    spent = 0

    async def tried(names: Sequence[str], is_fallback: bool) -> str:
        nonlocal spent
        for name in names:
            remaining = None if budget_tokens is None else budget_tokens - spent
            detection = await _detect(
                name,
                endpoint,
                answers.get(name, {}),
                fallback=is_fallback,
                budget_tokens=remaining,
                api_key=api_key,
            )
            detections.append(detection)
            spent += detection.result.tokens
            if detection.result.status == "skipped" and remaining is not None:
                return detection.result.detail
        return ""

    def refused(found: Sequence[Detection]) -> bool:
        """Whether every adapter in ``found`` that was sent got its key refused."""
        sent = [d for d in found if d.result.status not in ("skipped", "invalid")]
        return bool(sent) and all(d.result.stopped for d in sent)

    stopped = await tried(adapter_order(endpoint, candidates), False)
    native = list(detections)
    if not stopped and refused(native):
        stopped = "the endpoint refused the key"
    use_fallback = (
        not stopped
        and bool(fallback)
        and not any(d.passed for d in native)
        and not any(d.result.status == "unclear" or d.result.stopped for d in native)
    )
    if use_fallback:
        stopped = await tried(list(dict.fromkeys(fallback)), True)
        if not stopped and refused(detections[len(native) :]):
            stopped = "the endpoint refused the key"
    return AdapterSearch(tuple(detections), fallback=use_fallback, stopped=stopped)
