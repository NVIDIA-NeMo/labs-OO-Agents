# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect plugin interface: what one plugin per adapter provides.

A plugin knows one adapter's config schema. It says which settings to ask
for, builds the entry's settings in the adapter's own keys, and lists the
check calls that find out what the endpoint supports. It never sends
anything itself: the runner (``nooa.llm.connect.run_checks``) sends each
``Check`` through ``load_llm`` and the ``LLM`` class, or through
``load_decision_model`` and ``DecisionModel`` for a decision adapter, so a
check exercises the same adapter code the runtime uses.

Plugins of LLM adapters and of decision adapters have the same interface.
Their checks differ only in the request and reply types: an LLM check
sends an ``LLMRequest`` and judges an ``LLMResponse``, a decision check
sends a ``DecisionRequest`` and judges a ``DecisionResponse``.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import ModelError
from nooa.llm.types import LLMRequest

if TYPE_CHECKING:
    from nooa.decisions.requests import DecisionRequest

__all__ = [
    "Check",
    "ConnectPlugin",
    "Endpoint",
    "Finding",
    "ModelFacts",
    "Preference",
    "Question",
]

FindingStatus = Literal["passed", "failed", "unclear"]
"""What a check showed: the feature works, it doesn't, or the call gave no clear answer."""


@dataclass(frozen=True)
class ModelFacts:
    """What the endpoint's model listing or catalogue says about one model.

    Facts only, no calls: ``None`` or empty means the listing didn't say.
    ``source`` names where they came from (for example the listing URL);
    ``sources`` says it per fact (``context_window``, ``max_output_tokens``,
    ``media``, ``reasoning_levels``: ``endpoint``, ``endpoint_input_limit``
    or ``catalogue``). ``model_id`` is the id of the record the facts came
    from. ``context_window`` is already bounded by ``max_input_tokens``.
    ``media`` holds the input kinds the listing advertises (``image``,
    ``pdf``, ``audio``, ``video``): ``None`` when it says nothing, ``()``
    for text only. ``reasoning`` holds an Anthropic record's thinking and
    effort flags (``{"thinking": {"supported": True, ...}, ...}``).
    ``nooa.llm.connect.model_facts`` builds these from listing records.
    """

    context_window: int | None = None
    max_output_tokens: int | None = None
    input_modalities: tuple[str, ...] = ()
    reasoning_levels: tuple[str, ...] = ()
    source: str = ""
    model_id: str | None = None
    max_input_tokens: int | None = None
    media: tuple[str, ...] | None = None
    supported_parameters: tuple[str, ...] = ()
    reasoning: Mapping[str, Any] = field(default_factory=dict)
    sources: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Endpoint:
    """What the user gave before the adapter is known; the same for every adapter.

    ``model`` is the exact model id the endpoint expects. ``api_key_env``
    names the variable that holds the key; the key itself never appears
    here. ``provider`` is the preset the user picked, if any (such as
    ``"openai"`` or ``"custom"``).
    """

    model: str
    base_url: str | None = None
    api_key_env: str | None = None
    provider: str | None = None
    metadata: ModelFacts | None = None


@dataclass(frozen=True)
class Question:
    """One setting a plugin asks for.

    ``key`` is the adapter's own setting name (such as ``"instruction_role"``);
    the answer goes into ``ConnectPlugin.settings`` under that key. A
    frontend renders ``prompt`` with ``default`` and, when given, the
    ``choices``.
    """

    key: str
    prompt: str
    default: Any = None
    choices: Sequence[Any] | None = None


@dataclass(frozen=True)
class Finding:
    """What one check showed, and what it adds to the entry when it passed.

    ``capabilities`` is a patch for the ``capabilities:`` block,
    ``settings`` one for the adapter settings and ``reasoning_settings``
    one for the entry's ``reasoning_settings:`` (level name to the adapter
    settings that level sends). Only passed findings are applied: a check
    that failed or gave no clear answer leaves its feature out. ``detail``
    is shown to the user and kept in the check record.
    """

    status: FindingStatus
    capabilities: Mapping[str, Any] = field(default_factory=dict)
    settings: Mapping[str, Any] = field(default_factory=dict)
    reasoning_settings: Mapping[str, Mapping[str, Any]] = field(default_factory=dict)
    detail: str = ""


@dataclass(frozen=True)
class Check:
    """One test call, sent by the runner through the real adapter.

    ``name`` identifies the check, such as ``"text"``, ``"tools"``,
    ``"structured_output:json_schema"`` or ``"media:image/png"``.
    The candidate is loaded with ``trial`` as its capabilities block (the
    block must claim what the check tests, or the ``LLM`` class masks or
    rejects that part before it reaches the endpoint), the entry's
    settings with ``settings`` merged over them (for this call only) and,
    when given, ``reasoning_settings`` as the entry's ``reasoning_settings:``.
    ``request`` is an ``LLMRequest`` for an LLM adapter and a
    ``DecisionRequest`` for a decision adapter; ``judge`` reads the reply.
    ``reasoning_level`` and ``reply_cap`` are the standard load settings
    for the call (LLM adapters only). ``token_estimate`` counts against the
    run's budget until the reply reports its usage; with a ``follow_up`` it
    covers both calls, and a call without usage is charged half of it. ``timeout_seconds`` is
    the adapter's request timeout for the call. A check runs only if every
    check named in ``needs`` passed, and is skipped when every check named
    in ``unless`` passed, or when any check named in ``unless_any`` passed
    (a fallback that isn't needed then).

    ``follow_up`` makes an LLM check two calls on the same loaded model:
    it gets the first reply and returns the second request (for example the
    conversation so far plus the reply, to see that the reply's reasoning
    goes back in), or a ``Finding`` that ends the check there. ``judge``
    then reads the second reply. Not for decision checks.
    """

    name: str
    request: LLMRequest | DecisionRequest
    judge: Callable[[Any], Finding]
    trial: Capabilities = field(default_factory=Capabilities)
    settings: Mapping[str, Any] = field(default_factory=dict)
    reasoning_settings: Mapping[str, Mapping[str, Any]] | None = None
    reasoning_level: str | None = None
    reply_cap: int | None = None
    token_estimate: int = 1_000
    timeout_seconds: float = 60.0
    unless: tuple[str, ...] = ()
    unless_any: tuple[str, ...] = ()
    needs: tuple[str, ...] = ()
    follow_up: Callable[[Any], LLMRequest | Finding] | None = None


@dataclass(frozen=True)
class Preference:
    """An optional setting the writer adds as a comment with its default.

    ``key`` is a setting of the adapter's schema, or a dotted path into a
    nested setting (``reasoning.summary``), and ``default`` its value there;
    a dotted key is written as nested YAML comments. Uncommenting its lines
    must give an entry that still loads. ``note`` is a short comment after
    the value.
    """

    key: str
    default: Any
    note: str = ""


@runtime_checkable
class ConnectPlugin(Protocol):
    """The Connect plugin of one adapter; the adapter table names it.

    ``adapter`` is the adapter's name in the table. A plugin reads only its
    own adapter's schema and never sends anything itself.

    - ``questions``: the settings to ask the user for.
    - ``settings``: the entry's settings in the adapter's own keys (model,
      address, key variable and the answers); they must pass the adapter's
      config schema.
    - ``known_capabilities``: capability facts from the endpoint's metadata
      (or other local tables) for the entry's ``settings``, such as
      ``context_window``; no calls.
    - ``detect``: the cheapest check that shows the endpoint speaks this
      adapter's API.
    - ``checks``: the feature checks for an endpoint that passed ``detect``.
    - ``failure``: how a failure of one check reads, or ``None`` for the
      runner's default by error class.
    - ``preferences``: the optional settings written as comments, for the
      entry's ``settings`` (with its ``reasoning_settings`` when it has
      them) and ``capabilities``; ``passed`` names the checks that passed
      (empty when none ran), so a preference is offered only where a check
      showed it works.
    """

    adapter: str

    def questions(self, endpoint: Endpoint) -> Sequence[Question]: ...

    def settings(self, endpoint: Endpoint, answers: Mapping[str, Any]) -> dict[str, Any]: ...

    def known_capabilities(
        self, endpoint: Endpoint, settings: Mapping[str, Any]
    ) -> Mapping[str, Any]: ...

    def detect(self, endpoint: Endpoint) -> Check: ...

    def checks(
        self,
        endpoint: Endpoint,
        settings: Mapping[str, Any],
        known: Mapping[str, Any],
    ) -> Sequence[Check]: ...

    def failure(self, check: Check, exc: ModelError) -> Finding | None: ...

    def preferences(
        self,
        settings: Mapping[str, Any],
        capabilities: Capabilities,
        passed: Collection[str] = (),
    ) -> Sequence[Preference]: ...
