# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter table: which class and config schema an ``adapter:`` name means.

One row per adapter. Classes are written as ``"module:Name"`` strings and
imported only when an entry uses that adapter, so loading one adapter never
imports another adapter's SDK. A row also says which of the adapter's
settings carry the two standard load settings (reply ceiling and reasoning
level), because each API names them in its own terms; ``None`` means the
adapter has no such setting. Other settings, such as sampling, are
adapter-specific and keep the adapter's own names. It also names the settings fields
with the provider model id and the endpoint address, and how to build HTTP clients that loads for the same endpoint share.

Each row also has a ``kind``: ``"llm"`` for adapters that ``load_llm``
wraps in an ``LLM``, ``"decision"`` for decision adapters that
``load_decision_model`` wraps in a ``DecisionModel``. Each loader takes only
entries of its kind.

``register_adapter`` adds a row, for plugins and tests.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel

from nooa.llm.errors import ConfigError

__all__ = [
    "AdapterKind",
    "AdapterSpec",
    "adapter_names",
    "adapter_spec",
    "adapter_settings_schema",
    "load_adapter_classes",
    "load_connection_factory",
    "register_adapter",
]


AdapterKind = Literal["llm", "decision"]
"""What an adapter is for: ``"llm"`` (``load_llm``) or ``"decision"`` (``load_decision_model``)."""

_KINDS = ("llm", "decision")


@dataclass(frozen=True)
class AdapterSpec:
    """One row of the adapter table.

    ``adapter`` and ``settings`` are the adapter class and its config schema
    (a pydantic model), each a class or a ``"module:Name"`` string.
    ``max_output_tokens`` and ``reasoning_level`` name the settings field
    each standard load setting goes to, or ``None``.
    ``model`` names the settings field with the provider model id (it
    becomes ``LLM.model``) and ``endpoint`` the field with the endpoint
    address (``base_url``, ``api_base``... in the adapter's own terms), or
    ``None`` when the adapter has none; both make up the limiter key.
    ``connections`` builds the HTTP clients that loads for the same endpoint
    share: a function (or ``"module:function"`` string) that takes no
    arguments and returns new adapter options (such as ``http_client``), or
    ``None`` when the adapter keeps its own (LiteLLM pools on its own).
    ``kind`` says which loader takes the adapter's entries: ``"llm"``
    (``load_llm``) or ``"decision"`` (``load_decision_model``).
    """

    adapter: str | type
    settings: str | type
    max_output_tokens: str | None
    reasoning_level: str | None
    model: str = "model"
    endpoint: str | None = None
    connections: str | Callable[[], Mapping[str, Any]] | None = None
    kind: AdapterKind = "llm"

    def load_setting_field(self, name: str) -> str | None:
        """The settings field the standard load setting ``name`` goes to, or ``None``."""
        return {
            "max_output_tokens": self.max_output_tokens,
            "reasoning_level": self.reasoning_level,
        }[name]


_ADAPTERS: dict[str, AdapterSpec] = {
    "openai-chat": AdapterSpec(
        adapter="nooa.llm.adapters.openai_chat:OpenAIChatAdapter",
        settings="nooa.llm.adapters.openai_chat:OpenAIChatSettings",
        max_output_tokens="max_completion_tokens",
        reasoning_level="reasoning_effort",
        endpoint="base_url",
        connections="nooa.llm.adapters.openai_chat:connection_options",
    ),
    "openai-responses": AdapterSpec(
        adapter="nooa.llm.adapters.openai_responses:OpenAIResponsesAdapter",
        settings="nooa.llm.adapters.openai_responses:OpenAIResponsesSettings",
        max_output_tokens="max_output_tokens",
        reasoning_level="reasoning_effort",
        endpoint="base_url",
        connections="nooa.llm.adapters.openai_responses:connection_options",
    ),
    "anthropic-messages": AdapterSpec(
        adapter="nooa.llm.adapters.anthropic_messages:AnthropicMessagesAdapter",
        settings="nooa.llm.adapters.anthropic_messages:AnthropicMessagesSettings",
        max_output_tokens="max_tokens",
        reasoning_level="effort",
        endpoint="base_url",
        connections="nooa.llm.adapters.anthropic_messages:connection_options",
    ),
    "litellm-chat": AdapterSpec(
        adapter="nooa.llm.adapters.litellm_chat:LiteLLMChatAdapter",
        settings="nooa.llm.adapters.litellm_chat:LiteLLMChatSettings",
        max_output_tokens="max_tokens",
        reasoning_level="reasoning_effort",
        endpoint="api_base",
    ),
    "litellm-responses": AdapterSpec(
        adapter="nooa.llm.adapters.litellm_responses:LiteLLMResponsesAdapter",
        settings="nooa.llm.adapters.litellm_responses:LiteLLMResponsesSettings",
        max_output_tokens="max_output_tokens",
        reasoning_level="reasoning_effort",
        endpoint="api_base",
    ),
    "systemone-decisions": AdapterSpec(
        adapter="nooa.llm.adapters.systemone_decisions:SystemOneDecisionsAdapter",
        settings="nooa.llm.adapters.systemone_decisions:SystemOneDecisionsSettings",
        max_output_tokens=None,
        reasoning_level=None,
        endpoint="endpoint",
        connections="nooa.llm.adapters.systemone_decisions:connection_options",
        kind="decision",
    ),
    "openai-decisions": AdapterSpec(
        adapter="nooa.llm.adapters.openai_decisions:OpenAIDecisionsAdapter",
        settings="nooa.llm.adapters.openai_decisions:OpenAIDecisionsSettings",
        max_output_tokens=None,
        reasoning_level=None,
        endpoint="base_url",
        connections="nooa.llm.adapters.openai_decisions:connection_options",
        kind="decision",
    ),
}


def register_adapter(
    name: str,
    *,
    adapter: str | type,
    settings: str | type,
    max_output_tokens: str | None = None,
    reasoning_level: str | None = None,
    model: str = "model",
    endpoint: str | None = None,
    connections: str | Callable[[], Mapping[str, Any]] | None = None,
    kind: AdapterKind = "llm",
    replace: bool = False,
) -> AdapterSpec:
    """Add the adapter ``name`` to the table and return its row.

    An existing name is an error unless ``replace`` is true. Classes may be
    given directly or as ``"module:Name"`` strings, imported on first use.
    ``kind`` is ``"llm"`` or ``"decision"``.
    """
    if not name or not isinstance(name, str):
        raise ValueError("an adapter name must be a non-empty string")
    if kind not in _KINDS:
        raise ValueError(f"an adapter kind must be 'llm' or 'decision', got {kind!r}")
    if name in _ADAPTERS and not replace:
        raise ValueError(f"adapter {name!r} is already registered; pass replace=True to replace it")
    spec = AdapterSpec(
        adapter,
        settings,
        max_output_tokens,
        reasoning_level,
        model=model,
        endpoint=endpoint,
        connections=connections,
        kind=kind,
    )
    _ADAPTERS[name] = spec
    return spec


def adapter_names(kind: AdapterKind | None = None) -> tuple[str, ...]:
    """The registered adapter names, sorted; only those of ``kind`` when given."""
    return tuple(sorted(name for name, spec in _ADAPTERS.items() if kind in (None, spec.kind)))


def adapter_spec(name: str) -> AdapterSpec:
    """The row for ``name``; an unknown name is a ``ConfigError`` listing the known ones."""
    try:
        return _ADAPTERS[name]
    except KeyError:
        raise ConfigError(
            f"unknown adapter {name!r}; known adapters: {', '.join(adapter_names())}",
        ) from None


def _resolve(adapter_name: str, target: Any) -> Any:
    if not isinstance(target, str):
        return target
    module_name, _, attr = target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ConfigError(
            f"adapter {adapter_name!r} is not available: importing {module_name} failed ({exc})",
        ) from exc
    try:
        return getattr(module, attr)
    except AttributeError:
        raise ConfigError(
            f"adapter {adapter_name!r} is not available: {target} does not exist"
        ) from None


def load_adapter_classes(name: str) -> tuple[type, type[BaseModel]]:
    """Import and return ``(adapter class, settings model)`` for the adapter ``name``.

    An unknown name, or a module that can't be imported (for example because
    the adapter's SDK is not installed), is a ``ConfigError`` naming the
    adapter.
    """
    spec = adapter_spec(name)
    return _resolve(name, spec.adapter), _resolve(name, spec.settings)


def load_connection_factory(name: str) -> Callable[[], Mapping[str, Any]] | None:
    """The function that builds the shared HTTP clients of the adapter ``name``, or ``None``.

    Imported on first use, like the adapter class; a module that can't be
    imported is a ``ConfigError`` naming the adapter.
    """
    spec = adapter_spec(name)
    if spec.connections is None:
        return None
    return _resolve(name, spec.connections)


def adapter_settings_schema(name: str) -> dict[str, Any]:
    """The JSON schema of the adapter's config schema: its keys, types, defaults and descriptions."""
    _, settings = load_adapter_classes(name)
    return settings.model_json_schema()
