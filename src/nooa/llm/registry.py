# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter table: which class and config schema an ``adapter:`` name means.

One row per adapter. Classes are written as ``"module:Name"`` strings and
imported only when an entry uses that adapter, so loading one adapter never
imports another adapter's SDK. A row also says which of the adapter's
settings carry the three standard load settings (reply ceiling, reasoning
level, temperature), because each API names them in its own terms; ``None``
means the adapter has no such setting.

``register_adapter`` adds a row, for plugins and tests.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel

from nooa.llm.errors import LLMFailure

__all__ = [
    "AdapterSpec",
    "adapter_names",
    "adapter_spec",
    "adapter_settings_schema",
    "load_adapter_classes",
    "register_adapter",
    "unregister_adapter",
]


@dataclass(frozen=True)
class AdapterSpec:
    """One row of the adapter table.

    ``adapter`` and ``settings`` are the adapter class and its config schema
    (a pydantic model), each a class or a ``"module:Name"`` string.
    ``max_output_tokens``, ``reasoning_level`` and ``temperature`` name the
    settings field each standard load setting goes to, or ``None``.
    """

    adapter: str | type
    settings: str | type
    max_output_tokens: str | None
    reasoning_level: str | None
    temperature: str | None

    def load_setting_field(self, name: str) -> str | None:
        """The settings field the standard load setting ``name`` goes to, or ``None``."""
        return {
            "max_output_tokens": self.max_output_tokens,
            "reasoning_level": self.reasoning_level,
            "temperature": self.temperature,
        }[name]


_ADAPTERS: dict[str, AdapterSpec] = {
    "openai-chat": AdapterSpec(
        adapter="nooa.llm.adapters.openai_chat:OpenAIChatAdapter",
        settings="nooa.llm.adapters.openai_chat:OpenAIChatSettings",
        max_output_tokens="max_completion_tokens",
        reasoning_level="reasoning_effort",
        temperature="temperature",
    ),
    "openai-responses": AdapterSpec(
        adapter="nooa.llm.adapters.openai_responses:OpenAIResponsesAdapter",
        settings="nooa.llm.adapters.openai_responses:OpenAIResponsesSettings",
        max_output_tokens="max_output_tokens",
        reasoning_level="reasoning_effort",
        temperature="temperature",
    ),
    "anthropic-messages": AdapterSpec(
        adapter="nooa.llm.adapters.anthropic_messages:AnthropicMessagesAdapter",
        settings="nooa.llm.adapters.anthropic_messages:AnthropicMessagesSettings",
        max_output_tokens="max_tokens",
        reasoning_level="effort",
        temperature=None,  # the current Messages API has no sampling settings
    ),
    "litellm-chat": AdapterSpec(
        adapter="nooa.llm.adapters.litellm_chat:LiteLLMChatAdapter",
        settings="nooa.llm.adapters.litellm_chat:LiteLLMChatSettings",
        max_output_tokens="max_tokens",
        reasoning_level="reasoning_effort",
        temperature="temperature",
    ),
    "litellm-responses": AdapterSpec(
        adapter="nooa.llm.adapters.litellm_responses:LiteLLMResponsesAdapter",
        settings="nooa.llm.adapters.litellm_responses:LiteLLMResponsesSettings",
        max_output_tokens="max_output_tokens",
        reasoning_level="reasoning_effort",
        temperature="temperature",
    ),
}


def register_adapter(
    name: str,
    *,
    adapter: str | type,
    settings: str | type,
    max_output_tokens: str | None = None,
    reasoning_level: str | None = None,
    temperature: str | None = None,
    replace: bool = False,
) -> AdapterSpec:
    """Add the adapter ``name`` to the table and return its row.

    An existing name is an error unless ``replace`` is true. Classes may be
    given directly or as ``"module:Name"`` strings, imported on first use.
    """
    if not name or not isinstance(name, str):
        raise ValueError("an adapter name must be a non-empty string")
    if name in _ADAPTERS and not replace:
        raise ValueError(f"adapter {name!r} is already registered; pass replace=True to replace it")
    spec = AdapterSpec(adapter, settings, max_output_tokens, reasoning_level, temperature)
    _ADAPTERS[name] = spec
    return spec


def unregister_adapter(name: str) -> None:
    """Remove the adapter ``name`` from the table (for tests); a missing name is ignored."""
    _ADAPTERS.pop(name, None)


def adapter_names() -> tuple[str, ...]:
    """The registered adapter names, sorted."""
    return tuple(sorted(_ADAPTERS))


def adapter_spec(name: str) -> AdapterSpec:
    """The row for ``name``; an unknown name is a ``config`` failure listing the known ones."""
    try:
        return _ADAPTERS[name]
    except KeyError:
        raise LLMFailure(
            "config",
            f"unknown adapter {name!r}; known adapters: {', '.join(adapter_names())}",
        ) from None


def _resolve(adapter_name: str, target: str | type) -> type:
    if not isinstance(target, str):
        return target
    module_name, _, attr = target.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise LLMFailure(
            "config",
            f"adapter {adapter_name!r} is not available: importing {module_name} failed ({exc})",
        ) from exc
    try:
        return getattr(module, attr)
    except AttributeError:
        raise LLMFailure(
            "config", f"adapter {adapter_name!r} is not available: {target} does not exist"
        ) from None


def load_adapter_classes(name: str) -> tuple[type, type[BaseModel]]:
    """Import and return ``(adapter class, settings model)`` for the adapter ``name``.

    An unknown name, or a module that can't be imported (for example because
    the adapter's SDK is not installed), is a ``config`` failure naming the
    adapter.
    """
    spec = adapter_spec(name)
    return _resolve(name, spec.adapter), _resolve(name, spec.settings)


def adapter_settings_schema(name: str) -> dict[str, Any]:
    """The JSON schema of the adapter's config schema: its keys, types, defaults and descriptions."""
    _, settings = load_adapter_classes(name)
    return settings.model_json_schema()
