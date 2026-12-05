# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter table: rows, registration, lazy imports and the real adapters' fields."""

from __future__ import annotations

import pytest

from nooa.llm import LLMFailure
from nooa.llm.registry import (
    adapter_names,
    adapter_settings_schema,
    adapter_spec,
    load_adapter_classes,
    register_adapter,
    unregister_adapter,
)
from tests.llm.loader_fakes import FakeAdapter, FakeSettings

REAL = {
    "openai-chat": ("openai_chat", "OpenAIChatAdapter", "OpenAIChatSettings"),
    "openai-responses": ("openai_responses", "OpenAIResponsesAdapter", "OpenAIResponsesSettings"),
    "anthropic-messages": (
        "anthropic_messages",
        "AnthropicMessagesAdapter",
        "AnthropicMessagesSettings",
    ),
    "litellm-chat": ("litellm_chat", "LiteLLMChatAdapter", "LiteLLMChatSettings"),
    "litellm-responses": (
        "litellm_responses",
        "LiteLLMResponsesAdapter",
        "LiteLLMResponsesSettings",
    ),
}


@pytest.fixture
def registered():
    names: list[str] = []

    def add(name: str, **row):
        register_adapter(name, **row)
        names.append(name)

    yield add
    for name in names:
        unregister_adapter(name)


def test_initial_set_is_registered():
    assert set(REAL) <= set(adapter_names())


@pytest.mark.parametrize("name", sorted(REAL))
def test_rows_name_the_adapter_modules(name):
    module, adapter, settings = REAL[name]
    spec = adapter_spec(name)
    assert spec.adapter == f"nooa.llm.adapters.{module}:{adapter}"
    assert spec.settings == f"nooa.llm.adapters.{module}:{settings}"


@pytest.mark.parametrize("name", sorted(REAL))
def test_row_matches_the_real_adapter(name):
    module_name, adapter_name, settings_name = REAL[name]
    module = pytest.importorskip(f"nooa.llm.adapters.{module_name}")
    adapter, settings = load_adapter_classes(name)
    assert adapter is getattr(module, adapter_name)
    assert settings is getattr(module, settings_name)
    spec = adapter_spec(name)
    fields = settings.model_fields
    for load_setting in ("max_output_tokens", "reasoning_level", "temperature"):
        field = spec.load_setting_field(load_setting)
        if field is not None:
            assert field in fields, f"{name}: {load_setting} -> {field} is not a settings field"
    if spec.temperature is None:
        assert "temperature" not in fields
    assert "adapter" not in fields and "capabilities" not in fields
    assert adapter_settings_schema(name)["properties"].keys() == fields.keys()


def test_unknown_adapter_lists_the_known_ones():
    with pytest.raises(LLMFailure) as info:
        adapter_spec("nope")
    assert info.value.kind == "config"
    assert "unknown adapter 'nope'" in info.value.message
    assert "openai-chat" in info.value.message


def test_register_classes_and_schema(registered):
    registered(
        "fake-x", adapter=FakeAdapter, settings=FakeSettings, max_output_tokens="reply_ceiling"
    )
    assert "fake-x" in adapter_names()
    assert load_adapter_classes("fake-x") == (FakeAdapter, FakeSettings)
    assert adapter_spec("fake-x").load_setting_field("max_output_tokens") == "reply_ceiling"
    assert adapter_spec("fake-x").load_setting_field("temperature") is None
    schema = adapter_settings_schema("fake-x")
    assert schema["properties"]["effort"]["anyOf"][0]["enum"] == ["low", "medium", "high"]


def test_register_strings_import_lazily(registered):
    registered(
        "fake-lazy",
        adapter="tests.llm.loader_fakes:FakeAdapter",
        settings="tests.llm.loader_fakes:FakeSettings",
    )
    assert load_adapter_classes("fake-lazy") == (FakeAdapter, FakeSettings)


def test_register_twice_needs_replace(registered):
    registered("fake-twice", adapter=FakeAdapter, settings=FakeSettings)
    with pytest.raises(ValueError, match="already registered"):
        register_adapter("fake-twice", adapter=FakeAdapter, settings=FakeSettings)
    register_adapter("fake-twice", adapter=FakeAdapter, settings=FakeSettings, replace=True)
    with pytest.raises(ValueError):
        register_adapter("", adapter=FakeAdapter, settings=FakeSettings)


def test_missing_module_is_a_config_failure_naming_the_adapter(registered):
    registered(
        "fake-gone",
        adapter="nooa.llm.adapters.not_there:Adapter",
        settings="nooa.llm.adapters.not_there:Settings",
    )
    with pytest.raises(LLMFailure) as info:
        load_adapter_classes("fake-gone")
    assert info.value.kind == "config"
    assert "adapter 'fake-gone' is not available" in info.value.message
    assert "nooa.llm.adapters.not_there" in info.value.message


def test_missing_class_is_a_config_failure(registered):
    registered(
        "fake-noclass",
        adapter="tests.llm.loader_fakes:Missing",
        settings="tests.llm.loader_fakes:FakeSettings",
    )
    with pytest.raises(LLMFailure, match="tests.llm.loader_fakes:Missing does not exist"):
        load_adapter_classes("fake-noclass")
