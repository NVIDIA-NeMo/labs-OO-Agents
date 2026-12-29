# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The adapter table: rows, registration, lazy imports and the real adapters' fields."""

from __future__ import annotations

import asyncio
import inspect
import sys

import pytest

from nooa.llm import ConfigError, ModelError
from nooa.llm.connect import ConnectPlugin
from nooa.llm.registry import (
    adapter_names,
    adapter_settings_schema,
    adapter_spec,
    connect_adapters,
    load_adapter_classes,
    load_connect_plugin,
    load_connection_factory,
    register_adapter,
)
from tests.llm.loader_fakes import FakeAdapter, FakeSettings, unregister

REAL = {
    "openai-chat": ("openai_chat", "OpenAIChatAdapter", "OpenAIChatSettings"),
    "openai-responses": ("openai_responses", "OpenAIResponsesAdapter", "OpenAIResponsesSettings"),
    "anthropic-messages": (
        "anthropic_messages",
        "AnthropicMessagesAdapter",
        "AnthropicMessagesSettings",
    ),
    "google-genai": ("google_genai", "GoogleGenAIAdapter", "GoogleGenAISettings"),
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
        unregister(name)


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
    for standard in ("max_output_tokens", "reasoning_level", "reasoning_settings"):
        assert standard in fields, f"{name}: {standard} is not a settings field"
    assert spec.model in fields, f"{name}: model -> {spec.model} is not a settings field"
    assert spec.endpoint in fields, f"{name}: endpoint -> {spec.endpoint} is not a settings field"
    assert "adapter" not in fields and "capabilities" not in fields
    assert adapter_settings_schema(name)["properties"].keys() == fields.keys()
    factory = load_connection_factory(name)
    if factory is not None:
        assert factory is module.connection_options
        parameters = inspect.signature(adapter).parameters
        options = factory()
        try:
            assert options and set(options) <= set(parameters)
        finally:
            for client in options.values():
                if hasattr(client, "aclose"):
                    asyncio.run(client.aclose())
                else:
                    client.close()


def test_rows_say_which_adapters_have_shared_clients():
    rows = {name: adapter_spec(name) for name in REAL}
    assert {name: spec.connections for name, spec in rows.items()} == {
        "openai-chat": "nooa.llm.adapters.openai_chat:connection_options",
        "openai-responses": "nooa.llm.adapters.openai_responses:connection_options",
        "anthropic-messages": "nooa.llm.adapters.anthropic_messages:connection_options",
        "google-genai": "nooa.llm.adapters.google_genai:connection_options",
        "litellm-chat": None,  # LiteLLM pools connections on its own
        "litellm-responses": None,
    }


def test_unknown_adapter_lists_the_known_ones():
    with pytest.raises(ModelError) as info:
        adapter_spec("nope")
    assert type(info.value) is ConfigError
    assert "unknown adapter 'nope'" in info.value.message
    assert "openai-chat" in info.value.message


def test_register_classes_and_schema(registered):
    registered("fake-x", adapter=FakeAdapter, settings=FakeSettings)
    assert "fake-x" in adapter_names()
    assert load_adapter_classes("fake-x") == (FakeAdapter, FakeSettings)
    schema = adapter_settings_schema("fake-x")
    assert schema["properties"]["max_output_tokens"]["description"] == "Reply ceiling"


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
    with pytest.raises(ModelError) as info:
        load_adapter_classes("fake-gone")
    assert type(info.value) is ConfigError
    assert "adapter 'fake-gone' is not available" in info.value.message
    assert "nooa.llm.adapters.not_there" in info.value.message


def test_missing_class_is_a_config_failure(registered):
    registered(
        "fake-noclass",
        adapter="tests.llm.loader_fakes:Missing",
        settings="tests.llm.loader_fakes:FakeSettings",
    )
    with pytest.raises(ModelError, match="tests.llm.loader_fakes:Missing does not exist"):
        load_adapter_classes("fake-noclass")


# ---- Connect plugins ----


def test_built_in_rows_load_their_connect_plugin():
    with_plugin = set()
    for name in adapter_names():
        if adapter_spec(name).connect is None:
            assert load_connect_plugin(name) is None
            continue
        plugin = load_connect_plugin(name)
        assert isinstance(plugin, ConnectPlugin)
        assert plugin.adapter == name
        with_plugin.add(name)
    assert {
        "openai-chat",
        "openai-responses",
        "anthropic-messages",
        "litellm-chat",
        "litellm-responses",
        "systemone-decisions",
        "openai-decisions",
    } <= with_plugin


def test_connect_plugin_round_trip(registered):
    from tests.llm.connect.plugin_fakes import FakePlugin

    registered("fake-connect", adapter=FakeAdapter, settings=FakeSettings, connect=FakePlugin)
    assert adapter_spec("fake-connect").connect is FakePlugin
    plugin = load_connect_plugin("fake-connect")
    assert isinstance(plugin, FakePlugin) and isinstance(plugin, ConnectPlugin)
    assert plugin.adapter == "fake-connect"
    instance = FakePlugin()
    registered(
        "fake-connect", adapter=FakeAdapter, settings=FakeSettings, connect=instance, replace=True
    )
    assert load_connect_plugin("fake-connect") is instance


def test_decision_adapters_take_plugins_too(registered):
    from tests.llm.connect.plugin_fakes import FakePlugin

    registered(
        "fake-connect",
        adapter=FakeAdapter,
        settings=FakeSettings,
        kind="decision",
        connect=FakePlugin,
    )
    assert adapter_spec("fake-connect").kind == "decision"
    assert isinstance(load_connect_plugin("fake-connect"), FakePlugin)


def test_connect_plugin_is_imported_on_first_use(registered):
    sys.modules.pop("tests.llm.connect.plugin_fakes", None)
    registered(
        "fake-connect",
        adapter=FakeAdapter,
        settings=FakeSettings,
        connect="tests.llm.connect.plugin_fakes:FakePlugin",
    )
    assert "tests.llm.connect.plugin_fakes" not in sys.modules
    load_adapter_classes("fake-connect")
    assert "tests.llm.connect.plugin_fakes" not in sys.modules
    plugin = load_connect_plugin("fake-connect")
    assert type(plugin).__name__ == "FakePlugin"
    assert "tests.llm.connect.plugin_fakes" in sys.modules


@pytest.mark.parametrize(
    ("target", "message"),
    [
        ("tests.llm.connect.not_there:Plugin", "is not available: importing"),
        ("tests.llm.connect.plugin_fakes:Missing", "plugin_fakes:Missing does not exist"),
        ("tests.llm.connect.plugin_fakes:BrokenPlugin", "could not be built: boom"),
        ("tests.llm.connect.plugin_fakes:OtherPlugin", "is for adapter 'someone-else'"),
        ("tests.llm.connect.plugin_fakes:NotAPlugin", "is not a ConnectPlugin"),
    ],
)
def test_unusable_connect_plugin_is_a_config_failure(registered, target, message):
    registered("fake-connect", adapter=FakeAdapter, settings=FakeSettings, connect=target)
    with pytest.raises(ModelError) as info:
        load_connect_plugin("fake-connect")
    assert type(info.value) is ConfigError
    assert message in info.value.message
    assert "fake-connect" in info.value.message


def test_connect_plugin_of_unknown_adapter_is_a_config_failure():
    with pytest.raises(ConfigError, match="unknown adapter 'nope'"):
        load_connect_plugin("nope")


def test_a_row_says_how_connect_uses_its_adapter(registered):
    from tests.llm.connect.plugin_fakes import FakePlugin

    registered("fake-connect", adapter=FakeAdapter, settings=FakeSettings, connect=FakePlugin)
    spec = adapter_spec("fake-connect")
    assert (spec.connect_search, spec.connect_listing, spec.connect_label) == (
        "native",
        "openai",
        None,
    )
    registered(
        "fake-fallback",
        adapter=FakeAdapter,
        settings=FakeSettings,
        connect=FakePlugin,
        connect_search="fallback",
        connect_listing="anthropic",
        connect_label="Fake fallback",
    )
    spec = adapter_spec("fake-fallback")
    assert (spec.connect_search, spec.connect_listing, spec.connect_label) == (
        "fallback",
        "anthropic",
        "Fake fallback",
    )


@pytest.mark.parametrize(
    ("row", "message"),
    [
        ({"connect_search": "first"}, "connect_search must be"),
        ({"connect_listing": "google"}, "connect_listing must be"),
    ],
)
def test_a_wrong_connect_role_is_refused(row, message):
    with pytest.raises(ValueError, match=message):
        register_adapter("fake-connect", adapter=FakeAdapter, settings=FakeSettings, **row)
    assert "fake-connect" not in adapter_names()


def test_connect_adapters_are_listed_in_table_order(registered):
    from tests.llm.connect.plugin_fakes import FakePlugin

    before = connect_adapters()
    registered("fake-connect", adapter=FakeAdapter, settings=FakeSettings, connect=FakePlugin)
    registered("fake-noplugin", adapter=FakeAdapter, settings=FakeSettings)
    registered(
        "fake-decide",
        adapter=FakeAdapter,
        settings=FakeSettings,
        kind="decision",
        connect=FakePlugin,
    )
    assert connect_adapters() == (*before, "fake-connect", "fake-decide")
    assert connect_adapters("llm", "native")[-1] == "fake-connect"
    assert "fake-connect" not in connect_adapters("llm", "fallback")
    assert connect_adapters("decision")[-1] == "fake-decide"


# Optional provider SDKs of nooa, each with an adapter that needs it.
OPTIONAL_SDKS = [
    ("openai", "openai-chat"),
    ("anthropic", "anthropic-messages"),
    ("litellm", "litellm-chat"),
]


@pytest.mark.parametrize(("sdk", "adapter"), OPTIONAL_SDKS)
def test_an_adapter_whose_optional_sdk_is_missing_says_how_to_install_it(monkeypatch, sdk, adapter):
    """The provider SDKs are extras. Without one its adapter refuses to load, by name, with
    the command that installs it, and not with a bare import error."""
    import builtins

    real_import = builtins.__import__

    def without_sdk(name, *args, **kwargs):
        if name == sdk or name.startswith(f"{sdk}."):
            raise ModuleNotFoundError(f"No module named {sdk!r}", name=sdk)
        return real_import(name, *args, **kwargs)

    module_suffix = "adapters." + adapter.replace("-", "_")
    for module in [m for m in sys.modules if m.endswith(module_suffix)]:
        monkeypatch.delitem(sys.modules, module)
    monkeypatch.setattr(builtins, "__import__", without_sdk)
    with pytest.raises(ConfigError) as info:
        load_adapter_classes(adapter)
    assert f"needs the `{sdk}` package" in info.value.message
    assert f'uv add "nooa[{sdk}]"' in info.value.message


@pytest.mark.parametrize(("sdk", "adapter"), OPTIONAL_SDKS)
def test_nooa_imports_and_names_the_extra_in_a_process_without_the_sdk(sdk, adapter):
    """In a fresh interpreter where the SDK cannot be imported, nooa, its model layer, the
    loader and the registry still import, and loading the adapter fails with the install hint."""
    import subprocess
    import textwrap

    script = textwrap.dedent(
        """
        import importlib.abc, sys

        SDK = sys.argv[1]

        class Block(importlib.abc.MetaPathFinder):
            def find_spec(self, name, path=None, target=None):
                if name == SDK or name.startswith(SDK + "."):
                    raise ModuleNotFoundError(f"No module named {SDK!r}", name=SDK)
                return None

        sys.meta_path.insert(0, Block())
        import nooa, nooa.llm, nooa.llm.loader, nooa.llm.registry
        from nooa.llm.errors import ConfigError
        from nooa.llm.registry import load_adapter_classes

        assert SDK not in sys.modules
        try:
            load_adapter_classes(sys.argv[2])
        except ConfigError as error:
            print(error.message)
        else:
            raise SystemExit("the adapter loaded without its SDK")
        """
    )
    done = subprocess.run(
        [sys.executable, "-c", script, sdk, adapter],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert f'uv add "nooa[{sdk}]"' in done.stdout
