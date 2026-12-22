# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loader: entries, load settings, requirements and config files."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from nooa.llm import (
    LLM,
    Capabilities,
    ConcurrencyLimiter,
    ConfigError,
    ModelError,
    Need,
    Requirements,
    close_llm_connections,
    load_llm,
)
from nooa.llm.loader import (
    RESERVED_KEYS,
    _connection_key,
    _connections,
    _limiter_key,
    _parse_entry,
    compose_config_text,
    parse_config_text,
    read_llm_config,
    scoped_connections,
)
from nooa.llm.registry import register_adapter
from tests.llm.loader_fakes import (
    BrokenAdapter,
    FakeAdapter,
    FakeClient,
    FakeSettings,
    fake_connections,
    load_entry,
    unregister,
)

CAPS = {
    "context_window": 128_000,
    "max_output_tokens": 16_000,
    "tools": True,
    "reasoning_levels": ["low", "high"],
    "media_input": {"image/png": {"inline": True, "url": True}},
}
# For adapters without a reasoning field: a listed level would need reasoning_settings.
NO_LEVELS = {**CAPS, "reasoning_levels": []}


@pytest.fixture(autouse=True)
def fake_adapters():
    register_adapter(
        "fake",
        adapter=FakeAdapter,
        settings=FakeSettings,
        endpoint="base_url",
        connections=fake_connections,
    )
    register_adapter("fake-plain", adapter=FakeAdapter, settings=FakeSettings)
    register_adapter("fake-broken", adapter=BrokenAdapter, settings=FakeSettings)
    FakeAdapter.built.clear()
    yield
    for name in ("fake", "fake-plain", "fake-broken"):
        unregister(name)


@pytest.fixture(autouse=True)
def fresh_connections():
    yield
    asyncio.run(close_llm_connections())


def entry(**extra) -> dict:
    return {"adapter": "fake", "model": "m-1", "capabilities": CAPS, **extra}


def failure(call, *args, **kwargs) -> ModelError:
    with pytest.raises(ModelError) as info:
        call(*args, **kwargs)
    assert type(info.value) is ConfigError
    return info.value


def built() -> FakeAdapter:
    return FakeAdapter.built[-1]


# ---- entries ----


def test_parse_entry_splits_adapter_settings_and_capabilities():
    parsed = _parse_entry(entry(reasoning_level="low"), alias="m")
    assert parsed.alias == "m" and parsed.adapter == "fake"
    assert parsed.settings == FakeSettings(model="m-1", reasoning_level="low")
    assert parsed.capabilities == Capabilities.model_validate(CAPS)
    assert parsed.capabilities.media_support("image/png").url is True


def test_missing_capabilities_block_means_nothing_supported():
    parsed = _parse_entry({"adapter": "fake", "model": "m-1"})
    assert parsed.capabilities == Capabilities()


def test_missing_adapter_key_says_how_to_fix():
    message = failure(_parse_entry, {"model": "m-1", "model_name": "x"}, alias="old").message
    assert message.startswith("model 'old': the entry has no adapter: key")
    assert "run Connect again" in message and "add the key" in message


def test_unknown_settings_keys_are_named():
    message = failure(_parse_entry, entry(client_type="x", top_k=3), alias="m").message
    assert "invalid settings for adapter fake" in message
    assert "unknown key 'client_type'" in message and "unknown key 'top_k'" in message
    assert message.endswith(
        "(allowed keys: api_key_env, base_url, default_headers, extra_body, max_output_tokens, "
        "model, prompt_cache_key, reasoning_level, reasoning_settings, temperature, top_p)"
    )


def test_a_setting_named_like_a_loader_parameter_is_an_unknown_key():
    message = failure(load_llm, "m", config={"m": entry()}, entry="x").message
    assert "unknown key 'entry'" in message and "(allowed keys: " in message


def test_invalid_setting_value_names_the_key():
    message = failure(_parse_entry, entry(temperature=5), alias="m").message
    assert "temperature:" in message


def test_invalid_capabilities_name_the_key():
    message = failure(_parse_entry, entry(capabilities={"vision": True}), alias="m").message
    assert "invalid capabilities" in message and "unknown key 'vision'" in message
    allowed = (
        "(allowed keys: context_window, max_output_tokens, media_input, media_output, "
        "reasoning_levels, tools)"
    )
    assert message.endswith(allowed)
    old_name = {"media": {"image/png": {}}}
    message = failure(_parse_entry, entry(capabilities=old_name), alias="m").message
    assert "unknown key 'media'" in message and message.endswith(allowed)
    nested = {"media_input": {"image/png": {"links": True}}}
    message = failure(_parse_entry, entry(capabilities=nested), alias="m").message
    assert "links" in message and "allowed keys" not in message
    message = failure(_parse_entry, entry(capabilities={"media_output": ["image"]})).message
    assert "media_output" in message and "not a MIME type" in message
    message = failure(_parse_entry, entry(capabilities={"context_window": -1})).message
    assert "context_window" in message


def test_entry_must_be_a_mapping():
    assert "must be a mapping" in failure(_parse_entry, ["adapter"]).message
    assert "adapter: must be a name" in failure(_parse_entry, {"adapter": 3}).message


def test_unknown_and_unavailable_adapters_are_named():
    message = failure(_parse_entry, {"adapter": "nope", "model": "m"}, alias="m").message
    assert message.startswith("model 'm': unknown adapter 'nope'")
    register_adapter("fake-gone", adapter="not_a_module_xyz:A", settings="not_a_module_xyz:S")
    try:
        message = failure(_parse_entry, {"adapter": "fake-gone"}, alias="m").message
    finally:
        unregister("fake-gone")
    assert "adapter 'fake-gone' is not available" in message


# ---- building ----


def test_load_from_entry_builds_an_llm_without_contacting_the_endpoint():
    llm = load_entry(entry(), alias="m")
    assert isinstance(llm, LLM)
    assert llm.capabilities == Capabilities.model_validate(CAPS)
    assert built().settings.model == "m-1"
    assert llm.model == "m-1"


def test_the_llm_has_no_limiter_by_default():
    llm = load_entry(entry(), alias="m")
    assert llm._limiter is None


def test_a_limiter_is_shared_under_the_endpoint_and_model_key():
    limiter = ConcurrencyLimiter(2)
    llm = load_entry(entry(), alias="m", limiter=limiter)
    assert llm._limiter is limiter
    assert llm._limiter_key == "fake|https://fake.example/v1|m-1"
    again = load_llm(
        "other-alias",
        config={"other-alias": entry(temperature=0.5)},
        limiter=limiter,
    )
    assert again._limiter_key == llm._limiter_key
    moved = load_entry(entry(base_url="https://other.example/v1"), limiter=limiter)
    assert moved._limiter_key == "fake|https://other.example/v1|m-1"


def test_the_replay_scope_follows_the_endpoint_and_model():
    llm = load_entry(entry(), alias="m")
    same = load_llm("other-alias", config={"other-alias": entry(temperature=0.5)})
    assert same._replay_scope == llm._replay_scope
    assert load_entry(entry(base_url="https://other.example/v1"))._replay_scope != llm._replay_scope
    assert load_entry(entry(model="m-2"))._replay_scope != llm._replay_scope


def test_the_limiter_key_holds_no_secret(monkeypatch):
    monkeypatch.setenv("FAKE_LOADER_KEY", "sk-very-secret")
    llm = load_entry(entry(api_key_env="FAKE_LOADER_KEY"), alias="m", limiter=ConcurrencyLimiter(1))
    assert "secret" not in llm._limiter_key and "FAKE_LOADER_KEY" not in llm._limiter_key


def test_no_secret_of_the_address_reaches_the_limiter_key_or_the_replay_scope():
    address = "https://user:pass@fake.example/v1?key=sk-123#frag"
    llm = load_entry(entry(base_url=address), alias="m", limiter=ConcurrencyLimiter(1))
    assert llm._limiter_key == "fake|https://fake.example/v1|m-1"
    assert llm._replay_scope == load_entry(entry(), alias="m")._replay_scope
    for leaked in ("user", "pass", "sk-123", "key=", "frag"):
        assert leaked not in llm._limiter_key and leaked not in llm._replay_scope


def test_an_adapter_without_an_address_field_uses_default_in_the_key():
    parsed = _parse_entry({"adapter": "fake-plain", "model": "m-2"})
    assert _limiter_key(parsed) == "fake-plain|default|m-2"


def test_unknown_adapter_with_load_settings_is_named_once():
    message = failure(
        load_entry, {"adapter": "nope", "model": "x"}, alias="m", max_output_tokens=5
    ).message
    assert message.startswith("model 'm': unknown adapter 'nope'")
    assert message.count("model 'm'") == 1
    message = failure(
        load_entry, {"adapter": "nope", "model": "x"}, alias="m", temperature=0
    ).message
    assert message.startswith("model 'm': unknown adapter 'nope'")
    assert message.count("model 'm'") == 1


def test_adapter_static_check_becomes_a_config_failure_with_the_alias():
    caps = {**CAPS, "media_input": {"audio/*": {}}}
    message = failure(load_entry, entry(capabilities=caps), alias="m").message
    assert message == "model 'm': fake can't send what is configured: audio"


def test_other_constructor_errors_become_config_failures():
    message = failure(
        load_entry, entry(adapter="fake-broken", capabilities=NO_LEVELS), alias="m"
    ).message
    assert message == "model 'm': adapter fake-broken could not be built: boom"


def test_an_endpoint_the_llm_can_not_read_is_a_config_failure():
    message = failure(load_entry, entry(base_url="https://["), alias="m").message
    assert message.startswith("model 'm': the LLM could not be built: ")


def test_missing_api_key_is_a_config_failure(monkeypatch):
    monkeypatch.delenv("FAKE_LOADER_KEY", raising=False)
    message = failure(load_entry, entry(api_key_env="FAKE_LOADER_KEY"), alias="m").message
    assert "FAKE_LOADER_KEY is not set" in message
    monkeypatch.setenv("FAKE_LOADER_KEY", "secret")
    load_entry(entry(api_key_env="FAKE_LOADER_KEY"), alias="m")


# ---- settings given at load ----


def test_settings_given_at_load_are_merged_over_the_entry():
    llm = load_entry(
        entry(reasoning_level="low", max_output_tokens=100, temperature=1.0, top_p=0.5),
        reasoning_level="high",
        max_output_tokens=8192,
        temperature=0.2,
    )
    settings = built().settings
    assert (settings.reasoning_level, settings.max_output_tokens) == ("high", 8192)
    assert (settings.temperature, settings.top_p) == (0.2, 0.5)
    assert (llm.reasoning_level, llm.max_output_tokens) == ("high", 8192)
    llm = load_entry(entry(reasoning_level="low"))
    assert (llm.reasoning_level, llm.max_output_tokens) == ("low", None)


def test_a_setting_given_as_none_at_load_keeps_the_entrys_value():
    llm = load_entry(
        entry(reasoning_level="low", max_output_tokens=100),
        reasoning_level=None,
        max_output_tokens=None,
    )
    assert (llm.reasoning_level, llm.max_output_tokens) == ("low", 100)


def test_a_setting_the_adapter_lacks_lists_the_allowed_keys():
    message = failure(load_llm, "m", config={"m": entry()}, top_k=3).message
    assert "unknown key 'top_k'" in message and "allowed keys: " in message
    message = failure(load_entry, entry(), alias="m", adapter="fake-plain").message
    assert "unknown key 'adapter'" in message
    message = failure(load_entry, entry(), max_output_tokens=0).message
    assert "max_output_tokens:" in message


def test_the_adapter_checks_level_and_ceiling_against_the_capabilities():
    message = failure(load_entry, entry(), alias="m", reasoning_level="medium").message
    assert message == "model 'm': fake: reasoning_level 'medium' is not one of low, high"
    message = failure(load_entry, entry(max_output_tokens=16_001), alias="m").message
    assert message == "model 'm': fake: max_output_tokens 16001 is above the model's 16000"
    caps = {key: value for key, value in CAPS.items() if key != "max_output_tokens"}
    load_entry(entry(capabilities=caps), max_output_tokens=1_000_000)


def test_reasoning_settings_are_an_adapter_setting():
    levels = {"on": {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}}}
    caps = {**CAPS, "reasoning_levels": ["off", "on"]}
    llm = load_entry(entry(reasoning_settings=levels, capabilities=caps), reasoning_level="on")
    assert built().settings.reasoning_settings == levels
    assert llm.reasoning_level == "on"


ON_OFF_FILE = """
models:
  qwen3:
    adapter: fake
    model: Qwen/Qwen3-32B
    reasoning_settings:
      off: {extra_body: {chat_template_kwargs: {enable_thinking: false}}}
      on:  {extra_body: {chat_template_kwargs: {enable_thinking: true}}}
    capabilities:
      reasoning_levels: [off, on]
"""


def test_off_and_on_in_a_file_are_level_names(tmp_path):
    path = write(tmp_path / "model_config.yaml", ON_OFF_FILE)
    llm = load_llm("qwen3", config=path, reasoning_level="off")
    assert llm.capabilities.reasoning_levels == ("off", "on")
    assert llm.reasoning_level == "off"
    assert set(built().settings.reasoning_settings) == {"off", "on"}


# ---- requirements ----


def test_requirements_are_checked_at_load():
    load_entry(entry(), require=Need.IMAGES | Need.TOOLS)
    load_entry(entry(), require=Requirements(Need.IMAGES, min_context=128_000))
    FakeAdapter.built.clear()
    message = failure(
        load_entry,
        entry(),
        alias="m",
        require=Requirements(Need.PDFS | Need.AUDIO, min_context=200_000),
    ).message
    assert message.startswith("model 'm' lacks what is required: PDFs, audio, a context window")
    assert FakeAdapter.built == []


# ---- config files ----


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


FILE = """
models:
  small:
    adapter: fake
    model: small-1
    capabilities:
      tools: true
      reasoning_levels: [low, high]
  # Optional preferences (defaults shown):
  # temperature: 1.0
  legacy:
    model_name: openai/x
"""


def test_load_llm_from_a_file(tmp_path):
    path = write(tmp_path / "model_config.yaml", FILE)
    llm = load_llm("small", config=path, require=Need.TOOLS, reasoning_level="low")
    assert llm.capabilities.tools is True
    assert built().settings == FakeSettings(model="small-1", reasoning_level="low")
    message = failure(load_llm, "legacy", config=str(path)).message
    assert message.startswith("model 'legacy': the entry has no adapter: key")


def test_load_llm_from_a_mapping():
    load_llm("m", config={"m": entry()})
    assert built().settings.model == "m-1"


def test_load_llm_gives_the_llm_its_usage_counter():
    from nooa.llm import UsageCounter

    counter = UsageCounter()
    assert load_llm("m", config={"m": entry()}, usage=counter)._usage is counter
    assert load_llm("m", config={"m": entry()})._usage is None


def test_unknown_alias_lists_the_configured_models(tmp_path):
    message = failure(load_llm, "nope", config={"a": entry(), "b": entry()}).message
    assert message == "no model config entry named 'nope'; configured models: a, b"
    assert "configured models: none" in failure(load_llm, "x", config={}).message


def test_later_files_replace_whole_entries_and_null_removes(tmp_path):
    low = write(tmp_path / "a.yaml", FILE)
    high = write(
        tmp_path / "b.yaml",
        "models:\n  small:\n    adapter: fake\n    model: other\n  legacy: null\n",
    )
    entries = read_llm_config([low, high])
    assert entries == {"small": {"adapter": "fake", "model": "other"}}


def test_bad_files_are_config_failures(tmp_path):
    bad = write(tmp_path / "bad.yaml", "models: [\n")
    assert "is not valid YAML" in failure(read_llm_config, bad).message
    listed = write(tmp_path / "list.yaml", "- a\n")
    assert "must be a mapping" in failure(read_llm_config, listed).message
    models = write(tmp_path / "models.yaml", "models: [a]\n")
    assert "models: in model config" in failure(read_llm_config, models).message
    assert read_llm_config(write(tmp_path / "empty.yaml", "")) == {}
    assert "can't read model config" in failure(read_llm_config, tmp_path / "missing.yaml").message
    not_utf8 = tmp_path / "latin1.yaml"
    not_utf8.write_bytes(b"models:\n  a: \xff\n")
    message = failure(read_llm_config, not_utf8).message
    assert "is not valid UTF-8" in message and str(not_utf8) in message


def test_a_repeated_key_in_a_file_is_a_config_failure(tmp_path):
    aliases = write(
        tmp_path / "aliases.yaml",
        "models:\n  a:\n    adapter: fake\n  a:\n    adapter: other\n",
    )
    message = failure(read_llm_config, aliases).message
    assert "duplicate key 'a'" in message and str(aliases) in message
    fields = write(
        tmp_path / "fields.yaml",
        "models:\n  a:\n    adapter: fake\n    base_url: x\n    base_url: y\n",
    )
    message = failure(read_llm_config, fields).message
    assert "duplicate key 'base_url'" in message and str(fields) in message
    merged = write(
        tmp_path / "merged.yaml",
        "base: &base\n  adapter: fake\nmodels:\n  a:\n    <<: *base\n    adapter: other\n",
    )
    assert read_llm_config(merged) == {"a": {"adapter": "other"}}


@pytest.mark.parametrize(
    "source",
    [
        "{adapter: fake, base_url: x, base_url: y}",
        "[{adapter: fake}, {base_url: x, base_url: y}]",
    ],
)
def test_a_repeated_key_in_a_merge_source_is_a_config_failure(tmp_path, source):
    path = write(tmp_path / "merge.yaml", f"models:\n  a:\n    <<: {source}\n")
    message = failure(read_llm_config, path).message
    assert "duplicate key 'base_url'" in message and str(path) in message


def test_a_merge_source_used_twice_still_lets_own_keys_replace_merged_ones(tmp_path):
    text = (
        "base: &base {adapter: fake, base_url: x}\n"
        "mid: &mid\n  <<: *base\n  base_url: y\n"
        "models:\n  a: {<<: *mid}\n  b:\n    <<: [*mid, *base]\n    model: m\n"
    )
    assert read_llm_config(write(tmp_path / "twice.yaml", text)) == {
        "a": {"adapter": "fake", "base_url": "y"},
        "b": {"adapter": "fake", "base_url": "y", "model": "m"},
    }


def test_standard_files_are_found_like_the_other_config_files(tmp_path, monkeypatch):
    user = tmp_path / "user"
    project = tmp_path / "project"
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(project))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    write(
        user / "model_config.yaml",
        "models:\n  u:\n    adapter: fake\n    model: from-user\n"
        "  both:\n    adapter: fake\n    model: user\n",
    )
    write(
        project / "model_config.yaml", "models:\n  both:\n    adapter: fake\n    model: project\n"
    )
    assert read_llm_config() == {
        "u": {"adapter": "fake", "model": "from-user"},
        "both": {"adapter": "fake", "model": "project"},
    }
    load_llm("both")
    assert built().settings.model == "project"
    override = write(tmp_path / "env.yaml", "models:\n  both:\n    adapter: fake\n    model: env\n")
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(override))
    load_llm("both")
    assert built().settings.model == "env"


def project_and_user(tmp_path, monkeypatch) -> None:
    user = tmp_path / "user"
    project = tmp_path / "project"
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(project))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    write(user / "model_config.yaml", "models:\n  both:\n    adapter: fake\n    model: user\n")
    write(
        project / "model_config.yaml", "models:\n  both:\n    adapter: fake\n    model: project\n"
    )


def test_old_llm_config_files_are_not_read_and_the_error_says_to_reconnect(tmp_path, monkeypatch):
    user = tmp_path / "user"
    project = tmp_path / "project"
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(project))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    old = write(project / "llm_config.yaml", "models:\n  m:\n    adapter: fake\n    model: old\n")
    assert read_llm_config() == {}
    message = failure(load_llm, "m").message
    assert "configured models: none" in message
    assert str(old) in message and "set them up again with `nooa connect`" in message
    assert "rename" not in message  # the formats differ: renaming would not work
    # an untrusted workspace's project file is not mentioned
    assert "nooa connect" not in failure(load_llm, "m", trust_project_config=False).message
    # once a model_config.yaml configures models, the old file is not mentioned
    write(user / "model_config.yaml", "models:\n  other:\n    adapter: fake\n    model: x\n")
    assert "nooa connect" not in failure(load_llm, "m").message


def test_only_the_old_config_variable_set_logs_a_warning_once(tmp_path, monkeypatch, caplog):
    from nooa.llm import loader

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    monkeypatch.setattr(loader, "_warned_old_env", set())
    old = write(tmp_path / "old.yaml", "models:\n  m:\n    adapter: fake\n    model: old\n")
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", str(old))
    with caplog.at_level("WARNING", logger="nooa.llm.loader"):
        assert read_llm_config() == {}
        read_llm_config()
    warnings = [r.getMessage() for r in caplog.records if "NEMO_OO_LLM_CONFIG" in r.getMessage()]
    assert len(warnings) == 1
    assert "no longer read" in warnings[0] and "NOOA_MODEL_CONFIG" in warnings[0]
    assert "nooa connect" in warnings[0]
    caplog.clear()
    monkeypatch.setattr(loader, "_warned_old_env", set())
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(old))  # the new variable is set: no warning
    with caplog.at_level("WARNING", logger="nooa.llm.loader"):
        read_llm_config()
    assert not [r for r in caplog.records if "NEMO_OO_LLM_CONFIG" in r.getMessage()]


def test_untrusted_workspace_ignores_the_project_file(tmp_path, monkeypatch):
    project_and_user(tmp_path, monkeypatch)
    assert read_llm_config(trust_project_config=False) == {
        "both": {"adapter": "fake", "model": "user"}
    }
    load_llm("both", trust_project_config=False)
    assert built().settings.model == "user"


def test_the_project_file_is_read_by_default(tmp_path, monkeypatch):
    project_and_user(tmp_path, monkeypatch)
    assert read_llm_config()["both"]["model"] == "project"
    load_llm("both")
    assert built().settings.model == "project"


# ---- prompt cache key ----


def test_the_prompt_cache_key_is_an_ordinary_adapter_setting():
    # The loader leaves it to the adapter, which makes its own key when unset.
    load_entry(entry())
    assert built().settings.prompt_cache_key is None
    load_entry(entry(prompt_cache_key="shared"))
    assert built().settings.prompt_cache_key == "shared"
    load_entry(entry(), prompt_cache_key="agent-7")
    assert built().settings.prompt_cache_key == "agent-7"
    # cache_key is not a load setting: it is an unknown adapter key like any other.
    message = failure(load_llm, "a", config={"a": entry()}, cache_key="agent-8").message
    assert "unknown key 'cache_key'" in message


# ---- shared connections ----


def test_loads_for_the_same_endpoint_share_their_clients():
    calls = fake_connections.calls
    load_entry(entry(), reasoning_level="low")
    first = built().options
    load_entry(entry(model="m-2"), reasoning_level="high", temperature=0.3)
    second = built().options
    assert set(first) == {"http_client", "sync_http_client"}
    assert first["http_client"] is second["http_client"]
    assert first["sync_http_client"] is second["sync_http_client"]
    assert fake_connections.calls == calls + 1


def test_other_endpoints_and_key_variables_get_their_own_clients(monkeypatch):
    monkeypatch.setenv("NOOA_TEST_FAKE_KEY", "k")
    load_entry(entry())
    default = built().options["http_client"]
    load_entry(entry(base_url="https://other.example/v1"))
    other = built().options["http_client"]
    load_entry(entry(api_key_env="NOOA_TEST_FAKE_KEY"))
    keyed = built().options["http_client"]
    assert len({id(default), id(other), id(keyed)}) == 3
    parsed = _parse_entry(entry(api_key_env="NOOA_TEST_FAKE_KEY"))
    assert _connection_key(parsed) == (
        "fake",
        "https://fake.example/v1",
        (("api_key_env", '"NOOA_TEST_FAKE_KEY"'), ("default_headers", "{}")),
    )
    assert '"k"' not in str(_connection_key(parsed))  # the variable's name, never the key


def test_entries_with_other_default_headers_get_their_own_clients():
    load_entry(entry(default_headers={"X-Tenant": "a", "X-Title": "t"}))
    first = built().options["http_client"]
    load_entry(entry(default_headers={"X-Title": "t", "X-Tenant": "a"}))
    assert built().options["http_client"] is first  # the same headers, in any order
    load_entry(entry(default_headers={"X-Tenant": "b", "X-Title": "t"}))
    assert built().options["http_client"] is not first
    load_entry(entry())
    assert built().options["http_client"] is not first


def test_only_the_settings_the_adapter_declares_separate_clients_and_limiter_keys():
    limiter = ConcurrencyLimiter(1)
    load_entry(entry(default_headers={"X-Tenant": "a"}), limiter=limiter)
    first = built()
    # extra_body is not one of FakeAdapter.connection_settings: shared
    load_entry(entry(default_headers={"X-Tenant": "a"}, extra_body={"x": 1}), limiter=limiter)
    shared = built()
    load_entry(entry(default_headers={"X-Tenant": "b"}), limiter=limiter)
    separate = built()
    assert shared.options["http_client"] is first.options["http_client"]
    assert separate.options["http_client"] is not first.options["http_client"]
    keys = [
        _limiter_key(_parse_entry(entry(**extra)))
        for extra in (
            {"default_headers": {"X-Tenant": "a"}},
            {"default_headers": {"X-Tenant": "a"}, "extra_body": {"x": 1}},
            {"default_headers": {"X-Tenant": "b"}},
        )
    ]
    assert keys[0] == keys[1] != keys[2]
    assert all(key.startswith("fake|https://fake.example/v1|m-1|") for key in keys)
    assert not any("Tenant" in key for key in keys)  # the values go in as a digest only


def test_an_adapter_without_connection_settings_shares_on_everything_else():
    class Plain(FakeAdapter):
        connection_settings = ()

    register_adapter(
        "fake-shared",
        adapter=Plain,
        settings=FakeSettings,
        endpoint="base_url",
        connections=fake_connections,
    )
    try:
        load_entry(entry(adapter="fake-shared", default_headers={"X-Tenant": "a"}))
        first = built().options["http_client"]
        load_entry(entry(adapter="fake-shared", default_headers={"X-Tenant": "b"}))
        assert built().options["http_client"] is first
        parsed = _parse_entry(entry(adapter="fake-shared", default_headers={"X-Tenant": "b"}))
        assert _limiter_key(parsed) == "fake-shared|https://fake.example/v1|m-1"
    finally:
        unregister("fake-shared")


def test_a_declared_connection_setting_the_settings_lack_is_a_config_error():
    class Wrong(FakeAdapter):
        connection_settings = ("api_key_env", "no_such_setting")

    register_adapter(
        "fake-wrong", adapter=Wrong, settings=FakeSettings, connections=fake_connections
    )
    try:
        message = failure(load_entry, entry(adapter="fake-wrong"), alias="m").message
        assert "no_such_setting" in message and "'m'" in message
    finally:
        unregister("fake-wrong")


def test_adapters_without_a_factory_get_no_clients():
    load_entry(entry(adapter="fake-plain", capabilities=NO_LEVELS))
    assert built().options == {}


async def test_close_closes_every_client_and_empties_the_cache():
    load_entry(entry())
    old = built().options
    await close_llm_connections()
    assert old["http_client"].closed == 1 and old["sync_http_client"].closed == 1
    await close_llm_connections()  # nothing left to close
    assert old["http_client"].closed == 1
    load_entry(entry())
    new = built().options
    assert new["http_client"] is not old["http_client"]
    assert isinstance(new["http_client"], FakeClient)


async def test_scoped_connections_close_only_the_clients_added_inside():
    load_entry(entry())
    host = built().options
    async with scoped_connections():
        load_entry(entry(model="m-2"))  # the same endpoint: the host's clients, reused
        assert built().options["http_client"] is host["http_client"]
        load_entry(entry(base_url="https://other.example/v1"))
        added = built().options
        assert len(_connections) == 1  # built for the block alone, not shared
    assert added["http_client"].closed == 1 and added["sync_http_client"].closed == 1
    assert host["http_client"].closed == 0 and host["sync_http_client"].closed == 0
    assert list(_connections) == [
        (_connection_key(_parse_entry(entry())), asyncio.get_running_loop())
    ]


async def test_a_host_load_while_a_scope_is_open_keeps_its_clients():
    scope_open = asyncio.Event()

    async def host_load():
        await scope_open.wait()
        load_entry(entry(base_url="https://host.example/v1"))
        return built().options

    host = asyncio.create_task(host_load())  # the host's own task, outside the block
    async with scoped_connections():
        scope_open.set()
        host_options = await host
        load_entry(entry(base_url="https://other.example/v1"))
        added = built().options
    assert added["http_client"].closed == 1
    assert host_options["http_client"].closed == 0
    host_key = (
        _connection_key(_parse_entry(entry(base_url="https://host.example/v1"))),
        asyncio.get_running_loop(),
    )
    assert _connections[host_key]["http_client"] is host_options["http_client"]


async def test_a_load_after_the_scope_ended_uses_the_shared_cache():
    scope_ended = asyncio.Event()

    async def late_load():  # started in the block, loads after it ended
        await scope_ended.wait()
        load_entry(entry(base_url="https://late.example/v1"))
        return built().options

    async with scoped_connections():
        late = asyncio.create_task(late_load())
    scope_ended.set()
    late_options = await late
    late_key = (
        _connection_key(_parse_entry(entry(base_url="https://late.example/v1"))),
        asyncio.get_running_loop(),
    )
    # In the shared cache, so close_llm_connections closes it.
    assert _connections[late_key]["http_client"] is late_options["http_client"]
    await close_llm_connections()
    assert late_options["http_client"].closed == 1


async def test_scoped_connections_close_also_after_an_error():
    with pytest.raises(RuntimeError, match="boom"):
        async with scoped_connections():
            load_entry(entry())
            added = built().options
            raise RuntimeError("boom")
    assert added["http_client"].closed == 1
    assert not _connections


def test_config_text_is_read_as_the_loader_reads_files(tmp_path):
    text = "models:\n  m:\n    adapter: fake\n    levels: [off, on]\n    flag: true\n"
    path = tmp_path / "model_config.yaml"
    path.write_text(text)
    assert parse_config_text(text)["models"] == read_llm_config(path, trust_project_config=False)
    assert parse_config_text(text)["models"]["m"]["levels"] == ["off", "on"]  # not booleans
    assert compose_config_text(text).value[0][0].value == "models"
    assert RESERVED_KEYS == ("adapter", "capabilities")


def test_a_load_in_another_event_loop_gets_its_own_clients():
    """An async client belongs to its loop: two asyncio.run calls never share one."""

    async def load() -> dict:
        load_entry(entry())
        first = built().options
        load_entry(entry(model="m-2"))  # the same loop: shared
        assert built().options["http_client"] is first["http_client"]
        return first

    first = asyncio.run(load())
    second = asyncio.run(load())
    assert second["http_client"] is not first["http_client"]
    assert second["sync_http_client"] is not first["sync_http_client"]
    # the first loop has closed: its clients left the cache but stay open, as
    # an LLM loaded there may still send with its blocking client
    assert first["sync_http_client"].closed == 0
    assert len(_connections) == 1


def test_close_after_several_loops_closes_only_what_can_be_closed():
    async def load() -> dict:
        load_entry(entry())
        return built().options

    first = asyncio.run(load())
    second = asyncio.run(load())
    asyncio.run(close_llm_connections())  # the loops of both loads have closed
    assert first["http_client"].closed == 0 and second["http_client"].closed == 0
    assert first["sync_http_client"].closed == 0 and second["sync_http_client"].closed == 0
    assert not _connections


async def test_close_goes_on_after_a_failing_client():
    class Failing(FakeClient):
        async def aclose(self) -> None:
            raise RuntimeError("close failed")

    def failing_first() -> dict:
        return {"http_client": Failing("async"), "sync_http_client": FakeClient("async")}

    register_adapter(
        "fake-failing", adapter=FakeAdapter, settings=FakeSettings, connections=failing_first
    )
    try:
        load_entry(entry(adapter="fake-failing", capabilities=NO_LEVELS))
        options = built().options
        with pytest.raises(RuntimeError, match="close failed"):
            await close_llm_connections()
        assert options["sync_http_client"].closed == 1
    finally:
        unregister("fake-failing")


async def test_close_closes_every_client_when_one_close_is_cancelled():
    class Cancelled(FakeClient):
        async def aclose(self) -> None:
            raise asyncio.CancelledError

    class Failing(FakeClient):
        async def aclose(self) -> None:
            raise RuntimeError("close failed")

    def clients() -> dict:
        return {
            "http_client": Failing("async"),
            "cancelled": Cancelled("async"),
            "sync_http_client": FakeClient("async"),
        }

    register_adapter(
        "fake-cancelled", adapter=FakeAdapter, settings=FakeSettings, connections=clients
    )
    try:
        load_entry(entry(adapter="fake-cancelled", capabilities=NO_LEVELS))
        options = built().options
        with pytest.raises(asyncio.CancelledError):
            await close_llm_connections()
        assert options["sync_http_client"].closed == 1
    finally:
        unregister("fake-cancelled")


def test_a_failing_factory_is_a_config_failure():
    def broken() -> dict:
        raise OSError("no sockets")

    register_adapter(
        "fake-nofactory", adapter=FakeAdapter, settings=FakeSettings, connections=broken
    )
    try:
        message = failure(
            load_entry, entry(adapter="fake-nofactory", capabilities=NO_LEVELS), alias="m"
        ).message
        assert (
            message
            == "model 'm': adapter fake-nofactory could not build its HTTP clients: no sockets"
        )
    finally:
        unregister("fake-nofactory")


def test_a_factory_named_by_a_string_is_imported_on_first_use():
    register_adapter(
        "fake-lazyconn",
        adapter=FakeAdapter,
        settings=FakeSettings,
        connections="tests.llm.loader_fakes:fake_connections",
    )
    try:
        load_entry(entry(adapter="fake-lazyconn", capabilities=NO_LEVELS))
        assert isinstance(built().options["http_client"], FakeClient)
    finally:
        unregister("fake-lazyconn")
