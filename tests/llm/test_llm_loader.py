# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The loader: entries, load settings, requirements and config files."""

from __future__ import annotations

from pathlib import Path

import pytest

from nooa.llm import LLM, Capabilities, LLMFailure, Need, Requirements, load_llm
from nooa.llm.loader import (
    default_include_project,
    load_llm_from_entry,
    parse_entry,
    read_llm_config,
    set_default_include_project,
)
from nooa.llm.registry import register_adapter, unregister_adapter
from tests.llm.loader_fakes import BrokenAdapter, CeilingSettings, FakeAdapter, FakeSettings

CAPS = {
    "context_window": 128_000,
    "max_output_tokens": 16_000,
    "tools": True,
    "structured_output": ["json_schema"],
    "reasoning_levels": ["low", "high"],
    "media": {"image": {"mime_types": ["image/png"], "inline": True, "url": True}},
}


@pytest.fixture(autouse=True)
def fake_adapters():
    register_adapter(
        "fake",
        adapter=FakeAdapter,
        settings=FakeSettings,
        max_output_tokens="reply_ceiling",
        reasoning_level="effort",
        temperature="temperature",
    )
    register_adapter("fake-plain", adapter=FakeAdapter, settings=FakeSettings)
    register_adapter("fake-broken", adapter=BrokenAdapter, settings=FakeSettings)
    register_adapter(
        "fake-ceiling",
        adapter=FakeAdapter,
        settings=CeilingSettings,
        max_output_tokens="max_tokens",
    )
    FakeAdapter.built.clear()
    yield
    for name in ("fake", "fake-plain", "fake-broken", "fake-ceiling"):
        unregister_adapter(name)


@pytest.fixture(autouse=True)
def restore_include_project_default():
    saved = default_include_project()
    yield
    set_default_include_project(saved)


def entry(**extra) -> dict:
    return {"adapter": "fake", "model": "m-1", "capabilities": CAPS, **extra}


def failure(call, *args, **kwargs) -> LLMFailure:
    with pytest.raises(LLMFailure) as info:
        call(*args, **kwargs)
    assert info.value.kind == "config"
    return info.value


def built() -> FakeAdapter:
    return FakeAdapter.built[-1]


# ---- entries ----


def test_parse_entry_splits_adapter_settings_and_capabilities():
    parsed = parse_entry(entry(effort="low"), alias="m")
    assert parsed.alias == "m" and parsed.adapter == "fake"
    assert parsed.settings == FakeSettings(model="m-1", effort="low")
    assert parsed.capabilities == Capabilities.model_validate(CAPS)
    assert parsed.capabilities.media.image.url is True


def test_missing_capabilities_block_means_nothing_supported():
    parsed = parse_entry({"adapter": "fake", "model": "m-1"})
    assert parsed.capabilities == Capabilities()


def test_missing_adapter_key_says_how_to_fix():
    message = failure(parse_entry, {"model": "m-1", "model_name": "x"}, alias="old").message
    assert message.startswith("model 'old': the entry has no adapter: key")
    assert "run Connect again" in message and "add the key" in message


def test_unknown_settings_keys_are_named():
    message = failure(parse_entry, entry(client_type="x", top_k=3), alias="m").message
    assert "invalid settings for adapter fake" in message
    assert "unknown key 'client_type'" in message and "unknown key 'top_k'" in message


def test_invalid_setting_value_names_the_key():
    message = failure(parse_entry, entry(temperature=5), alias="m").message
    assert "temperature:" in message


def test_invalid_capabilities_name_the_key():
    message = failure(parse_entry, entry(capabilities={"vision": True}), alias="m").message
    assert "invalid capabilities" in message and "unknown key 'vision'" in message
    message = failure(parse_entry, entry(capabilities={"context_window": -1})).message
    assert "context_window" in message


def test_entry_must_be_a_mapping():
    assert "must be a mapping" in failure(parse_entry, ["adapter"]).message
    assert "adapter: must be a name" in failure(parse_entry, {"adapter": 3}).message


def test_unknown_and_unavailable_adapters_are_named():
    message = failure(parse_entry, {"adapter": "nope", "model": "m"}, alias="m").message
    assert message.startswith("model 'm': unknown adapter 'nope'")
    register_adapter("fake-gone", adapter="not_a_module_xyz:A", settings="not_a_module_xyz:S")
    try:
        message = failure(parse_entry, {"adapter": "fake-gone"}, alias="m").message
    finally:
        unregister_adapter("fake-gone")
    assert "adapter 'fake-gone' is not available" in message


# ---- building ----


def test_load_from_entry_builds_an_llm_without_contacting_the_endpoint():
    llm = load_llm_from_entry(entry(), alias="m")
    assert isinstance(llm, LLM)
    assert llm.capabilities == Capabilities.model_validate(CAPS)
    assert built().settings.model == "m-1"


def test_unknown_adapter_with_load_settings_is_named_once():
    message = failure(
        load_llm_from_entry, {"adapter": "nope", "model": "x"}, alias="m", temperature=0
    ).message
    assert message.startswith("model 'm': unknown adapter 'nope'")
    assert message.count("model 'm'") == 1


def test_adapter_options_reach_the_constructor():
    client = object()
    load_llm_from_entry(entry(), adapter_options={"http_client": client})
    assert built().options == {"http_client": client}


def test_adapter_static_check_becomes_a_config_failure_with_the_alias():
    caps = {**CAPS, "media": {"audio": {}}}
    message = failure(load_llm_from_entry, entry(capabilities=caps), alias="m").message
    assert message == "model 'm': fake can't send what is configured: audio"


def test_other_constructor_errors_become_config_failures():
    message = failure(load_llm_from_entry, entry(adapter="fake-broken"), alias="m").message
    assert message == "model 'm': adapter fake-broken could not be built: boom"


def test_missing_api_key_is_a_config_failure(monkeypatch):
    monkeypatch.delenv("FAKE_LOADER_KEY", raising=False)
    message = failure(load_llm_from_entry, entry(api_key_env="FAKE_LOADER_KEY"), alias="m").message
    assert "FAKE_LOADER_KEY is not set" in message
    monkeypatch.setenv("FAKE_LOADER_KEY", "secret")
    load_llm_from_entry(entry(api_key_env="FAKE_LOADER_KEY"), alias="m")


# ---- load settings ----


def test_load_settings_go_to_the_adapters_fields():
    load_llm_from_entry(
        entry(effort="low", temperature=1.0),
        temperature=0,
        reasoning_level="high",
        max_output_tokens=8192,
    )
    settings = built().settings
    assert (settings.temperature, settings.effort, settings.reply_ceiling) == (0, "high", 8192)


def test_unset_load_settings_keep_the_entry_values():
    load_llm_from_entry(entry(effort="low", reply_ceiling=100))
    assert (built().settings.effort, built().settings.reply_ceiling) == ("low", 100)


def test_level_not_offered_fails_at_load():
    message = failure(load_llm_from_entry, entry(), alias="m", reasoning_level="medium").message
    assert message == "model 'm': reasoning level 'medium' is not offered (levels: low, high)"
    no_levels = entry(capabilities={**CAPS, "reasoning_levels": []})
    message = failure(load_llm_from_entry, no_levels, reasoning_level="low").message
    assert "(levels: none)" in message


def test_level_in_the_entry_is_checked_too():
    message = failure(load_llm_from_entry, entry(effort="medium"), alias="m").message
    assert "effort='medium' is not one of the model's reasoning levels (low, high)" in message


def test_level_in_the_entry_fails_when_the_capabilities_list_none():
    no_levels = entry(effort="low", capabilities={**CAPS, "reasoning_levels": []})
    message = failure(load_llm_from_entry, no_levels, alias="m").message
    assert message == (
        "model 'm': effort='low' is set but the capabilities list no reasoning levels; "
        "add reasoning_levels to the capabilities block or drop the setting"
    )
    load_llm_from_entry(entry(capabilities={**CAPS, "reasoning_levels": []}))


def test_ceiling_above_the_limit_fails_at_load():
    message = failure(load_llm_from_entry, entry(), alias="m", max_output_tokens=16_001).message
    assert (
        "reply ceiling reply_ceiling=16001 is above the model's max_output_tokens 16000" in message
    )
    failure(load_llm_from_entry, entry(reply_ceiling=20_000))
    load_llm_from_entry(entry(), max_output_tokens=16_000)


def ceiling_entry(max_output: int | None, **extra) -> dict:
    caps = {"max_output_tokens": max_output} if max_output is not None else {}
    return {"adapter": "fake-ceiling", "model": "m-1", "capabilities": caps, **extra}


def test_default_ceiling_above_the_limit_is_lowered_to_the_limit():
    # Like the Anthropic adapter: a default max_tokens of 8192, a model limited to 4096.
    load_llm_from_entry(ceiling_entry(4096), alias="m")
    assert built().settings.max_tokens == 4096


def test_default_ceiling_within_the_limit_or_without_one_is_kept():
    load_llm_from_entry(ceiling_entry(16_000))
    assert built().settings.max_tokens == 8192
    load_llm_from_entry(ceiling_entry(None))
    assert built().settings.max_tokens == 8192


def test_a_ceiling_the_user_set_is_never_lowered():
    message = failure(load_llm_from_entry, ceiling_entry(4096, max_tokens=8192), alias="m").message
    assert "reply ceiling max_tokens=8192 is above the model's max_output_tokens 4096" in message
    failure(load_llm_from_entry, ceiling_entry(4096), max_output_tokens=8192)
    load_llm_from_entry(ceiling_entry(4096), max_output_tokens=1000)
    assert built().settings.max_tokens == 1000


def test_ceiling_is_free_when_the_limit_is_unknown():
    caps = {key: value for key, value in CAPS.items() if key != "max_output_tokens"}
    load_llm_from_entry(entry(capabilities=caps), max_output_tokens=1_000_000)
    assert built().settings.reply_ceiling == 1_000_000


def test_load_setting_the_adapter_lacks_fails_at_load():
    plain = entry(adapter="fake-plain")
    for name, value in (("temperature", 0), ("reasoning_level", "low"), ("max_output_tokens", 5)):
        message = failure(load_llm_from_entry, plain, alias="m", **{name: value}).message
        assert message == (
            f"model 'm': adapter fake-plain has no {name} setting: its API has no such "
            f"setting, so drop {name} for this model"
        )


def test_invalid_load_setting_value_fails_at_load():
    message = failure(load_llm_from_entry, entry(), temperature=9).message
    assert "temperature:" in message


# ---- requirements ----


def test_requirements_are_checked_at_load():
    load_llm_from_entry(entry(), require=Need.IMAGES | Need.TOOLS)
    load_llm_from_entry(entry(), require=Requirements(Need.IMAGES, min_context=128_000))
    FakeAdapter.built.clear()
    message = failure(
        load_llm_from_entry,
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
    path = write(tmp_path / "llm_config.yaml", FILE)
    llm = load_llm("small", config=path, require=Need.TOOLS, reasoning_level="low")
    assert llm.capabilities.tools is True
    assert built().settings == FakeSettings(model="small-1", effort="low")
    message = failure(load_llm, "legacy", config=str(path)).message
    assert message.startswith("model 'legacy': the entry has no adapter: key")


def test_load_llm_from_a_mapping():
    load_llm("m", config={"m": entry()})
    assert built().settings.model == "m-1"


def test_unknown_alias_lists_the_configured_models(tmp_path):
    message = failure(load_llm, "nope", config={"a": entry(), "b": entry()}).message
    assert message == "no LLM config entry named 'nope'; configured models: a, b"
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
    assert "models: in LLM config" in failure(read_llm_config, models).message
    assert read_llm_config(write(tmp_path / "empty.yaml", "")) == {}
    assert "can't read LLM config" in failure(read_llm_config, tmp_path / "missing.yaml").message


def test_standard_files_are_found_like_the_other_config_files(tmp_path, monkeypatch):
    user = tmp_path / "user"
    project = tmp_path / "project"
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(project))
    monkeypatch.delenv("NEMO_OO_LLM_CONFIG", raising=False)
    write(
        user / "llm_config.yaml",
        "models:\n  u:\n    adapter: fake\n    model: from-user\n"
        "  both:\n    adapter: fake\n    model: user\n",
    )
    write(project / "llm_config.yaml", "models:\n  both:\n    adapter: fake\n    model: project\n")
    assert read_llm_config() == {
        "u": {"adapter": "fake", "model": "from-user"},
        "both": {"adapter": "fake", "model": "project"},
    }
    load_llm("both")
    assert built().settings.model == "project"
    override = write(tmp_path / "env.yaml", "models:\n  both:\n    adapter: fake\n    model: env\n")
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", str(override))
    load_llm("both")
    assert built().settings.model == "env"


def project_and_user(tmp_path, monkeypatch) -> None:
    user = tmp_path / "user"
    project = tmp_path / "project"
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(project))
    monkeypatch.delenv("NEMO_OO_LLM_CONFIG", raising=False)
    write(user / "llm_config.yaml", "models:\n  both:\n    adapter: fake\n    model: user\n")
    write(project / "llm_config.yaml", "models:\n  both:\n    adapter: fake\n    model: project\n")


def test_untrusted_workspace_ignores_the_project_file(tmp_path, monkeypatch):
    project_and_user(tmp_path, monkeypatch)
    assert read_llm_config(include_project=False) == {"both": {"adapter": "fake", "model": "user"}}
    load_llm("both", include_project=False)
    assert built().settings.model == "user"
    set_default_include_project(False)
    assert read_llm_config()["both"]["model"] == "user"
    load_llm("both")
    assert built().settings.model == "user"


def test_explicit_include_project_wins_over_the_default(tmp_path, monkeypatch):
    project_and_user(tmp_path, monkeypatch)
    assert default_include_project() is True
    set_default_include_project(False)
    load_llm("both", include_project=True)
    assert built().settings.model == "project"
    set_default_include_project(True)
    load_llm("both", include_project=False)
    assert built().settings.model == "user"
