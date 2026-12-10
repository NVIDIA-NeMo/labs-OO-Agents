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
    CeilingSettings,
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
    "media": {"image/png": {"inline": True, "url": True}},
}
# For adapters without a reasoning field: a listed level would need reasoning_settings.
NO_LEVELS = {**CAPS, "reasoning_levels": []}


@pytest.fixture(autouse=True)
def fake_adapters():
    register_adapter(
        "fake",
        adapter=FakeAdapter,
        settings=FakeSettings,
        max_output_tokens="reply_ceiling",
        reasoning_level="effort",
        endpoint="base_url",
        connections=fake_connections,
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
    parsed = _parse_entry(entry(effort="low"), alias="m")
    assert parsed.alias == "m" and parsed.adapter == "fake"
    assert parsed.settings == FakeSettings(model="m-1", effort="low")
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
        "(allowed keys: api_key_env, base_url, effort, extra_body, model, prompt_cache_key, "
        "reply_ceiling, temperature, top_p)"
    )


def test_invalid_setting_value_names_the_key():
    message = failure(_parse_entry, entry(temperature=5), alias="m").message
    assert "temperature:" in message


def test_invalid_capabilities_name_the_key():
    message = failure(_parse_entry, entry(capabilities={"vision": True}), alias="m").message
    assert "invalid capabilities" in message and "unknown key 'vision'" in message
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
    caps = {**CAPS, "media": {"audio/*": {}}}
    message = failure(load_entry, entry(capabilities=caps), alias="m").message
    assert message == "model 'm': fake can't send what is configured: audio"


def test_other_constructor_errors_become_config_failures():
    message = failure(
        load_entry, entry(adapter="fake-broken", capabilities=NO_LEVELS), alias="m"
    ).message
    assert message == "model 'm': adapter fake-broken could not be built: boom"


def test_missing_api_key_is_a_config_failure(monkeypatch):
    monkeypatch.delenv("FAKE_LOADER_KEY", raising=False)
    message = failure(load_entry, entry(api_key_env="FAKE_LOADER_KEY"), alias="m").message
    assert "FAKE_LOADER_KEY is not set" in message
    monkeypatch.setenv("FAKE_LOADER_KEY", "secret")
    load_entry(entry(api_key_env="FAKE_LOADER_KEY"), alias="m")


# ---- load settings ----


def test_load_settings_go_to_the_adapters_fields():
    load_entry(
        entry(effort="low", reply_ceiling=100),
        reasoning_level="high",
        max_output_tokens=8192,
    )
    settings = built().settings
    assert (settings.effort, settings.reply_ceiling) == ("high", 8192)


def test_adapter_settings_are_merged_over_the_entry():
    load_entry(
        entry(temperature=1.0, top_p=0.5),
        reasoning_level="high",
        max_output_tokens=8192,
        temperature=0.2,
    )
    settings = built().settings
    assert (settings.temperature, settings.top_p) == (0.2, 0.5)
    assert (settings.effort, settings.reply_ceiling) == ("high", 8192)
    load_llm("m", config={"m": entry()}, temperature=0.2, top_p=0.9)
    assert (built().settings.temperature, built().settings.top_p) == (0.2, 0.9)


def test_adapter_setting_the_adapter_lacks_lists_the_allowed_keys():
    message = failure(load_entry, ceiling_entry(None), alias="m", temperature=0).message
    assert message == (
        "model 'm': invalid settings for adapter fake-ceiling: unknown key 'temperature' "
        "(allowed keys: api_key_env, budget_tokens, max_tokens, model)"
    )
    message = failure(load_llm, "m", config={"m": entry()}, top_k=3).message
    assert "unknown key 'top_k'" in message and "allowed keys: " in message


def test_reserved_keys_cant_be_given_as_settings():
    for key, value in (("adapter", "fake-plain"), ("capabilities", {})):
        message = failure(load_entry, entry(), alias="m", **{key: value}).message
        assert message == f"model 'm': {key} can't be set at load; it belongs to the config entry"


def test_the_standard_settings_fields_cant_be_given_as_settings():
    message = failure(load_entry, entry(), alias="m", effort="high").message
    assert message == (
        "model 'm': effort is the adapter's field for reasoning_level; "
        "pass reasoning_level= instead"
    )
    message = failure(load_llm, "m", config={"m": entry()}, reply_ceiling=5).message
    assert "reply_ceiling is the adapter's field for max_output_tokens" in message


def test_unset_load_settings_keep_the_entry_values():
    load_entry(entry(effort="low", reply_ceiling=100))
    assert (built().settings.effort, built().settings.reply_ceiling) == ("low", 100)


def test_level_not_offered_fails_at_load():
    message = failure(load_entry, entry(), alias="m", reasoning_level="medium").message
    assert message == (
        "model 'm': reasoning_level 'medium' is not one of the model's reasoning levels (low, high)"
    )
    no_levels = entry(capabilities={**CAPS, "reasoning_levels": []})
    message = failure(load_entry, no_levels, reasoning_level="low").message
    assert "reasoning_level 'low' is set but the capabilities list no reasoning levels" in message


def test_level_in_the_entry_is_checked_too():
    message = failure(load_entry, entry(effort="medium"), alias="m").message
    assert "effort='medium' is not one of the model's reasoning levels (low, high)" in message


def test_level_in_the_entry_fails_when_the_capabilities_list_none():
    no_levels = entry(effort="low", capabilities={**CAPS, "reasoning_levels": []})
    message = failure(load_entry, no_levels, alias="m").message
    assert message == (
        "model 'm': effort='low' is set but the capabilities list no reasoning levels; "
        "add reasoning_levels to the capabilities block or drop the setting"
    )
    load_entry(entry(capabilities={**CAPS, "reasoning_levels": []}))


def test_ceiling_above_the_limit_fails_at_load():
    message = failure(load_entry, entry(), alias="m", max_output_tokens=16_001).message
    assert (
        "reply ceiling reply_ceiling=16001 is above the model's max_output_tokens 16000" in message
    )
    failure(load_entry, entry(reply_ceiling=20_000))
    load_entry(entry(), max_output_tokens=16_000)


def ceiling_entry(max_output: int | None, **extra) -> dict:
    caps = {"max_output_tokens": max_output} if max_output is not None else {}
    return {"adapter": "fake-ceiling", "model": "m-1", "capabilities": caps, **extra}


def test_default_ceiling_above_the_limit_is_lowered_to_the_limit():
    # Like the Anthropic adapter: a default max_tokens of 8192, a model limited to 4096.
    load_entry(ceiling_entry(4096), alias="m")
    assert built().settings.max_tokens == 4096


def test_a_lowered_default_ceiling_is_checked_by_the_adapters_schema():
    # 6000 fits under the default 8192, but not under the limit it is lowered to
    message = failure(load_entry, ceiling_entry(4096, budget_tokens=6000), alias="m").message
    assert message.startswith("model 'm': the adapter's default max_tokens=8192 is above")
    assert "budget_tokens must be below max_tokens" in message
    load_entry(ceiling_entry(4096, budget_tokens=2000), alias="m")
    assert built().settings.max_tokens == 4096


def test_default_ceiling_within_the_limit_or_without_one_is_kept():
    load_entry(ceiling_entry(16_000))
    assert built().settings.max_tokens == 8192
    load_entry(ceiling_entry(None))
    assert built().settings.max_tokens == 8192


def test_a_ceiling_the_user_set_is_never_lowered():
    message = failure(load_entry, ceiling_entry(4096, max_tokens=8192), alias="m").message
    assert "reply ceiling max_tokens=8192 is above the model's max_output_tokens 4096" in message
    failure(load_entry, ceiling_entry(4096), max_output_tokens=8192)
    load_entry(ceiling_entry(4096), max_output_tokens=1000)
    assert built().settings.max_tokens == 1000


def test_the_llm_carries_the_reply_ceiling_that_is_sent():
    assert load_llm("m", config={"m": entry()}, max_output_tokens=8192).max_output_tokens == 8192
    assert load_llm("m", config={"m": ceiling_entry(16_000)}).max_output_tokens == 8192
    assert load_llm("m", config={"m": ceiling_entry(4096)}).max_output_tokens == 4096
    assert load_llm("m", config={"m": entry()}).max_output_tokens is None
    assert (
        load_llm(
            "m", config={"m": entry(adapter="fake-plain", capabilities=NO_LEVELS)}
        ).max_output_tokens
        is None
    )


def test_the_llm_carries_the_reasoning_level_that_is_sent():
    assert load_llm("m", config={"m": entry()}, reasoning_level="high").reasoning_level == "high"
    assert load_llm("m", config={"m": entry(effort="low")}).reasoning_level == "low"
    assert load_llm("m", config={"m": entry()}).reasoning_level is None
    assert (
        load_llm(
            "m", config={"m": entry(adapter="fake-plain", capabilities=NO_LEVELS)}
        ).reasoning_level
        is None
    )


def test_ceiling_is_free_when_the_limit_is_unknown():
    caps = {key: value for key, value in CAPS.items() if key != "max_output_tokens"}
    load_entry(entry(capabilities=caps), max_output_tokens=1_000_000)
    assert built().settings.reply_ceiling == 1_000_000


def test_load_setting_the_adapter_lacks_fails_at_load():
    plain = entry(adapter="fake-plain", capabilities=NO_LEVELS)
    for name, value in (("reasoning_level", "low"), ("max_output_tokens", 5)):
        message = failure(load_entry, plain, alias="m", **{name: value}).message
        assert message == (
            f"model 'm': adapter fake-plain has no {name} setting: its API has no such "
            f"setting, so drop {name} for this model"
        )


def test_invalid_load_setting_value_fails_at_load():
    message = failure(load_entry, entry(), temperature=9).message
    assert "temperature:" in message
    message = failure(load_entry, entry(), max_output_tokens=0).message
    assert "reply_ceiling:" in message


# ---- reasoning levels ----

ON_OFF = {
    "off": {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
    "on": {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
}
ON_OFF_CAPS = {**CAPS, "reasoning_levels": ["off", "on"]}


def on_off_entry(**extra) -> dict:
    return entry(**{"reasoning_settings": ON_OFF, "capabilities": ON_OFF_CAPS, **extra})


def test_a_level_with_reasoning_settings_sends_them_instead_of_the_field():
    llm = load_entry(on_off_entry(temperature=0.5), reasoning_level="on")
    settings = built().settings
    assert settings.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}
    assert settings.effort is None and settings.temperature == 0.5
    assert llm.reasoning_level == "on"
    llm = load_entry(on_off_entry(), reasoning_level="off")
    assert built().settings.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}
    assert llm.reasoning_level == "off"


def test_level_settings_win_over_the_entry_and_load_settings_over_them():
    levels = {**ON_OFF, "on": {**ON_OFF["on"], "temperature": 0.6}}
    tuned = on_off_entry(reasoning_settings=levels, extra_body={"top_k": 20}, temperature=1.0)
    load_entry(tuned, reasoning_level="on")
    settings = built().settings
    # Top-level keys are replaced: the level's extra_body replaces the entry's.
    assert settings.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}
    assert settings.temperature == 0.6
    load_entry(tuned, reasoning_level="on", temperature=0.2)
    assert built().settings.temperature == 0.2
    load_entry(tuned, reasoning_level="off")
    assert built().settings.temperature == 1.0


def test_a_level_with_reasoning_settings_drops_the_entrys_reasoning_field():
    caps = {**CAPS, "reasoning_levels": ["low", "on"]}
    tuned = entry(effort="low", reasoning_settings={"on": ON_OFF["on"]}, capabilities=caps)
    load_entry(tuned, reasoning_level="on")
    assert built().settings.effort is None  # not sent beside the level's settings
    assert built().settings.extra_body == ON_OFF["on"]["extra_body"]
    load_entry(tuned)
    assert built().settings.effort == "low"
    # the level's own settings may still set the field
    both = entry(effort="low", reasoning_settings={"on": {"effort": "high"}}, capabilities=caps)
    load_entry(both, reasoning_level="on")
    assert built().settings.effort == "high"


def test_reasoning_settings_never_reach_the_adapter():
    load_entry(on_off_entry(), reasoning_level="on")
    assert "reasoning_settings" not in type(built().settings).model_fields
    message = failure(load_entry, entry(), alias="m", reasoning_settings=ON_OFF).message
    assert message == (
        "model 'm': reasoning_settings can't be set at load; it belongs to the config entry"
    )


def test_without_a_level_no_level_settings_are_applied():
    llm = load_entry(on_off_entry())
    assert built().settings.extra_body == {} and llm.reasoning_level is None


def test_an_adapter_without_a_reasoning_field_needs_settings_for_every_level():
    plain = on_off_entry(adapter="fake-plain")
    llm = load_entry(plain, reasoning_level="on")
    assert built().settings.extra_body == {"chat_template_kwargs": {"enable_thinking": True}}
    assert llm.reasoning_level == "on"
    missing = on_off_entry(adapter="fake-plain", reasoning_settings={"on": ON_OFF["on"]})
    expected = (
        "model 'm': reasoning level 'off' has no reasoning_settings, and adapter fake-plain "
        "has no reasoning field to send it in; add reasoning_settings for 'off'"
    )
    # Every level is checked at load, not only the one loaded.
    assert failure(load_entry, missing, alias="m", reasoning_level="on").message == expected
    assert failure(load_entry, missing, alias="m").message == expected


def test_levels_without_settings_are_sent_as_the_field_and_must_be_valid_values():
    mixed = entry(
        reasoning_settings={"max": {"effort": "high", "temperature": 1.0}},
        capabilities={**CAPS, "reasoning_levels": ["low", "high", "max"]},
    )
    assert load_entry(mixed, reasoning_level="low").reasoning_level == "low"
    assert built().settings.effort == "low"
    llm = load_entry(mixed, reasoning_level="max")
    assert (built().settings.effort, built().settings.temperature) == ("high", 1.0)
    assert llm.reasoning_level == "max"
    turbo = entry(capabilities={**CAPS, "reasoning_levels": ["low", "turbo"]})
    message = failure(load_entry, turbo, alias="m", reasoning_level="low").message
    assert message.startswith(
        "model 'm': reasoning level 'turbo' (sent as effort) is invalid for adapter fake: effort:"
    )


def test_reasoning_settings_may_only_name_listed_levels():
    message = failure(
        load_entry, entry(reasoning_settings={"turbo": {"temperature": 1.0}}), alias="m"
    ).message
    assert message == (
        "model 'm': reasoning_settings has level 'turbo', which is not one of the model's "
        "reasoning levels (low, high)"
    )


def test_every_levels_settings_are_checked_at_load():
    bad_value = on_off_entry(reasoning_settings={**ON_OFF, "off": {"temperature": 9}})
    message = failure(load_entry, bad_value, alias="m", reasoning_level="on").message
    assert message.startswith(
        "model 'm': reasoning_settings for level 'off' is invalid for adapter fake: temperature:"
    )
    unknown = on_off_entry(reasoning_settings={**ON_OFF, "on": {"thinking": True}})
    message = failure(load_entry, unknown, alias="m").message
    assert message.startswith(
        "model 'm': reasoning_settings for level 'on' is invalid for adapter fake: "
        "unknown key 'thinking' (allowed keys: "
    )


def test_reasoning_settings_shape_is_checked():
    cases = (
        (["on"], "reasoning_settings: must map each reasoning level to the adapter settings"),
        ({"on": "yes"}, "reasoning_settings for level 'on' must be a mapping of adapter settings"),
        ({"on": {"adapter": "x"}}, "reasoning_settings for level 'on' can't set adapter"),
        ({1: {}}, "reasoning_settings: level names must be strings, got 1"),
    )
    for block, expected in cases:
        message = failure(load_entry, on_off_entry(reasoning_settings=block), alias="m").message
        assert message.startswith(f"model 'm': {expected}"), message


def test_a_level_not_listed_fails_as_before():
    message = failure(load_entry, on_off_entry(), alias="m", reasoning_level="medium").message
    assert message == (
        "model 'm': reasoning_level 'medium' is not one of the model's reasoning levels (off, on)"
    )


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
    assert built().settings.extra_body == {"chat_template_kwargs": {"enable_thinking": False}}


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
    assert built().settings == FakeSettings(model="small-1", effort="low")
    message = failure(load_llm, "legacy", config=str(path)).message
    assert message.startswith("model 'legacy': the entry has no adapter: key")


def test_load_llm_from_a_mapping():
    load_llm("m", config={"m": entry()})
    assert built().settings.model == "m-1"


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


def test_old_llm_config_files_are_not_read_and_the_error_says_to_rename(tmp_path, monkeypatch):
    user = tmp_path / "user"
    project = tmp_path / "project"
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(user))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(project))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    old = write(project / "llm_config.yaml", "models:\n  m:\n    adapter: fake\n    model: old\n")
    assert read_llm_config() == {}
    message = failure(load_llm, "m").message
    assert "configured models: none" in message
    assert str(old) in message and "rename the file to model_config.yaml" in message
    # an untrusted workspace's project file is not mentioned
    assert "rename" not in failure(load_llm, "m", include_project=False).message
    # once a model_config.yaml configures models, the old file is not mentioned
    write(user / "model_config.yaml", "models:\n  other:\n    adapter: fake\n    model: x\n")
    assert "rename" not in failure(load_llm, "m").message


def test_untrusted_workspace_ignores_the_project_file(tmp_path, monkeypatch):
    project_and_user(tmp_path, monkeypatch)
    assert read_llm_config(include_project=False) == {"both": {"adapter": "fake", "model": "user"}}
    load_llm("both", include_project=False)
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
    assert _connection_key(parsed) == ("fake", "https://fake.example/v1", "NOOA_TEST_FAKE_KEY")
    assert "k" not in _connection_key(parsed)  # the variable's name, never the key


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
        assert len(_connections) == 2
    assert added["http_client"].closed == 1 and added["sync_http_client"].closed == 1
    assert host["http_client"].closed == 0 and host["sync_http_client"].closed == 0
    assert list(_connections) == [_connection_key(_parse_entry(entry()))]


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
    assert parse_config_text(text)["models"] == read_llm_config(path, include_project=False)
    assert parse_config_text(text)["models"]["m"]["levels"] == ["off", "on"]  # not booleans
    assert compose_config_text(text).value[0][0].value == "models"
    assert RESERVED_KEYS == ("adapter", "capabilities", "reasoning_settings")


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
