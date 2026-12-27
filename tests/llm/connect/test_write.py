# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect writer: entry text, preference comments, checks and the file update."""

from __future__ import annotations

import asyncio
import os
import stat

import pytest
import yaml

from nooa.llm import ConfigError, close_llm_connections, load_decision_model, load_llm
from nooa.llm.connect import Preference, _write
from nooa.llm.connect._write import (
    ALIAS_MISSING,
    PREFERENCES_HEADER,
    WriteError,
    alias_target,
    check_entry,
    render_entry,
    write_entry,
)
from nooa.llm.loader import _connections, parse_config_text, read_llm_config

CHAT = {
    "adapter": "openai-chat",
    "model": "nemotron-super",
    "base_url": "https://integrate.example/v1",
    "api_key_env": None,
    "instruction_role": "developer",
    "response_format": "json_object",
    "capabilities": {
        "context_window": 131072,
        "tools": True,
        "media_input": {"image/png": {"inline": True, "url": True}},
    },
}
CHAT_PREFERENCES = (
    Preference("temperature", None, "0 to 2"),
    Preference("reasoning_level", None),
    Preference("extra_body", {}, "e.g. {chat_template_kwargs: {enable_thinking: true}}"),
    Preference("parallel_tool_calls", None),
)
QWEN = {
    "adapter": "openai-chat",
    "model": "Qwen/Qwen3-32B",
    "base_url": "http://localhost:8000/v1",
    "api_key_env": None,
    "reasoning_settings": {
        "off": {"extra_body": {"chat_template_kwargs": {"enable_thinking": False}}},
        "on": {"extra_body": {"chat_template_kwargs": {"enable_thinking": True}}},
    },
    "capabilities": {"reasoning_levels": ["off", "on"]},
}
JEV = {
    "adapter": "systemone-decisions",
    "model": "typesafe/jev-1.13",
    "endpoint": "https://decision.example/v1/decisions",
    "image_transport": "typesafe_multipart",
    "typesafe_danger_zone_images": True,
    "capabilities": {"media_input": {"image/png": {"inline": True, "url": False}}},
}

EXISTING = """\
# my models
models:
  # the old one
  first:
    adapter: openai-chat
    model: first-model
    api_key_env: null
    # Optional preferences (defaults shown):
    # temperature: null

  # keep this comment with second
  second:
    adapter: anthropic-messages
    model: claude-x
    api_key_env: null
other_key: 1
"""


@pytest.fixture(autouse=True)
def fresh_connections():
    asyncio.run(close_llm_connections())
    yield
    asyncio.run(close_llm_connections())


def write(path, alias, entry, *, expected=ALIAS_MISSING, preferences=()):
    asyncio.run(write_entry(path, alias, entry, expected=expected, preferences=preferences))


def test_render_orders_the_entry_and_comments_the_preferences():
    shuffled = {"capabilities": CHAT["capabilities"], "model": "m", "adapter": "openai-chat"}
    text = render_entry("chat", shuffled, CHAT_PREFERENCES)
    lines = text.splitlines()
    assert lines[:3] == ["chat:", "  adapter: openai-chat", "  model: m"]
    assert lines[3] == "  capabilities:"
    start = lines.index("  " + PREFERENCES_HEADER)
    assert lines[start + 1 :] == [
        "  # temperature: null  # 0 to 2",
        "  # reasoning_level: null",
        "  # extra_body: {}  # e.g. {chat_template_kwargs: {enable_thinking: true}}",
        "  # parallel_tool_calls: null",
    ]
    assert yaml.safe_load(text) == {
        "chat": {"adapter": "openai-chat", "model": "m", "capabilities": CHAT["capabilities"]}
    }


RESPONSES = {
    "adapter": "openai-responses",
    "model": "gpt-5",
    "api_key_env": None,
    "capabilities": {"reasoning_levels": ["low", "high"]},
}
NESTED_PREFERENCES = (
    Preference("reasoning.summary", None, "auto | concise | detailed"),
    Preference("reasoning.context", None),
    Preference("text.verbosity", None),
    Preference("store", False),
)


def test_dotted_preferences_are_nested_comments_and_load_uncommented(tmp_path):
    text = render_entry("gpt", RESPONSES, NESTED_PREFERENCES)
    lines = text.splitlines()
    start = lines.index("  " + PREFERENCES_HEADER)
    assert lines[start + 1 :] == [
        "  # reasoning:",
        "  #   summary: null  # auto | concise | detailed",
        "  #   context: null",
        "  # text:",
        "  #   verbosity: null",
        "  # store: false",
    ]
    path = tmp_path / "model_config.yaml"
    write(path, "gpt", RESPONSES, preferences=NESTED_PREFERENCES)
    written = path.read_text()
    variant = written.replace(
        "    # text:\n    #   verbosity: null", "    text:\n      verbosity: low"
    )
    assert variant != written
    loaded = parse_config_text(variant)["models"]["gpt"]
    assert loaded["text"] == {"verbosity": "low"}
    load_llm("gpt", config={"gpt": loaded})


def test_a_dotted_preference_whose_setting_the_entry_has_is_refused(tmp_path):
    entry = {**RESPONSES, "reasoning": {"summary": "auto"}}
    with pytest.raises(ConfigError, match="already set in the entry"):
        write(tmp_path / "model_config.yaml", "gpt", entry, preferences=NESTED_PREFERENCES[1:2])


def test_no_preferences_no_header():
    assert PREFERENCES_HEADER not in render_entry("chat", CHAT)


def test_a_new_file_reads_back_and_loads(tmp_path):
    path = tmp_path / "model_config.yaml"
    write(path, "nemotron", CHAT, preferences=CHAT_PREFERENCES)
    assert read_llm_config(path) == {"nemotron": CHAT}
    llm = load_llm("nemotron", config=[path])
    assert llm.model == "nemotron-super"
    assert llm.capabilities.media_support("image/png").url
    text = path.read_text()
    assert text.startswith("models:\n  nemotron:\n    adapter: openai-chat\n")
    assert "    # temperature: null  # 0 to 2\n" in text
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_every_preference_loads_when_uncommented(tmp_path):
    path = tmp_path / "model_config.yaml"
    write(path, "nemotron", CHAT, preferences=CHAT_PREFERENCES)
    text = path.read_text()
    for preference in CHAT_PREFERENCES:
        commented = f"    # {preference.key}:"
        variant = text.replace(commented, f"    {preference.key}:")
        assert variant != text
        loaded = parse_config_text(variant)["models"]["nemotron"]
        assert loaded[preference.key] == preference.default
        load_llm("nemotron", config={"nemotron": loaded})


def test_reasoning_settings_are_written_and_load_per_level(tmp_path):
    path = tmp_path / "model_config.yaml"
    write(path, "qwen3", QWEN, preferences=[Preference("temperature", None)])
    assert read_llm_config(path)["qwen3"] == QWEN
    text = path.read_text()
    assert "'off':" in text and "'on':" in text
    llm = load_llm("qwen3", config=[path], reasoning_level="on")
    assert llm.reasoning_level == "on"
    assert llm.capabilities.reasoning_levels == ("off", "on")


def test_a_decision_entry_is_written_and_loads(tmp_path):
    path = tmp_path / "model_config.yaml"
    write(path, "jev", JEV, preferences=[Preference("timeout", 60.0, "seconds per request")])
    assert read_llm_config(path) == {"jev": JEV}
    model = load_decision_model("jev", config=[path])
    assert model.model == "typesafe/jev-1.13"
    assert "    # timeout: 60.0  # seconds per request\n" in path.read_text()


def test_other_entries_and_comments_are_kept(tmp_path):
    path = tmp_path / "model_config.yaml"
    path.write_text(EXISTING)
    write(path, "nemotron", CHAT, preferences=CHAT_PREFERENCES)
    text = path.read_text()
    for line in EXISTING.splitlines():
        assert line in text
    data = yaml.safe_load(text)
    assert data["other_key"] == 1
    assert set(data["models"]) == {"first", "second", "nemotron"}
    assert text.index("  second:") < text.index("  nemotron:") < text.index("other_key: 1")


def test_replacing_an_entry_replaces_its_preference_comments(tmp_path):
    path = tmp_path / "model_config.yaml"
    path.write_text(EXISTING)
    models = read_llm_config(path)
    write(path, "first", CHAT, expected=alias_target(models, "first"), preferences=CHAT_PREFERENCES)
    write(
        path,
        "first",
        CHAT,
        expected=alias_target(read_llm_config(path), "first"),
        preferences=CHAT_PREFERENCES[:1],
    )
    text = path.read_text()
    assert text.count(PREFERENCES_HEADER) == 1
    assert "# reasoning_level" not in text
    assert "first-model" not in text
    assert "  # the old one\n  first:\n" in text
    assert "  # keep this comment with second\n  second:\n" in text
    assert read_llm_config(path)["first"] == CHAT
    assert read_llm_config(path)["second"]["model"] == "claude-x"


def test_a_new_entry_goes_after_the_last_entry_and_its_comments(tmp_path):
    path = tmp_path / "model_config.yaml"
    path.write_text(
        "models:\n  a:\n    adapter: openai-chat\n    model: a\n    # temperature: null\n"
    )
    write(path, "b", CHAT)
    text = path.read_text()
    assert text.index("    # temperature: null\n") < text.index("  b:\n")
    assert set(read_llm_config(path)) == {"a", "b"}


def test_empty_models_and_missing_models(tmp_path):
    empty = tmp_path / "empty.yaml"
    empty.write_text("models:\n")
    write(empty, "chat", CHAT)
    assert read_llm_config(empty) == {"chat": CHAT}
    other = tmp_path / "other.yaml"
    other.write_text("something: else")
    write(other, "chat", CHAT)
    assert yaml.safe_load(other.read_text())["something"] == "else"
    assert read_llm_config(other) == {"chat": CHAT}


def test_line_endings_and_permissions_are_kept(tmp_path):
    path = tmp_path / "model_config.yaml"
    path.write_bytes(EXISTING.replace("\n", "\r\n").encode())
    os.chmod(path, 0o640)
    write(path, "nemotron", CHAT, preferences=CHAT_PREFERENCES)
    raw = path.read_bytes()
    assert b"\r\n" in raw and b"\n" not in raw.replace(b"\r\n", b"")
    assert stat.S_IMODE(path.stat().st_mode) == 0o640
    assert read_llm_config(path)["nemotron"] == CHAT


@pytest.mark.parametrize(
    "source",
    [
        "base: &base\n  adapter: openai-chat\nmodels:\n  a: *base\n",
        "models: {a: {adapter: openai-chat, model: a}}\n",
        "models: [1, 2]\n",
        "- just a list\n",
        "models:\n  a: [unclosed\n",
    ],
)
def test_files_that_cant_be_updated_are_refused_and_left_alone(tmp_path, source):
    path = tmp_path / "model_config.yaml"
    path.write_text(source)
    with pytest.raises(WriteError):
        write(path, "nemotron", CHAT)
    assert path.read_text() == source
    assert sorted(p.name for p in tmp_path.iterdir()) == [".model_config.yaml.lock", path.name]


def test_expected_value_guards_against_changes_since_review(tmp_path):
    path = tmp_path / "model_config.yaml"
    path.write_text(EXISTING)
    with pytest.raises(WriteError, match="changed since it was reviewed"):
        write(path, "first", CHAT)  # expected ALIAS_MISSING, but first exists
    stale = alias_target(read_llm_config(path), "first")
    path.write_text(EXISTING.replace("first-model", "edited"))
    with pytest.raises(WriteError, match="changed since it was reviewed"):
        write(path, "first", CHAT, expected=stale)
    assert "edited" in path.read_text()
    assert alias_target({}, "x") is ALIAS_MISSING


def test_a_change_during_the_save_is_refused(tmp_path, monkeypatch):
    path = tmp_path / "model_config.yaml"
    path.write_text(EXISTING)
    real = _write.read_llm_config

    def meanwhile(config):
        path.write_text(EXISTING + "# someone else\n")
        return real(config)

    monkeypatch.setattr(_write, "read_llm_config", meanwhile)
    with pytest.raises(WriteError, match="changed during the save"):
        write(path, "nemotron", CHAT)
    assert path.read_text() == EXISTING + "# someone else\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == [".model_config.yaml.lock", path.name]


def test_the_save_holds_the_write_lock(tmp_path, monkeypatch):
    path = tmp_path / "model_config.yaml"
    held = []
    real = _write.registry_write_lock

    def spy(target):
        held.append(target)
        return real(target)

    monkeypatch.setattr(_write, "registry_write_lock", spy)
    write(path, "chat", CHAT)
    assert held == [path]
    assert (tmp_path / ".model_config.yaml.lock").exists()


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({k: v for k, v in CHAT.items() if k != "adapter"}, "no adapter: key"),
        ({**CHAT, "adapter": "nope"}, "unknown adapter 'nope'"),
        ({**CHAT, "max_tokens": 10}, "unknown key 'max_tokens'"),
        (
            {
                **CHAT,
                "capabilities": {
                    "media_input": {"application/pdf": {"inline": False, "url": True}}
                },
            },
            "model 'chat'",
        ),
        ({**CHAT, "reasoning_level": "high"}, "reasoning_level 'high' is not one of none"),
        ({**JEV, "capabilities": {"tools": True}}, "model 'chat'"),
    ],
)
def test_entries_that_dont_load_are_refused(tmp_path, entry, message):
    path = tmp_path / "model_config.yaml"
    with pytest.raises(ConfigError) as info:
        write(path, "chat", entry)
    assert message in info.value.message
    assert not path.exists()


@pytest.mark.parametrize(
    ("preference", "message"),
    [
        (Preference("max_tokens", None), "is not a setting of adapter openai-chat"),
        (Preference("instruction_role", "system"), "already set in the entry"),
        (Preference("capabilities", {}), "can't be an optional preference"),
        (Preference("temperature", 5), "does not load when uncommented"),
        (Preference("reasoning_level", "high"), "does not load when uncommented"),
        (Preference("prompt_cache_options.mode", "loud"), "does not load when uncommented"),
        (Preference("tools.verbose", None), "is not a setting of adapter openai-chat"),
    ],
)
def test_preferences_that_dont_load_are_refused(tmp_path, preference, message):
    path = tmp_path / "model_config.yaml"
    with pytest.raises(ConfigError) as info:
        write(path, "chat", CHAT, preferences=[preference])
    assert message in info.value.message
    assert not path.exists()


def test_a_preference_listed_twice_is_refused():
    with pytest.raises(ConfigError, match="listed twice"):
        asyncio.run(check_entry("chat", CHAT, [Preference("top_p", None)] * 2))


def test_an_unset_key_variable_is_checked_with_a_temporary_placeholder(monkeypatch):
    monkeypatch.delenv("NOOA_TEST_UNSET_KEY", raising=False)
    entry = {**CHAT, "api_key_env": "NOOA_TEST_UNSET_KEY"}
    before = dict(os.environ)
    asyncio.run(check_entry("chat", entry, CHAT_PREFERENCES))
    assert dict(os.environ) == before
    assert not _connections  # the check's HTTP clients are closed and dropped


def test_the_checks_leave_existing_connections_alone(monkeypatch):
    monkeypatch.setenv("NOOA_TEST_SET_KEY", "sk-test")
    entry = {**CHAT, "api_key_env": "NOOA_TEST_SET_KEY"}
    host = load_llm("chat", config={"chat": entry})
    kept = dict(_connections)
    asyncio.run(check_entry("chat", entry))
    assert _connections == kept
    assert host.model == "nemotron-super"


def test_a_default_key_variable_counts(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    entry = {k: v for k, v in CHAT.items() if k != "api_key_env"}  # schema default OPENAI_API_KEY
    asyncio.run(check_entry("chat", entry))
    assert "OPENAI_API_KEY" not in os.environ
