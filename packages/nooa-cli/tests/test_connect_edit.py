# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nooa connect --edit-model``: start from a saved entry, check again, replace only it."""

import socket

import pytest
import yaml
from click.testing import CliRunner
from nooa_cli.commands.connect import command

from tests.llm.connect.chat_server import chat_endpoint

KEY = "sk-edit-secret-123456"
SAVED = """\
# my models
models:
  other:
    adapter: openai-chat
    model: other
    api_key_env: null
  local:  # the local server
    adapter: openai-chat
    model: qwen3
    base_url: https://vllm.example/v1
    api_key_env: SERVER_KEY
    temperature: 0.2
    capabilities:
      context_window: 32768
  legacy:
    model_name: openai/old
    api_base: https://old.example/v1
"""


@pytest.fixture
def registry(monkeypatch, tmp_path):
    monkeypatch.setenv("SERVER_KEY", KEY)
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: pytest.fail("socket opened"))
    path = tmp_path / "project" / "model_config.yaml"
    path.parent.mkdir()
    path.write_text(SAVED)
    return path


def edit(args, answers):
    with chat_endpoint() as bodies:
        result = CliRunner().invoke(
            command,
            ["--no-metadata", *args],
            input="".join(answer + "\n" for answer in answers),
        )
    assert KEY not in result.output
    return result, bodies


@pytest.mark.parametrize("selector", [["--edit-model", "local"], ["--edit-model"]])
def test_edit_keeps_the_adapter_and_custom_settings_and_replaces_only_the_alias(registry, selector):
    answers = [] if selector[-1] == "local" else ["local"]
    # reply ceiling, write
    result, bodies = edit([*selector, "--probe", "none"], [*answers, "", ""])
    assert result.exit_code == 0, result.output
    assert "Editing: local" in result.output
    assert all(sent == [] for sent in bodies.values())  # the adapter is known: no find calls
    text = registry.read_text()
    assert text.startswith("# my models\n")
    data = yaml.safe_load(text)["models"]
    assert data["other"] == {"adapter": "openai-chat", "model": "other", "api_key_env": None}
    assert data["local"]["temperature"] == 0.2
    assert data["local"]["capabilities"] == {"context_window": 32768}
    assert data["legacy"]["model_name"] == "openai/old"


def test_edit_runs_the_checks_again(registry):
    # reply ceiling, budget, run checks, write
    result, bodies = edit(
        ["--edit-model", "local", "--levels", "low", "--test-media-inputs", "-"], ["", "", "", ""]
    )
    assert result.exit_code == 0, result.output
    assert bodies["openai-responses"] == [] and bodies["openai-chat"]
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    assert local["capabilities"]["tools"] is True
    assert local["capabilities"]["reasoning_levels"] == ["low"]


def test_edit_cancel_preserves_the_file(registry):
    result, _ = edit(["--edit-model", "local", "--probe", "none"], ["", "n"])
    assert result.exit_code == 1
    assert registry.read_text() == SAVED


def test_an_entry_in_the_old_format_must_be_set_up_again(registry):
    result, _ = edit(["--edit-model", "legacy"], [])
    assert result.exit_code == 1
    assert "old format" in result.output
    assert registry.read_text() == SAVED


def test_an_explicit_endpoint_or_key_variable_overrides_the_saved_one(registry, monkeypatch):
    monkeypatch.setenv("OTHER_KEY", KEY)
    result, _ = edit(
        [
            "--edit-model",
            "local",
            "--probe",
            "none",
            "--api-key-env",
            "OTHER_KEY",
            "--endpoint",
            "https://vllm2.example/v1",
        ],
        ["", ""],
    )
    assert result.exit_code == 0, result.output
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    assert local["api_key_env"] == "OTHER_KEY"
    assert local["base_url"] == "https://vllm2.example/v1"


def test_edit_keeps_a_hand_set_reply_limit_and_a_decision_timeout(registry):
    registry.write_text(
        SAVED
        + """\
  tuned:
    adapter: openai-chat
    model: qwen3
    base_url: https://vllm.example/v1
    api_key_env: SERVER_KEY
    capabilities:
      context_window: 32768
      max_output_tokens: 4096
  triage:
    adapter: systemone-decisions
    model: typesafe/jev-1.13
    endpoint: https://decide.example/v1/decisions
    api_key_env: SERVER_KEY
    timeout: 90.0
"""
    )
    # reply ceiling, write
    result, _ = edit(["--edit-model", "tuned", "--probe", "none"], ["", ""])
    assert result.exit_code == 0, result.output
    tuned = yaml.safe_load(registry.read_text())["models"]["tuned"]
    assert tuned["capabilities"] == {"context_window": 32768, "max_output_tokens": 4096}
    # image transport, image opt-in, write
    result, _ = edit(["--edit-model", "triage", "--probe", "none"], ["", "", ""])
    assert result.exit_code == 0, result.output
    triage = yaml.safe_load(registry.read_text())["models"]["triage"]
    assert triage["timeout"] == 90.0


def test_max_output_tokens_option_sets_the_reply_limit(registry):
    result, _ = edit(
        ["--edit-model", "local", "--probe", "none", "--max-output-tokens", "2048"], ["", ""]
    )
    assert result.exit_code == 0, result.output
    local = yaml.safe_load(registry.read_text())["models"]["local"]
    assert local["capabilities"]["max_output_tokens"] == 2048
