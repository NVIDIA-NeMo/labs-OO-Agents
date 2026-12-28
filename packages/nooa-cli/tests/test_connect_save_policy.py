# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Saving in the guided setup: consent, replacing an alias, concurrent changes, typed keys."""

import socket

import pytest
import yaml
from click.testing import CliRunner
from nooa_cli.commands import _connect_flow as flow
from nooa_cli.commands import _connect_prompts as prompts
from nooa_cli.commands.connect import command

from nooa.llm.connect import WriteError

KEY = "sk-typed-secret-123456"
ARGS = [
    "qwen3",
    "--endpoint",
    "https://vllm.example/v1",
    "--no-metadata",
    "--context-window",
    "32768",
    "--adapter",
    "openai-chat",
    "--probe",
    "none",
]


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.delenv("SERVER_KEY", raising=False)
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: pytest.fail("socket opened"))


def run(args, answers):
    result = CliRunner().invoke(command, args, input="".join(a + "\n" for a in answers))
    assert KEY not in result.output
    return result


def test_declining_the_write_leaves_no_file(tmp_path):
    target = tmp_path / "model_config.yaml"
    result = run([*ARGS, "--api-key-env", "", "--as", "q", "--output", str(target)], ["", "n"])
    assert result.exit_code == 1
    assert not target.exists()


def test_replacing_an_alias_needs_consent_or_another_name(tmp_path):
    target = tmp_path / "model_config.yaml"
    target.write_text("models:\n  q:\n    adapter: openai-chat\n    model: kept\n")
    # reply ceiling, alias, decline replacing, new alias, write
    result = run([*ARGS, "--api-key-env", "", "--output", str(target)], ["", "q", "n", "q2", ""])
    assert result.exit_code == 0, result.output
    models = yaml.safe_load(target.read_text())["models"]
    assert models["q"]["model"] == "kept" and models["q2"]["model"] == "qwen3"
    result = run([*ARGS, "--api-key-env", "", "--output", str(target)], ["", "q", "y", ""])
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(target.read_text())["models"]["q"]["model"] == "qwen3"


@pytest.mark.parametrize("change", ["add", "edit"])
def test_a_change_made_while_the_user_decides_is_not_overwritten(tmp_path, monkeypatch, change):
    target = tmp_path / "model_config.yaml"
    if change == "edit":
        target.write_text("models:\n  q:\n    adapter: openai-chat\n    model: before\n")
    concurrent = "models:\n  q:\n    adapter: openai-chat\n    model: concurrent\n"
    real_confirm = prompts.confirm

    def confirm(text, *, default):
        if text.startswith("Write model entry"):
            target.write_text(concurrent)  # another process saves the alias meanwhile
        return real_confirm(text, default=default)

    monkeypatch.setattr(prompts, "confirm", confirm)
    answers = ["", "y", ""] if change == "edit" else ["", ""]  # reply ceiling, (replace), write
    result = run([*ARGS, "--api-key-env", "", "--as", "q", "--output", str(target)], answers)
    assert result.exit_code == 1, result.output
    assert "Nothing was saved." in result.output
    assert target.read_text() == concurrent


@pytest.mark.parametrize("save_key", [True, False])
def test_a_typed_key_is_saved_only_with_separate_consent(tmp_path, save_key):
    target = tmp_path / "model_config.yaml"
    secrets = tmp_path / "user" / "secrets.yaml"
    # key, reply ceiling, write, save the key?
    result = run(
        [
            *ARGS,
            "--api-key-env",
            "SERVER_KEY",
            "--prompt-key",
            "--as",
            "q",
            "--output",
            str(target),
        ],
        [KEY, "", "", "y" if save_key else "n"],
    )
    assert result.exit_code == 0, result.output
    assert yaml.safe_load(target.read_text())["models"]["q"]["api_key_env"] == "SERVER_KEY"
    assert KEY not in target.read_text()
    if save_key:
        assert yaml.safe_load(secrets.read_text())["env"]["SERVER_KEY"] == KEY
        assert "Saved the key as SERVER_KEY" in result.output
    else:
        assert not secrets.exists()
        assert "The key was not saved. Set SERVER_KEY" in result.output


def test_a_failed_model_write_takes_the_new_key_back(tmp_path, monkeypatch):
    target = tmp_path / "model_config.yaml"
    secrets = tmp_path / "user" / "secrets.yaml"

    def fails(*args, **kwargs):
        raise WriteError("the file changed")

    monkeypatch.setattr(flow, "save", fails)
    result = run(
        [
            *ARGS,
            "--api-key-env",
            "SERVER_KEY",
            "--prompt-key",
            "--as",
            "q",
            "--output",
            str(target),
        ],
        [KEY, "", "", "y"],
    )
    assert result.exit_code == 1, result.output
    assert not target.exists()
    assert "The entry was not saved" in result.output
    assert not secrets.exists() or KEY not in secrets.read_text()


def test_an_unset_variable_asks_for_the_key_for_the_checks_only(tmp_path):
    target = tmp_path / "model_config.yaml"
    result = run(
        [*ARGS, "--api-key-env", "SERVER_KEY", "--as", "q", "--output", str(target), "--yes"], []
    )
    assert result.exit_code == 1
    assert "SERVER_KEY is not set" in result.output
    assert not target.exists()


def test_an_alias_shadowed_by_the_project_file_is_named(tmp_path):
    project = tmp_path / "project" / "model_config.yaml"
    project.parent.mkdir()
    project.write_text("models:\n  q:\n    adapter: openai-chat\n    model: project\n")
    result = run([*ARGS, "--api-key-env", "", "--as", "q"], ["", "2", ""])
    assert result.exit_code == 0, result.output
    assert "also defines q and is read later" in " ".join(result.output.split())
