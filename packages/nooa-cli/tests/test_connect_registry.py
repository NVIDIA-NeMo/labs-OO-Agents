# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Connect reads the model config files the loader reads, by the loader's file name and chain."""

from __future__ import annotations

import pytest
from nooa_cli.commands import _connect_flow, _connect_registry

from nooa.llm.loader import MODEL_CONFIG_ENV, MODEL_CONFIG_FILE


@pytest.fixture(autouse=True)
def places(monkeypatch, tmp_path):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(tmp_path / "project"))
    monkeypatch.delenv(MODEL_CONFIG_ENV, raising=False)


def write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def test_the_files_are_the_loaders(tmp_path, monkeypatch):
    user, project = _connect_registry.save_targets()
    assert user == tmp_path / "user" / MODEL_CONFIG_FILE
    assert project == tmp_path / "project" / MODEL_CONFIG_FILE
    assert _connect_registry.project_config_path(tmp_path / "w") == (
        tmp_path / "w" / ".nooa" / MODEL_CONFIG_FILE
    )
    assert _connect_registry.config_chain() == []  # only files that exist
    write(user, "models: {}\n")
    write(project, "models: {}\n")
    extra = write(tmp_path / "extra.yaml", "models: {}\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(extra))
    assert _connect_registry.config_chain() == [p.resolve() for p in (user, project, extra)]


def test_a_user_file_named_again_in_the_variable_wins_as_for_the_loader(monkeypatch):
    from nooa.llm.loader import model_config_files

    user, project = _connect_registry.save_targets()
    write(user, "models:\n  a: {adapter: openai-chat, model: from-user}\n")
    write(project, "models:\n  a: {adapter: openai-chat, model: from-project}\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(user))
    assert model_config_files() == [project.resolve(), user.resolve()]
    assert _connect_registry.config_chain() == model_config_files()
    entry, source = _connect_registry.entries()["a"]
    assert (entry["model"], source.resolve()) == ("from-user", user.resolve())
    assert _connect_registry.shadowing_source("a", project) == str(source)
    assert _connect_registry.shadowing_source("a", user) is None


def test_a_new_project_file_is_shadowed_only_by_later_files(tmp_path, monkeypatch):
    user, project = _connect_registry.save_targets()
    write(user, "models:\n  q: {adapter: openai-chat, model: q}\n")
    assert _connect_registry.shadowing_source("q", project) is None  # project beats user
    user.unlink()
    extra = write(tmp_path / "extra.yaml", "models:\n  q: {adapter: openai-chat, model: q}\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(extra))
    assert _connect_registry.shadowing_source("q", user) == str(extra.resolve())


def test_a_file_in_the_override_variable_shadows_the_saved_alias(tmp_path, monkeypatch):
    project = _connect_registry.project_config_path()
    write(project, "models:\n  q: {adapter: openai-chat, model: q}\n")
    assert _connect_registry.shadowing_source("q", project) is None
    extra = write(tmp_path / "extra.yaml", "models:\n  q: {adapter: openai-chat, model: other}\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(extra))
    assert _connect_registry.shadowing_source("q", project) == str(extra)
    assert _connect_registry.entries()["q"][1] == extra


def test_a_later_removal_shadows_the_saved_alias(tmp_path, monkeypatch):
    from nooa.llm.loader import read_llm_config

    project = _connect_registry.project_config_path()
    write(project, "models:\n  q: {adapter: openai-chat, model: q}\n")
    extra = write(tmp_path / "extra.yaml", "models:\n  q: null\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(extra))
    assert "q" not in read_llm_config()  # the loader: the later file removes it
    assert "q" not in _connect_registry.entries()
    assert _connect_registry.shadowing("q", project) == (str(extra), True)
    assert _connect_registry.shadowing_source("q", project) == str(extra)
    # A file read after the removal defines it again: nothing shadows a save there.
    assert _connect_registry.shadowing("q", extra) is None


def test_connect_warns_that_a_save_under_a_removal_does_not_take_effect(tmp_path, monkeypatch):
    import socket

    from click.testing import CliRunner
    from nooa_cli.commands.connect import command

    monkeypatch.setenv("SERVER_KEY", "sk-removal-123456")
    monkeypatch.setattr(socket.socket, "connect", lambda *a, **k: pytest.fail("socket opened"))
    extra = write(tmp_path / "override.yaml", "models:\n  local: null\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(extra))
    result = CliRunner().invoke(
        command,
        [
            "qwen3",
            "--as",
            "local",
            "--endpoint",
            "https://vllm.example/v1",
            "--adapter",
            "openai-chat",
            "--api-key-env",
            "SERVER_KEY",
            "--probe",
            "none",
            "--no-metadata",
            "--context-window",
            "32768",
            "--yes",
        ],
    )
    assert result.exit_code == 0, result.output
    output = " ".join(result.output.split())
    assert "removes local and is read later" in output


def test_entries_are_read_as_the_loader_reads_them(tmp_path):
    path = write(
        tmp_path / "m.yaml",
        "models:\n  q:\n    reasoning_settings: {off: {}, on: {}}\n"
        "    capabilities: {reasoning_levels: [off, on]}\n",
    )
    entry = _connect_flow.read_models(path)["q"]
    assert entry["capabilities"]["reasoning_levels"] == ["off", "on"]
    assert set(entry["reasoning_settings"]) == {"off", "on"}
    assert _connect_flow.parse_sets(["reasoning_level=off"]) == {"reasoning_level": "off"}


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("[]\n", "must be a mapping"),
        ("models: []\n", "must be a mapping"),
        ("models: {q: [\n  api_key: sk-secret-value\n", "is not valid YAML (line"),
    ],
)
def test_a_file_the_loader_refuses_is_refused(tmp_path, text, message):
    path = write(tmp_path / "m.yaml", text)
    with pytest.raises(_connect_flow.FlowError) as caught:
        _connect_flow.read_models(path)
    assert message in str(caught.value)
    assert "sk-secret-value" not in str(caught.value)


def test_an_empty_file_has_no_models(tmp_path):
    assert _connect_flow.read_models(write(tmp_path / "m.yaml", "")) == {}
    assert _connect_flow.read_models(write(tmp_path / "n.yaml", "models:\n")) == {}


def test_a_wrong_setting_name_is_a_flow_error():
    where = _connect_flow.endpoint("m1", base_url="https://vllm.example/v1", api_key_env=None)
    with pytest.raises(
        _connect_flow.FlowError, match="adapter openai-chat has no setting temprature"
    ):
        _connect_flow.make_plan("openai-chat", where, {"temprature": 0.2})
