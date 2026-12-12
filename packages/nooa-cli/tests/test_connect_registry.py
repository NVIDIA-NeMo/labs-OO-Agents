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
    user, project = _connect_registry.config_chain()
    assert user == tmp_path / "user" / MODEL_CONFIG_FILE
    assert project == tmp_path / "project" / MODEL_CONFIG_FILE
    assert _connect_registry.project_config_path(tmp_path / "w") == (
        tmp_path / "w" / ".nooa" / MODEL_CONFIG_FILE
    )
    extra = write(tmp_path / "extra.yaml", "models: {}\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(extra))
    assert _connect_registry.config_chain() == [user, project, extra]


def test_a_file_in_the_override_variable_shadows_the_saved_alias(tmp_path, monkeypatch):
    project = _connect_registry.project_config_path()
    write(project, "models:\n  q: {adapter: openai-chat, model: q}\n")
    assert _connect_registry.shadowing_source("q", project) is None
    extra = write(tmp_path / "extra.yaml", "models:\n  q: {adapter: openai-chat, model: other}\n")
    monkeypatch.setenv(MODEL_CONFIG_ENV, str(extra))
    assert _connect_registry.shadowing_source("q", project) == str(extra)
    assert _connect_registry.entries()["q"][1] == extra


def test_entries_are_read_as_the_loader_reads_them(tmp_path):
    path = write(
        tmp_path / "m.yaml",
        "models:\n  q:\n    reasoning_settings: {off: {}, on: {}}\n"
        "    capabilities: {reasoning_levels: [off, on]}\n",
    )
    entry = _connect_flow.read_models(path)["q"]
    assert entry["capabilities"]["reasoning_levels"] == ["off", "on"]
    assert set(entry["reasoning_settings"]) == {"off", "on"}
    assert _connect_flow.parse_sets(["reasoning_effort=off"]) == {"reasoning_effort": "off"}
