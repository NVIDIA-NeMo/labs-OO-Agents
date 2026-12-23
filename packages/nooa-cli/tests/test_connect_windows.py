# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nooa connect on native Windows: saving works; POSIX-only failures stay readable."""

import json

import filelock
import yaml
from click.testing import CliRunner
from nooa_cli.commands import _connect_flow as flow
from nooa_cli.commands.connect import command

import nooa._platform as platform
from nooa._platform import PosixOnlyFeatureError

ARGS = [
    "fake-model",
    "--endpoint",
    "http://127.0.0.1:9/v1",
    "--adapter",
    "openai-chat",
    "--api-key-env",
    "",
    "--as",
    "fake",
    "--no-metadata",
    "--probe",
    "none",
    "--yes",
]


def test_connect_saves_on_native_windows(monkeypatch, tmp_path):
    # Native Windows takes the filelock branch of the write lock (no fcntl there).
    monkeypatch.setattr(platform, "is_native_windows", lambda: True)

    # The Windows branch locks with filelock (whose Unix backend also uses
    # flock, so spy on FileLock rather than blocking fcntl).
    used = []
    real_file_lock = filelock.FileLock

    def spy(*args, **kwargs):
        used.append(args)
        return real_file_lock(*args, **kwargs)

    monkeypatch.setattr(filelock, "FileLock", spy)
    output = tmp_path / "model_config.yaml"
    result = CliRunner().invoke(command, [*ARGS, "--output", str(output)])

    assert result.exit_code == 0, result.output
    assert "fake" in yaml.safe_load(output.read_text())["models"]
    assert used, "native Windows must take the filelock branch of the write lock"


def save_fails(*args, **kwargs):
    raise PosixOnlyFeatureError("A POSIX-only step")


def test_wizard_reports_posix_only_save_cleanly(monkeypatch, tmp_path):
    monkeypatch.setattr(flow, "save", save_fails)
    result = CliRunner().invoke(command, [*ARGS, "--output", str(tmp_path / "model_config.yaml")])

    assert result.exit_code == 1
    assert "WSL 2" in result.output and "Traceback" not in result.output


def test_stage_json_keeps_the_wsl_hint(monkeypatch, tmp_path):
    plan = tmp_path / "plan.json"
    plan.write_text(CliRunner().invoke(command, [*ARGS[:-1], "--stage", "plan"]).stdout)
    monkeypatch.setattr(flow, "save", save_fails)
    result = CliRunner().invoke(
        command, ["--stage", "save", "--input", str(plan), "--output", str(tmp_path / "m.yaml")]
    )
    report = json.loads(result.stdout)
    assert result.exit_code == 1
    assert "WSL 2" in report["error"]["message"]
