# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Connect command stays lazy, and its options fit together before anything runs."""

import json
import subprocess
import sys

import click
import pytest
from click.testing import CliRunner
from nooa_cli.commands.connect import command

REMOVED = (
    "--api-style",
    "--listing-style",
    "--systemone-endpoint",
    "--share-interface-key",
    "--reasoning-template",
    "--levels-file",
    "--structured-output-mode",
    "--decision-image-transport",
    "--typesafe-danger-zone-images",
    "--media-inputs ",
    "--no-probe",
    "--no-cache",
    "--output-tokens",
    "--reasoning-output-tokens",
    "--reply-tokens",
    "--discovery-file",
    "--catalogue-file",
)


def test_connect_entrypoint_does_not_import_framework():
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; import nooa_cli.commands.connect; assert 'nooa' not in sys.modules",
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_help_lists_the_plugin_options_and_not_the_removed_ones():
    result = CliRunner().invoke(command, ["--help"], env={"COLUMNS": "200", "NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    for option in (
        "--adapter",
        "--kind",
        "--set",
        "--save-checks",
        "--stage",
        "--edit-model",
        "--allow-unverified",
        "--discovery-api-key-env",
    ):
        assert option in result.output
    for option in REMOVED:
        assert option not in result.output, option
    assert "model_config.yaml" in result.output


def test_connect_help_keeps_option_columns():
    result = CliRunner().invoke(command, ["--help"], env={"COLUMNS": "80", "NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    options = [line for line in lines[lines.index("  Options:") + 1 :] if line]
    assert all(line.startswith("    ") for line in options)
    adapter = next(i for i, line in enumerate(options) if line.startswith("    --adapter "))
    _, _, description = options[adapter].split(maxsplit=2)
    column = options[adapter].index(description)
    continuation = options[adapter + 1]
    assert continuation.strip()
    assert len(continuation) - len(continuation.lstrip()) == column


@pytest.mark.parametrize("columns", [24, 40, 80])
def test_connect_help_fits_terminal_width(columns):
    result = CliRunner().invoke(command, ["--help"], env={"COLUMNS": str(columns), "NO_COLOR": "1"})
    assert result.exit_code == 0, result.output
    assert max(map(len, result.output.splitlines())) <= columns


@pytest.mark.parametrize("no_color", [None, "1"])
def test_connect_help_heading_color_respects_no_color(no_color):
    result = CliRunner().invoke(command, ["--help"], color=True, env={"NO_COLOR": no_color})
    assert result.exit_code == 0, result.output
    if no_color:
        assert "\x1b" not in result.output
    else:
        assert click.style("Options:", bold=True, fg="bright_cyan") in result.output


@pytest.mark.parametrize(
    "args, message",
    [
        (["--set", "novalue"], "KEY=VALUE"),
        (["--adapter", "no-such-adapter"], "unknown adapter"),
        (["--adapter", "openai-chat", "--kind", "decision"], "not decision"),
        (["--provider", "nowhere"], "unknown provider"),
        (["--test-media-inputs", "smell"], "unknown media kind"),
        (["--test-media-inputs", "image", "--probe", "none"], "--probe all"),
        (["--levels", "low,low"], "each level once"),
        (["--stage", "plan", "--save-checks", "x.json"], "--save-checks"),
        (["--input", __file__], "--stage save"),
        (["--stage", "plan", "--edit-model", "x"], "--edit-model"),
        (["--no-metadata", "--stage", "discover"], "metadata stages"),
        (["--no-metadata", "--models-url", "https://x/models"], "--no-metadata"),
        (["--output", "a.yaml", "--working-dir", "."], "mutually exclusive"),
        (["--working-dir", ".", "--stage", "plan"], "--working-dir only applies"),
        (["--allow-unverified"], "--allow-unverified requires --stage save"),
        (["--allow-unverified", "--stage", "check"], "--allow-unverified requires --stage save"),
        (["--discovery-api-key-env", "NOT A NAME"], "must be a variable name"),
    ],
)
def test_option_errors_are_usage_errors(args, message):
    result = CliRunner().invoke(command, args)
    assert result.exit_code == 2, result.output
    assert message in result.output


def test_unknown_stage_keeps_the_usage_exit_code():
    assert CliRunner().invoke(command, ["--stage", "routing"]).exit_code == 2


def test_working_dir_expands_tilde_and_rejects_a_file(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    (tmp_path / "file").write_text("")
    result = CliRunner().invoke(command, ["--working-dir", "~/missing"])
    assert result.exit_code == 2 and "does not exist" in result.output
    result = CliRunner().invoke(command, ["--working-dir", "~/file"])
    assert result.exit_code == 2 and "is not a directory" in result.output


def test_set_values_are_read_as_yaml():
    result = CliRunner().invoke(
        command,
        [
            "m",
            "--endpoint",
            "https://x.example/v1",
            "--api-key-env",
            "",
            "--adapter",
            "openai-chat",
            "--no-metadata",
            "--stage",
            "plan",
            "--set",
            "max_output_tokens=8192",
            "--set",
            "extra_body={chat_template_kwargs: {enable_thinking: true}}",
        ],
    )
    settings = json.loads(result.stdout)["data"]["settings"]
    assert settings["max_output_tokens"] == 8192
    assert settings["extra_body"] == {"chat_template_kwargs": {"enable_thinking": True}}
    assert settings["api_key_env"] is None


def test_a_set_key_the_adapter_does_not_have_is_an_error():
    result = CliRunner().invoke(
        command,
        [
            "m",
            "--endpoint",
            "https://x.example/v1",
            "--adapter",
            "openai-chat",
            "--no-metadata",
            "--stage",
            "plan",
            "--set",
            "max_tokens=1",
        ],
    )
    report = json.loads(result.stdout)
    assert result.exit_code == 1
    assert "no setting max_tokens" in report["error"]["message"]


def test_connect_does_not_print_the_otel_tracing_line(tmp_path):
    result = CliRunner().invoke(
        command,
        [
            "m",
            "--endpoint",
            "https://x.example/v1",
            "--adapter",
            "openai-chat",
            "--no-metadata",
            "--stage",
            "plan",
        ],
    )
    assert "OTel" not in result.output
