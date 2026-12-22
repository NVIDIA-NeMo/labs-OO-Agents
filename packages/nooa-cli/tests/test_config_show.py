# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nooa config show`` counts the configured aliases and the API key variables they name."""

from click.testing import CliRunner
from nooa_cli.commands.config import command


def test_show_counts_the_configured_aliases_and_their_key_variables(tmp_path, monkeypatch):
    config = tmp_path / "model_config.yaml"
    config.write_text(
        "models:\n"
        "  one:\n    adapter: openai-chat\n    model: m1\n    api_key_env: CONFIG_SHOW_KEY\n"
        "  two:\n    adapter: anthropic-messages\n    model: m2\n"
    )
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(config))
    monkeypatch.delenv("CONFIG_SHOW_KEY", raising=False)
    # Only this file: not the user's or the project's.
    monkeypatch.setattr("nooa.llm.loader.model_config_files", lambda **kwargs: [config])
    result = CliRunner().invoke(command, ["show"])
    assert result.exit_code == 0, result.output
    assert "Total: 2 model aliases configured" in result.output
    assert "CONFIG_SHOW_KEY" in result.output and "NOT SET" in result.output


def test_each_layer_counts_its_aliases_as_the_loader_reads_them(tmp_path, monkeypatch):
    config = tmp_path / "model_config.yaml"
    # `no` and `off` are two alias names in YAML 1.2 (YAML 1.1 reads both as
    # the same boolean key); `gone: null` removes an alias.
    config.write_text(
        "models:\n"
        "  no:\n    adapter: openai-chat\n    model: m1\n"
        "  off:\n    adapter: openai-chat\n    model: m2\n"
        "  gone: null\n"
    )
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(config))
    monkeypatch.setattr("nooa.llm.loader.model_config_files", lambda **kwargs: [config])
    result = CliRunner().invoke(command, ["show"])
    assert result.exit_code == 0, result.output
    assert f"{config.resolve()}  (2 aliases)" in result.output
