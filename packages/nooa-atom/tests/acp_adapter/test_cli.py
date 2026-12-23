# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The nooa-atom command line: model, agent, sessions directory, tee."""

import pathlib
import re
import shutil
import subprocess

import click.testing
import pytest
from nooa_atom.acp.cli import command


@pytest.fixture
def served(monkeypatch):
    """Capture what the command would serve with, instead of serving."""
    monkeypatch.setenv("NOOA_MODEL", "m")
    captured: dict = {}
    monkeypatch.setattr("nooa_atom.acp.cli.run", lambda **kwargs: captured.update(kwargs))
    # The real one repoints this process's stdin and stdout.
    monkeypatch.setattr("nooa_atom.acp.cli.reserve_stdio_for_acp", lambda: (0, 1))
    monkeypatch.setattr("nooa.secrets.load_secrets_into_env", lambda *a, **k: None)
    return captured


@pytest.fixture
def requested(monkeypatch):
    calls: list = []

    def fake_load(name, workspace, **settings):
        calls.append((name, settings))
        return name

    monkeypatch.setattr("nooa_atom.agent.factory.load_workspace_llm", fake_load)
    return calls


def _invoke(args, **kwargs):
    return click.testing.CliRunner().invoke(command, args, **kwargs)


def _models(path, **aliases):
    (path / ".nooa").mkdir(exist_ok=True)
    lines = ["models:"]
    for alias, model in aliases.items():
        lines += [f"  {alias}:", "    adapter: openai-chat", f"    model: {model}"]
    (path / ".nooa" / "model_config.yaml").write_text("\n".join(lines) + "\n")


NO_SETTINGS = {"reasoning_level": None, "max_output_tokens": None}


def test_without_a_model_the_first_configured_one_is_used(monkeypatch, served, requested, tmp_path):
    monkeypatch.delenv("NOOA_MODEL", raising=False)
    assert _invoke([]).exit_code == 0
    assert served["model"] is None
    _models(tmp_path, first="openai/a", second="openai/b")
    served["llm_factory"](None, tmp_path)
    assert requested[-1][0] == "first"


def test_the_model_comes_from_the_environment(monkeypatch, served, requested, tmp_path):
    monkeypatch.setenv("NOOA_MODEL", "env-model")
    assert _invoke([]).exit_code == 0
    assert served["model"] == "env-model"
    # The factory loads the alias a session asks for, else the default.
    served["llm_factory"](None, tmp_path)
    served["llm_factory"]("other", tmp_path, reasoning_level="high")
    assert requested == [
        ("env-model", NO_SETTINGS),
        ("other", {**NO_SETTINGS, "reasoning_level": "high"}),
    ]


def test_the_old_client_type_option_is_gone(served):
    assert _invoke(["--client-type", "responses"]).exit_code != 0


def test_the_factory_reads_the_session_workspace_configuration(served, tmp_path, monkeypatch):
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    _models(tmp_path, mine="mine-model")
    assert _invoke([]).exit_code == 0
    assert served["llm_factory"]("mine", tmp_path).model == "mine-model"


def test_a_relative_agent_file_is_resolved_where_the_command_runs(served, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert _invoke(["--agent", "agents/my_agent.py:MyAgent"]).exit_code == 0
    assert served["agent_spec"] == f"{tmp_path / 'agents/my_agent.py'}:MyAgent"
    assert _invoke(["--agent", "pkg.module:Agent"]).exit_code == 0
    assert served["agent_spec"] == "pkg.module:Agent"


def test_without_agent_the_workspace_setting_decides(served):
    assert _invoke([]).exit_code == 0
    assert served["agent_spec"] is None  # the workspace setting, else the Atom agent


def test_sessions_dir_and_tee_are_passed_on(served, tmp_path):
    result = _invoke(["--sessions-dir", str(tmp_path / "s"), "--tee", str(tmp_path / "t.jsonl")])
    assert result.exit_code == 0, result.output
    assert served["sessions_dir"] == tmp_path / "s"
    assert served["tee"] == tmp_path / "t.jsonl"


def test_end_turn_on_waiting_is_on_unless_the_flag_or_environment_keeps_the_prompt_open(
    served, monkeypatch
):
    monkeypatch.delenv("NOOA_ATOM_KEEP_PROMPT_OPEN_ON_WAITING", raising=False)
    assert _invoke([]).exit_code == 0
    assert served["end_turn_on_waiting"] is True
    assert _invoke(["--keep-prompt-open-on-waiting"]).exit_code == 0
    assert served["end_turn_on_waiting"] is False
    monkeypatch.setenv("NOOA_ATOM_KEEP_PROMPT_OPEN_ON_WAITING", "1")
    assert _invoke([]).exit_code == 0
    assert served["end_turn_on_waiting"] is False
    monkeypatch.setenv("NOOA_ATOM_KEEP_PROMPT_OPEN_ON_WAITING", "0")
    assert _invoke([]).exit_code == 0
    assert served["end_turn_on_waiting"] is True
    result = _invoke(["--end-turn-on-waiting"])
    assert result.exit_code != 0  # the old flag is gone


def test_the_command_is_the_nooa_atom_plugin():
    from nooa_cli.commands import discover_commands

    assert dict(discover_commands())["atom"] is command


def test_nooa_atom_runs():
    path = shutil.which("nooa")
    assert path is not None, "nooa is not installed; nooa-atom depends on nooa-cli"
    result = subprocess.run([path, "atom", "--help"], capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    assert "Serve NOOA Atom over ACP" in result.stdout


def test_the_router_guide_lists_only_real_shared_options():
    guide = pathlib.Path(__file__).parents[2] / "docs" / "acp-router.md"
    text = " ".join(guide.read_text().split())
    shared = text.split("The shared options are", 1)[1].split("The router starts", 1)[0]
    documented = set(re.findall(r"`(--[a-z-]+)`", shared))
    accepted = {opt for param in command.params for opt in param.opts}
    assert documented and documented <= accepted
