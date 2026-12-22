# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""nooa-atom's roles: router by default, --http, --single-process, and the hidden worker options."""

import sys
from pathlib import Path
from typing import Any

import pytest
from click.testing import CliRunner
from nooa_atom.acp import cli


@pytest.fixture
def served(monkeypatch):
    """What the command passes to run(), instead of serving."""
    monkeypatch.setenv("NOOA_MODEL", "m")
    captured: dict[str, Any] = {}
    monkeypatch.setattr(cli, "run", lambda **kwargs: captured.update(kwargs))
    monkeypatch.setattr(cli, "reserve_stdio_for_acp", lambda: (0, 1))
    monkeypatch.setattr("nooa.secrets.load_secrets_into_env", lambda *a, **k: None)
    return captured


@pytest.fixture
def roles(monkeypatch):
    """Which role run() chose, instead of serving."""
    calls: dict[str, Any] = {}

    def record(role: str):
        def fake(**kwargs: Any) -> None:
            calls[role] = kwargs

        return fake

    monkeypatch.setattr(cli, "reserve_stdio_for_acp", lambda: (0, 1))
    monkeypatch.setattr(cli, "_run_router", record("router"))
    monkeypatch.setattr(cli, "_run_worker", record("worker"))
    monkeypatch.setattr(cli, "_run_http", lambda options, **kwargs: calls.update(http=options))

    async def fake_serve(**kwargs: Any) -> None:
        calls["single"] = kwargs

    monkeypatch.setattr(cli, "_serve", fake_serve)
    return calls


def _factory(alias: str | None, workspace: Path) -> Any:
    return None


def test_help_describes_the_four_roles():
    result = CliRunner().invoke(cli.command, ["--help"])
    assert result.exit_code == 0
    assert "router (default)" in result.output
    assert "ws://HOST:PORT/acp" in result.output
    assert "--single-process" in result.output
    assert "worker" in result.output
    assert "--worker-fd" not in result.output.split("Options:")[1]  # hidden


def test_the_command_passes_the_role_options_to_run(served):
    assert CliRunner().invoke(cli.command, []).exit_code == 0
    assert (served["single_process"], served["worker_fd"], served["id_base"]) == (False, None, None)
    args = ["--worker-fd", "7", "--id-base", str(3 << 32)]
    assert CliRunner().invoke(cli.command, args).exit_code == 0
    assert (served["worker_fd"], served["id_base"]) == (7, 3 << 32)
    assert CliRunner().invoke(cli.command, ["--single-process"]).exit_code == 0
    assert served["single_process"] is True


def test_no_trust_prompt_turns_the_trust_question_off(served, monkeypatch):
    import os

    from nooa_atom.acp.server import TRUST_PROMPT_ENV, trust_prompt_enabled

    # Restored after the test, whatever the command set.
    monkeypatch.setenv(TRUST_PROMPT_ENV, "1")
    assert CliRunner().invoke(cli.command, []).exit_code == 0
    assert trust_prompt_enabled()
    assert CliRunner().invoke(cli.command, ["--no-trust-prompt"]).exit_code == 0
    assert os.environ[TRUST_PROMPT_ENV] == "0"
    assert not trust_prompt_enabled()


@pytest.mark.parametrize(
    "args",
    [
        ["--worker-fd", "7"],
        ["--id-base", "1"],
        ["--single-process", "--worker-fd", "7", "--id-base", "1"],
    ],
)
def test_inconsistent_role_options_are_usage_errors(served, args):
    result = CliRunner().invoke(cli.command, [*args])
    assert result.exit_code == 2


def test_http_needs_a_token_or_no_auth(served, monkeypatch):
    monkeypatch.delenv(cli.TOKEN_ENV, raising=False)
    result = CliRunner().invoke(cli.command, ["--http"])
    assert result.exit_code == 2
    assert cli.TOKEN_ENV in result.output
    assert not served


def test_http_takes_the_token_out_of_the_environment(served, monkeypatch):
    """Workers and the cells they run inherit the environment; the token stays in the server."""
    monkeypatch.setenv(cli.TOKEN_ENV, "s3cret")
    args = ["--http", "--port", "9001", "--allowed-origin", "https://a.example"]
    result = CliRunner().invoke(cli.command, args)
    assert result.exit_code == 0, result.output
    assert served["http"] == cli.HttpOptions(
        host="127.0.0.1", port=9001, token="s3cret", allowed_origins=("https://a.example",)
    )
    import os

    assert cli.TOKEN_ENV not in os.environ


def test_no_auth_is_only_for_loopback(served, monkeypatch):
    monkeypatch.delenv(cli.TOKEN_ENV, raising=False)
    result = CliRunner().invoke(cli.command, ["--http", "--no-auth"])
    assert result.exit_code == 0, result.output
    assert served["http"].token is None
    served.clear()
    args = ["--http", "--no-auth", "--host", "0.0.0.0"]
    result = CliRunner().invoke(cli.command, args)
    assert result.exit_code == 2
    assert "loopback" in result.output
    assert not served


@pytest.mark.parametrize("extra", [["--single-process"], ["--tee", "frames.jsonl"]])
def test_http_rejects_the_stdio_only_options(served, monkeypatch, extra):
    monkeypatch.setenv(cli.TOKEN_ENV, "t")
    result = CliRunner().invoke(cli.command, ["--http", *extra])
    assert result.exit_code == 2


def test_a_worker_of_an_http_server_needs_no_token(served, monkeypatch):
    """Workers re-run the server's command line, --http included."""
    monkeypatch.delenv(cli.TOKEN_ENV, raising=False)
    args = ["--http", "--worker-fd", "7", "--id-base", "1"]
    result = CliRunner().invoke(cli.command, args)
    assert result.exit_code == 0, result.output
    assert served["worker_fd"] == 7


def test_run_serves_http_when_asked(roles):
    options = cli.HttpOptions(host="127.0.0.1", port=1, token="t")
    cli.run(llm_factory=_factory, single_process=False, http=options)
    assert roles == {"http": options}


def test_a_factory_in_the_context_object_replaces_the_default(served):
    result = CliRunner().invoke(cli.command, [], obj={"llm_factory": _factory})
    assert result.exit_code == 0, result.output
    assert served["llm_factory"] is _factory


def test_run_is_the_router_by_default_with_workers_from_the_same_command(roles, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["fake_agent.py", "--blocking"])
    cli.run(llm_factory=_factory, model="fake")
    assert list(roles) == ["router"]


def test_run_reads_the_worker_options_from_argv(roles, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["fake_agent.py", "--worker-fd", "9", "--id-base", "8"])
    cli.run(llm_factory=_factory, model="fake")
    assert roles["worker"]["fd"] == 9 and roles["worker"]["id_base"] == 8
    assert roles["worker"]["llm_factory"] is _factory


def test_run_reads_single_process_from_argv(roles, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["fake_agent.py", "--single-process"])
    cli.run(llm_factory=_factory, model="fake")
    assert list(roles) == ["single"]


def test_explicit_role_arguments_win_over_argv(roles, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["fake_agent.py", "--single-process"])
    cli.run(llm_factory=_factory, single_process=False)
    assert list(roles) == ["router"]


def test_workers_run_under_sys_executable_with_the_rest_of_the_command_line(monkeypatch):
    """A macOS framework Python reports the base Python.app as ``orig_argv[0]``.

    That interpreter does not see the virtual environment, so workers must be
    started with ``sys.executable`` and the rest of ``sys.orig_argv`` as is.
    """
    base = "/opt/homebrew/Frameworks/Python.framework/Versions/3.12/Resources/Python.app/Contents/MacOS/Python"
    venv = "/Users/me/.cache/uv/archive-v0/abc/bin/python3"
    monkeypatch.setattr(
        sys, "orig_argv", [base, "-X", "utf8", "/env/bin/nooa", "atom", "--model", "m"]
    )
    monkeypatch.setattr(sys, "executable", venv)
    assert cli.worker_command() == [venv, "-X", "utf8", "/env/bin/nooa", "atom", "--model", "m"]


def test_the_router_and_http_server_spawn_workers_from_worker_command(monkeypatch):
    """No role starts a worker from the raw ``sys.orig_argv``."""
    from nooa_atom.acp import router, websocket

    monkeypatch.setattr(sys, "orig_argv", ["/base/Python", "/env/bin/nooa", "atom"])
    monkeypatch.setattr(sys, "executable", "/env/bin/python")
    monkeypatch.setattr(cli, "_configure_logging", lambda name: None)
    commands: list[list[str]] = []
    monkeypatch.setattr(router, "process_spawn", lambda command: commands.append(command))

    class FakeRouter:
        def __init__(self, **kwargs: Any) -> None:
            pass

        async def serve_stdio(self, **kwargs: Any) -> None:
            pass

    async def fake_serve_websocket(**kwargs: Any) -> None:
        pass

    monkeypatch.setattr(router, "Router", FakeRouter)
    monkeypatch.setattr(websocket, "serve_websocket", fake_serve_websocket)
    cli._run_router(sessions_dir=None, tee=None, acp_stdin=0, acp_stdout=1)
    cli._run_http(cli.HttpOptions(host="127.0.0.1", port=0, token="t"), sessions_dir=None)
    assert commands == [["/env/bin/python", "/env/bin/nooa", "atom"]] * 2


def test_the_cli_module_imports_nothing_heavy_at_load_time():
    """Importing the command must not import nooa: every nooa command would pay for it.

    Only module-level imports count; imports under ``if TYPE_CHECKING:``
    and inside functions run later or never.
    """
    import ast

    tree = ast.parse(Path(cli.__file__).read_text(encoding="utf-8"))
    loaded: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            loaded.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            loaded.append(node.module)
    heavy = [name for name in loaded if name.split(".")[0] in ("nooa", "nooa_atom", "acp")]
    assert heavy == []


def test_llm_config_summary_names_the_files_and_the_env_var(tmp_path, monkeypatch):
    """The server logs where a workspace's model configuration comes from."""
    from nooa_atom.acp.cli import llm_config_summary

    workspace = tmp_path / "workspace"
    (workspace / ".nooa").mkdir(parents=True)
    own = workspace / ".nooa" / "llm_config.yaml"
    own.write_text("models: {}\n")
    config = tmp_path / "llm_config.yaml"
    config.write_text("models: {}\n")
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", str(config))
    summary = llm_config_summary(workspace)
    assert f"{own.resolve()}, {config.resolve()}" in summary
    assert f"NEMO_OO_LLM_CONFIG={config}" in summary

    monkeypatch.delenv("NEMO_OO_LLM_CONFIG")
    assert "NEMO_OO_LLM_CONFIG not set" in llm_config_summary(workspace)
