# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The machinery of ``python -m nooa_bench.harness_check``, without a real model.

The command checks a harness with a real model, which no test here has. These tests cover
what the command itself does: its tool server, its grading, its options and exit codes.
"""

from __future__ import annotations

import io
import json
import os
import re
import subprocess
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from nooa_bench import harness_check
from nooa_bench.gym import _RecordingClient, resource_tools
from nooa_bench.harness_check import (
    FAIL,
    PASS,
    REFUSED,
    SKIP,
    Options,
    Outcome,
    Run,
    ToolServer,
    credential_like,
    credential_names,
    empty_home,
    exit_code,
    grade,
    grade_close,
    grade_file,
    main,
    parse_setting,
    plain_http_host,
    processes_in,
    read_answer,
    redact_results,
    refusal,
    run_cases,
    scrub,
    write_png,
    write_skill,
)


def _episode(stop_reason="completed", error=None, model_calls=2, setup=()):
    return SimpleNamespace(
        stop_reason=stop_reason,
        error=error,
        model_calls=[object()] * model_calls,
        runtime={"setup": json.dumps(list(setup))} if setup else {},
    )


# A made-up value: no test may print a real key, also not in a failure message.
FAKE_KEY = "fake-key-0123456789"


@pytest.fixture
def clean_environment(monkeypatch):
    """The start-up check sees no credential-like name, whatever the developer's shell holds."""
    for name in credential_names(os.environ):
        monkeypatch.delenv(name)


class _Terminal(io.StringIO):
    def isatty(self) -> bool:
        return True


def _answer(workspace: Path, text: str) -> Path:
    workspace.mkdir(parents=True, exist_ok=True)
    (workspace / "answer.txt").write_text(text, encoding="utf-8")
    return workspace


# --- the tool server ------------------------------------------------------------------------------


async def test_the_tool_server_answers_the_workers_tool_grant_and_records_each_call():
    with ToolServer({"get_code": "code-1234abcd"}) as server:
        grant = server.payload()
        failures: list[str] = []
        (tool,) = resource_tools(
            grant["tools"], base_url=grant["tool_access"]["base_url"], failures=failures
        )
        assert tool.name == "get_code"
        assert await tool.callable() == "code-1234abcd"
        assert server.calls == [("get_code", {})] and failures == []
        # A name the server does not know is an error the caller can read, and is not recorded.
        reply = httpx.post(f"{server.base_url}/other", json={})
        assert reply.status_code == 404 and "no tool named 'other'" in reply.json()["error"]
        assert len(server.calls) == 1
    with pytest.raises(httpx.TransportError):  # stopped with the case
        httpx.post(f"{server.base_url}/get_code", json={}, timeout=2)


# --- what a case brings ---------------------------------------------------------------------------


def test_the_image_is_a_png_of_one_colour_and_the_skill_holds_the_value(tmp_path):
    from nooa.media import Image
    from nooa.task_skills import stage_task_skills

    path = write_png(tmp_path / "image.png", (0, 255, 0), size=4)
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    pixels = zlib.decompress(data[data.index(b"IDAT") + 4 : data.index(b"IEND") - 8])
    assert pixels == (b"\x00" + b"\x00\xff\x00" * 4) * 4
    assert Image.from_file(str(path)) is not None
    skills = write_skill(tmp_path / "skills", "code-1234abcd")
    (declaration,) = stage_task_skills(skills).declarations
    assert declaration.name == "procedure" and "code-1234abcd" in declaration.body


# --- grading --------------------------------------------------------------------------------------


def test_the_answer_file_is_graded_from_the_workspace(tmp_path):
    assert grade_file(tmp_path, "word-1") == (False, "answer.txt is not in the workspace")
    assert grade_file(_answer(tmp_path, " Word-1\n"), "word-1") == (
        True,
        "answer.txt holds 'word-1'",
    )
    ok, seen = grade_file(_answer(tmp_path, "something else"), "word-1")
    assert not ok and seen == "answer.txt holds 'something else', not 'word-1'"
    # The whole text is compared: the value among other text is not the answer.
    assert grade_file(_answer(tmp_path, "red"), "red")[0]
    for wrong in ("red or blue", "infrared", "not-word-1-extra", "the word is word-1", "word-1."):
        for expected in ("red", "word-1"):
            assert not grade_file(_answer(tmp_path, wrong), expected)[0], (wrong, expected)
    # A long wrong answer is cut with NOOA's own cut line, which says where the file is.
    ok, seen = grade_file(_answer(tmp_path, "x" * 5000), "word-1")
    assert not ok and "omitted" in seen and "case's workspace" in seen and len(seen) < 1000


def test_an_answer_that_is_not_a_plain_small_file_fails_and_is_not_read(tmp_path):
    """The agent wrote the workspace: what it left as answer.txt decides nothing the host reads."""
    outside = tmp_path / "outside.txt"
    outside.write_text("word-1 and a secret of the host", encoding="utf-8")
    cases: dict[str, str] = {}
    # A link to a file outside the case's folder, which holds the expected value.
    linked = tmp_path / "linked"
    linked.mkdir()
    (linked / "answer.txt").symlink_to(outside)
    cases["linked"] = "is a symbolic link"
    # A FIFO nobody writes to: reading it by path would wait for ever.
    fifo = tmp_path / "fifo"
    fifo.mkdir()
    os.mkfifo(fifo / "answer.txt")
    cases["fifo"] = "is not a regular file"
    # A second name for a file elsewhere.
    hard = tmp_path / "hard"
    hard.mkdir()
    os.link(outside, hard / "answer.txt")
    cases["hard"] = "has another name"
    # Far more than an answer; it starts with the expected value.
    large = tmp_path / "large"
    large.mkdir()
    (large / "answer.txt").write_bytes(b"word-1" + b"x" * harness_check.MAX_ANSWER_BYTES)
    cases["large"] = "is larger than"
    # The workspace itself replaced by a link to a folder elsewhere.
    elsewhere = _answer(tmp_path / "elsewhere", "word-1")
    (tmp_path / "moved").symlink_to(elsewhere, target_is_directory=True)
    cases["moved"] = "the workspace is no longer a plain folder"
    for name, reason in cases.items():
        text, problem = read_answer(tmp_path / name)
        assert text is None and reason in problem, name
        ok, seen = grade_file(tmp_path / name, "word-1")
        assert not ok and reason in seen, name
        assert "secret of the host" not in seen and "xxx" not in seen, name
        outcome = grade("workspace", Run(episode=_episode()), tmp_path / name, "word-1")
        assert outcome.status == FAIL and reason in outcome.observed, name
    # At the bound a file is still read, and through one handle only.
    exact = tmp_path / "exact"
    exact.mkdir()
    (exact / "answer.txt").write_bytes(b" " * (harness_check.MAX_ANSWER_BYTES - 6) + b"word-1")
    assert grade_file(exact, "word-1")[0]
    assert read_answer(tmp_path / "missing") == (None, None)


def test_a_case_passes_only_when_the_host_saw_everything(tmp_path):
    work = _answer(tmp_path, "code-1")
    passed = grade("tool", Run(episode=_episode()), work, "code-1", calls=1)
    assert (passed.status, passed.details) == (PASS, [])
    assert (
        "the tool was called 1 time(s)" in passed.observed and "2 model call(s)" in passed.observed
    )
    # The file is right, but the worker found a part dropped: the harness's fault, by name.
    dropped = _episode("error", "the harness did not use what the task brought: the task's tools")
    outcome = grade("tool", Run(episode=dropped), work, "code-1", calls=1)
    assert outcome.status == FAIL and outcome.observed.startswith("a harness problem:")
    # The file is right and the episode did not complete: not a pass.
    cut_short = grade("workspace", Run(episode=_episode("max_iterations_exceeded")), work, "code-1")
    assert cut_short.status == FAIL and "ended as max_iterations_exceeded" in cut_short.observed


def test_a_failure_says_which_half_failed(tmp_path):
    setup = [{"step": "tool", "item": "task_tools", "outcome": "bound", "detail": "1 tool(s)"}]
    # The tool was called and the file is wrong: the harness did its part.
    work = _answer(tmp_path / "a", "nothing")
    outcome = grade("tool", Run(episode=_episode(setup=setup)), work, "code-1", calls=2)
    assert outcome.status == FAIL
    assert "the tool was called 2 time(s)" in outcome.observed
    assert "points at the agent or the model" in outcome.observed
    assert outcome.details == [
        "stop_reason: completed",
        "error: None",
        "model calls: 2",
        "set-up report:",
        "  tool task_tools: bound (1 tool(s))",
    ]
    # The tool was never called, although the model ran to the end.
    outcome = grade("tool", Run(episode=_episode()), tmp_path / "b", "code-1", calls=0)
    assert outcome.status == FAIL and "the tool was never called" in outcome.observed
    assert "did not offer it, or the model did not use it" in outcome.observed
    assert "set-up report: empty" in outcome.details
    # The model failed before anything could be called.
    failed = _episode("error", "BadRequestError", model_calls=1)
    outcome = grade("tool", Run(episode=failed), tmp_path / "b", "code-1", calls=0)
    assert "the episode ended as error" in outcome.observed
    # No tool in the case, no harness error, and no file: the model's side.
    outcome = grade("workspace", Run(episode=_episode()), tmp_path / "b", "word-1")
    assert outcome.status == FAIL and "the model ran without a harness error" in outcome.observed
    # A run that did not end in time, and a payload the worker would not take.
    assert grade("workspace", Run(timed_out=True), tmp_path / "b", "w").status == FAIL
    outcome = grade("workspace", Run(error="ValueError: bad"), tmp_path / "b", "w")
    assert (
        outcome.status == FAIL
        and "the worker refused the payload: ValueError: bad" in outcome.observed
    )


def test_a_refusal_before_the_task_ran_is_not_a_failure(tmp_path):
    raised = Run(error="ValueError: the task brings skills")
    built = Run(episode=_episode("error", "the task brings skills (/s)", model_calls=0))
    for run in (raised, built):
        outcome = grade("skill", run, tmp_path, "code-1", may_refuse=True)
        assert outcome.status == REFUSED and "the task brings skills" in outcome.observed
    # Not refusals: the task ran, the worker found a part dropped, or the run timed out.
    assert refusal(Run(episode=_episode("error", "boom", model_calls=1))) is None
    assert refusal(Run(episode=_episode("completed", None, model_calls=0))) is None
    dropped = "the harness did not use what the task brought: the task's skills"
    assert refusal(Run(episode=_episode("error", dropped, model_calls=0))) is None
    assert refusal(Run(timed_out=True, error="no result")) is None
    # A case that brings nothing a class may refuse is graded as a failure.
    assert grade("workspace", raised, tmp_path, "w").status == FAIL


def test_the_close_case_names_what_is_left_in_a_cases_folder(tmp_path):
    assert grade_close({}).status == SKIP
    assert grade_close({"tool": None}).status == SKIP  # not Linux
    assert grade_close({"tool": [], "mcp": []}).status == PASS
    outcome = grade_close({"tool": [], "mcp": ["pid 7: sleep 60"]})
    assert outcome.status == FAIL and outcome.details == ["mcp: pid 7: sleep 60"]
    if not sys.platform.startswith("linux"):
        assert processes_in(tmp_path) is None
        return
    inside = tmp_path / "work"
    inside.mkdir()
    assert processes_in(tmp_path) == []
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], cwd=inside)
    try:
        (found,) = processes_in(tmp_path)
        assert found.startswith(f"pid {process.pid}: ") and "time.sleep(60)" in found
        assert processes_in(tmp_path / "other") == []
    finally:
        process.kill()
        process.wait()
    assert processes_in(tmp_path) == []


# --- the command line -----------------------------------------------------------------------------


def test_settings_are_json_when_they_parse_and_text_otherwise():
    assert parse_setting("experimental_done_reflection=false") == (
        "experimental_done_reflection",
        False,
    )
    assert parse_setting("benchmark_policy=no_reflection_no_titles_v1") == (
        "benchmark_policy",
        "no_reflection_no_titles_v1",
    )
    assert parse_setting('preload=["import os"]') == ("preload", ["import os"])
    assert parse_setting("name=a=b") == ("name", "a=b")
    with pytest.raises(Exception, match="expected key=value"):
        parse_setting("novalue")


def test_the_exit_code_is_one_only_for_a_failed_case():
    ok = [Outcome("a", PASS, ""), Outcome("b", REFUSED, ""), Outcome("c", SKIP, "")]
    assert exit_code(ok) == 0 and exit_code([]) == 0
    assert exit_code([*ok, Outcome("d", FAIL, "")]) == 1


def test_a_name_is_credential_like_by_its_parts():
    for name in (
        "OPENAI_API_KEY",
        "HF_TOKEN",
        "AWS_SECRET_ACCESS_KEY",
        "nvidia_api_key",
        "Github_Token",
        "DB_PASSWORD",
        "MYSQL_PASSWD",
        "PGPASSWORD",
        "HFTOKEN",
        "GOOGLE_APPLICATION_CREDENTIALS",
        "AWS_SHARED_CREDENTIALS_FILE",
        "KEY",
        "MY_APIKEY",
        "SSH_KEYS",
        "NOOA_HARNESS_CHECK_API_KEY",
        # NOOA reads model configuration, which can hold keys, through these.
        "NEMO_OO_LLM_CONFIG",
        "NEMO_OO_USER_DIR",
    ):
        assert credential_like(name), name
    for name in (
        "MONKEY",
        "HOTKEY",
        "KEYBOARD_LAYOUT",
        "KEYMAP",
        "SSH_AUTH_SOCK",
        "PATH",
        "HOME",
        "PWD",
        "OLDPWD",
        "TOKENIZERS_PARALLELISM",
        "SECRETARY",
        "PASSPORT_ID",
        "LESSKEYIN",
        "",
    ):
        assert not credential_like(name), name


def test_only_set_and_unacknowledged_names_are_reported_and_never_a_value():
    environment = {
        "PATH": "/bin",
        "OPENAI_API_KEY": FAKE_KEY,
        "HF_TOKEN": FAKE_KEY,
        "EMPTY_TOKEN": "",  # set to nothing: no secret
        "SORT_KEY": "name",
    }
    assert credential_names(environment) == ["HF_TOKEN", "OPENAI_API_KEY", "SORT_KEY"]
    assert credential_names(environment, ["SORT_KEY", "HF_TOKEN"]) == ["OPENAI_API_KEY"]
    assert credential_names({"PATH": "/bin"}) == []


def test_plain_http_is_named_only_for_another_machine():
    assert plain_http_host("http://model.example/v1") == "model.example"
    assert plain_http_host("HTTP://10.0.0.7:8000/v1") == "10.0.0.7"
    for url in (
        "https://model.example/v1",
        "http://127.0.0.1:8000/v1",
        "http://127.8.9.1/v1",
        "http://localhost:8000/v1",
        "http://[::1]:8000/v1",
    ):
        assert plain_http_host(url) is None, url


def test_the_command_refuses_an_environment_with_credential_like_names(
    monkeypatch, capsys, clean_environment
):
    monkeypatch.setattr(harness_check, "run_cases", None)
    monkeypatch.setattr(harness_check, "reach", None)  # refused before anything is contacted
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    monkeypatch.setenv("OPENAI_API_KEY", FAKE_KEY)
    monkeypatch.setenv("SORT_KEY", "by-name")
    command = ["nooa_bench.gym:Missing", "--model-url", "https://model.invalid/v1"]
    assert main([*command, "--api-key-stdin"]) == 2
    output = capsys.readouterr()
    assert "names look like credentials: OPENAI_API_KEY, SORT_KEY." in output.err
    assert "Every command the agent runs inherits this environment" in output.err
    assert "--allow-env NAME" in output.err
    assert FAKE_KEY not in output.out + output.err and "by-name" not in output.err
    assert "cannot import" not in output.err  # nothing was imported before the refusal
    # One name acknowledged: the other still refuses.
    assert main([*command, "--no-api-key", "--allow-env", "SORT_KEY"]) == 2
    assert "credentials: OPENAI_API_KEY." in capsys.readouterr().err
    # Both acknowledged: the command goes on (here to a class that does not exist).
    allowed = ["--allow-env", "SORT_KEY", "--allow-env", "OPENAI_API_KEY"]
    assert main([*command, "--no-api-key", *allowed]) == 2
    assert "cannot import nooa_bench.gym:Missing" in capsys.readouterr().err
    # The old variable is a credential-like name as any other, and is never read as the key.
    monkeypatch.delenv("OPENAI_API_KEY")
    monkeypatch.delenv("SORT_KEY")
    monkeypatch.setenv("NOOA_HARNESS_CHECK_API_KEY", FAKE_KEY)
    assert main([*command, "--no-api-key"]) == 2
    assert "credentials: NOOA_HARNESS_CHECK_API_KEY." in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main([*command, "--api-key-env", "NOOA_HARNESS_CHECK_API_KEY"])  # the flag is gone


def test_usage_errors_and_an_unreachable_model_exit_with_two(
    monkeypatch, capsys, clean_environment
):
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    with pytest.raises(SystemExit) as stopped:
        main(["nooa_bench.gym:ShellAgent"])  # no --model-url
    assert stopped.value.code == 2
    with pytest.raises(SystemExit) as stopped:
        main(["nooa_bench.gym:ShellAgent", "--model-url", "http://x", "--case", "unknown"])
    assert stopped.value.code == 2
    with pytest.raises(SystemExit) as stopped:  # one way to give the key, not two
        main(["a:B", "--model-url", "http://x", "--api-key-stdin", "--no-api-key"])
    assert stopped.value.code == 2
    capsys.readouterr()
    local = ["--model-url", "http://127.0.0.1:1/v1"]
    assert main(["nooa_bench.gym:Missing", *local, "--no-api-key"]) == 2
    assert "cannot import nooa_bench.gym:Missing" in capsys.readouterr().err
    assert main(["no-colon", *local, "--no-api-key"]) == 2
    # Nothing listens on port 1: said plainly, and no case is run.
    monkeypatch.setattr(harness_check, "run_cases", None)
    assert main(["nooa_bench.gym:ShellAgent", *local, "--api-key-stdin"]) == 2
    output = capsys.readouterr()
    assert "the model endpoint cannot be reached, so nothing was checked" in output.err
    assert "API key: read from standard input, held in memory only" in output.out
    assert FAKE_KEY not in output.out + output.err  # the key is never printed


def test_the_key_comes_from_stdin_or_a_prompt_and_never_from_the_environment(
    monkeypatch, capsys, clean_environment
):
    seen: list[Options] = []

    async def cases(options, root, report):
        seen.append(options)
        return []

    monkeypatch.setattr(harness_check, "run_cases", cases)
    monkeypatch.setattr(harness_check, "reach", lambda url: None)
    prompts: list[str] = []

    def prompt(text):
        prompts.append(text)
        return f" {FAKE_KEY}\n"

    monkeypatch.setattr(harness_check.getpass, "getpass", prompt)
    command = ["nooa_bench.gym:ShellAgent", "--model-url", "https://model.invalid/v1"]

    # A pipe: the first line, without its line end; what follows is not the key.
    monkeypatch.setattr("sys.stdin", io.StringIO(f"{FAKE_KEY}\r\nsecond line\n"))
    assert main([*command, "--api-key-stdin"]) == 0
    assert seen.pop().api_key == FAKE_KEY and prompts == []
    assert "read from standard input" in capsys.readouterr().out
    # A pipe that holds nothing.
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert main([*command, "--api-key-stdin"]) == 2
    assert "first line of standard input is empty" in capsys.readouterr().err
    # No terminal and no flag: refused, and nothing is asked for or read.
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    assert main(command) == 2
    error = capsys.readouterr().err
    assert "standard input is not a terminal" in error and "--api-key-stdin" in error
    assert "--no-api-key" in error and prompts == [] and seen == []
    # A terminal: asked for without echo.
    monkeypatch.setattr("sys.stdin", _Terminal())
    assert main(command) == 0
    assert seen.pop().api_key == FAKE_KEY and len(prompts) == 1 and "not echoed" in prompts[0]
    assert "read from the terminal" in capsys.readouterr().out
    monkeypatch.setattr(harness_check.getpass, "getpass", lambda text: "")
    assert main(command) == 2
    assert "no API key was entered" in capsys.readouterr().err
    # No key at all, said explicitly: neither stdin nor the terminal is read.
    monkeypatch.setattr("sys.stdin", None)
    assert main([*command, "--no-api-key"]) == 0
    assert seen.pop().api_key is None
    assert "API key: none (--no-api-key)" in capsys.readouterr().out
    # The key is in no text made from the options.
    assert FAKE_KEY not in repr(Options(agent="a:B", model_url="u", api_key=FAKE_KEY))


def test_the_key_is_not_sent_over_plain_http_to_another_machine_unasked(
    monkeypatch, capsys, clean_environment
):
    seen: list[Options] = []

    async def cases(options, root, report):
        seen.append(options)
        return []

    monkeypatch.setattr(harness_check, "run_cases", cases)
    monkeypatch.setattr(harness_check, "reach", lambda url: None)
    command = ["nooa_bench.gym:ShellAgent", "--model-url", "http://model.invalid/v1"]
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    assert main([*command, "--api-key-stdin"]) == 2
    error = capsys.readouterr().err
    assert "refusing to send the API key to model.invalid over plain http://" in error
    assert "--allow-plain-http" in error and seen == [] and FAKE_KEY not in error
    # Said explicitly: it runs, with a warning.
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    assert main([*command, "--api-key-stdin", "--allow-plain-http"]) == 0
    assert "warning: the API key is sent to model.invalid over plain http://" in (
        capsys.readouterr().err
    )
    # No key, or this machine: nothing to protect.
    assert main([*command, "--no-api-key"]) == 0
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    assert main([command[0], "--model-url", "http://127.0.0.1:9/v1", "--api-key-stdin"]) == 0
    assert capsys.readouterr().err == "" and len(seen) == 3


def test_the_command_hands_its_options_to_the_cases_and_reports_a_failure(
    monkeypatch, capsys, tmp_path, clean_environment
):
    seen: list[Options] = []
    homes: list[tuple[str, list[str], str | None]] = []

    async def cases(options, root, report):
        seen.append(options)
        home = os.environ["HOME"]
        homes.append((home, os.listdir(home), os.environ.get("XDG_CONFIG_HOME")))
        assert root.is_absolute() and root.is_dir()
        outcomes = [
            Outcome("workspace", PASS, "answer.txt holds 'w'"),
            Outcome("tool", FAIL, "the tool was never called", ["stop_reason: completed"]),
            Outcome("skill", REFUSED, "refused"),
        ]
        for outcome in outcomes:
            report(outcome)
        return outcomes

    monkeypatch.setattr(harness_check, "run_cases", cases)
    monkeypatch.setattr(harness_check, "reach", lambda url: None)
    own_home = tmp_path / "own-home"
    (own_home / ".config").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(own_home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(own_home / ".config"))
    monkeypatch.chdir(tmp_path)
    command = [
        "nooa_bench.gym:ShellAgent",
        "--model-url",
        "https://model.invalid/v1",
        "--model",
        "m",
        "--api-key-stdin",
        "--setting",
        "summarize_above=1000",
        "--case",
        "tool",
        "--case",
        "workspace",
        "--timeout",
        "5",
        "--max-model-calls",
        "7",
        "--images",
        "--keep",
        "kept",  # relative: the cases get an absolute folder all the same
    ]
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    assert main(command) == 1
    (options,) = seen
    assert options.cases == ("workspace", "tool")  # in the command's own order
    assert options.settings == {"summarize_above": 1000} and options.api_key == FAKE_KEY
    assert (options.model, options.timeout, options.max_model_calls, options.images) == (
        "m",
        5.0,
        7,
        True,
    )
    assert options.keep == tmp_path / "kept"
    output = capsys.readouterr().out
    assert "FAIL    tool       the tool was never called\n        stop_reason: completed" in output
    assert "1 passed, 1 failed, 1 refused, 0 skipped" in output
    assert FAKE_KEY not in output
    assert [path.parent for path in (tmp_path / "kept").iterdir()] == [tmp_path / "kept"]
    # The cases ran with an empty home of their own, which is gone, and the user's is back.
    ((home, entries, xdg),) = homes
    assert home != str(own_home) and entries == [] and xdg is None
    assert "home: a fresh, empty folder for the agent" in output
    assert not os.path.exists(home) and not (tmp_path / "kept" / Path(home).name).exists()
    assert os.environ["HOME"] == str(own_home)
    assert os.environ["XDG_CONFIG_HOME"] == str(own_home / ".config")
    # --keep-home: the user's own, and the output says so.
    monkeypatch.setattr("sys.stdin", io.StringIO(FAKE_KEY + "\n"))
    assert main([*command, "--keep-home"]) == 1
    assert homes[-1] == (str(own_home), [".config"], str(own_home / ".config"))
    assert len(list((tmp_path / "kept").iterdir())) == 2  # each run keeps a folder of its own
    assert "home: your own (--keep-home)" in capsys.readouterr().out


def test_the_empty_home_is_restored_when_the_cases_fail(monkeypatch, tmp_path):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    with pytest.raises(RuntimeError), empty_home() as home:
        assert os.environ["HOME"] == str(home) and list(home.iterdir()) == []
        assert "XDG_DATA_HOME" not in os.environ
        raise RuntimeError("a case broke")
    assert os.environ["HOME"] == str(tmp_path) and not home.exists()
    assert os.environ["XDG_DATA_HOME"] == str(tmp_path / "data")
    assert "XDG_CONFIG_HOME" not in os.environ


def test_the_key_is_replaced_in_what_is_printed_and_in_a_kept_result(tmp_path):
    assert scrub(f"401 for Bearer {FAKE_KEY}", FAKE_KEY) == "401 for Bearer [the API key]"
    assert scrub("nothing", None) == "nothing" and scrub("nothing", FAKE_KEY) == "nothing"
    home = tmp_path / "case"
    (home / "work").mkdir(parents=True)
    quoted = 'a"key\\with quotes'  # as JSON text its bytes differ from the key's own
    for key in (FAKE_KEY, quoted):
        (home / "result.json").write_text(json.dumps({"error": f"Bearer {key}"}))
        (home / ".result.json.1.ab.tmp").write_text(f"partial {key}")
        (home / "work" / "result.json").write_text(key)  # the agent's own file: not touched
        (home / "other.txt").write_text(key)
        assert redact_results(home, key) == [".result.json.1.ab.tmp", "result.json"]
        assert json.loads((home / "result.json").read_text()) == {"error": "Bearer [the API key]"}
        assert (home / ".result.json.1.ab.tmp").read_text() == "partial [the API key]"
        assert (home / "work" / "result.json").read_text() == key
        assert redact_results(home, key) == []  # nothing left to find
    assert redact_results(home, None) == [] and redact_results(tmp_path / "missing", "k") == []
    # A link in the place of the result is not followed, nor written through.
    (home / "result.json").unlink()
    (home / "result.json").symlink_to(home / "other.txt")
    assert redact_results(home, quoted) == [] and (home / "other.txt").read_text() == quoted


async def test_a_key_that_reached_a_result_or_an_error_is_not_kept_or_reported(
    monkeypatch, tmp_path
):
    """Whatever put the key there: the kept result and the report do not hold it."""
    from nooa_bench import gym_worker

    async def leaking(payload, result, **kwargs):
        assert payload["headers"] == {"Authorization": f"Bearer {FAKE_KEY}"}
        result.write_text(json.dumps({"recorded": payload["headers"]}), encoding="utf-8")
        raise RuntimeError(f"401 Unauthorized for Bearer {FAKE_KEY}")

    monkeypatch.setattr(gym_worker, "run_payload", leaking)
    options = Options(
        agent="a:B", model_url="https://model.invalid/v1", api_key=FAKE_KEY, cases=("workspace",)
    )
    (outcome,) = await run_cases(options, tmp_path / "run")
    assert outcome.status == FAIL
    assert "401 Unauthorized for Bearer [the API key]" in outcome.observed
    assert outcome.details == [
        "the API key was in result.json and was replaced there: it has leaked"
    ]
    written = [path for path in (tmp_path / "run").rglob("*") if path.is_file()]
    assert (tmp_path / "run" / "workspace" / "result.json") in written
    assert not [path for path in written if FAKE_KEY.encode() in path.read_bytes()]
    assert FAKE_KEY not in repr(outcome)


def test_the_command_in_a_process_of_its_own_reads_the_key_from_a_pipe(tmp_path):
    """The whole command, as it is called: the key goes in through a pipe and comes out nowhere."""
    environment = {
        "PATH": os.environ.get("PATH", ""),
        "PYTHONPATH": os.pathsep.join(sys.path),
        "HOME": str(tmp_path),
    }
    command = [
        sys.executable,
        "-m",
        "nooa_bench.harness_check",
        "nooa_bench.gym:ShellAgent",
        "--model-url",
        "http://127.0.0.1:1/v1",  # nothing listens there: no model is contacted
    ]

    def run(*flags, key_in_environment=False):
        extra = {"MODEL_API_KEY": FAKE_KEY} if key_in_environment else {}
        return subprocess.run(
            [*command, *flags],
            input=FAKE_KEY + "\n",
            env={**environment, **extra},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            timeout=110,
        )

    done = run("--api-key-stdin")
    assert done.returncode == 2, done.stderr.replace(FAKE_KEY, "<key>")
    assert "API key: read from standard input" in done.stdout
    assert "cannot be reached" in done.stderr
    assert FAKE_KEY not in done.stdout + done.stderr
    # A pipe and no flag: refused, the pipe is not read as a key.
    done = run()
    assert done.returncode == 2 and "standard input is not a terminal" in done.stderr
    # A credential-like variable in the process's own environment: refused by name.
    done = run("--api-key-stdin", key_in_environment=True)
    assert done.returncode == 2 and "credentials: MODEL_API_KEY." in done.stderr
    assert FAKE_KEY not in done.stdout + done.stderr
    assert not [path for path in tmp_path.rglob("*") if path.is_file()]  # nothing was written


# --- the plumbing, end to end ---------------------------------------------------------------------


@pytest.fixture
def scripted_model(monkeypatch, tmp_path):
    """A stand-in for the model, for ``ShellAgent`` only: it is a test of the command's plumbing.

    This is not conformance, and the command has nothing like it: it reads the requests and
    knows that ``ShellAgent`` calls function tools. It does what a real model would do with
    the command's tasks: call ``get_code`` when offered, then write the value it has seen
    into ``answer.txt`` with the shell tool.
    """
    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)
    monkeypatch.setattr("nooa.tracing._litellm_journal._post_json", lambda *args, **kwargs: None)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    headers: list[str | None] = []
    served = 0

    def call(name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        return {
            "type": "function_call",
            "id": f"fc_{served}",
            "call_id": f"call_{served}",
            "name": name,
            "arguments": json.dumps(arguments),
            "status": "completed",
        }

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal served
        served += 1
        headers.append(request.headers.get("authorization"))
        body = json.loads(request.content)
        conversation = json.dumps(body.get("input"))
        offered = [tool["name"] for tool in body.get("tools", [])]
        getter = next((name for name in offered if name.endswith("get_code")), None)
        value = re.search(r"(?:word|code)-[0-9a-f]{8}", conversation)
        if '"name": "shell"' in conversation:
            output: dict[str, Any] = {
                "type": "message",
                "id": f"msg_{served}",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "done", "annotations": []}],
            }
        elif value is not None:
            output = call("shell", {"command": f"printf %s {value.group()} > answer.txt"})
        else:
            assert getter is not None, f"nothing to do with {offered}"
            output = call(getter, {})
        return httpx.Response(
            200,
            json={
                "id": f"resp_{served}",
                "object": "response",
                "created_at": 1,
                "status": "completed",
                "model": "m",
                "output": [output],
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        )

    original = _RecordingClient.__init__

    def init(client, *args, **kwargs):
        original(client, *args, **kwargs)
        http = client._http.httpx_async
        mock = httpx.MockTransport(respond)
        http._transport = mock
        http._mounts = dict.fromkeys(http._mounts, mock)

    monkeypatch.setattr(_RecordingClient, "__init__", init)
    return headers


async def test_the_cases_run_through_the_worker_and_are_graded_from_the_host_side(
    scripted_model, tmp_path
):
    pytest.importorskip("mcp")
    options = Options(
        agent="nooa_bench.gym:ShellAgent",
        model_url="http://model.invalid/v1",
        api_key=FAKE_KEY,
        timeout=60,
    )
    reported: list[Outcome] = []
    outcomes = await run_cases(options, tmp_path / "run", reported.append)
    assert outcomes == reported
    by_case = {outcome.case: outcome for outcome in outcomes}
    assert list(by_case) == ["workspace", "tool", "mcp", "skill", "attachment", "close"]
    assert {case: outcome.status for case, outcome in by_case.items()} == {
        "workspace": PASS,
        "tool": PASS,
        "mcp": PASS,
        "skill": REFUSED,  # a plain agent class takes no skills, and says so
        "attachment": SKIP,  # no --images
        "close": PASS if sys.platform.startswith("linux") else SKIP,
    }, [(o.case, o.observed, o.details) for o in outcomes]
    assert "the tool was called 1 time(s)" in by_case["tool"].observed
    assert "the tool was called 1 time(s)" in by_case["mcp"].observed
    assert "the task brings skills" in by_case["skill"].observed
    assert exit_code(outcomes) == 0
    # The key reaches the model as a header, and no file the command wrote holds it.
    assert scripted_model and set(scripted_model) == {f"Bearer {FAKE_KEY}"}
    written = [path for path in (tmp_path / "run").rglob("*") if path.is_file()]
    assert (tmp_path / "run" / "tool" / "result.json") in written
    assert not [path for path in written if FAKE_KEY.encode() in path.read_bytes()]
    # The worker records each request's body and not its headers: nothing had to be replaced,
    # and the recorded requests are there in full.
    assert not [line for outcome in outcomes for line in outcome.details if "API key" in line]
    recorded = json.loads((tmp_path / "run" / "tool" / "result.json").read_text())["model_calls"]
    assert recorded and all(call["request"].get("input") for call in recorded)
    assert not [call for call in recorded if "headers" in call or "headers" in call["request"]]


async def test_a_harness_that_drops_the_tools_fails_the_tool_case(
    scripted_model, tmp_path, monkeypatch
):
    """The reason for the command: a harness that drops a part is told apart from a weak model."""
    from nooa_bench import gym_worker
    from nooa_bench.gym import ShellAgent
    from nooa_bench.harness import HarnessBase

    class DropsTools(HarnessBase):
        def build_agent(self, llm, setup, **settings):
            return ShellAgent(llm, workdir=setup.workdir)

        async def run_turn(self, agent, task):
            return await agent.solve(task)

        def bind_tools(self, agent, tools):
            pass  # neither bound nor reported

    monkeypatch.setattr(gym_worker, "_import", lambda name: DropsTools)
    options = Options(
        agent="probe:DropsTools", model_url="http://model.invalid/v1", cases=("tool",), timeout=60
    )
    (outcome,) = await run_cases(options, tmp_path / "run")
    assert outcome.status == FAIL
    assert "the tool was never called" in outcome.observed
    assert any("DropsTools did not report what it bound" in line for line in outcome.details)
    assert exit_code([outcome]) == 1
