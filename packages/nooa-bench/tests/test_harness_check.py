# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The machinery of ``python -m nooa_bench.harness_check``, without a real model.

The command checks a harness with a real model, which no test here has. These tests cover
what the command itself does: its tool server, its grading, its options and exit codes.
"""

from __future__ import annotations

import json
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
    exit_code,
    grade,
    grade_close,
    grade_file,
    main,
    parse_setting,
    processes_in,
    refusal,
    run_cases,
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
    # A colour is right only when no other colour is named with it.
    assert grade_file(_answer(tmp_path, "red"), "red", others=["green", "blue"])[0]
    assert not grade_file(_answer(tmp_path, "red or blue"), "red", others=["green", "blue"])[0]
    # A long wrong answer is cut with NOOA's own cut line, which says where the file is.
    ok, seen = grade_file(_answer(tmp_path, "x" * 5000), "word-1")
    assert not ok and "omitted" in seen and "case's workspace" in seen and len(seen) < 1000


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


def test_usage_errors_and_an_unreachable_model_exit_with_two(monkeypatch, capsys):
    monkeypatch.setenv("NOOA_HARNESS_CHECK_API_KEY", "sk-secret-value")
    with pytest.raises(SystemExit) as stopped:
        main(["nooa_bench.gym:ShellAgent"])  # no --model-url
    assert stopped.value.code == 2
    with pytest.raises(SystemExit) as stopped:
        main(["nooa_bench.gym:ShellAgent", "--model-url", "http://x", "--case", "unknown"])
    assert stopped.value.code == 2
    assert main(["nooa_bench.gym:Missing", "--model-url", "http://127.0.0.1:1/v1"]) == 2
    assert "cannot import nooa_bench.gym:Missing" in capsys.readouterr().err
    assert main(["no-colon", "--model-url", "http://127.0.0.1:1/v1"]) == 2
    # Nothing listens on port 1: said plainly, and no case is run.
    monkeypatch.setattr(harness_check, "run_cases", None)
    assert main(["nooa_bench.gym:ShellAgent", "--model-url", "http://127.0.0.1:1/v1"]) == 2
    output = capsys.readouterr()
    assert "the model endpoint cannot be reached, so nothing was checked" in output.err
    assert "API key: from $NOOA_HARNESS_CHECK_API_KEY" in output.out
    assert "sk-secret-value" not in output.out + output.err  # the key is never printed


def test_the_command_hands_its_options_to_the_cases_and_reports_a_failure(
    monkeypatch, capsys, tmp_path
):
    seen: list[Options] = []

    async def cases(options, root, report):
        seen.append(options)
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
    monkeypatch.setenv("MY_KEY", "sk-secret-value")
    code = main(
        [
            "nooa_bench.gym:ShellAgent",
            "--model-url",
            "http://model.invalid/v1",
            "--model",
            "m",
            "--api-key-env",
            "MY_KEY",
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
            str(tmp_path / "kept"),
        ]
    )
    assert code == 1
    (options,) = seen
    assert options.cases == ("workspace", "tool")  # in the command's own order
    assert options.settings == {"summarize_above": 1000} and options.api_key == "sk-secret-value"
    assert (options.model, options.timeout, options.max_model_calls, options.images) == (
        "m",
        5.0,
        7,
        True,
    )
    output = capsys.readouterr().out
    assert "FAIL    tool       the tool was never called\n        stop_reason: completed" in output
    assert "1 passed, 1 failed, 1 refused, 0 skipped" in output
    assert "sk-secret-value" not in output
    assert [path.parent for path in (tmp_path / "kept").iterdir()] == [tmp_path / "kept"]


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
        api_key="test-key",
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
    assert scripted_model and set(scripted_model) == {"Bearer test-key"}
    written = [path for path in (tmp_path / "run").rglob("*") if path.is_file()]
    assert (tmp_path / "run" / "tool" / "result.json") in written
    assert not [path for path in written if b"test-key" in path.read_bytes()]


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
