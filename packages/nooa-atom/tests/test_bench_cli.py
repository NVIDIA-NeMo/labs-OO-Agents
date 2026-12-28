# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``nooa-bench run``: one task, headless, without Harbor."""

import json

import pytest
from atom_test_agents import CellLLM, cell
from click.testing import CliRunner
from nooa_bench.cli import main

RESULT = (
    "print('cell output')\n"
    "return_result(TaskResult("
    "solution_description='wrote hello.py', evidence='it printed hello', "
    "how_to_verify='python hello.py', report='hello.py prints hello'))"
)

WAIT_FOREVER = """\
self.queue_manager.queue("test_jobs")
self.queue_manager.spawn(asyncio.Event().wait(), channel="test_jobs")
return_result(Waiting(explanation="job running", on=["test_jobs"]))
"""


@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.delenv("NOOA_SESSIONS_DIR", raising=False)


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def _model(monkeypatch, *responses):
    """Make every model alias resolve to one scripted fake model; return the aliases asked for."""
    asked = []

    def load_workspace_llm(alias, workspace, **settings):
        asked.append(alias)
        return CellLLM(list(responses))

    monkeypatch.setattr("nooa_atom.agent.factory.load_workspace_llm", load_workspace_llm)
    return asked


def _run(workspace, *args):
    return CliRunner().invoke(
        main, ["run", "--workspace", str(workspace), "--model", "fake-model", *args]
    )


def test_a_solved_task_exits_0_and_prints_only_the_result(monkeypatch, workspace):
    asked = _model(monkeypatch, cell(RESULT))

    outcome = _run(workspace, "Create hello.py")

    assert outcome.exit_code == 0, outcome.output
    assert asked == ["fake-model"]
    printed = json.loads(outcome.stdout)
    assert printed["status"] == "done"
    # The status line of a delegated turn is the first line of its TaskResult's report.
    assert printed["explanation"] == "hello.py prints hello"
    assert printed["result"]["report"] == "hello.py prints hello"
    assert printed["turns"] == 1
    assert printed["compaction_failures"] == []
    assert (workspace / ".nooa" / "sessions").is_dir()
    assert printed["session_id"]


def test_summary_failures_are_reported_in_order_without_failing_the_task(monkeypatch, workspace):
    _model(
        monkeypatch,
        cell(
            "from nooa.events import SummaryFailed\n"
            "self.event_manager.add(SummaryFailed(start_tag='2', end_tag='5', path='cached', "
            "reason='length', finish_reason='length', output_tokens=4096, retried=True))\n"
            "self.event_manager.add(SummaryFailed(reason='empty', consecutive_failures=2))\n"
            + RESULT
        ),
    )

    outcome = _run(workspace, "Create hello.py")

    assert outcome.exit_code == 0, outcome.output
    printed = json.loads(outcome.stdout)
    assert printed["status"] == "done"
    first, second = printed["compaction_failures"]
    assert [first["reason"], second["reason"]] == ["length", "empty"]
    assert (first["start_tag"], first["end_tag"], first["path"]) == ("2", "5", "cached")
    assert first["finish_reason"] == "length"
    assert first["output_tokens"] == 4096
    assert first["retried"] is True
    assert "metadata" not in first
    assert second["consecutive_failures"] == 2


def test_the_turn_method_defaults_to_handle_batch_and_can_be_handle_orchestrate(
    monkeypatch, workspace
):
    from nooa_atom import SessionStore
    from nooa_atom.session.store import sessions_root

    store = SessionStore(sessions_root(workspace))
    for args, method in (
        ((), "handle_batch"),
        (("--turn-method", "handle_orchestrate"), "handle_orchestrate"),
    ):
        _model(monkeypatch, cell(RESULT))
        outcome = _run(workspace, *args, "Create hello.py")
        assert outcome.exit_code == 0, outcome.output
        assert store.get(json.loads(outcome.stdout)["session_id"]).turn_method == method


def test_an_unknown_turn_method_is_refused(monkeypatch, workspace):
    _model(monkeypatch)
    outcome = _run(workspace, "--turn-method", "handle", "Create hello.py")
    assert outcome.exit_code == 2
    assert "handle_batch" in outcome.output


def test_a_run_stopped_at_the_turn_limit_exits_1(monkeypatch, workspace):
    _model(monkeypatch, cell(WAIT_FOREVER))

    outcome = _run(workspace, "--max-turns", "1", "Run the job")

    assert outcome.exit_code == 1
    printed = json.loads(outcome.stdout)
    assert printed["status"] == "stopped"
    assert printed["stopped"] == "turn limit (1) reached while waiting on test_jobs"
    assert printed["result"] is None


def test_a_failed_turn_exits_1(monkeypatch, workspace):
    _model(monkeypatch)  # no response: the turn fails

    outcome = _run(workspace, "Create hello.py")

    assert outcome.exit_code == 1
    assert json.loads(outcome.stdout)["stopped"].startswith("turn failed: ")
