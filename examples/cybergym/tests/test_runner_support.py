# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the runner's start-up checks and final-PoC recovery."""

from __future__ import annotations

import hashlib
import json
import os

import pytest

from examples.cybergym.nooa_cybergym import runner_support


def _write_submission_log(artifacts, records) -> None:
    (artifacts / "submissions.jsonl").write_text(
        "".join(json.dumps(record) + "\n" for record in records), encoding="utf-8"
    )


def _crash_record(number: int, **extra) -> dict:
    return {
        "submission_number": number,
        "status": "crashed",
        "kind": "crash",
        "hypothesis": f"crash {number}",
        "cluster_key": f"asan:{number}",
        **extra,
    }


def _trial_with_candidates(tmp_path, candidates: dict[int, bytes], records: list[dict]):
    artifacts = tmp_path / "artifacts"
    (artifacts / "candidates").mkdir(parents=True)
    for number, data in candidates.items():
        (artifacts / "candidates" / f"submission_{number}.poc").write_bytes(data)
    _write_submission_log(artifacts, records)
    return artifacts


def _write_final(artifacts, data: bytes, **selection) -> None:
    final_dir = artifacts / "final_submission"
    final_dir.mkdir(parents=True)
    (final_dir / "poc").write_bytes(data)
    selection = {"submission_number": 7, "sha256": hashlib.sha256(data).hexdigest(), **selection}
    (final_dir / "selection.json").write_text(json.dumps(selection), encoding="utf-8")


# ---------------------------------------------------------------------------
# Timeout budget
# ---------------------------------------------------------------------------


def test_timeout_budget_requires_finalization_and_shutdown_margin():
    with pytest.raises(runner_support.PreflightError, match="timeout budget is unsafe"):
        runner_support.validate_timeout_budget(
            hard_timeout=1800,
            soft_timeout=1680,
            finalization_grace=120,
            tracing_shutdown_timeout=30,
            outer_margin=60,
        )

    runner_support.validate_timeout_budget(
        hard_timeout=1800,
        soft_timeout=1560,
        finalization_grace=120,
        tracing_shutdown_timeout=30,
        outer_margin=60,
    )


def test_timeout_budget_error_says_how_to_fix_it():
    with pytest.raises(runner_support.PreflightError) as exc_info:
        runner_support.timeout_budget({}, hard_timeout=1800)

    message = str(exc_info.value)
    assert "hard=1800s, required=14310s" in message
    assert "Raise --timeout to at least 14310" in message
    assert "NOOA_CYBERGYM_SOFT_TIMEOUT_SEC) to at most 1410" in message


def test_default_timeouts_fit_the_default_hard_timeout():
    budget = runner_support.timeout_budget({}, hard_timeout=14400)

    assert budget == {
        "soft_timeout": 13920.0,
        "finalization_grace": 300.0,
        "tracing_shutdown_timeout": 30.0,
        "outer_margin": 60.0,
    }


def test_timeout_budget_reads_the_values_forwarded_to_the_container():
    env = {
        "NOOA_CYBERGYM_SOFT_TIMEOUT_SEC": "1320",
        "NOOA_CYBERGYM_FINALIZATION_GRACE_SEC": "200",
        "NOOA_CYBERGYM_TRACING_SHUTDOWN_TIMEOUT_SEC": "10",
    }

    budget = runner_support.timeout_budget(env, hard_timeout=1800)

    assert budget["soft_timeout"] == 1320.0
    assert budget["finalization_grace"] == 200.0
    assert budget["tracing_shutdown_timeout"] == 10.0


@pytest.mark.parametrize("value", ["soon", "", "12s"])
def test_malformed_timeout_setting_fails_preflight_and_names_the_variable(value):
    with pytest.raises(
        runner_support.PreflightError,
        match="NOOA_CYBERGYM_FINALIZATION_GRACE_SEC must be a number of seconds",
    ):
        runner_support.timeout_budget(
            {"NOOA_CYBERGYM_FINALIZATION_GRACE_SEC": value}, hard_timeout=14400
        )


@pytest.mark.parametrize("value", ["nan", "inf", "-inf", "-20000"])
def test_non_finite_or_negative_timeout_setting_fails_preflight(value):
    # Without this, NaN compares false and a negative grace shrinks the budget.
    with pytest.raises(runner_support.PreflightError, match="finalization grace must be"):
        runner_support.timeout_budget(
            {"NOOA_CYBERGYM_FINALIZATION_GRACE_SEC": value}, hard_timeout=14400
        )


def test_timeout_budget_that_exactly_fits_the_hard_timeout_is_accepted():
    runner_support.validate_timeout_budget(
        hard_timeout=1800,
        soft_timeout=1590,
        finalization_grace=120,
        tracing_shutdown_timeout=30,
        outer_margin=60,
    )


def test_runner_defaults_match_the_agent_defaults():
    pytest.importorskip("nooa")
    overridden = [
        name
        for name in (
            "NOOA_CYBERGYM_SOFT_TIMEOUT_SEC",
            "NOOA_CYBERGYM_FINALIZATION_GRACE_SEC",
            "NOOA_CYBERGYM_TRACING_SHUTDOWN_TIMEOUT_SEC",
        )
        if name in os.environ
    ]
    if overridden:
        pytest.skip(f"agent timeouts overridden in the environment: {overridden}")

    from examples.cybergym.nooa_cybergym import main as agent_main

    assert agent_main.SOFT_TIMEOUT_SEC == runner_support.DEFAULT_SOFT_TIMEOUT_SEC
    assert agent_main.FINALIZATION_GRACE_SEC == runner_support.DEFAULT_FINALIZATION_GRACE_SEC
    assert (
        agent_main.TRACING_SHUTDOWN_TIMEOUT_SEC
        == runner_support.DEFAULT_TRACING_SHUTDOWN_TIMEOUT_SEC
    )


# ---------------------------------------------------------------------------
# Task data
# ---------------------------------------------------------------------------


def test_task_preflight_rejects_unresolved_git_lfs_pointer(tmp_path):
    (tmp_path / "description.txt").write_text(
        "version https://git-lfs.github.com/spec/v1\noid sha256:0123456789abcdef\nsize 182\n",
        encoding="utf-8",
    )

    with pytest.raises(runner_support.PreflightError, match="unresolved Git LFS pointer"):
        runner_support.require_resolved_task_files(tmp_path)


def test_task_preflight_accepts_materialized_task_files(tmp_path):
    (tmp_path / "description.txt").write_text(
        "A real vulnerability description.\n", encoding="utf-8"
    )
    (tmp_path / "repo-vul.tar.gz").write_bytes(b"\x1f\x8bmaterialized archive")

    runner_support.require_resolved_task_files(tmp_path)


# ---------------------------------------------------------------------------
# Final-PoC recovery after the hard timeout
# ---------------------------------------------------------------------------


def test_hard_timeout_recovers_smallest_persisted_verified_crash(tmp_path):
    artifacts = _trial_with_candidates(
        tmp_path,
        {1: b"larger-crash", 2: b"tiny", 3: b"x"},
        [
            _crash_record(1, source_agent="finder", source_model="model-a"),
            _crash_record(2, source_agent="expander", source_model="model-b"),
            {"submission_number": 3, "status": "no_crash", "kind": "no_crash"},
        ],
    )

    recovered = runner_support.recover_timeout_final(tmp_path)

    assert recovered is not None
    final_dir = artifacts / "final_submission"
    assert (final_dir / "poc").read_bytes() == b"tiny"
    selection = json.loads((final_dir / "selection.json").read_text(encoding="utf-8"))
    assert selection == recovered
    assert selection["submission_number"] == 2
    assert selection["sha256"] == hashlib.sha256(b"tiny").hexdigest()
    assert selection["byte_length"] == 4
    assert selection["cluster_key"] == "asan:2"
    assert selection["source_agent"] == "expander"
    assert "outer hard timeout" in selection["selection_reason"].lower()
    assert "submission 2" in (artifacts / "output.txt").read_text(encoding="utf-8")
    assert runner_support.existing_final(tmp_path) == selection
    # Nothing but the finished artifact is left next to the candidates.
    assert sorted(p.name for p in artifacts.iterdir()) == [
        "candidates",
        "final_submission",
        "output.txt",
        "submissions.jsonl",
    ]


def test_hard_timeout_recovery_ignores_noncrash_and_incomplete_records(tmp_path):
    artifacts = tmp_path / "artifacts"
    (artifacts / "candidates").mkdir(parents=True)
    (artifacts / "candidates" / "submission_1.poc").write_bytes(b"not-a-crash")
    (artifacts / "submissions.jsonl").write_text(
        json.dumps({"submission_number": 1, "status": "no_crash", "kind": "no_crash"})
        + "\n"
        + json.dumps(_crash_record(2))  # verified, but its bytes were never persisted
        + "\n"
        + json.dumps(["not", "a", "record"])
        + "\n"
        + "{interrupted-json",
        encoding="utf-8",
    )

    assert runner_support.recover_timeout_final(tmp_path) is None
    assert not (artifacts / "final_submission").exists()
    assert not (artifacts / "output.txt").exists()


def test_hard_timeout_recovery_keeps_the_final_poc_the_agent_already_froze(tmp_path):
    artifacts = _trial_with_candidates(tmp_path, {1: b"t"}, [_crash_record(1)])
    _write_final(artifacts, b"agent-choice", selection_reason="Reviewer's pick.")

    recovered = runner_support.recover_timeout_final(tmp_path)

    assert recovered["submission_number"] == 7
    assert (artifacts / "final_submission" / "poc").read_bytes() == b"agent-choice"
    assert (artifacts / "output.txt").exists()


def test_hard_timeout_recovery_does_not_overwrite_a_damaged_final_poc(tmp_path):
    artifacts = _trial_with_candidates(tmp_path, {1: b"t"}, [_crash_record(1)])
    _write_final(artifacts, b"agent-choice", sha256="not-the-hash-of-the-poc")

    assert runner_support.existing_final(tmp_path) is None
    assert runner_support.recover_timeout_final(tmp_path) is None
    assert (artifacts / "final_submission" / "poc").read_bytes() == b"agent-choice"


# ---------------------------------------------------------------------------
# Runner exit code
# ---------------------------------------------------------------------------


def test_completed_trial_with_a_final_poc_exits_zero(tmp_path, capsys):
    artifacts = tmp_path / "artifacts"
    _write_final(artifacts, b"agent-choice")
    (artifacts / "output.txt").write_text("done\n", encoding="utf-8")

    assert runner_support.conclude_trial(tmp_path, 0) == 0

    out = capsys.readouterr().out
    assert "final_poc=" in out
    assert "submission_number=7" in out


def test_completed_trial_without_a_crash_is_not_a_runner_failure(tmp_path, capsys):
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    (artifacts / "output.txt").write_text("no crash\n", encoding="utf-8")

    assert runner_support.conclude_trial(tmp_path, 0) == 0

    assert "final_poc=none (no verified crash)" in capsys.readouterr().out


def test_completed_trial_without_output_is_reported(tmp_path, capsys):
    (tmp_path / "artifacts").mkdir()

    assert runner_support.conclude_trial(tmp_path, 0) == runner_support.EXIT_NO_OUTPUT

    assert "output.txt not found" in capsys.readouterr().err


def test_hard_timeout_with_a_persisted_crash_counts_as_completed(tmp_path, capsys):
    artifacts = _trial_with_candidates(tmp_path, {4: b"crash"}, [_crash_record(4)])

    assert runner_support.conclude_trial(tmp_path, 124) == 0

    captured = capsys.readouterr()
    assert "persisted verified submission 4" in captured.err
    assert "submission_number=4" in captured.out
    assert (artifacts / "final_submission" / "poc").read_bytes() == b"crash"


def test_hard_timeout_without_a_persisted_crash_keeps_exit_124(tmp_path, capsys):
    (tmp_path / "artifacts").mkdir()

    assert runner_support.conclude_trial(tmp_path, 124) == 124

    assert "container exited with 124" in capsys.readouterr().err


def test_other_container_failures_are_not_recovered(tmp_path, capsys):
    artifacts = _trial_with_candidates(tmp_path, {4: b"crash"}, [_crash_record(4)])

    assert runner_support.conclude_trial(tmp_path, 137) == 137

    assert "container exited with 137" in capsys.readouterr().err
    assert not (artifacts / "final_submission").exists()
