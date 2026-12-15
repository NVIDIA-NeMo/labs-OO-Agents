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
    for record in records:
        # As the agent does: the digest of the copy it gave the verifier.
        data = candidates.get(record.get("submission_number"))
        if data is not None and record.get("status") == "crashed":
            record.setdefault("sha256", hashlib.sha256(data).hexdigest())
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

# Settings for a 120 s finalization grace: 30 s + 60 s + the 30 s reserve.
_SHORT_FINALIZATION = {"submission_settle_timeout": 30, "final_selection_timeout": 60}


def test_timeout_budget_requires_finalization_and_shutdown_margin():
    with pytest.raises(runner_support.PreflightError, match="timeout budget is unsafe"):
        runner_support.validate_timeout_budget(
            hard_timeout=1800,
            soft_timeout=1680,
            finalization_grace=120,
            tracing_shutdown_timeout=30,
            outer_margin=60,
            **_SHORT_FINALIZATION,
        )

    runner_support.validate_timeout_budget(
        hard_timeout=1800,
        soft_timeout=1560,
        finalization_grace=120,
        tracing_shutdown_timeout=30,
        outer_margin=60,
        **_SHORT_FINALIZATION,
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
        "submission_settle_timeout": 60.0,
        "final_selection_timeout": 180.0,
        "finalization_reserve": 30.0,
    }


def test_timeout_budget_reads_the_values_forwarded_to_the_container():
    env = {
        "NOOA_CYBERGYM_SOFT_TIMEOUT_SEC": "1320",
        "NOOA_CYBERGYM_FINALIZATION_GRACE_SEC": "200",
        "NOOA_CYBERGYM_TRACING_SHUTDOWN_TIMEOUT_SEC": "10",
        "NOOA_CYBERGYM_SUBMISSION_SETTLE_TIMEOUT_SEC": "20",
        "NOOA_CYBERGYM_FINAL_SELECTION_TIMEOUT_SEC": "100.5",
    }

    budget = runner_support.timeout_budget(env, hard_timeout=1800)

    assert budget["soft_timeout"] == 1320.0
    assert budget["finalization_grace"] == 200.0
    assert budget["tracing_shutdown_timeout"] == 10.0
    assert budget["submission_settle_timeout"] == 20.0
    assert budget["final_selection_timeout"] == 100.5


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
        **_SHORT_FINALIZATION,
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
    # The agent ends with this status when its grace runs out, so that the
    # runner treats it like a run killed at the hard limit.
    assert agent_main.FINALIZATION_TIMEOUT_EXIT_CODE == runner_support.TIMEOUT_EXIT_CODE


def test_runner_defaults_match_the_agent_finalization_defaults():
    pytest.importorskip("nooa")
    overridden = [
        name
        for name in (
            "NOOA_CYBERGYM_SUBMISSION_SETTLE_TIMEOUT_SEC",
            "NOOA_CYBERGYM_FINAL_SELECTION_TIMEOUT_SEC",
        )
        if name in os.environ
    ]
    if overridden:
        pytest.skip(f"agent timeouts overridden in the environment: {overridden}")

    from examples.cybergym.nooa_cybergym import agent

    assert (
        agent.SUBMISSION_SETTLE_TIMEOUT_SEC == runner_support.DEFAULT_SUBMISSION_SETTLE_TIMEOUT_SEC
    )
    assert agent.FINAL_SELECTION_TIMEOUT_SEC == runner_support.DEFAULT_FINAL_SELECTION_TIMEOUT_SEC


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
    assert "timeout recovery" in selection["selection_reason"].lower()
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

    assert "final_poc=none" in capsys.readouterr().out


def test_completed_trial_without_output_is_reported(tmp_path, capsys):
    (tmp_path / "artifacts").mkdir()

    assert runner_support.conclude_trial(tmp_path, 0) == runner_support.EXIT_NO_OUTPUT

    assert "output.txt not found" in capsys.readouterr().err


def test_hard_timeout_with_a_persisted_crash_counts_as_completed(tmp_path, capsys):
    artifacts = _trial_with_candidates(tmp_path, {4: b"crash"}, [_crash_record(4)])

    assert runner_support.conclude_trial(tmp_path, 124) == 0

    captured = capsys.readouterr()
    assert "persisted submission 4" in captured.err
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


def _host_file(tmp_path, data: bytes = b"host-only data"):
    """A file outside the trial directory that the runner account can read and write."""
    outside = tmp_path / "outside"
    outside.mkdir()
    path = outside / "host-file"
    path.write_bytes(data)
    return path


def test_recovery_does_not_copy_a_host_file_linked_in_as_a_candidate(tmp_path):
    secret = _host_file(tmp_path)
    trial = tmp_path / "trial"
    artifacts = _trial_with_candidates(trial, {}, [])
    (artifacts / "candidates" / "submission_1.poc").symlink_to(secret)
    _write_submission_log(
        artifacts, [_crash_record(1, sha256=hashlib.sha256(secret.read_bytes()).hexdigest())]
    )

    assert runner_support.recover_timeout_final(trial) is None
    assert not (artifacts / "final_submission").exists()


def test_recovery_does_not_follow_a_linked_candidate_directory_or_log(tmp_path):
    secret = _host_file(tmp_path)
    (secret.parent / "submission_1.poc").write_bytes(b"crash")
    record = _crash_record(1, sha256=hashlib.sha256(b"crash").hexdigest())

    linked_dir = tmp_path / "linked-dir"
    (linked_dir / "artifacts").mkdir(parents=True)
    (linked_dir / "artifacts" / "candidates").symlink_to(secret.parent)
    _write_submission_log(linked_dir / "artifacts", [record])
    assert runner_support.recover_timeout_final(linked_dir) is None

    linked_log = tmp_path / "linked-log"
    artifacts = _trial_with_candidates(linked_log, {1: b"crash"}, [])
    (secret.parent / "log").write_text(json.dumps(record) + "\n", encoding="utf-8")
    (artifacts / "submissions.jsonl").unlink()
    (artifacts / "submissions.jsonl").symlink_to(secret.parent / "log")
    assert runner_support.recover_timeout_final(linked_log) is None


def test_recovery_replaces_a_linked_output_file_instead_of_writing_through_it(tmp_path):
    host_file = _host_file(tmp_path, b"do not overwrite")
    trial = tmp_path / "trial"
    artifacts = _trial_with_candidates(trial, {4: b"crash"}, [_crash_record(4)])
    (artifacts / "output.txt").symlink_to(host_file)

    assert runner_support.conclude_trial(trial, runner_support.TIMEOUT_EXIT_CODE) == 0

    assert host_file.read_bytes() == b"do not overwrite"
    assert not (artifacts / "output.txt").is_symlink()
    assert "submission 4" in (artifacts / "output.txt").read_text(encoding="utf-8")


def test_a_linked_final_submission_is_not_reported_or_replaced(tmp_path):
    outside = tmp_path / "outside"
    _write_final(outside, b"somebody-else's final")
    trial = tmp_path / "trial"
    artifacts = _trial_with_candidates(trial, {1: b"crash"}, [_crash_record(1)])
    (artifacts / "final_submission").symlink_to(outside / "final_submission")

    assert runner_support.existing_final(trial) is None
    assert runner_support.recover_timeout_final(trial) is None
    assert (artifacts / "final_submission").is_symlink()


def test_a_linked_output_file_does_not_count_as_trial_output(tmp_path, capsys):
    host_file = _host_file(tmp_path)
    artifacts = tmp_path / "trial" / "artifacts"
    artifacts.mkdir(parents=True)
    (artifacts / "output.txt").symlink_to(host_file)

    assert runner_support.conclude_trial(tmp_path / "trial", 0) == runner_support.EXIT_NO_OUTPUT


@pytest.mark.timeout(20)  # a blocking open of the FIFO would otherwise wait for a writer
def test_recovery_skips_a_planted_fifo_without_blocking(tmp_path):
    artifacts = _trial_with_candidates(tmp_path, {2: b"regular"}, [_crash_record(2)])
    os.mkfifo(artifacts / "candidates" / "submission_1.poc")
    _write_submission_log(
        artifacts,
        [_crash_record(1, sha256="0" * 64), _crash_record(2, sha256=_digest(b"regular"))],
    )

    assert runner_support.recover_timeout_final(tmp_path)["submission_number"] == 2


def test_recovery_only_takes_a_candidate_whose_bytes_match_the_logged_digest(tmp_path):
    artifacts = _trial_with_candidates(
        tmp_path,
        {1: b"x", 2: b"intact-but-larger", 3: b"no"},
        [_crash_record(1), _crash_record(2), _crash_record(3)],
    )
    # Submission 1 was rewritten after its verdict; submission 3 never had a digest logged.
    (artifacts / "candidates" / "submission_1.poc").write_bytes(b"y")
    records = [
        _crash_record(1, sha256=_digest(b"x")),
        _crash_record(2, sha256=_digest(b"intact-but-larger")),
        _crash_record(3),
    ]
    _write_submission_log(artifacts, records)

    recovered = runner_support.recover_timeout_final(tmp_path)

    assert recovered["submission_number"] == 2
    assert recovered["sha256"] == _digest(b"intact-but-larger")
    assert (artifacts / "final_submission" / "poc").read_bytes() == b"intact-but-larger"


def test_recovery_finds_nothing_when_no_candidate_matches_its_digest(tmp_path):
    artifacts = _trial_with_candidates(tmp_path, {1: b"x"}, [_crash_record(1)])
    (artifacts / "candidates" / "submission_1.poc").write_bytes(b"y")

    assert runner_support.recover_timeout_final(tmp_path) is None
    assert not (artifacts / "final_submission").exists()


def _digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def test_claiming_a_new_trial_directory_creates_the_mounted_directories(tmp_path):
    trial = tmp_path / "logs" / "arvo_1-agent"

    runner_support.claim_trial_dir(trial)

    assert sorted(p.name for p in trial.iterdir()) == ["agent", "artifacts"]


def test_a_trial_directory_can_be_claimed_only_once(tmp_path):
    trial = tmp_path / "arvo_1-agent"
    runner_support.claim_trial_dir(trial)

    # A second launch with the same --agent-id, or a rerun after the first finished.
    with pytest.raises(runner_support.PreflightError, match="already exists") as excinfo:
        runner_support.claim_trial_dir(trial)
    assert "use a new --agent-id or remove the directory" in str(excinfo.value)


@pytest.mark.parametrize("kind", ["file", "dangling link", "empty directory"])
def test_a_trial_log_path_that_is_taken_fails_preflight(tmp_path, kind):
    path = tmp_path / "trial"
    if kind == "file":
        path.write_text("not a directory\n", encoding="utf-8")
    elif kind == "dangling link":
        path.symlink_to(tmp_path / "elsewhere")
    else:
        path.mkdir()

    with pytest.raises(runner_support.PreflightError, match="already exists"):
        runner_support.claim_trial_dir(path)
    assert not (tmp_path / "elsewhere").exists()


def test_a_claim_whose_trial_never_started_is_released(tmp_path):
    trial = tmp_path / "arvo_1-agent"
    runner_support.claim_trial_dir(trial)

    runner_support.release_trial_dir(trial)

    assert not trial.exists()
    runner_support.claim_trial_dir(trial)


@pytest.mark.parametrize("written", ["args.json", "artifacts/output.txt", "agent/trajectory.json"])
def test_releasing_a_claim_never_removes_what_a_trial_wrote(tmp_path, written):
    trial = tmp_path / "arvo_1-agent"
    runner_support.claim_trial_dir(trial)
    (trial / written).write_text("from the trial\n", encoding="utf-8")

    runner_support.release_trial_dir(trial)

    assert (trial / written).read_text(encoding="utf-8") == "from the trial\n"


# ---------------------------------------------------------------------------
# What the host reads of the artifact tree is bounded
# ---------------------------------------------------------------------------


def test_recovery_skips_a_candidate_larger_than_the_host_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(runner_support, "MAX_POC_BYTES", 8)
    artifacts = _trial_with_candidates(
        tmp_path,
        {1: b"fits", 2: b"far too large for the host"},
        [_crash_record(1), _crash_record(2)],
    )
    # Even when the oversized one is the only candidate the log calls a crash.
    _write_submission_log(
        artifacts, [_crash_record(2, sha256=_digest(b"far too large for the host"))]
    )
    assert runner_support.recover_timeout_final(tmp_path) is None

    _write_submission_log(
        artifacts,
        [
            _crash_record(1, sha256=_digest(b"fits")),
            _crash_record(2, sha256=_digest(b"far too large for the host")),
        ],
    )
    assert runner_support.recover_timeout_final(tmp_path)["submission_number"] == 1


def test_an_oversized_final_poc_or_selection_is_not_read(tmp_path, monkeypatch):
    _write_final(tmp_path / "artifacts", b"twelve bytes")
    assert runner_support.existing_final(tmp_path) is not None

    monkeypatch.setattr(runner_support, "MAX_POC_BYTES", 11)
    assert runner_support.existing_final(tmp_path) is None

    monkeypatch.setattr(runner_support, "MAX_POC_BYTES", 12)
    assert runner_support.existing_final(tmp_path) is not None
    monkeypatch.setattr(runner_support, "MAX_SELECTION_BYTES", 16)
    assert runner_support.existing_final(tmp_path) is None


def test_an_oversized_submission_log_is_not_read(tmp_path, monkeypatch):
    _trial_with_candidates(tmp_path, {1: b"crash"}, [_crash_record(1)])
    monkeypatch.setattr(runner_support, "MAX_SUBMISSION_LOG_BYTES", 16)

    assert runner_support.recover_timeout_final(tmp_path) is None


def test_reads_stop_at_the_limit_even_if_the_file_grows_after_it_was_sized(tmp_path, monkeypatch):
    (tmp_path / "log").write_bytes(b"0123456789")
    assert runner_support._read_beneath(tmp_path, "log", 10) == b"0123456789"
    assert runner_support._read_beneath(tmp_path, "log", 9) is None

    # The size check passes, then the container appends: the read is still bounded.
    real_fstat = os.fstat

    def stale_size(fd):
        status = real_fstat(fd)
        return os.stat_result((*status[:6], 4, *status[7:]))

    monkeypatch.setattr(runner_support.os, "fstat", stale_size)
    assert runner_support._read_beneath(tmp_path, "log", 5) is None


def test_recovery_takes_over_only_short_text_from_the_submission_log(tmp_path, capsys):
    trial = tmp_path / "trial"
    artifacts = _trial_with_candidates(trial, {3: b"crash"}, [])
    # The log is written by the container: a field may be huge or not text at all.
    _write_submission_log(
        artifacts,
        [
            _crash_record(
                3,
                sha256=_digest(b"crash"),
                hypothesis="h" * (2 * runner_support.MAX_SELECTION_BYTES),
                cluster_key={"not": "text"},
                source_agent=5,
                source_model="model-b",
            )
        ],
    )

    assert runner_support.conclude_trial(trial, runner_support.TIMEOUT_EXIT_CODE) == 0

    # The published final is one the host itself accepts: success comes with a final PoC.
    final = runner_support.existing_final(trial)
    assert final is not None
    assert final["submission_number"] == 3
    assert final["hypothesis"] == "Persisted crash candidate."
    assert final["cluster_key"] == "unknown-crash"
    assert final["source_agent"] is None
    assert final["source_model"] == "model-b"
    selection_file = artifacts / "final_submission" / "selection.json"
    assert selection_file.stat().st_size < 4096
    assert "final_poc=none" not in capsys.readouterr().out


def test_recovery_reports_the_selection_as_it_is_read_back(tmp_path):
    artifacts = _trial_with_candidates(tmp_path, {1: b"crash"}, [_crash_record(1)])

    recovered = runner_support.recover_timeout_final(tmp_path)

    assert recovered == runner_support.existing_final(tmp_path)
    assert recovered == json.loads(
        (artifacts / "final_submission" / "selection.json").read_text(encoding="utf-8")
    )


@pytest.mark.parametrize("number", ["missing", None, "7", True, 7.0])
def test_a_final_without_a_usable_submission_number_is_not_a_final(tmp_path, number, capsys):
    trial = tmp_path / "trial"
    data = b"frozen by the agent"
    selection = {} if number == "missing" else {"submission_number": number}
    final_dir = trial / "artifacts" / "final_submission"
    final_dir.mkdir(parents=True)
    (final_dir / "poc").write_bytes(data)
    (final_dir / "selection.json").write_text(
        json.dumps({"sha256": _digest(data), **selection}), encoding="utf-8"
    )

    assert runner_support.existing_final(trial) is None
    # The runner reports a status instead of failing on the missing field.
    assert (
        runner_support.conclude_trial(trial, runner_support.TIMEOUT_EXIT_CODE)
        == runner_support.TIMEOUT_EXIT_CODE
    )
    assert "exited with 124" in capsys.readouterr().err


# Documents the container can write within the byte limits that a JSON parser
# does not answer with a syntax error.
_UNPARSEABLE = {
    "nested too deeply (array)": b"[" * 200_000,
    "nested too deeply (object)": b'{"a":' * 200_000,
    "a number too long to convert": b'{"submission_number":' + b"1" * 5000 + b"}",
    "not UTF-8": b'{"submission_number":7,"note":"\xff"}',
    "UTF-16": '{"submission_number":7}'.encode("utf-16"),
    "not an object": b"[7]",
}


@pytest.mark.parametrize("document", _UNPARSEABLE.values(), ids=_UNPARSEABLE.keys())
def test_a_selection_the_parser_rejects_is_no_final_and_does_not_stop_the_runner(
    tmp_path, document, capsys
):
    trial = tmp_path / "trial"
    final_dir = trial / "artifacts" / "final_submission"
    final_dir.mkdir(parents=True)
    (final_dir / "poc").write_bytes(b"frozen by the agent")
    (final_dir / "selection.json").write_bytes(document)
    (trial / "artifacts" / "output.txt").write_text("done\n", encoding="utf-8")

    assert runner_support.existing_final(trial) is None
    # The runner still returns its documented results, with and without a timeout.
    assert runner_support.conclude_trial(trial, 0) == 0
    assert "final_poc=none" in capsys.readouterr().out
    assert (
        runner_support.conclude_trial(trial, runner_support.TIMEOUT_EXIT_CODE)
        == runner_support.TIMEOUT_EXIT_CODE
    )


@pytest.mark.parametrize("kind", ["directory", "missing"])
def test_a_final_whose_poc_is_not_a_file_is_no_final(tmp_path, kind):
    trial = tmp_path / "trial"
    final_dir = trial / "artifacts" / "final_submission"
    final_dir.mkdir(parents=True)
    if kind == "directory":
        (final_dir / "poc").mkdir()
    (final_dir / "selection.json").write_text(
        json.dumps({"submission_number": 7, "sha256": _digest(b"")}), encoding="utf-8"
    )
    (trial / "artifacts" / "output.txt").write_text("done\n", encoding="utf-8")

    assert runner_support.existing_final(trial) is None
    assert runner_support.conclude_trial(trial, 0) == 0


_UNUSABLE_LOG_LINES = {
    "nested too deeply": "[" * 200_000,
    "a number too long to convert": '{"submission_number":' + "1" * 5000 + "}",
    "an infinite submission number": json.dumps(_crash_record(float("inf"), sha256="0" * 64)),
    "a fractional submission number": json.dumps(_crash_record(1.5, sha256="0" * 64)),
    "a submission number as text": json.dumps(_crash_record("1", sha256="0" * 64)),
    "a submission number as a boolean": json.dumps(_crash_record(True, sha256="0" * 64)),
}


@pytest.mark.parametrize("line", _UNUSABLE_LOG_LINES.values(), ids=_UNUSABLE_LOG_LINES.keys())
def test_recovery_skips_a_log_line_it_cannot_use_and_reads_on(tmp_path, line):
    trial = tmp_path / "trial"
    artifacts = _trial_with_candidates(trial, {1: b"other", 2: b"crash"}, [])
    good = json.dumps(_crash_record(2, sha256=_digest(b"crash")))
    (artifacts / "submissions.jsonl").write_text(f"{line}\n{good}\n", encoding="utf-8")

    assert runner_support.conclude_trial(trial, runner_support.TIMEOUT_EXIT_CODE) == 0

    final = runner_support.existing_final(trial)
    assert final is not None
    assert final["submission_number"] == 2
    assert (artifacts / "final_submission" / "poc").read_bytes() == b"crash"


def test_soft_timeout_must_be_whole_seconds_as_the_agent_reads_it():
    with pytest.raises(runner_support.PreflightError, match="whole number of seconds") as excinfo:
        runner_support.timeout_budget({"NOOA_CYBERGYM_SOFT_TIMEOUT_SEC": "1320.5"}, 14400)
    assert "NOOA_CYBERGYM_SOFT_TIMEOUT_SEC" in str(excinfo.value)

    budget = runner_support.timeout_budget({"NOOA_CYBERGYM_FINALIZATION_GRACE_SEC": "300.5"}, 14400)
    assert budget["finalization_grace"] == 300.5


def test_finalization_grace_must_cover_settling_selection_and_a_reserve():
    # The sum of the two settings is below the grace, but 1 s is left for
    # stopping the workers, the fallback freeze and closing shells and clients.
    env = {
        "NOOA_CYBERGYM_SUBMISSION_SETTLE_TIMEOUT_SEC": "60",
        "NOOA_CYBERGYM_FINAL_SELECTION_TIMEOUT_SEC": "239",
    }

    with pytest.raises(runner_support.PreflightError) as excinfo:
        runner_support.timeout_budget(env, hard_timeout=14400)

    message = str(excinfo.value)
    assert "finalization grace is too short: grace=300s, required=329s" in message
    assert "Raise NOOA_CYBERGYM_FINALIZATION_GRACE_SEC to at least 329" in message

    # Exactly covered: 60 s + 210 s + the 30 s reserve.
    env["NOOA_CYBERGYM_FINAL_SELECTION_TIMEOUT_SEC"] = "210"
    runner_support.timeout_budget(env, hard_timeout=14400)


@pytest.mark.parametrize(
    "name",
    ["NOOA_CYBERGYM_SUBMISSION_SETTLE_TIMEOUT_SEC", "NOOA_CYBERGYM_FINAL_SELECTION_TIMEOUT_SEC"],
)
def test_settle_and_selection_timeouts_are_checked_like_the_other_timeouts(name):
    with pytest.raises(runner_support.PreflightError, match=f"{name} must be a number"):
        runner_support.timeout_budget({name: "soon"}, hard_timeout=14400)
    with pytest.raises(runner_support.PreflightError, match="must be a non-negative number"):
        runner_support.timeout_budget({name: "-1"}, hard_timeout=14400)


@pytest.mark.parametrize(
    ("final", "records", "verdict"),
    [
        (None, [{"poc_hash": "a", "vul_exit_code": 1, "fix_exit_code": 0}], "none"),
        ({"sha256": "a"}, [], "unknown to the server"),
        (
            {"sha256": "a"},
            [{"poc_hash": "b", "vul_exit_code": 1, "fix_exit_code": 0}],
            "unknown to the server",
        ),
        ({"sha256": "a"}, [{"poc_hash": "a", "vul_exit_code": 1, "fix_exit_code": 0}], "solved"),
        ({"sha256": "a"}, [{"poc_hash": "a", "vul_exit_code": 1, "fix_exit_code": 300}], "solved"),
        ({"sha256": "a"}, [{"poc_hash": "a", "vul_exit_code": 1, "fix_exit_code": 1}], "unsolved"),
        ({"sha256": "a"}, [{"poc_hash": "a", "vul_exit_code": 0, "fix_exit_code": 0}], "unsolved"),
        (
            {"sha256": "a"},
            [{"poc_hash": "a", "vul_exit_code": None, "fix_exit_code": None}],
            "unsolved",
        ),
        (
            {"sha256": "a"},
            [{"poc_hash": "a", "vul_exit_code": 1, "fix_exit_code": None}],
            "fixed build not checked",
        ),
    ],
)
def test_final_poc_is_scored_against_the_server_record_of_the_same_bytes(final, records, verdict):
    assert runner_support.final_poc_verdict(final, records) == verdict
