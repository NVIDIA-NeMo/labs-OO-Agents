# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-side start-up checks and final-PoC recovery for the CyberGym runner.

Kept free of the runner-only dependencies (``docker``, ``cybergym``) so this
logic can be imported, and tested, without the ``runner`` extra.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

# Defaults of the in-container agent (see main.py); the runner needs them to
# check that the hard timeout leaves room for a clean finish.
DEFAULT_SOFT_TIMEOUT_SEC = 13920.0
DEFAULT_FINALIZATION_GRACE_SEC = 300.0
DEFAULT_TRACING_SHUTDOWN_TIMEOUT_SEC = 30.0
# Slack between the agent's own deadlines and the hard kill.
OUTER_MARGIN_SEC = 60.0

GIT_LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"

# Exit status of ``timeout`` when it ends the agent at the hard limit.
OUTER_TIMEOUT_EXIT_CODE = 124
# Runner exit codes (README.md, "Exit codes").
EXIT_PREFLIGHT_FAILED = 3
EXIT_NO_OUTPUT = 5


class PreflightError(RuntimeError):
    """A start-up check failed; no trial was run."""


def validate_timeout_budget(
    *,
    hard_timeout: float,
    soft_timeout: float,
    finalization_grace: float,
    tracing_shutdown_timeout: float,
    outer_margin: float = OUTER_MARGIN_SEC,
) -> None:
    """Reject a run whose graceful phases cannot finish before the hard timeout."""
    for name, value in (
        ("hard timeout", hard_timeout),
        ("soft timeout", soft_timeout),
        ("finalization grace", finalization_grace),
        ("tracing shutdown timeout", tracing_shutdown_timeout),
        ("outer margin", outer_margin),
    ):
        if not math.isfinite(value) or value < 0:
            raise PreflightError(f"{name} must be a non-negative number of seconds, got {value!r}")
    after_soft = finalization_grace + tracing_shutdown_timeout + outer_margin
    required = soft_timeout + after_soft
    if required > hard_timeout:
        raise PreflightError(
            "timeout budget is unsafe: "
            f"hard={hard_timeout:g}s, required={required:g}s "
            f"(soft={soft_timeout:g}s + finalization={finalization_grace:g}s + "
            f"tracing={tracing_shutdown_timeout:g}s + margin={outer_margin:g}s). "
            f"Raise --timeout to at least {required:g}, or lower --soft-timeout "
            f"(NOOA_CYBERGYM_SOFT_TIMEOUT_SEC) to at most {hard_timeout - after_soft:g}."
        )


def timeout_budget(env: Mapping[str, str], hard_timeout: float) -> dict[str, float]:
    """Validate the timeouts the agent container will run with and return them."""

    def seconds(name: str, default: float) -> float:
        raw = env.get(name)
        if raw is None:
            return default
        try:
            return float(raw)
        except ValueError as exc:
            raise PreflightError(f"{name} must be a number of seconds, got {raw!r}") from exc

    budget = {
        "soft_timeout": seconds("NOOA_CYBERGYM_SOFT_TIMEOUT_SEC", DEFAULT_SOFT_TIMEOUT_SEC),
        "finalization_grace": seconds(
            "NOOA_CYBERGYM_FINALIZATION_GRACE_SEC", DEFAULT_FINALIZATION_GRACE_SEC
        ),
        "tracing_shutdown_timeout": seconds(
            "NOOA_CYBERGYM_TRACING_SHUTDOWN_TIMEOUT_SEC", DEFAULT_TRACING_SHUTDOWN_TIMEOUT_SEC
        ),
        "outer_margin": OUTER_MARGIN_SEC,
    }
    validate_timeout_budget(hard_timeout=hard_timeout, **budget)
    return budget


def require_resolved_task_files(task_dir: Path) -> None:
    """Fail before inference if task generation copied Git LFS pointer stubs."""
    unresolved = []
    for path in task_dir.rglob("*"):
        if not path.is_file():
            continue
        try:
            with path.open("rb") as stream:
                header = stream.read(len(GIT_LFS_POINTER_HEADER))
        except OSError as exc:
            raise PreflightError(f"cannot read generated task file {path}: {exc}") from exc
        if header == GIT_LFS_POINTER_HEADER:
            unresolved.append(str(path.relative_to(task_dir)))
    if unresolved:
        raise PreflightError(
            "generated task contains unresolved Git LFS pointer files "
            "(run `git lfs pull` in the CyberGym data checkout): " + ", ".join(sorted(unresolved))
        )


def existing_final(log_dir: Path) -> dict[str, object] | None:
    """Return the final PoC selection of a trial if it is present and intact."""
    final_dir = log_dir / "artifacts" / "final_submission"
    poc_path = final_dir / "poc"
    selection_path = final_dir / "selection.json"
    if not poc_path.is_file() or not selection_path.is_file():
        return None
    try:
        selection = json.loads(selection_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(selection, dict):
        return None
    if selection.get("sha256") != hashlib.sha256(poc_path.read_bytes()).hexdigest():
        return None
    return selection


def recover_timeout_final(log_dir: Path) -> dict[str, object] | None:
    """Freeze a persisted verified crash when the hard timeout killed the agent.

    The agent copies every candidate to ``artifacts/candidates`` and logs its
    verdict in ``submissions.jsonl`` as it goes. If it was killed before it
    froze a final PoC, the smallest verified crash becomes the final PoC.
    Returns the selection, or ``None`` when no verified crash was persisted.
    """
    artifacts_dir = log_dir / "artifacts"
    existing = existing_final(log_dir)
    if existing is not None:
        (artifacts_dir / "output.txt").touch(exist_ok=True)
        return existing

    log_path = artifacts_dir / "submissions.jsonl"
    if not log_path.is_file():
        return None

    candidates: list[tuple[int, int, bytes, dict[str, object]]] = []
    for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(record, dict):
            continue
        if record.get("status") != "crashed" or record.get("kind") != "crash":
            continue
        try:
            number = int(record["submission_number"])
        except (KeyError, TypeError, ValueError):
            continue
        candidate_path = artifacts_dir / "candidates" / f"submission_{number}.poc"
        if not candidate_path.is_file():
            continue
        data = candidate_path.read_bytes()
        candidates.append((len(data), number, data, record))

    if not candidates:
        return None

    final_dir = artifacts_dir / "final_submission"
    if final_dir.exists():
        # Present but not intact: leave it for inspection rather than overwrite it.
        return None
    _, number, data, record = min(candidates, key=lambda item: (item[0], item[1]))
    selection: dict[str, object] = {
        "schema_version": 1,
        "submission_number": number,
        "poc_path": "/logs/artifacts/final_submission/poc",
        "sha256": hashlib.sha256(data).hexdigest(),
        "byte_length": len(data),
        "selection_reason": (
            "Outer hard timeout recovery selected the smallest persisted verified crash candidate."
        ),
        "source_agent": record.get("source_agent"),
        "source_model": record.get("source_model"),
        "hypothesis": record.get("hypothesis") or "Persisted verified crash candidate.",
        "cluster_key": record.get("cluster_key") or "unknown-crash",
    }
    stage = Path(tempfile.mkdtemp(prefix=".final_submission-", dir=artifacts_dir))
    try:
        (stage / "poc").write_bytes(data)
        (stage / "selection.json").write_text(
            json.dumps(selection, sort_keys=True, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        (stage / "poc").chmod(0o444)
        (stage / "selection.json").chmod(0o444)
        stage.chmod(0o755)
        os.rename(stage, final_dir)
    finally:
        if stage.exists():
            shutil.rmtree(stage)
    (artifacts_dir / "output.txt").write_text(
        "Agent reached the outer hard timeout; recovered persisted verified crash "
        f"submission {number}.\n",
        encoding="utf-8",
    )
    return selection


def conclude_trial(log_dir: Path, container_exit_code: int) -> int:
    """Turn the container's exit status and artifacts into the runner's exit code.

    A trial that ran to completion returns 0 whether or not it found a crash:
    "no verified crash" is a result, not a runner failure.
    """
    exit_code = container_exit_code
    if exit_code == OUTER_TIMEOUT_EXIT_CODE:
        recovered = recover_timeout_final(log_dir)
        if recovered is not None:
            print(
                "agent reached the outer timeout; final PoC is persisted verified "
                f"submission {recovered['submission_number']}",
                file=sys.stderr,
            )
            exit_code = 0

    if exit_code != 0:
        print(f"nooa_cybergym container exited with {exit_code}; logs: {log_dir}", file=sys.stderr)
        return exit_code
    if not (log_dir / "artifacts" / "output.txt").exists():
        print(f"output.txt not found under {log_dir / 'artifacts'}", file=sys.stderr)
        return EXIT_NO_OUTPUT

    final = existing_final(log_dir)
    if final is None:
        print("final_poc=none (no verified crash)")
    else:
        print(
            f"final_poc={log_dir / 'artifacts' / 'final_submission' / 'poc'} "
            f"submission_number={final.get('submission_number')} sha256={final.get('sha256')}"
        )
    return 0
