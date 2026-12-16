# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark the unchanged CI test selection with sequential xdist configurations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def junit_summary(path: Path) -> dict:
    if not path.exists():
        return {"tests": 0, "failures": [], "errors": [], "skipped": 0, "manifest_sha256": None}
    cases = list(ET.parse(path).getroot().iter("testcase"))
    identities = sorted((case.get("classname", ""), case.get("name", "")) for case in cases)
    return {
        "tests": len(cases),
        "unique_tests": len(set(identities)),
        "failures": [
            [case.get("classname"), case.get("name")]
            for case in cases
            if case.find("failure") is not None
        ],
        "errors": [
            [case.get("classname"), case.get("name")]
            for case in cases
            if case.find("error") is not None
        ],
        "skipped": sum(case.find("skipped") is not None for case in cases),
        "manifest_sha256": hashlib.sha256(json.dumps(identities).encode()).hexdigest(),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, nargs="+", default=[4, 8, 10, 16])
    parser.add_argument("--scheduler", choices=["load", "worksteal"], default="worksteal")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-junit", type=Path)
    parser.add_argument("--expected-tests", type=int)
    args = parser.parse_args()
    if args.repeats < 1 or any(n < 0 for n in args.workers):
        parser.error("repeats must be positive and worker counts nonnegative")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    baseline = junit_summary(args.baseline_junit) if args.baseline_junit else None
    if baseline and not baseline["tests"]:
        parser.error("baseline JUnit must contain tests")
    metadata = {
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "python": sys.version,
        "platform": platform.platform(),
        "logical_cpus": os.cpu_count(),
        "github_run_id": os.environ.get("GITHUB_RUN_ID"),
        "github_job": os.environ.get("GITHUB_JOB"),
        "started_utc": datetime.now(UTC).isoformat(),
        "baseline": baseline,
        "runs": [],
    }
    summary_path = output / "summary.json"
    for repeat in range(1, args.repeats + 1):
        for workers in args.workers:
            name = f"n{workers}-{args.scheduler}-{repeat}"
            log_path, junit_path = output / f"{name}.log", output / f"{name}.xml"
            if log_path.exists() or junit_path.exists():
                parser.error(f"refusing to overwrite results: {name}")
            command = [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-m",
                "not integration and not stress",
                "-n",
                str(workers),
                "--dist",
                args.scheduler,
                "--max-worker-restart=0",
                "--durations=30",
                f"--junitxml={junit_path}",
            ]
            print(f"Starting {name}; complete pytest output: {log_path}", flush=True)
            started = time.perf_counter()
            with log_path.open("w") as log:
                result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
            elapsed = time.perf_counter() - started
            junit = junit_summary(junit_path)
            parity = (not baseline or junit["manifest_sha256"] == baseline["manifest_sha256"]) and (
                args.expected_tests is None or junit["tests"] == args.expected_tests
            )
            valid = result.returncode == 0 and parity and junit["tests"] > 0
            run = {
                "name": name,
                "workers": workers,
                "scheduler": args.scheduler,
                "repeat": repeat,
                "command": command,
                "wall_seconds": elapsed,
                "exit_code": result.returncode,
                "valid": valid,
                "collection_matches": parity,
                "junit": junit,
            }
            metadata["runs"].append(run)
            summary_path.write_text(json.dumps(metadata, indent=2) + "\n")
            print(
                f"Finished {name}: {elapsed:.2f}s, exit={result.returncode}, "
                f"tests={junit['tests']}, failures={len(junit['failures'])}, "
                f"errors={len(junit['errors'])}, collection_matches={parity}",
                flush=True,
            )
            if workers == 0 and valid and baseline is None:
                baseline = junit
                metadata["baseline"] = baseline
    return 0 if all(run["valid"] for run in metadata["runs"]) else 1


if __name__ == "__main__":
    raise SystemExit(main())
