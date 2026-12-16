# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compare benchmark artifacts, requiring the same source commit and test identities."""

from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    documents = [json.loads(path.read_text()) for path in sorted(args.input.rglob("summary.json"))]
    if not documents:
        parser.error("no summary.json artifacts found")
    serial = [
        run for doc in documents for run in doc["runs"] if run["workers"] == 0 and run["valid"]
    ]
    if not serial:
        parser.error("a successful serial baseline (workers=0) is required")
    digest = serial[0]["junit"]["manifest_sha256"]
    baseline_seconds = statistics.median(run["wall_seconds"] for run in serial)
    commits = {doc["commit"] for doc in documents}
    valid = len(commits) == 1
    groups = defaultdict(list)
    lines = [
        "# Pytest parallel benchmark",
        "",
        f"Commits: {', '.join(sorted(commits))}",
        f"Serial median: {baseline_seconds:.2f}s",
        "",
        "| Workers | Scheduler | Valid / runs | Median s | Min–max s | Speedup |",
        "|---:|---|---:|---:|---|---:|",
    ]
    for doc in documents:
        for run in doc["runs"]:
            run["parity"] = run["junit"]["manifest_sha256"] == digest
            run["qualifies"] = run["valid"] and run["parity"]
            valid = valid and run["qualifies"]
            groups[run["workers"], run["scheduler"]].append(run)
    for (workers, scheduler), runs in sorted(groups.items()):
        durations = [run["wall_seconds"] for run in runs if run["qualifies"]]
        if durations:
            median = statistics.median(durations)
            lines.append(
                f"| {workers} | {scheduler} | {len(durations)} / {len(runs)} | "
                f"{median:.2f} | {min(durations):.2f}–{max(durations):.2f} | "
                f"{baseline_seconds / median:.2f}× |"
            )
        else:
            lines.append(f"| {workers} | {scheduler} | 0 / {len(runs)} | — | — | — |")
    lines += ["", "Every qualifying run must have the same complete test list and source commit."]
    for doc in documents:
        for run in doc["runs"]:
            if not run["qualifies"]:
                lines.append(
                    f"Invalid: {run['name']}; exit={run['exit_code']}; "
                    f"tests={run['junit']['tests']}; collection parity={run['parity']}."
                )
    args.output.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
