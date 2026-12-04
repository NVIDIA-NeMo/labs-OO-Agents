# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Public tracing setup, real offline CodeAct and the installed report CLI."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("kind", ["jsonl", "journal"])
def test_exported_codeact_workloads_and_actual_cli(tmp_path, kind):
    """Match diagnostic-on/off workflows across both storage and file backends."""
    fixture = Path(__file__).parent / "fixtures" / "context_diagnostics_workload.py"
    env = {**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"}
    result = subprocess.run(
        [sys.executable, str(fixture), str(tmp_path), kind],
        capture_output=True,
        text=True,
        timeout=150,
        env=env,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    results = json.loads(result.stdout.splitlines()[-1])
    assert len(results) == 32
    selected = next(r for r in results if r["case"] == "recovered" and r["enabled"])
    command = [
        str(Path(sys.executable).parent / "trace-explorer"),
        selected["path"],
        "--context-diagnostics",
    ]
    for suffix in ([], ["--json"]):
        cli = subprocess.run(
            [*command, *suffix], capture_output=True, text=True, timeout=40, env=env
        )
        assert cli.returncode == 0, cli.stdout + cli.stderr
        if suffix:
            report = json.loads(cli.stdout)
            assert report["captures"][0]["metadata_complete"]
            assert len(report["calls"]) == 3
        else:
            assert "collapse create" in cli.stdout and "get" in cli.stdout
            assert "Recorded logical calls" in cli.stdout
        assert "SYNTHETIC-SOURCE-CONTENT" not in cli.stdout
    bad = subprocess.run(
        [*command, "--timeline"], capture_output=True, text=True, timeout=40, env=env
    )
    assert bad.returncode == 2 and "cannot be combined" in bad.stderr
