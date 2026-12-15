# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the standalone commit-to-commit capability A/B runner."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "capability_ab", Path(__file__).resolve().parents[1] / "scripts/capability_ab.py"
)
assert _spec and _spec.loader
capability_ab = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = capability_ab
_spec.loader.exec_module(capability_ab)


def _write_results(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps({"_type": "result", **row}) for row in rows), encoding="utf-8"
    )
    return path


def test_configured_models_prefers_agent_model_matrix(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("agent_models:\n  - model-a\n  - model-b\nmodels:\n  scorer: scorer-model\n")

    assert capability_ab.configured_models(config) == ["model-a", "model-b"]


def test_absolute_config_is_shared_and_relative_config_is_per_tree(tmp_path):
    tree = tmp_path / "tree"
    shared = tmp_path / "shared.yaml"

    assert capability_ab._config_for_tree(shared.resolve(), tree) == shared.resolve()
    assert capability_ab._config_for_tree(Path("tests/config.yaml"), tree) == (
        tree / "tests/config.yaml"
    )


def test_parser_keeps_duplicate_case_ids_separate_by_test(tmp_path):
    path = _write_results(
        tmp_path / "results.jsonl",
        [
            {
                "model": "model-a",
                "test_name": "agent_help",
                "test_case": "shared_001",
                "tier": "stable",
                "run_id": 1,
                "passed": True,
            },
            {
                "model": "model-a",
                "test_name": "agent_no_help",
                "test_case": "shared_001",
                "tier": "stable",
                "run_id": 1,
                "passed": False,
            },
        ],
    )

    arm = capability_ab.parse_results(path, "arm")

    assert len(arm.by_task) == 2
    assert arm.counts() == (1, 2)


def test_task_clustered_bootstrap_reports_uniform_improvement(tmp_path):
    base_rows: list[dict] = []
    head_rows: list[dict] = []
    for task in range(8):
        for run in range(3):
            common = {
                "model": "model-a",
                "test_name": f"test_{task}",
                "test_case": f"case_{task}",
                "tier": "stable",
                "run_id": run + 1,
            }
            base_rows.append({**common, "passed": False})
            head_rows.append({**common, "passed": True})
    base = capability_ab.parse_results(_write_results(tmp_path / "base.jsonl", base_rows), "base")
    head = capability_ab.parse_results(_write_results(tmp_path / "head.jsonl", head_rows), "head")

    stats = capability_ab.bootstrap_comparison(base, head, samples=500, seed=7)

    assert stats["overall"]["delta"] == 1.0
    assert stats["overall"]["delta_ci95"] == [1.0, 1.0]


def test_eval_command_options_are_recorded_in_cache_signature(tmp_path, monkeypatch):
    """A changed run option must not silently reuse an incompatible result."""
    tree = tmp_path / "tree"
    tree.mkdir()
    config = tree / "config.yaml"
    config.write_text("agent_models: [model-a]\n")
    output = tmp_path / "output"
    output.mkdir()
    result_path = output / "prior.noo-eval.jsonl"
    _write_results(
        result_path,
        [
            {
                "model": "model-a",
                "test_name": "test",
                "test_case": "case",
                "tier": "stable",
                "run_id": 1,
                "passed": True,
            }
        ],
    )
    (output / "run.json").write_text("{}")
    called = False

    def fake_run(command, **kwargs):
        nonlocal called
        called = True
        destination = Path(command[command.index("--output-dir") + 1])
        _write_results(
            destination / "fresh.noo-eval.jsonl",
            [{"model": "model-a", "test_name": "test", "test_case": "case", "passed": True}],
        )
        return type("Process", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    capability_ab._run_arm(
        tree,
        label="arm",
        revision="abc",
        config=Path("config.yaml"),
        models=["model-a"],
        runs=3,
        parallel=40,
        output_dir=output,
        limit=None,
        timeout=900,
        test_filter=None,
        no_cache=True,
        trace_files=False,
        reuse=True,
        max_error_rate=0.5,
    )

    assert called, "mismatched signature must execute instead of reusing prior output"
    signature = json.loads((output / "run.json").read_text(encoding="utf-8"))["signature"]
    assert signature["timeout"] == 900
    assert signature["no_cache"] is True
    assert signature["runs"] == 3
    assert signature["parallel"] == 40
    assert signature["models"] == ["model-a"]


@pytest.fixture
def arm_options(tmp_path):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "config.yaml").write_text("agent_models: [model-a]\n", encoding="utf-8")
    return {
        "tree": tree,
        "label": "arm",
        "revision": "abc",
        "config": Path("config.yaml"),
        "models": ["model-a"],
        "runs": 1,
        "parallel": 1,
        "output_dir": tmp_path / "output",
        "limit": None,
        "timeout": None,
        "test_filter": None,
        "no_cache": True,
        "trace_files": False,
        "reuse": True,
        "max_error_rate": 0.5,
    }


def test_rerun_cannot_promote_stale_results(arm_options, monkeypatch):
    output = arm_options["output_dir"]
    output.mkdir()
    _write_results(output / "stale.noo-eval.jsonl", [{"model": "model-a", "passed": True}])
    marker = output / "run.json"
    marker.write_text("{}", encoding="utf-8")
    monkeypatch.setattr(capability_ab, "_run", lambda *a, **kw: None)

    with pytest.raises(capability_ab.CapabilityABError, match="no .noo-eval.jsonl"):
        capability_ab._run_arm(**arm_options)
    assert not marker.exists()


@pytest.mark.parametrize("problem", ["empty", "errors", "missing-model"])
def test_reuse_revalidates_results(arm_options, monkeypatch, problem):
    def fake_run(command, **kwargs):
        destination = Path(command[command.index("--output-dir") + 1])
        _write_results(destination / "fresh.noo-eval.jsonl", [{"model": "model-a", "passed": True}])

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    first = capability_ab._run_arm(**arm_options)
    path = Path(first.result_path)
    if problem == "empty":
        _write_results(path, [])
    elif problem == "errors":
        _write_results(path, [{"model": "model-a", "error_type": "TimeoutError"}])
    else:
        _write_results(path, [{"model": "model-b", "passed": True}])

    def forbidden_run(*args, **kwargs):
        raise AssertionError("matching cache signature should reuse the existing run")

    monkeypatch.setattr(capability_ab, "_run", forbidden_run)
    with pytest.raises(capability_ab.CapabilityABError):
        capability_ab._run_arm(**arm_options)


def test_bootstrap_pairs_only_shared_model_task_cells(tmp_path):
    common = {"model": "shared", "test_name": "test", "test_case": "case", "passed": True}
    base = capability_ab.parse_results(
        _write_results(
            tmp_path / "base.jsonl", [common, {**common, "model": "removed", "passed": False}]
        ),
        "base",
    )
    head = capability_ab.parse_results(_write_results(tmp_path / "head.jsonl", [common]), "head")

    stats = capability_ab.bootstrap_comparison(base, head, samples=100)

    assert stats["overall"]["delta"] == 0.0
    assert stats["overall"]["delta_ci95"] == [0.0, 0.0]


def test_reuse_is_bound_to_recorded_file_and_invalidates_changed_options(arm_options, monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        destination = Path(command[command.index("--output-dir") + 1])
        _write_results(destination / "fresh.noo-eval.jsonl", [{"model": "model-a", "passed": True}])

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    first = capability_ab._run_arm(**arm_options)
    # An unrelated, newer file must not override the marker's named result.
    _write_results(arm_options["output_dir"] / "unrelated.noo-eval.jsonl", [{"model": "wrong"}])
    reused = capability_ab._run_arm(**arm_options)
    assert reused.result_path == first.result_path
    assert reused.reused and not first.reused
    assert len(calls) == 1

    capability_ab._run_arm(**{**arm_options, "timeout": 42})
    assert len(calls) == 2


def test_bootstrap_mixed_tasks_is_seed_stable_and_namespaces_tiers(tmp_path):
    base_rows, head_rows = [], []
    for task in range(12):
        for run in range(3):
            common = {
                "model": "model-a",
                "test_name": f"task-{task}",
                "test_case": "case",
                "tier": "overall",
                "run_id": run + 1,
            }
            base_rows.append({**common, "passed": task % 3 == 0})
            head_rows.append({**common, "passed": task % 2 == 0})
    base = capability_ab.parse_results(_write_results(tmp_path / "base.jsonl", base_rows), "base")
    head = capability_ab.parse_results(_write_results(tmp_path / "head.jsonl", head_rows), "head")
    first = capability_ab.bootstrap_comparison(base, head, samples=500, seed=7)
    second = capability_ab.bootstrap_comparison(base, head, samples=500, seed=7)
    low, high = first["overall"]["delta_ci95"]
    assert low < first["overall"]["delta"] < high
    assert first == second
    assert first["overall"]["tasks"] == 12
    assert first["per_tier"]["overall"]["tasks"] == 12


def test_reused_arms_are_identified_in_report(tmp_path):
    path = _write_results(tmp_path / "results.jsonl", [{"model": "model-a", "passed": True}])
    base = capability_ab.parse_results(path, "base")
    head = capability_ab.parse_results(path, "head")
    base.reused = True
    report = capability_ab.compare(base, head, "base", "head", bootstrap_samples=50)
    assert "baseline: reused; candidate: fresh" in report.markdown
    assert "both arms run fresh" not in report.markdown


def test_run_ab_uses_candidate_config_and_cleans_real_worktrees(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return subprocess.run(
            ["git", *args], cwd=repo, check=True, capture_output=True, text=True
        ).stdout.strip()

    git("init")
    git("config", "user.name", "Test")
    git("config", "user.email", "test@example.com")
    config = repo / "config.yaml"
    config.write_text("agent_models: [candidate-model]\n", encoding="utf-8")
    git("add", ".")
    git("commit", "-m", "candidate")
    candidate = git("rev-parse", "HEAD")
    config.write_text("agent_models: [caller-model]\n", encoding="utf-8")
    trees = []

    def fake_arm(tree, *, models, output_dir, label, **kwargs):
        trees.append(tree)
        assert models == ["candidate-model"]
        output_dir.mkdir(parents=True)
        return capability_ab.parse_results(
            _write_results(
                output_dir / "result.noo-eval.jsonl",
                [{"model": models[0], "test_name": "test", "test_case": "case", "passed": True}],
            ),
            label,
        )

    monkeypatch.setattr(capability_ab, "_prepare_tree", lambda *a, **kw: None)
    monkeypatch.setattr(capability_ab, "_run_arm", fake_arm)
    result = capability_ab.run_ab(
        repo=repo,
        base_ref=candidate,
        head_ref=candidate,
        config=Path("config.yaml"),
        extra_packages=[],
        bootstrap_samples=50,
    )
    assert result.diff.clean
    assert result.report_path.is_file() and result.summary_path.is_file()
    assert len(trees) == 2 and trees[0] != trees[1]
    assert all(not tree.exists() for tree in trees)


@pytest.mark.parametrize("option", ["runs", "parallel", "bootstrap_samples"])
def test_invalid_counts_fail_before_preparing_arms(tmp_path, option):
    with pytest.raises(capability_ab.CapabilityABError, match="must be positive"):
        capability_ab.run_ab(repo=tmp_path, base_ref="base", head_ref="head", **{option: 0})
