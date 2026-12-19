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
    monkeypatch.setattr(
        capability_ab, "_runtime_fingerprint", lambda *a: capability_ab._Fingerprint("test-runtime")
    )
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
    commands = []

    def fake_run(command, **kwargs):
        nonlocal called
        called = True
        commands.append(command)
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
    assert "--no-cache" in commands[0]
    assert commands[0][commands[0].index("--timeout") + 1] == "900"
    signature = json.loads((output / "run.json").read_text(encoding="utf-8"))["signature"]
    assert signature["timeout"] == 900
    assert signature["no_cache"] is True
    assert signature["runs"] == 3
    assert signature["parallel"] == 40
    assert signature["models"] == ["model-a"]


@pytest.fixture
def arm_options(tmp_path, monkeypatch):
    monkeypatch.setattr(
        capability_ab, "_runtime_fingerprint", lambda *a: capability_ab._Fingerprint("test-runtime")
    )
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
    monkeypatch.setenv("GIT_DIR", str(tmp_path / "foreign.git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(tmp_path / "foreign-worktree"))
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*args):
        return capability_ab._git(repo, *args)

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
        output_dir.mkdir(parents=True, exist_ok=True)
        return capability_ab.parse_results(
            _write_results(
                output_dir / "result.noo-eval.jsonl",
                [{"model": models[0], "test_name": "test", "test_case": "case", "passed": True}],
            ),
            label,
        )

    monkeypatch.setattr(capability_ab, "_prepare_tree", lambda *a, **kw: None)
    monkeypatch.setattr(
        capability_ab,
        "_runtime_fingerprint",
        lambda *a, **kw: capability_ab._Fingerprint("test-runtime"),
    )
    monkeypatch.setattr(capability_ab, "_run_arm", fake_arm)
    options = {
        "repo": repo,
        "base_ref": candidate,
        "head_ref": candidate,
        "config": Path("config.yaml"),
        "extra_packages": [],
        "bootstrap_samples": 50,
        "experiment": "same-experiment",
    }
    result = capability_ab.run_ab(**options)
    assert result.diff.clean
    assert result.report_path.is_file() and result.summary_path.is_file()
    assert len(trees) == 2 and trees[0] != trees[1]
    assert all(not tree.exists() for tree in trees)

    original_report = result.report_path.read_bytes()
    original_summary = result.summary_path.read_bytes()
    second = capability_ab.run_ab(**options)
    assert second.report_path != result.report_path
    assert second.summary_path != result.summary_path
    assert second.report_path.parent == second.summary_path.parent

    write_json = capability_ab._write_json_atomic

    def interrupted_write(path, *args, **kwargs):
        if path.name == "summary.json":
            raise OSError("interrupted publication")
        return write_json(path, *args, **kwargs)

    monkeypatch.setattr(capability_ab, "_write_json_atomic", interrupted_write)
    with pytest.raises(OSError, match="interrupted publication"):
        capability_ab.run_ab(**options)
    assert result.report_path.read_bytes() == original_report
    assert result.summary_path.read_bytes() == original_summary
    assert all(not tree.exists() for tree in trees)


@pytest.mark.parametrize("option", ["runs", "parallel", "bootstrap_samples"])
def test_invalid_counts_fail_before_preparing_arms(tmp_path, option):
    with pytest.raises(capability_ab.CapabilityABError, match="must be positive"):
        capability_ab.run_ab(repo=tmp_path, base_ref="base", head_ref="head", **{option: 0})


def test_non_object_json_records_are_ignored(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(
        'null\n[]\n42\n{"_type":"metadata"}\n{"_type":"result","model":"a","passed":true}\n',
        encoding="utf-8",
    )
    assert capability_ab.parse_results(path, "arm").counts() == (1, 1)


def test_bootstrap_does_not_confuse_model_mix_with_improvement(tmp_path):
    def rows(a_count, b_count):
        return [
            {"model": "a", "test_name": "test", "test_case": "case", "passed": True}
        ] * a_count + [
            {"model": "b", "test_name": "test", "test_case": "case", "passed": False}
        ] * b_count

    base = capability_ab.parse_results(_write_results(tmp_path / "base", rows(1, 7)), "base")
    head = capability_ab.parse_results(_write_results(tmp_path / "head", rows(7, 1)), "head")
    stats = capability_ab.bootstrap_comparison(base, head, samples=100)
    assert stats["overall"]["before_rate"] == stats["overall"]["after_rate"] == 0.5
    assert stats["overall"]["delta_ci95"] == [0.0, 0.0]


def test_missing_stable_samples_fail_the_release_hard_gate(tmp_path):
    path = _write_results(
        tmp_path / "results", [{"model": "a", "tier": "frontier", "passed": True}]
    )
    arm = capability_ab.parse_results(path, "arm")
    diff = capability_ab.compare(arm, arm, "base", "head", bootstrap_samples=50)
    assert not diff.hard_gate_passed
    assert "no stable-tier samples" in diff.floor_breach


def test_model_report_labels_paired_estimate_separately_from_raw_change(tmp_path):
    common = {"model": "a", "test_name": "test", "test_case": "shared"}
    base = capability_ab.parse_results(
        _write_results(
            tmp_path / "base",
            [{**common, "passed": True}, {**common, "passed": True}, {**common, "passed": False}],
        ),
        "base",
    )
    head = capability_ab.parse_results(
        _write_results(
            tmp_path / "head",
            [
                *[{**common, "passed": True}] * 3,
                *[{**common, "test_case": "added", "passed": False}] * 3,
            ],
        ),
        "head",
    )
    diff = capability_ab.compare(base, head, "base", "head", bootstrap_samples=50)
    assert "All-sample change" in diff.markdown
    assert "+33.33 pts [+33.33, +33.33]" in diff.markdown
    assert "-16.7" in diff.markdown


def test_uv_environment_is_local_for_arms_but_not_caller_discovery(tmp_path, monkeypatch):
    inherited = str(tmp_path / "caller-venv")
    monkeypatch.setenv("UV_PROJECT_ENVIRONMENT", inherited)
    monkeypatch.setenv("UV_PROJECT", str(tmp_path / "wrong-project"))
    monkeypatch.setenv("UV_WORKING_DIR", str(tmp_path / "wrong-directory"))
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "other-checkout/src"))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "other-python"))
    captured = []

    def fake_run(command, **kwargs):
        captured.append(kwargs["env"])
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(capability_ab.subprocess, "run", fake_run)
    capability_ab._prepare_tree(tmp_path, env_file=None, extra_packages=[])
    assert captured[-1]["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")
    assert "UV_PROJECT" not in captured[-1] and "UV_WORKING_DIR" not in captured[-1]
    assert "PYTHONPATH" not in captured[-1] and "PYTHONHOME" not in captured[-1]
    capability_ab._run(["uv", "run", "--no-sync", "python"], cwd=tmp_path, isolated=True)
    assert captured[-1]["UV_PROJECT_ENVIRONMENT"] == str(tmp_path / ".venv")
    capability_ab._run(["uv", "pip", "freeze"], cwd=tmp_path)
    assert captured[-1]["UV_PROJECT_ENVIRONMENT"] == inherited
    assert "UV_PROJECT" in captured[-1] and "UV_WORKING_DIR" in captured[-1]
    assert "PYTHONPATH" in captured[-1] and "PYTHONHOME" in captured[-1]


def test_credential_copy_rejects_worktree_symlinks(tmp_path, monkeypatch):
    tree = tmp_path / "tree"
    tree.mkdir()
    victim = tmp_path / "victim"
    victim.write_text("original", encoding="utf-8")
    (tree / ".env").symlink_to(victim)
    credentials = tmp_path / "credentials"
    credentials.write_text("TOKEN=example", encoding="utf-8")
    monkeypatch.setattr(capability_ab, "_run", lambda *a, **kw: None)
    with pytest.raises(capability_ab.CapabilityABError, match="credential|symlink"):
        capability_ab._prepare_tree(tree, env_file=credentials, extra_packages=[])
    assert victim.read_text(encoding="utf-8") == "original"


@pytest.mark.parametrize("invalid", [None, [], "", 123])
def test_invalid_marker_paths_trigger_fresh_runs(arm_options, monkeypatch, invalid):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        dest = Path(command[command.index("--output-dir") + 1])
        _write_results(dest / "result.noo-eval.jsonl", [{"model": "model-a", "passed": True}])

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    capability_ab._run_arm(**arm_options)
    marker = arm_options["output_dir"] / "run.json"
    record = json.loads(marker.read_text(encoding="utf-8"))
    record["result"] = invalid
    marker.write_text(json.dumps(record), encoding="utf-8")
    assert not capability_ab._run_arm(**arm_options).reused
    assert len(calls) == 2


def test_runtime_provenance_changes_invalidate_reuse(arm_options, monkeypatch):
    calls = []
    runtime = ["one"]
    monkeypatch.setattr(
        capability_ab,
        "_runtime_fingerprint",
        lambda *a: capability_ab._Fingerprint(runtime[0]) if runtime[0] else None,
    )

    def fake_run(command, **kwargs):
        calls.append(command)
        dest = Path(command[command.index("--output-dir") + 1])
        _write_results(dest / "result.noo-eval.jsonl", [{"model": "model-a", "passed": True}])

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    capability_ab._run_arm(**arm_options)
    assert capability_ab._run_arm(**arm_options).reused
    runtime[0] = "two"
    assert not capability_ab._run_arm(**arm_options).reused
    assert len(calls) == 2
    runtime[0] = None
    capability_ab._run_arm(**arm_options)
    capability_ab._run_arm(**arm_options)
    assert len(calls) == 4


def test_runtime_fingerprint_tracks_registry_dependencies_and_wheels(tmp_path, monkeypatch):
    registry = tmp_path / "registry.yaml"
    registry.write_text("models: {a: {model_name: first}}", encoding="utf-8")
    wheel = tmp_path / "adapter.whl"
    wheel.write_bytes(b"first-wheel")
    freeze = ["dependency==1.0"]
    python_version = ["3.12"]
    registry_paths = [str(registry)]

    def fake_run(command, **kwargs):
        output = (
            freeze[0]
            if "freeze" in command
            else json.dumps({"registry": registry_paths, "python": python_version[0]})
        )
        return subprocess.CompletedProcess(command, 0, output, "")

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    first = capability_ab._runtime_fingerprint(tmp_path, [str(wheel)])
    assert first and capability_ab._runtime_fingerprint(tmp_path, [str(wheel)]) == first
    assert first.shared_files == {}  # Project registries may differ by revision.
    registry.write_text("models: {a: {model_name: second}}", encoding="utf-8")
    second = capability_ab._runtime_fingerprint(tmp_path, [str(wheel)])
    assert second != first
    freeze[0] = "dependency==2.0"
    third = capability_ab._runtime_fingerprint(tmp_path, [str(wheel)])
    assert third != second
    wheel.write_bytes(b"second-wheel")
    fourth = capability_ab._runtime_fingerprint(tmp_path, [str(wheel)])
    assert fourth != third
    python_version[0] = "3.13"
    assert capability_ab._runtime_fingerprint(tmp_path, [str(wheel)]) != fourth
    external = tmp_path.parent / f"{tmp_path.name}-external.yaml"
    external.write_text("models: {}")
    registry_paths.append(str(external))
    shared = capability_ab._runtime_fingerprint(tmp_path, [str(wheel)])
    assert set(shared.shared_files) == {str(external.resolve())}
    registry.write_text("models: {project: changed}")
    assert (
        capability_ab._runtime_fingerprint(tmp_path, [str(wheel)]).shared_files
        == shared.shared_files
    )
    external.write_text("models: {external: changed}")
    assert (
        capability_ab._runtime_fingerprint(tmp_path, [str(wheel)]).shared_files
        != shared.shared_files
    )
    assert capability_ab._runtime_fingerprint(tmp_path, [str(tmp_path)]) is None


def test_native_windows_fails_before_git_or_worktree_preparation(tmp_path, monkeypatch):
    from nooa import _platform

    monkeypatch.setattr(_platform, "is_native_windows", lambda: True)
    with pytest.raises(_platform.PosixOnlyFeatureError, match="WSL 2"):
        capability_ab.run_ab(repo=tmp_path, base_ref="base", head_ref="head")


def test_extra_dependency_discovery_uses_the_callers_interpreter(tmp_path, monkeypatch):
    (tmp_path / "uv.lock").write_text('name = "locked-package"\n', encoding="utf-8")
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return subprocess.CompletedProcess(
            command, 0, "locked-package==1.0\nextra-package==2.0\n", ""
        )

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    assert capability_ab.discover_env_extras(tmp_path) == ["extra-package==2.0"]
    assert calls[0][0] == ["uv", "pip", "freeze", "--python", sys.executable]
    assert not calls[0][1].get("isolated", False)


def test_shared_fixture_changes_or_missing_provenance_prevent_reuse(
    arm_options, tmp_path, monkeypatch
):
    fixture = tmp_path / "shared-data.jsonl"
    fixture.write_text('{"input":"first"}\n', encoding="utf-8")
    config = arm_options["tree"] / "config.yaml"
    config.write_text(
        f"agent_models: [model-a]\ntest_suite:\n  - data_file: {fixture}\n", encoding="utf-8"
    )
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        dest = Path(command[command.index("--output-dir") + 1])
        _write_results(dest / "result.noo-eval.jsonl", [{"model": "model-a", "passed": True}])

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    first = capability_ab._run_arm(**arm_options)
    assert set(first.shared_input_digests) == {str(fixture.resolve())}
    assert capability_ab._run_arm(**arm_options).reused
    fixture.write_text('{"input":"changed"}\n', encoding="utf-8")
    assert not capability_ab._run_arm(**arm_options).reused
    fixture.unlink()
    assert not capability_ab._run_arm(**arm_options).reused
    assert not capability_ab._run_arm(**arm_options).reused
    assert len(calls) == 4


@pytest.mark.parametrize("changed", ["config", "fixture", "runtime"])
def test_inputs_changed_during_evaluation_are_not_cached(arm_options, monkeypatch, changed):
    config = arm_options["tree"] / "config.yaml"
    fixture = arm_options["tree"] / "data.jsonl"
    fixture.write_text('{"input":"before"}\n', encoding="utf-8")
    config.write_text("agent_models: [model-a]\ntest_suite:\n  - data_file: data.jsonl\n")
    runtime = ["before"]
    monkeypatch.setattr(
        capability_ab,
        "_runtime_fingerprint",
        lambda *a: capability_ab._Fingerprint(runtime[0]) if runtime[0] else None,
    )

    def fake_run(command, **kwargs):
        dest = Path(command[command.index("--output-dir") + 1])
        _write_results(dest / "result.noo-eval.jsonl", [{"model": "model-a", "passed": True}])
        if changed == "config":
            config.write_text(config.read_text() + "# changed\n")
        elif changed == "fixture":
            fixture.write_text('{"input":"after"}\n')
        else:
            runtime[0] = "after"

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    with pytest.raises(capability_ab.CapabilityABError, match="inputs changed"):
        capability_ab._run_arm(**arm_options)
    assert not (arm_options["output_dir"] / "run.json").exists()


def test_experiment_lock_rejects_another_process_and_releases_after_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    # Use a separate process: contention must protect independent CLI invocations.
    script = (
        "import sys; from pathlib import Path; from scripts.capability_ab import "
        "_experiment_lock; "
        "\nwith _experiment_lock(Path(sys.argv[1])): pass"
    )
    command = [sys.executable, "-c", script, str(tmp_path)]
    with pytest.raises(RuntimeError, match="interrupted"):
        with capability_ab._experiment_lock(tmp_path):
            child = subprocess.run(command, cwd=capability_ab.REPO, capture_output=True, text=True)
            assert child.returncode != 0
            assert "already running" in child.stderr
            raise RuntimeError("interrupted")
    subprocess.run(command, cwd=capability_ab.REPO, check=True, capture_output=True, text=True)


def test_failed_json_publication_preserves_previous_record(tmp_path):
    marker = tmp_path / "run.json"
    marker.write_text('{"previous":true}')
    with pytest.raises(TypeError):
        capability_ab._write_json_atomic(marker, {"partial": object()})
    assert json.loads(marker.read_text()) == {"previous": True}
    assert list(tmp_path.iterdir()) == [marker]
    capability_ab._write_json_atomic(marker, {"complete": True})
    assert json.loads(marker.read_text()) == {"complete": True}


@pytest.mark.parametrize("error_type", [None, "TimeoutError"])
def test_errors_in_added_cases_require_review(tmp_path, error_type):
    rows = [
        {"model": "a", "test_name": "test", "test_case": str(i), "passed": True} for i in range(20)
    ]
    added = {"model": "a", "test_name": "test", "test_case": "added", "passed": not error_type}
    if error_type:
        added["error_type"] = error_type
    base = capability_ab.parse_results(_write_results(tmp_path / "base", rows), "base")
    head = capability_ab.parse_results(_write_results(tmp_path / "head", [*rows, added]), "head")
    diff = capability_ab.compare(base, head, "base", "head", bootstrap_samples=10)
    assert bool(diff.new_errors) == bool(error_type)
    assert diff.clean == (error_type is None)


def test_absolute_config_does_not_reuse_untracked_sibling_modules(arm_options, monkeypatch):
    arm_options["config"] = arm_options["tree"] / "config.yaml"
    sibling = arm_options["tree"] / "shared_agent.py"
    sibling.write_text('VALUE = "first"\n')
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        dest = Path(command[command.index("--output-dir") + 1])
        _write_results(dest / "result.noo-eval.jsonl", [{"model": "model-a", "passed": True}])

    monkeypatch.setattr(capability_ab, "_run", fake_run)
    capability_ab._run_arm(**arm_options)
    sibling.write_text('VALUE = "changed"\n')
    assert not capability_ab._run_arm(**arm_options).reused
    assert len(calls) == 2


@pytest.mark.parametrize("shared", [False, True])
def test_comparison_rejects_changes_between_arms_only_for_shared_configs(
    arm_options, monkeypatch, tmp_path, shared
):
    from contextlib import nullcontext

    config = arm_options["tree"] / "config.yaml"
    original_run_arm = capability_ab._run_arm
    calls = []

    def fake_run(command, **kwargs):
        dest = Path(command[command.index("--output-dir") + 1])
        _write_results(dest / "result.noo-eval.jsonl", [{"model": "model-a", "passed": True}])

    def run_arm(*args, **kwargs):
        arm = original_run_arm(*args, **kwargs)
        calls.append(arm)
        config.write_text(config.read_text() + "# changed between arms\n")
        return arm

    monkeypatch.setattr(capability_ab, "_git", lambda *a, **kw: "abc")
    monkeypatch.setattr(
        capability_ab, "isolated_worktree", lambda *a: nullcontext(arm_options["tree"])
    )
    monkeypatch.setattr(capability_ab, "_prepare_tree", lambda *a, **kw: None)
    monkeypatch.setattr(capability_ab, "_run", fake_run)
    monkeypatch.setattr(capability_ab, "_run_arm", run_arm)
    options = {
        "repo": tmp_path,
        "base_ref": "base",
        "head_ref": "head",
        "extra_packages": [],
        "config": config if shared else Path("config.yaml"),
        "bootstrap_samples": 10,
    }
    if shared:
        with pytest.raises(capability_ab.CapabilityABError, match="shared config or fixtures"):
            capability_ab.run_ab(**options)
    else:
        assert capability_ab.run_ab(**options).diff.clean
    assert len(calls) == 2


def test_subprocess_failure_does_not_expose_dependency_credentials(tmp_path, monkeypatch):
    url = "https://private-user:synthetic-secret@example.test/package.whl"
    monkeypatch.setattr(
        capability_ab.subprocess,
        "run",
        lambda *a, **kw: subprocess.CompletedProcess(a[0], 7, "", f"Could not download {url}"),
    )
    with pytest.raises(capability_ab.CapabilityABError) as caught:
        capability_ab._run(["uv", "pip", "install", url], cwd=tmp_path)
    assert "7" in str(caught.value)
    assert "uv" in str(caught.value)
    assert "synthetic-secret" not in str(caught.value)
    assert url not in str(caught.value)


def test_terminal_explains_findings_even_when_overall_rate_is_unchanged(tmp_path, capsys):
    rows = [
        {"model": "a", "test_name": "test", "test_case": "old-good", "passed": True},
        {"model": "a", "test_name": "test", "test_case": "old-bad", "passed": False},
    ]
    base = capability_ab.parse_results(_write_results(tmp_path / "base", rows), "base")
    head = capability_ab.parse_results(
        _write_results(
            tmp_path / "head",
            [
                {**rows[0], "passed": False, "error_type": "TimeoutError"},
                {**rows[1], "passed": True},
            ],
        ),
        "head",
    )
    diff = capability_ab.compare(base, head, "base", "head", bootstrap_samples=10)
    capability_ab.print_comparison(base, head, diff)
    terminal = capsys.readouterr().out
    assert "old-good" in terminal and "TimeoutError" in terminal
    assert diff.floor_breach in terminal


@pytest.mark.parametrize("kind", ["registry", "fixture"])
@pytest.mark.parametrize("reused", [False, True])
def test_shared_file_drift_is_rejected_with_revision_relative_yaml(
    tmp_path, monkeypatch, kind, reused
):
    from contextlib import nullcontext

    shared = str(tmp_path / f"shared-{kind}.yaml")
    arms = []
    for label, digest in [("base", "before"), ("head", "after")]:
        arm = capability_ab.parse_results(
            _write_results(tmp_path / label, [{"model": "a", "passed": True}]), label
        )
        arm.shared_input_digests = {shared: digest}
        arm.reused = reused
        arms.append(arm)
    monkeypatch.setattr(capability_ab, "_git", lambda *a, **kw: "abc")
    monkeypatch.setattr(capability_ab, "isolated_worktree", lambda *a: nullcontext(tmp_path))
    monkeypatch.setattr(capability_ab, "_prepare_tree", lambda *a, **kw: None)
    monkeypatch.setattr(capability_ab, "_run_arm", lambda *a, **kw: arms.pop())
    with pytest.raises(capability_ab.CapabilityABError, match="shared inputs changed"):
        capability_ab.run_ab(
            repo=tmp_path,
            base_ref="base",
            head_ref="head",
            models=["a"],
            extra_packages=[],
            bootstrap_samples=10,
        )
