# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the release script's capability-diff reporting.

The expensive parts of `scripts/make_release.py` (evals, builds, `gh`) cannot
run in CI, but the part that decides whether a release is safe — parsing eval
output and classifying the diff — is pure and worth pinning down. These tests
feed synthetic `.noo-eval.jsonl` through the real parser and comparator.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from contextlib import contextmanager, nullcontext
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent

# (model, test_name, test_case, tier, passed, error_type)
Row = tuple[str, str, str, str, bool, str | None]


@pytest.fixture(scope="module")
def mr():
    """Load make_release.py, which lives in scripts/ and is not importable."""
    spec = importlib.util.spec_from_file_location("_make_release", REPO / "scripts/make_release.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: @dataclass resolves annotations via sys.modules.
    sys.modules["_make_release"] = module
    spec.loader.exec_module(module)
    return module


def write_eval(path: Path, rows: Sequence[Row]) -> Path:
    """Write a .noo-eval.jsonl from (model, test, case, tier, passed, error_type)."""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"_type": "metadata", "metadata": {}}) + "\n")
        for model, test, case, tier, passed, error in rows:
            fh.write(
                json.dumps(
                    {
                        "_type": "result",
                        "model": model,
                        "test_name": test,
                        "test_case": case,
                        "tier": tier,
                        "passed": passed,
                        "error_type": error,
                        "output_tokens": 900,
                        "total_tokens": 16_000,
                    }
                )
                + "\n"
            )
    return path


MODELS = ["claude-haiku", "gpt-5.4-mini"]
SUITE = [
    ("sentiment_single", "sentiment_single_001", "stable"),
    ("router_multi", "router_multi_001", "stable"),
    ("structured_nested", "structured_nested_001", "stable"),
    ("truncation_deep", "truncation_deep_001", "frontier"),
]


def all_passing(stable_only: bool = False) -> list:
    return [
        (m, t, c, tier, (tier == "stable") if stable_only else True, None)
        for m in MODELS
        for t, c, tier in SUITE
        for _ in range(3)
    ]


def test_parses_pass_rates_tiers_and_tokens(mr, tmp_path):
    arm = mr.parse_results(write_eval(tmp_path / "a.jsonl", all_passing()), "head")
    assert arm.counts() == (24, 24)
    assert arm.overall() == 1.0
    assert arm.tier_counts() == {"stable": (18, 18), "frontier": (6, 6)}
    assert arm.total_tokens == 24 * 16_000


def test_clean_diff_when_nothing_changed(mr, tmp_path):
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", all_passing()), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", all_passing()), "head")
    diff = mr.compare(base, head, "v0.0.8", "abc123456789")
    assert diff.clean
    assert diff.floor_breach is None
    assert "Release OK" in diff.markdown


def test_flags_collapse_and_new_error_type(mr, tmp_path):
    head_rows = []
    for m in MODELS:
        for t, c, tier in SUITE:
            for _ in range(3):
                if m == "claude-haiku" and t == "router_multi":
                    head_rows.append((m, t, c, tier, False, None))
                elif m == "gpt-5.4-mini" and t == "structured_nested":
                    head_rows.append((m, t, c, tier, False, "TypeError"))
                else:
                    head_rows.append((m, t, c, tier, True, None))

    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", all_passing()), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", head_rows), "head")
    diff = mr.compare(base, head, "v0.0.8", "abc123456789")

    assert len(diff.regressions) == 2
    assert len(diff.new_errors) == 1
    assert "TypeError" in diff.new_errors[0]
    assert not diff.clean


def test_tier_regression_is_caught_when_aggregate_is_flat(mr, tmp_path):
    """Frontier gains must not mask a stable-tier drop.

    The suite has 18 stable samples and 6 frontier ones. Baseline passes all
    stable and no frontier (18/24). Head loses exactly one stable test — 6
    samples — and gains all 6 frontier ones, so the overall rate is unchanged
    at 18/24 while stable falls 100% → 66.7%. Only a per-tier check sees it.
    """
    base_rows = all_passing(stable_only=True)
    head_rows = [
        (m, t, c, tier, tier == "stable" and t != "router_multi", None)
        for m in MODELS
        for t, c, tier in SUITE
        for _ in range(3)
    ]
    head_rows = [
        (m, t, c, tier, True if tier == "frontier" else passed, err)
        for m, t, c, tier, passed, err in head_rows
    ]
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", base_rows), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", head_rows), "head")

    assert base.counts() == (18, 24)
    assert head.counts() == (18, 24), "precondition: aggregate is flat"
    assert base.overall() == pytest.approx(head.overall())
    assert head.tier_counts()["stable"] == (12, 18)

    diff = mr.compare(base, head, "v0.0.8", "abc123456789")
    assert any("stable tier" in note for note in diff.beyond_noise)
    assert not diff.clean


def test_floor_breach_blocks(mr, tmp_path):
    head_rows = [
        (m, t, c, tier, tier != "stable", None)
        for m in MODELS
        for t, c, tier in SUITE
        for _ in range(3)
    ]
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", all_passing()), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", head_rows), "head")
    diff = mr.compare(base, head, "v0.0.8", "abc123456789")

    assert diff.floor_breach is not None
    assert "Release BLOCKED" in diff.markdown
    assert not diff.clean


def test_floor_passes_just_above_the_line(mr, tmp_path):
    """18 stable samples, 12 passing = 66.7%, comfortably over the 60% floor."""
    head_rows = []
    for m in MODELS:
        for t, c, tier in SUITE:
            for _ in range(3):
                failed = tier == "stable" and t == "router_multi"
                head_rows.append((m, t, c, tier, not failed, None))
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", all_passing()), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", head_rows), "head")
    diff = mr.compare(base, head, "v0.0.8", "abc123456789")

    assert head.tier_counts()["stable"] == (12, 18)
    assert diff.floor_breach is None


def test_added_tests_are_listed_but_do_not_block(mr, tmp_path):
    """A new test has no baseline to regress from, so it must not fail the run."""
    base_rows = all_passing()
    head_rows = all_passing() + [
        ("claude-haiku", "brand_new", "brand_new_001", "stable", True, None)
    ]
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", base_rows), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", head_rows), "head")
    diff = mr.compare(base, head, "v0.0.8", "abc123456789")

    assert diff.added == ["claude-haiku/brand_new"]
    assert diff.removed == []
    assert "*(new)*" in diff.markdown
    assert diff.clean


def test_removed_test_is_not_clean(mr, tmp_path):
    """Deleting or renaming a failing test must not erase the regression.

    Without this, dropping a test that fails on HEAD leaves the verdict at
    "no regressions" and `--checks-only` exiting 0, while testing less.
    """
    head_rows = [
        row for row in all_passing() if row[1] != "router_multi"
    ]  # router_multi deleted on HEAD
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", all_passing()), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", head_rows), "head")
    diff = mr.compare(base, head, "v0.0.8", "abc123456789")

    assert sorted(diff.removed) == ["claude-haiku/router_multi", "gpt-5.4-mini/router_multi"]
    assert not diff.clean, "a disappearing test must not report as clean"
    assert "removed test(s)" in diff.markdown


def test_model_set_change_is_not_reported_as_removed_tests(mr, tmp_path):
    """Changing GATE_MODELS must not look like the suite being deleted.

    Every test of a model that ran in only one arm would otherwise land in
    added/removed, and gating on `removed` would block every model-set change.
    """
    head_rows = [row for row in all_passing() if row[0] == "claude-haiku"]
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", all_passing()), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", head_rows), "head")
    diff = mr.compare(base, head, "v0.0.8", "abc123456789")

    assert diff.models_changed == ["gpt-5.4-mini"]
    assert diff.removed == [], "a dropped model is not a dropped test"
    assert diff.added == []
    assert diff.clean


def test_progress_bar_encodes_gain_and_loss(mr):
    assert mr._bar(0.5, 0.5, width=10) == "🟦" * 5 + "⬜" * 5
    assert mr._bar(0.5, 0.8, width=10) == "🟦" * 5 + "🟩" * 3 + "⬜" * 2
    assert mr._bar(0.8, 0.5, width=10) == "🟦" * 5 + "🟥" * 3 + "⬜" * 2
    assert len(mr._bar(0.37, 0.94, width=20)) == 20 * len("🟦")


def test_markdown_report_has_the_expected_sections(mr, tmp_path):
    base = mr.parse_results(write_eval(tmp_path / "b.jsonl", all_passing()), "v0.0.8")
    head = mr.parse_results(write_eval(tmp_path / "h.jsonl", all_passing()), "head")
    md = mr.compare(base, head, "v0.0.8", "abc123456789", runs=3).markdown

    assert md.startswith("## 🧪 Capability Test Results")
    for section in ("Per-tier breakdown", "Per-test breakdown", "| Tests Passed |", "Total Tokens"):
        assert section in md
    assert md.rstrip().endswith("*2 models × 3 runs* | *both arms run fresh*")


@pytest.mark.parametrize(
    "tag",
    ["0.0.10", "v1.2", "v01.2.3", "v1.02.3", "v1.2.03", "v1.2.3-rc1", "v1.2.3;bad"],
)
def test_release_tag_validation_fails_closed(mr, tag):
    with pytest.raises(mr.ReleaseError):
        mr.validate_tag(tag)


def test_exact_sha_validation(mr):
    sha = "a" * 40
    assert mr.validate_candidate_sha(sha) == sha
    for invalid in ("a" * 39, "A" * 40, "g" * 40, "a" * 40 + ";echo"):
        with pytest.raises(mr.ReleaseError):
            mr.validate_candidate_sha(invalid)


def test_git_returns_empty_when_an_allowed_failure_echoes_the_unresolved_ref(mr, monkeypatch):
    unresolved = "refs/tags/v0.0.10^{commit}"
    monkeypatch.setattr(
        mr,
        "run",
        lambda *_args, **_kwargs: subprocess.CompletedProcess([], 128, unresolved + "\n", ""),
    )

    assert mr.git("rev-parse", unresolved, check=False) == ""


def test_tool_versions_records_missing_diagnostic_tools(mr, monkeypatch):
    monkeypatch.setattr(mr.shutil, "which", lambda _executable: None)
    monkeypatch.setattr(
        mr,
        "run",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("missing diagnostic tool was executed")
        ),
    )

    versions = mr.tool_versions("release-image@sha256:digest")

    assert versions["runner_image"] == "release-image@sha256:digest"
    for tool in ("uv", "git", "rg", "sha256sum", "base64", "curl", "gcc", "make", "gh"):
        assert versions[tool] == "unavailable"


@pytest.mark.parametrize(
    "candidate_ref",
    ["refs/heads/topic", "refs/pull/0/head", "refs/pull/163/merge", "refs/pull/1/head:evil"],
)
def test_candidate_ref_validation_is_limited_to_pull_heads(mr, candidate_ref):
    with pytest.raises(mr.ReleaseError):
        mr.validate_candidate_ref(candidate_ref)


def test_ci_candidate_remains_valid_when_main_advances(mr, monkeypatch):
    candidate = "1" * 40
    advanced_main = "2" * 40
    previous = "3" * 40

    def fake_git(*args, **_kwargs):
        if args == ("rev-parse", "--abbrev-ref", "HEAD"):
            return "HEAD"
        if args == ("status", "--porcelain"):
            return ""
        if args == ("rev-parse", "HEAD"):
            return candidate
        if args == ("rev-parse", "origin/main"):
            return advanced_main
        if args[0] == "describe":
            return "v0.0.9"
        if args == ("rev-parse", "v0.0.9^{commit}"):
            return previous
        raise AssertionError(args)

    commands = []

    def fake_run(cmd, **_kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mr, "git", fake_git)
    monkeypatch.setattr(mr, "run", fake_run)
    monkeypatch.setattr(mr, "validate_existing_release", lambda *_args: None)

    head, _tag, _prev, _release = mr.preflight("v0.0.10", False, candidate_sha=candidate, ci=True)

    assert head == candidate
    assert ["git", "merge-base", "--is-ancestor", candidate, advanced_main] in commands


def test_ci_unmerged_rehearsal_skips_only_main_reachability(mr, monkeypatch):
    candidate = "1" * 40
    advanced_main = "2" * 40
    previous = "3" * 40

    def fake_git(*args, **_kwargs):
        if args == ("rev-parse", "--abbrev-ref", "HEAD"):
            return "HEAD"
        if args == ("status", "--porcelain"):
            return ""
        if args == ("rev-parse", "HEAD"):
            return candidate
        if args == ("rev-parse", "origin/main"):
            return advanced_main
        if args[0] == "describe":
            return "v0.0.9"
        if args == ("rev-parse", "v0.0.9^{commit}"):
            return previous
        raise AssertionError(args)

    commands = []

    def fake_run(cmd, **_kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mr, "git", fake_git)
    monkeypatch.setattr(mr, "run", fake_run)
    monkeypatch.setattr(
        mr,
        "validate_existing_release",
        lambda *_args: (_ for _ in ()).throw(AssertionError("release state is production-only")),
    )

    head, _tag, _prev, existing = mr.preflight(
        "v0.0.10",
        False,
        candidate_sha=candidate,
        ci=True,
        allow_unmerged_candidate=True,
    )

    assert head == candidate
    assert existing is None
    assert not any("merge-base" in command for command in commands)


def test_existing_release_must_be_matching_unpublished_draft(mr, monkeypatch):
    sha = "a" * 40
    monkeypatch.setattr(
        mr, "run", lambda *_args, **_kwargs: subprocess.CompletedProcess([], 0, "", "")
    )
    monkeypatch.setattr(
        mr, "release_for_tag", lambda _tag: {"draft": True, "target_commitish": sha}
    )
    assert mr.validate_existing_release("v1.2.3", sha)["draft"]

    monkeypatch.setattr(
        mr, "release_for_tag", lambda _tag: {"draft": False, "target_commitish": sha}
    )
    with pytest.raises(mr.ReleaseError, match="already published"):
        mr.validate_existing_release("v1.2.3", sha)

    monkeypatch.setattr(
        mr, "release_for_tag", lambda _tag: {"draft": True, "target_commitish": "b" * 40}
    )
    with pytest.raises(mr.ReleaseError, match="not frozen candidate"):
        mr.validate_existing_release("v1.2.3", sha)


def test_release_lookup_uses_draft_aware_gh_command(mr, monkeypatch):
    metadata = {
        "apiUrl": f"https://api.github.com/repos/{mr.GITHUB_REPO}/releases/7",
        "isDraft": True,
        "targetCommitish": "a" * 40,
        "url": "https://draft",
    }
    commands = []

    def fake_run(cmd, **_kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, json.dumps(metadata), "")

    monkeypatch.setattr(mr, "run", fake_run)

    assert mr.release_for_tag("v1.2.3") == {
        "id": 7,
        "draft": True,
        "target_commitish": "a" * 40,
        "html_url": "https://draft",
    }
    assert commands == [
        [
            "gh",
            "release",
            "view",
            "v1.2.3",
            "--repo",
            mr.GITHUB_REPO,
            "--json",
            "apiUrl,isDraft,targetCommitish,url",
        ]
    ]


def test_release_lookup_returns_none_when_cli_reports_not_found(mr, monkeypatch):
    monkeypatch.setattr(
        mr,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 1, "", "release not found"),
    )

    assert mr.release_for_tag("v1.2.3") is None


def test_release_lookup_fails_closed_on_api_error_or_invalid_metadata(mr, monkeypatch):
    monkeypatch.setattr(
        mr,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 1, "", "HTTP 403"),
    )
    with pytest.raises(mr.ReleaseError, match="HTTP 403"):
        mr.release_for_tag("v1.2.3")

    monkeypatch.setattr(
        mr,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, "not-json", ""),
    )
    with pytest.raises(mr.ReleaseError, match="invalid release metadata"):
        mr.release_for_tag("v1.2.3")


def test_release_lookup_rejects_string_draft_state(mr, monkeypatch):
    metadata = {
        "apiUrl": f"https://api.github.com/repos/{mr.GITHUB_REPO}/releases/7",
        "isDraft": "false",
        "targetCommitish": "a" * 40,
        "url": "https://release",
    }
    monkeypatch.setattr(
        mr,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, json.dumps(metadata), ""),
    )

    with pytest.raises(mr.ReleaseError, match="invalid release metadata"):
        mr.release_for_tag("v1.2.3")


@pytest.mark.parametrize(
    "api_url",
    [
        "https://api.github.com/repos/NVIDIA-NeMo/labs-OO-Agents/releases/0",
        "https://api.github.com/repos/NVIDIA-NeMo/labs-OO-Agents/releases/not-an-id",
        "https://api.github.com/repos/other/repo/releases/7",
        "https://example.com/repos/NVIDIA-NeMo/labs-OO-Agents/releases/7",
        f"https://api.github.com/repos/NVIDIA-NeMo/labs-OO-Agents/releases/1{'0' * 5000}",
    ],
)
def test_release_lookup_rejects_invalid_api_url(mr, monkeypatch, api_url):
    metadata = {
        "apiUrl": api_url,
        "isDraft": True,
        "targetCommitish": "a" * 40,
        "url": "https://release",
    }
    monkeypatch.setattr(
        mr,
        "run",
        lambda cmd, **_kwargs: subprocess.CompletedProcess(cmd, 0, json.dumps(metadata), ""),
    )

    with pytest.raises(mr.ReleaseError, match="invalid release metadata"):
        mr.release_for_tag("v1.2.3")


def test_strict_fast_checks_sync_all_public_ci_dependencies_first(mr, monkeypatch):
    commands = []

    def fake_run(cmd, **_kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mr, "run", fake_run)

    mr.fast_checks(verify_containment=True)

    assert commands[0] == [
        "uv",
        "sync",
        "--frozen",
        "--all-extras",
        "--no-extra",
        "sandbox",
    ]
    assert commands.index(["uv", "run", "ruff", "check", "."]) < commands.index(
        ["uv", "run", "pytest", "-q", "-m", "not integration and not stress"]
    )


def test_strict_arm_uses_explicit_gate_config_without_env_or_ambient_extras(
    mr, tmp_path, monkeypatch
):
    tree = tmp_path / "tree"
    tree.mkdir()
    (tree / "uv.lock").write_text("locked", encoding="utf-8")
    gate_config = tmp_path / "gate.yaml"
    gate_config.write_text("models: {}\n", encoding="utf-8")
    output_root = tmp_path / "evidence"
    commands = []
    envs = {}
    eval_env = None

    def forbidden_extras():
        raise AssertionError("strict CI must not inspect the ambient environment")

    def fake_run(cmd, **kwargs):
        nonlocal eval_env
        commands.append(cmd)
        envs[tuple(cmd)] = kwargs.get("env")
        if "eval_pipeline" in cmd:
            eval_env = kwargs["env"]
            result_dir = output_root / "candidate" / "run"
            result_dir.mkdir(parents=True)
            write_eval(
                result_dir / "result.noo-eval.jsonl",
                [("model-a", "test-a", "case-a", "stable", True, None)],
            )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mr, "run", fake_run)
    monkeypatch.setattr(mr, "env_extras", forbidden_extras)
    monkeypatch.setenv("OTLP_ENDPOINT", "https://viewer.invalid/v1/traces")
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", str(tmp_path / "ambient.yaml"))

    arm = mr.run_capability_arm(
        tree,
        "candidate",
        "candidate",
        ["model-a"],
        1,
        1,
        strict_ci=True,
        gate_config=gate_config,
        output_root=output_root,
        sample_timeout=10,
        hang_timeout=20,
        overall_timeout=30,
    )

    assert arm.counts() == (1, 1)
    assert ["uv", "sync", "--frozen", "--all-extras", "--no-extra", "sandbox"] in commands
    assert not any("pip" in cmd or "--with" in cmd for cmd in commands)
    alias_check = next(cmd for cmd in commands if "-c" in cmd)
    assert envs[tuple(alias_check)]["NEMO_OO_LLM_CONFIG"] == str(gate_config)
    assert eval_env["NEMO_OO_LLM_CONFIG"] == str(gate_config)
    eval_cmd = next(cmd for cmd in commands if "eval_pipeline" in cmd)
    assert "--no-cache" in eval_cmd and "--trace-files" in eval_cmd
    assert "--timeout" in eval_cmd and "--hang-timeout" in eval_cmd
    assert "OTLP_ENDPOINT" not in eval_env
    assert not (tree / ".env").exists()


def test_strict_capability_loads_same_gate_config_in_both_fresh_arms(mr, tmp_path, monkeypatch):
    gate_config = tmp_path / "gate.yaml"
    gate_config.write_text("models: {}\n", encoding="utf-8")
    calls = []

    @contextmanager
    def fake_worktree(ref):
        tree = tmp_path / ref.replace("/", "_")
        tree.mkdir(exist_ok=True)
        yield tree

    def fake_arm(tree, label, cache_key, models, runs, limit, **kwargs):
        calls.append((tree, kwargs["gate_config"], kwargs["strict_ci"]))
        arm = mr.ArmResults(label)
        arm.by_case["case"] = [True]
        arm.case_tier["case"] = "stable"
        arm.by_test[(models[0], "test")] = [True]
        arm.lock_sha256 = "f" * 64
        return arm

    monkeypatch.setattr(mr, "worktree_at", fake_worktree)
    monkeypatch.setattr(mr, "run_capability_arm", fake_arm)
    diff, _base, _head = mr.capability_diff(
        "v0.0.9",
        "a" * 40,
        ["model-a"],
        1,
        1,
        strict_ci=True,
        gate_config=gate_config,
        artifact_dir=tmp_path / "artifacts",
    )

    assert diff.hard_gate_passed
    assert len(calls) == 2
    assert all(call[1:] == (gate_config, True) for call in calls)
    assert calls[0][0] != calls[1][0]


def test_advisories_do_not_become_hard_gate_failures(mr):
    diff = mr.Diff(regressions=["collapse"], beyond_noise=["overall -6 pts"])
    assert not diff.clean
    assert diff.hard_gate_passed
    diff.floor_breach = "stable floor"
    assert not diff.hard_gate_passed


@pytest.mark.parametrize("existing", [None, {"id": 7, "draft": True}])
def test_draft_command_targets_full_sha_and_is_idempotent(mr, tmp_path, monkeypatch, existing):
    sha = "a" * 40
    notes = tmp_path / "notes.md"
    notes.write_text("safe")
    commands = []

    def fake_run(cmd, **_kwargs):
        commands.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mr, "run", fake_run)
    release = {
        "id": 7,
        "draft": True,
        "target_commitish": sha,
        "html_url": "https://draft",
    }
    responses = iter([existing, release])
    monkeypatch.setattr(mr, "validate_existing_release", lambda *_args: next(responses))
    url, release_id = mr.create_or_update_draft("v1.2.3", sha, notes)

    cmd = commands[0]
    assert cmd[:3] == ["gh", "release", "edit" if existing else "create"]
    assert cmd[cmd.index("--target") + 1] == sha
    assert "--draft" in cmd
    assert not any("draft=false" in part for part in cmd)
    assert (url, release_id) == ("https://draft", 7)


def test_draft_is_rechecked_before_mutation(mr, tmp_path, monkeypatch):
    notes = tmp_path / "notes.md"
    notes.write_text("safe")
    commands = []
    monkeypatch.setattr(
        mr,
        "validate_existing_release",
        lambda *_args: (_ for _ in ()).throw(mr.ReleaseError("already published")),
    )
    monkeypatch.setattr(mr, "run", lambda cmd, **_kwargs: commands.append(cmd))
    with pytest.raises(mr.ReleaseError, match="already published"):
        mr.create_or_update_draft("v1.2.3", "a" * 40, notes)
    assert commands == []


def test_public_report_sanitization(mr):
    unsafe = (
        "api_key=supersecret\nAuthorization: Bearer-token\n"
        "https://alice:password@internal.example/path\n/home/alice/private/trace.jsonl\n"
    )
    safe = mr.sanitize_public_text(unsafe)
    assert "supersecret" not in safe
    assert "Bearer-token" not in safe
    assert "alice:password" not in safe
    assert "/home/alice" not in safe
    assert "[REDACTED]" in safe and "[private-path]" in safe


def test_public_notes_put_github_changes_before_capability_report(mr):
    changes = "## What's Changed\n* Added a feature"
    capability = (
        "## 🧪 Capability Test Results\n\n"
        "✅ Release OK — [full results](https://example.com/results)"
    )
    notes = mr.build_public_notes(
        diff=mr.Diff(markdown=capability),
        change_notes=changes,
    )

    assert notes == f"{changes}\n\n---\n\n{capability}\n"
    assert "Unpublished NOOA release candidate" not in notes
    assert "Reviewer checklist" not in notes


def test_public_notes_have_a_fallback_when_github_returns_no_changes(mr):
    notes = mr.build_public_notes(
        diff=mr.Diff(markdown="capability report"),
        change_notes="",
    )

    assert notes == "No generated change notes were returned.\n\n---\n\ncapability report\n"


def _ci_args(mr, tmp_path):
    gate_config = tmp_path / "gate-llm_config.yaml"
    gate_config.write_text("models: {}\n", encoding="utf-8")
    return mr._parser().parse_args(
        [
            "v1.2.3",
            "--ci",
            "--candidate-sha",
            "a" * 40,
            "--controller-sha",
            "b" * 40,
            "--gate-config",
            str(gate_config),
            "--artifact-dir",
            str(tmp_path / "artifacts"),
            "--pipeline-url",
            "https://gitlab.example/pipelines/1",
            "--job-url",
            "https://gitlab.example/jobs/2",
            "--image-digest",
            "registry.example/release@sha256:" + "c" * 64,
            "--create-draft",
        ]
    )


def test_unmerged_candidate_requires_reduced_scope_and_never_drafts(mr, tmp_path, monkeypatch):
    args = _ci_args(mr, tmp_path)
    args.candidate_ref = "refs/pull/163/head"
    args.create_draft = False
    monkeypatch.delenv("GH_TOKEN", raising=False)

    with pytest.raises(mr.ReleaseError, match="requires a reduced rehearsal"):
        mr.ci_main(args)

    args.models = "claude-haiku"
    args.runs = 1
    args.limit = 1
    args.create_draft = True
    with pytest.raises(mr.ReleaseError, match="can never create a draft"):
        mr.ci_main(args)


def test_unmerged_rehearsal_does_not_require_github_token(mr, tmp_path, monkeypatch):
    args = _ci_args(mr, tmp_path)
    args.candidate_ref = "refs/pull/163/head"
    args.create_draft = False
    args.models = "claude-haiku"
    args.runs = 1
    args.limit = 1
    monkeypatch.delenv("GH_TOKEN", raising=False)
    monkeypatch.setattr(mr, "tool_versions", lambda _image: {})
    monkeypatch.setattr(mr, "sha256", lambda _path: "e" * 64)
    monkeypatch.setattr(
        mr,
        "preflight",
        lambda *_args, **_kwargs: ("a" * 40, "v1.2.2", "d" * 40, None),
    )
    monkeypatch.setattr(mr, "fast_checks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mr, "build_and_smoke", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(mr, "provider_preflight", lambda _gate_config: None)
    monkeypatch.setattr(mr, "provider_checks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mr, "_copy_distributions", lambda _path: [])
    base = mr.ArmResults("base")
    head = mr.ArmResults("head")
    for arm in (base, head):
        arm.by_case["case"] = [True]
        arm.case_tier["case"] = "stable"
        arm.by_test[("model", "test")] = [True]
        arm.lock_sha256 = "f" * 64
    clean = mr.Diff(markdown="clean")
    monkeypatch.setattr(mr, "capability_diff", lambda *_args, **_kwargs: (clean, base, head))
    monkeypatch.setattr(mr, "local_change_notes", lambda *_args: "local changes")
    monkeypatch.setattr(
        mr,
        "generated_change_notes",
        lambda *_args: (_ for _ in ()).throw(AssertionError("unmerged rehearsal called GitHub")),
    )

    assert mr.ci_main(args) == 0
    manifest = json.loads((tmp_path / "artifacts" / "release-manifest.json").read_text())
    assert manifest["status"] == "passed"
    assert manifest["unmerged_candidate"] is True


@pytest.mark.parametrize(
    "failure_point",
    [
        "provider-preflight",
        "deterministic",
        "quickstarts",
        "provider",
        "infrastructure",
        "hard-gate",
    ],
)
def test_ci_never_creates_draft_after_gate_failure(mr, tmp_path, monkeypatch, failure_point):
    """Any hard gate failure must prevent draft creation."""
    args = _ci_args(mr, tmp_path)
    monkeypatch.setenv("GH_TOKEN", "masked")
    monkeypatch.setattr(mr, "tool_versions", lambda _image: {})
    monkeypatch.setattr(
        mr,
        "preflight",
        lambda *_args, **_kwargs: ("a" * 40, "v1.2.2", "d" * 40, None),
    )
    monkeypatch.setattr(mr, "sha256", lambda _path: "e" * 64)
    builds = []
    monkeypatch.setattr(mr, "build_and_smoke", lambda *_args, **_kwargs: builds.append(True))

    def provider_preflight(gate_config):
        assert gate_config == args.gate_config.resolve()
        if failure_point == "provider-preflight":
            raise mr.ReleaseError("release-gate-openai: NVIDIA_INFERENCE_API_KEY is not set")

    monkeypatch.setattr(mr, "provider_preflight", provider_preflight)
    monkeypatch.setattr(mr, "_copy_distributions", lambda _path: [])
    provider_calls = []

    def providers(*_args, **_kwargs):
        assert _kwargs["gate_config"] == args.gate_config.resolve()
        provider_calls.append(True)
        if failure_point == "provider":
            raise mr.ReleaseError("provider replay failed")

    monkeypatch.setattr(mr, "provider_checks", providers, raising=False)
    draft_calls = []
    monkeypatch.setattr(mr, "create_or_update_draft", lambda *_args: draft_calls.append(True))

    if failure_point == "deterministic":
        monkeypatch.setattr(
            mr,
            "fast_checks",
            lambda *_args, **_kwargs: (_ for _ in ()).throw(mr.ReleaseError("lint")),
        )
    else:
        monkeypatch.setattr(mr, "fast_checks", lambda *_args, **_kwargs: None)
        if failure_point == "quickstarts":
            monkeypatch.setattr(
                mr,
                "build_and_smoke",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(mr.ReleaseError("quickstart")),
            )
        elif failure_point == "infrastructure":
            monkeypatch.setattr(
                mr,
                "capability_diff",
                lambda *_args, **_kwargs: (_ for _ in ()).throw(mr.ReleaseError("endpoint")),
            )
        else:
            base = mr.ArmResults("base")
            head = mr.ArmResults("head")
            blocked = mr.Diff(floor_breach="stable floor", markdown="blocked")
            monkeypatch.setattr(
                mr, "capability_diff", lambda *_args, **_kwargs: (blocked, base, head)
            )

    with pytest.raises(mr.ReleaseError):
        mr.ci_main(args)
    assert draft_calls == []
    if failure_point == "provider-preflight":
        assert builds == [] and provider_calls == []
    if failure_point == "provider":
        assert provider_calls == [True]
    manifest = json.loads((tmp_path / "artifacts" / "release-manifest.json").read_text())
    assert manifest["status"] == "failed"


def test_noninteractive_ci_drafts_when_only_advisories_exist(mr, tmp_path, monkeypatch):
    args = _ci_args(mr, tmp_path)
    monkeypatch.setenv("GH_TOKEN", "masked")
    monkeypatch.setattr(mr, "tool_versions", lambda _image: {})
    monkeypatch.setattr(
        mr,
        "preflight",
        lambda *_args, **_kwargs: ("a" * 40, "v1.2.2", "d" * 40, None),
    )
    monkeypatch.setattr(mr, "sha256", lambda _path: "e" * 64)
    monkeypatch.setattr(mr, "fast_checks", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(mr, "build_and_smoke", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(mr, "provider_preflight", lambda _gate_config: None)
    provider_calls = []
    monkeypatch.setattr(
        mr, "provider_checks", lambda *_args, **_kwargs: provider_calls.append(True)
    )
    monkeypatch.setattr(mr, "_copy_distributions", lambda _path: [])
    base = mr.ArmResults("base")
    head = mr.ArmResults("head")
    for arm in (base, head):
        arm.by_case["case"] = [True]
        arm.case_tier["case"] = "stable"
        arm.by_test[("model", "test")] = [True]
        arm.lock_sha256 = "f" * 64
    advisory = mr.Diff(regressions=["collapse"], markdown="advisory report")
    monkeypatch.setattr(mr, "capability_diff", lambda *_args, **_kwargs: (advisory, base, head))
    monkeypatch.setattr(mr, "generated_change_notes", lambda *_args: "changes")
    draft_calls = []

    def fake_draft(*call_args):
        assert provider_calls == [True]
        draft_calls.append(call_args)
        return "https://github.example/draft", 42

    monkeypatch.setattr(mr, "create_or_update_draft", fake_draft)

    assert mr.ci_main(args) == 0
    assert len(draft_calls) == 1
    manifest = json.loads((tmp_path / "artifacts" / "release-manifest.json").read_text())
    assert manifest["status"] == "passed"
    assert manifest["capability"]["hard_gate_outcome"] == "passed"
    assert manifest["capability"]["advisory"]["collapses"] == ["collapse"]
    assert manifest["github_release_database_id"] == 42


def test_release_runner_contains_no_publish_operation(mr):
    source = (REPO / "scripts/make_release.py").read_text()
    assert "--draft=false" not in source
    assert "def publish(" not in source


@pytest.mark.parametrize(
    "outcome",
    [
        "passed",
        "skipped",
        "failure",
        "error",
        "empty",
        "partial",
        "missing",
        "malformed",
        "exit",
        "duplicate",
        "wrong_name",
        "wrong_module",
    ],
)
def test_provider_gate_requires_seven_passes(mr, monkeypatch, tmp_path, outcome):
    monkeypatch.setenv("NOOA_TEST_OMITTED_REASONING", "1")
    calls = []
    identities = sorted(mr.provider_cases())
    first = identities[0]
    nodes = {
        (path.removesuffix(".py").replace("/", "."), function): path
        for path, function in (node.split("::") for node in mr.PROVIDER_TESTS)
    }

    def run(cmd, **kwargs):
        calls.append(cmd[-1])
        assert kwargs["env"]["NOOA_RUN_OPEN_MODEL_REPLAY"] == "1"
        assert kwargs["env"]["NOOA_RUN_CACHE_RESUME_LIVE"] == "1"
        assert "NOOA_TEST_OMITTED_REASONING" not in kwargs["env"]
        assert kwargs["timeout"] == 900
        assert kwargs["check"] is False
        assert cmd[cmd.index("--reruns") + 1] == "0"
        # One case per process: "<path>::<function>[<family>]".
        path, case = cmd[-1].split("::")
        module = path.removesuffix(".py").replace("/", ".")
        identity = (module, case)
        assert identity in identities
        assert nodes[(module, case.split("[")[0])] == path
        report = Path(cmd[cmd.index("--junitxml") + 1])
        if outcome == "exit" and identity == first:
            raise mr.ReleaseError("pytest failed")
        if outcome == "missing" and identity == first:
            return subprocess.CompletedProcess(cmd, 1, "", "")
        if outcome == "malformed" and identity == first:
            report.write_text("invalid", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 1, "", "")
        written = identity
        if identity == first:
            if outcome == "duplicate":
                written = identities[1]
            elif outcome == "wrong_name":
                written = (first[0], "unrelated_test")
            elif outcome == "wrong_module":
                written = ("unrelated_module", first[1])
        keep = outcome != "empty" and not (outcome == "partial" and identity == first)
        child = (
            f"<{outcome}/>"
            if outcome in {"skipped", "failure", "error"} and identity == first
            else ""
        )
        report.write_text(
            "<testsuites><testsuite>"
            + (
                f'<testcase classname="{written[0]}" name="{written[1]}">{child}</testcase>'
                if keep
                else ""
            )
            + "</testsuite></testsuites>",
            encoding="utf-8",
        )
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mr, "run", run)
    manifest = mr.ReleaseManifest(tmp_path / "manifest.json", {})
    if outcome == "passed":
        mr.provider_checks(tmp_path, manifest)
        assert manifest.data["provider_validation"]["outcome"] == "passed"
    else:
        with pytest.raises(mr.ReleaseError):
            mr.provider_checks(tmp_path, manifest)
        assert manifest.data["provider_validation"]["outcome"] == "failed"
    # Every case runs in its own process, even when another case fails.
    assert sorted(calls) == sorted(
        f"{node}[{family}]" for node, families in mr.PROVIDER_TESTS.items() for family in families
    )


@pytest.mark.parametrize("with_config", [False, True])
def test_provider_preflight_checks_aliases_without_provider_calls(
    mr, monkeypatch, tmp_path, with_config
):
    gate_config = tmp_path / "gate.yaml" if with_config else None
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", "/ambient.yaml")
    calls = []

    def run(cmd, **kwargs):
        calls.append((cmd, kwargs["env"].get("NEMO_OO_LLM_CONFIG")))
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(mr, "run", run)
    mr.provider_preflight(gate_config)
    assert calls == [
        (
            ["uv", "run", "--frozen", "python", "-m", "tests.integration._release_gate"],
            str(gate_config) if gate_config else "/ambient.yaml",
        )
    ]


def test_provider_preflight_runs_the_real_alias_check(mr):
    """Without the gate config the check fails before any build or paid call."""
    proc = subprocess.run(
        [sys.executable, "-m", "tests.integration._release_gate"],
        cwd=REPO,
        capture_output=True,
        text=True,
    )
    if proc.returncode == 0:
        pytest.skip("release-gate aliases are installed in this environment")
    assert "release-gate-openai" in proc.stderr


def test_provider_gate_reports_unwritable_evidence_directory(mr, monkeypatch, tmp_path):
    def unwritable(*_args, **_kwargs):
        raise OSError("No space left on device")

    monkeypatch.setattr(mr.tempfile, "mkdtemp", unwritable)
    monkeypatch.setattr(mr, "run", lambda *_args, **_kwargs: pytest.fail("ran pytest"))
    manifest = mr.ReleaseManifest(tmp_path / "manifest.json", {})
    with pytest.raises(mr.ReleaseError, match="No space left on device"):
        mr.provider_checks(tmp_path / "artifacts", manifest)
    assert manifest.data["provider_validation"]["outcome"] == "failed"


def test_provider_gate_cases_match_the_collected_live_tests(mr, tmp_path):
    """Renaming a test, module or family must change the gate's expected cases too."""
    report = tmp_path / "collected.xml"
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"NOOA_RUN_CACHE_RESUME_LIVE", "NOOA_RUN_OPEN_MODEL_REPLAY"}
    }
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-m",
            "integration",
            "-o",
            "junit_family=xunit1",
            "--junitxml",
            str(report),
            *mr.PROVIDER_TESTS,
        ],
        cwd=REPO,
        env=env,
        check=True,
        capture_output=True,
    )
    cases = ET.parse(report).findall(".//testcase")
    assert all(case.find("skipped") is not None for case in cases)  # no provider calls
    assert {(case.get("classname"), case.get("name")) for case in cases} == mr.provider_cases()
    assert len(cases) == len(mr.provider_cases())


@pytest.mark.parametrize("with_config", [False, True])
def test_provider_gate_loads_gate_config_through_env(mr, monkeypatch, tmp_path, with_config):
    gate_config = tmp_path / "gate.yaml" if with_config else None
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", "/ambient.yaml")

    def run(cmd, **kwargs):
        assert cmd[:4] == ["uv", "run", "--frozen", "pytest"]
        expected = str(gate_config) if gate_config else "/ambient.yaml"
        assert kwargs["env"]["NEMO_OO_LLM_CONFIG"] == expected
        raise mr.ReleaseError("stop before provider calls")

    monkeypatch.setattr(mr, "run", run)
    with pytest.raises(mr.ReleaseError, match="stop before provider calls"):
        mr.provider_checks(tmp_path, gate_config=gate_config)


def test_local_release_rejects_gate_config(mr, tmp_path):
    """Local provider checks and capability diff both use the ambient registry."""
    gate_config = tmp_path / "gate.yaml"
    args = mr._parser().parse_args(["v1.2.3", "--gate-config", str(gate_config)])
    with pytest.raises(mr.ReleaseError, match="require --ci"):
        mr.local_main(args)


def _stub_local_release(mr, monkeypatch, order):
    monkeypatch.setattr(mr, "quickstart_api_key", lambda: "test-key")
    monkeypatch.setattr(mr, "preflight", lambda *_args: ("a" * 40, "v1.2.2", "b" * 40, None))
    monkeypatch.setattr(mr, "fast_checks", lambda: None)
    monkeypatch.setattr(mr, "build_and_smoke", lambda *_args: order.append("build"))
    monkeypatch.setattr(
        mr,
        "provider_preflight",
        lambda gate_config: order.append(("provider_preflight", gate_config)),
    )
    monkeypatch.setattr(
        mr,
        "provider_checks",
        lambda *_args, **kwargs: order.append(("provider_checks", kwargs.get("gate_config"))),
    )
    clean = mr.Diff(markdown="clean")
    monkeypatch.setattr(
        mr,
        "capability_diff",
        lambda *_args, **_kwargs: order.append("capability") or (clean, None, None),
    )


def test_local_release_checks_provider_setup_before_build(mr, monkeypatch):
    order = []
    _stub_local_release(mr, monkeypatch, order)
    assert mr.local_main(mr._parser().parse_args(["v1.2.3", "--checks-only"])) == 0
    assert order == [
        ("provider_preflight", None),
        "build",
        ("provider_checks", None),
        "capability",
    ]


def test_skip_capability_also_skips_paid_provider_checks(mr, monkeypatch):
    order = []
    _stub_local_release(mr, monkeypatch, order)
    args = mr._parser().parse_args(["v1.2.3", "--skip-capability", "--checks-only"])
    assert mr.local_main(args) == 0
    assert order == ["build"]


def test_existing_publication_workflow_still_uses_published_release_trigger():
    workflow = (REPO / ".github/workflows/publish.yml").read_text()
    assert "release:" in workflow
    assert "types: [published]" in workflow
    assert "workflow_dispatch:" in workflow
    assert "if: github.event_name == 'release'" in workflow


@pytest.mark.parametrize("failure", [None, "install", "example", "timeout", "unexpected"])
def test_fresh_wheel_quickstarts_isolate_customer_install_and_record_failures(
    mr, tmp_path, monkeypatch, failure
):
    """Verify environment isolation and durable evidence across smoke failures."""
    wheel = tmp_path / "nooa-1.2.3-py3-none-any.whl"
    wheel.touch()
    manifest = mr.ReleaseManifest(tmp_path / "evidence" / "release-manifest.json", {})
    monkeypatch.setenv("NVIDIA_INTERNAL_API_KEY", "test-inference-key")
    monkeypatch.delenv("NVIDIA_INFERENCE_API_KEY", raising=False)
    monkeypatch.setenv("GH_TOKEN", "release-token-must-not-leak")
    monkeypatch.setenv("OPENAI_API_KEY", "different-provider-must-not-win")
    monkeypatch.setenv("PYTHONPATH", str(REPO / "src"))
    monkeypatch.setenv("UV_CONSTRAINT", "ambient-constraints.txt")
    monkeypatch.setenv("NEMO_OO_LLM_CONFIG", "ambient-registry.yaml")
    calls = []

    def fake_run(cmd, **kwargs):
        """Simulate subprocess outcomes without running external services."""
        calls.append((cmd, kwargs))
        assert kwargs["cwd"] != REPO
        assert kwargs["timeout"] > 0
        env = kwargs["env"]
        live = cmd[-1].endswith(tuple(mr.QUICKSTART_EXAMPLES))
        assert env.get("NVIDIA_INFERENCE_API_KEY") == ("test-inference-key" if live else None)
        for name in (
            "GH_TOKEN",
            "OPENAI_API_KEY",
            "PYTHONPATH",
            "UV_CONSTRAINT",
            "NEMO_OO_LLM_CONFIG",
        ):
            assert name not in env
        assert env["PYTHON_DOTENV_DISABLED"] == "1"
        if "install" in cmd and failure == "install":
            return subprocess.CompletedProcess(cmd, 1, "", "resolver failed")
        if "-c" in cmd:
            Path(cmd[-1]).write_text(
                json.dumps({"packages": {"nooa": "1.2.3", "example-dependency": "4.5.6"}}),
                encoding="utf-8",
            )
            return subprocess.CompletedProcess(
                cmd,
                0,
                "import banner on stdout",
                "",
            )
        if cmd[-1].endswith(mr.QUICKSTART_EXAMPLES[0]):
            copied = Path(cmd[-1])
            assert copied.parent == kwargs["cwd"]
            assert copied.read_bytes() == (REPO / "examples/quickstart" / copied.name).read_bytes()
            assert cmd[1:3] == ["-I", "-u"]
            assert Path(cmd[-2]).name == "quickstart_smoke.py"
            assert Path(cmd[-2]).read_bytes() == (REPO / "scripts/quickstart_smoke.py").read_bytes()
            if failure == "timeout":
                raise mr.ReleaseError("command timed out\npartial output test-inference-key")
            if failure == "example":
                return subprocess.CompletedProcess(cmd, 1, "", "error test-inference-key")
            if failure == "unexpected":
                raise TypeError("unexpected failure test-inference-key")
        return subprocess.CompletedProcess(cmd, 0, "OK", "")

    monkeypatch.setattr(mr, "run", fake_run)
    if failure:
        with pytest.raises(mr.ReleaseError):
            mr.fresh_wheel_quickstarts(wheel, manifest)
    else:
        mr.fresh_wheel_quickstarts(wheel, manifest)
    report = json.loads((manifest.path.parent / "quickstart-smoke/result.json").read_text())
    assert report == json.loads(manifest.path.read_text())["quickstart_smoke"]
    assert report["outcome"] == ("failed" if failure else "passed")
    install = next(cmd for cmd, _ in calls if "install" in cmd)
    assert install[:4] == ["uv", "--no-config", "pip", "install"]
    assert install[-3:] == ["--index-url", "https://pypi.org/simple", str(wheel)]
    if failure in ("example", "timeout", "unexpected"):
        assert report["examples"][0]["outcome"] == "failed"
        assert [case["outcome"] for case in report["examples"][1:]] == ["not_run", "not_run"]
    if failure == "timeout":
        log = manifest.path.parent / "quickstart-smoke" / f"{mr.QUICKSTART_EXAMPLES[0]}.log"
        assert "partial output [REDACTED]" in log.read_text()
    if failure is None:
        assert [case["example"] for case in report["examples"]] == mr.QUICKSTART_EXAMPLES
        assert all(case["outcome"] == "passed" for case in report["examples"])
        assert report["validator_sha256"] == mr.sha256(REPO / "scripts/quickstart_smoke.py")
    for log in (manifest.path.parent / "quickstart-smoke").iterdir():
        assert "test-inference-key" not in log.read_text()


def test_fresh_wheel_quickstarts_require_credentials(mr, tmp_path, monkeypatch):
    """Missing credentials must produce explicit failed smoke evidence."""
    monkeypatch.delenv("NVIDIA_INTERNAL_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_INFERENCE_API_KEY", raising=False)
    manifest = mr.ReleaseManifest(tmp_path / "release-manifest.json", {})
    with pytest.raises(mr.ReleaseError, match="require NVIDIA"):
        mr.fresh_wheel_quickstarts(tmp_path / "nooa.whl", manifest)
    assert manifest.data["quickstart_smoke"]["outcome"] == "failed"


@pytest.mark.parametrize("flags", [[], ["--skip-capability"], ["--checks-only"], ["--dry-run"]])
def test_local_release_requires_credentials_before_checks(mr, monkeypatch, flags):
    """Local release modes must reject missing credentials before expensive checks."""
    monkeypatch.delenv("NVIDIA_INTERNAL_API_KEY", raising=False)
    monkeypatch.delenv("NVIDIA_INFERENCE_API_KEY", raising=False)
    monkeypatch.setattr(
        mr, "preflight", lambda *_args: pytest.fail("preflight ran before checking credentials")
    )
    with pytest.raises(mr.ReleaseError, match="require NVIDIA"):
        mr.local_main(mr._parser().parse_args(["v1.2.3", *flags]))


@pytest.mark.parametrize("partial", ["partial output", b"partial output"])
def test_timeout_preserves_partial_output(mr, monkeypatch, partial):
    """Timeout diagnostics must retain both byte and text subprocess output."""

    def timed_out(*_args, **_kwargs):
        """Model a timeout that retains partial stdout and stderr."""
        raise subprocess.TimeoutExpired(["python"], 1, output=partial, stderr=b"partial stderr")

    monkeypatch.setattr(mr.subprocess, "run", timed_out)
    with pytest.raises(mr.ReleaseError, match="partial output\\s*partial stderr"):
        mr.run(["python"], timeout=1)


@pytest.mark.parametrize("fail_quickstart", [False, True])
def test_built_core_wheel_must_pass_quickstarts_before_combined_smoke(
    mr, tmp_path, monkeypatch, fail_quickstart
):
    """Fresh core-wheel failures must stop the combined-package smoke checks."""
    monkeypatch.setattr(mr, "REPO", tmp_path)
    monkeypatch.setattr(mr, "temporary_tag", lambda *_args: nullcontext())
    manifest = mr.ReleaseManifest(tmp_path / "release-manifest.json", {})
    calls = []

    def fake_run(cmd, **kwargs):
        """Simulate subprocess outcomes without running external services."""
        calls.append(cmd)
        if "build" in cmd:
            dist = tmp_path / "dist"
            dist.mkdir(exist_ok=True)
            package = cmd[cmd.index("--package") + 1].replace("-", "_")
            (dist / f"{package}-1.2.3-py3-none-any.whl").touch()
        return subprocess.CompletedProcess(cmd, 0, "1.2.3", "")

    def quickstarts(wheel, received_manifest):
        """Check that the core-only gate runs before combined-package installation."""
        assert wheel.name == "nooa-1.2.3-py3-none-any.whl"
        assert received_manifest is manifest
        assert not any("install" in cmd for cmd in calls)
        calls.append(["quickstarts"])
        if fail_quickstart:
            raise mr.ReleaseError("live quickstart failed")

    monkeypatch.setattr(mr, "run", fake_run)
    monkeypatch.setattr(mr, "fresh_wheel_quickstarts", quickstarts)
    monkeypatch.setattr(
        mr.subprocess, "run", lambda *args, **kwargs: subprocess.CompletedProcess([], 0, "OK", "")
    )
    if fail_quickstart:
        with pytest.raises(mr.ReleaseError, match="live quickstart failed"):
            mr.build_and_smoke("v1.2.3", "a" * 40, manifest)
        assert not any("install" in cmd for cmd in calls)
    else:
        mr.build_and_smoke("v1.2.3", "a" * 40, manifest)
        assert any("install" in cmd for cmd in calls)
    assert calls.count(["quickstarts"]) == 1
