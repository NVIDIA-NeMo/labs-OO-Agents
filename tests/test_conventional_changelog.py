# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``scripts/conventional_changelog.py`` (PR titles and the changelog made from them)."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "conventional_changelog", REPO / "scripts" / "conventional_changelog.py"
)
cc = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = cc  # dataclasses look the module up
_spec.loader.exec_module(cc)


@pytest.mark.parametrize(
    "title",
    [
        "fix: keep the session",
        "feat(nooa-atom): add /trust",
        "feat(atom)!: drop the old flag",
        "docs(release notes): typo",
    ],
)
def test_valid_titles(title):
    assert cc.title_problem(title) is None
    assert cc.main(["check-title", title]) == 0


@pytest.mark.parametrize(
    ("title", "why"),
    [
        ("Fix the session", "must look like"),
        ("fix:no space", "must look like"),
        ("fix(): empty scope", "must look like"),
        ("feature: add x", "not one of"),
        ("FIX: shout", "must look like"),
        ("fix: ", "must look like"),
    ],
)
def test_invalid_titles(title, why, capsys):
    assert why in cc.title_problem(title)
    assert cc.main(["check-title", title]) == 1
    assert "Conventional Commits" in capsys.readouterr().err


def test_parse_reads_type_scope_breaking_and_pr_suffix():
    e = cc.parse("feat(atom)!: drop the flag (#12)")
    assert (e.type, e.scope, e.breaking, e.description, e.pr) == (
        "feat",
        "atom",
        True,
        "drop the flag",
        12,
    )
    assert cc.parse("fix: x", body="BREAKING CHANGE: y").breaking
    plain = cc.parse("Update README")
    assert (plain.type, plain.title) == (None, "Update README")


def test_old_merge_commits_use_the_title_on_their_first_body_line():
    e = cc.entry_for_commit(
        "Merge pull request #620 from NVIDIA-NeMo/remove-x", "\nfeat(sandbox): remove X\n"
    )
    assert (e.type, e.scope, e.description, e.pr) == ("feat", "sandbox", "remove X", 620)
    titled = cc.entry_for_commit("fix(media): keep images (#600)", "Long description.")
    assert (titled.type, titled.pr) == ("fix", 600)


def test_render_groups_entries_and_strips_agent_markers():
    entries = [
        cc.parse("fix(atom): keep it \N{ROBOT FACE}\N{ROBOT FACE}", pr=2),
        cc.parse("feat: add it", pr=1),
        cc.parse("feat(core)!: break it", pr=3),
        cc.parse("chore: tidy", pr=4),
        cc.parse("Some old title", pr=5),
    ]
    assert cc.render(entries) == (
        "### Breaking changes\n\n- **core:** break it (#3)\n\n"
        "### Features\n\n- add it (#1)\n\n"
        "### Fixes\n\n- **atom:** keep it (#2)\n\n"
        "### Other changes\n\n- tidy (#4)\n- Some old title (#5)\n"
    )
    assert "[#1](https://x/pull/1)" in cc.render(entries, "https://x")


def test_check_changelog_flags_direct_edits_except_on_release_branches():
    changed = ["src/x.py", "CHANGELOG.md", "packages/nooa-atom/CHANGELOG.md"]
    assert cc.edited_changelogs(changed, "fix/x") == [
        "CHANGELOG.md",
        "packages/nooa-atom/CHANGELOG.md",
    ]
    assert cc.edited_changelogs(changed, "release/v0.0.14") == []
    assert cc.edited_changelogs(["src/x.py"], "fix/x") == []


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_notes_reads_only_commits_made_on_main(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "T")
    (tmp_path / "a").write_text("a")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "chore: start")
    _git(tmp_path, "tag", "v0.0.1")
    _git(tmp_path, "switch", "-q", "-c", "topic")
    (tmp_path / "b").write_text("b")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "fix: an inner commit that is not an entry")
    _git(tmp_path, "switch", "-q", "main")
    _git(
        tmp_path,
        "merge",
        "-q",
        "--no-ff",
        "topic",
        "-m",
        "Merge pull request #7 from o/topic",
        "-m",
        "feat(atom): the PR",
    )
    commits = cc.first_parent_commits("v0.0.1", root=tmp_path)
    assert [cc.entry_for_commit(s, b).description for s, b in commits] == ["the PR"]


def test_the_titles_since_the_last_tag_render():
    """Smoke test on this repository's own history (skipped in shallow clones)."""
    tags = subprocess.run(
        ["git", "tag", "--sort=-creatordate"], cwd=REPO, capture_output=True, text=True
    ).stdout.split()
    if not tags:
        pytest.skip("no tags in this clone")
    commits = cc.first_parent_commits(tags[0], root=REPO)
    cc.render(cc.entry_for_commit(s, b) for s, b in commits)


def test_changed_paths_shows_a_renamed_changelog_and_unquoted_paths(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "T")
    (tmp_path / "CHANGELOG.md").write_text("# Changelog\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "chore: start")
    _git(tmp_path, "switch", "-q", "-c", "topic")
    _git(tmp_path, "mv", "CHANGELOG.md", "HISTORY.md")
    (tmp_path / "données").mkdir()
    (tmp_path / "données" / "CHANGELOG.md").write_text("x\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "chore: move it")
    changed = cc.changed_paths("main", root=tmp_path)
    assert cc.edited_changelogs(changed) == ["CHANGELOG.md", "données/CHANGELOG.md"]
