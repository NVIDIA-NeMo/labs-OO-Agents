# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``scripts/changelog_fragments.py`` (one changelog file per pull request)."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
_spec = importlib.util.spec_from_file_location(
    "changelog_fragments", REPO / "scripts" / "changelog_fragments.py"
)
cf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cf)

HEADER = "# Changelog\n\nIntro.\n\n## [Unreleased]\n\n"


def _repo(
    tmp_path: Path,
    root_entries: str = "- Old root entry.\n",
    atom_entries: str = "- Old atom entry.\n",
) -> Path:
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "README.md").write_text("# Not an entry\n")
    (tmp_path / "CHANGELOG.md").write_text(HEADER + root_entries + "\n## [0.0.1]\n\n- First.\n")
    atom = tmp_path / "packages" / "nooa-atom"
    (atom / "changelog.d").mkdir(parents=True)
    (atom / "CHANGELOG.md").write_text(HEADER + atom_entries)
    return tmp_path


def test_collect_moves_fragments_to_the_top_of_unreleased_and_deletes_them(tmp_path):
    root = _repo(tmp_path)
    (root / "changelog.d" / "b-branch.md").write_text("- B entry.\n")
    (root / "changelog.d" / "a-branch.md").write_text("- A entry,\n  wrapped.\n\n")
    (root / "packages/nooa-atom/changelog.d/atom-branch.md").write_text("- Atom entry.\n")

    moved = cf.collect(root)

    assert sorted(p.name for p in moved) == ["a-branch.md", "atom-branch.md", "b-branch.md"]
    assert (root / "CHANGELOG.md").read_text() == (
        HEADER + "- A entry,\n  wrapped.\n- B entry.\n- Old root entry.\n\n## [0.0.1]\n\n- First.\n"
    )
    assert (
        root / "packages/nooa-atom/CHANGELOG.md"
    ).read_text() == HEADER + "- Atom entry.\n- Old atom entry.\n"
    assert [p.name for p in (root / "changelog.d").iterdir()] == ["README.md"]
    assert not list((root / "packages/nooa-atom/changelog.d").iterdir())


def test_collect_into_an_empty_unreleased_section_keeps_the_next_heading_apart(tmp_path):
    root = _repo(tmp_path, root_entries="")
    (root / "changelog.d" / "x.md").write_text("- X.\n")
    cf.collect(root)
    assert (root / "CHANGELOG.md").read_text() == HEADER + "- X.\n\n## [0.0.1]\n\n- First.\n"


def test_dry_run_changes_nothing(tmp_path):
    root = _repo(tmp_path)
    fragment = root / "changelog.d" / "x.md"
    fragment.write_text("- X.\n")
    before = (root / "CHANGELOG.md").read_text()
    assert cf.collect(root, dry_run=True) == [fragment]
    assert fragment.exists()
    assert (root / "CHANGELOG.md").read_text() == before


def test_collect_without_fragments_changes_nothing(tmp_path):
    root = _repo(tmp_path)
    before = (root / "CHANGELOG.md").read_text()
    assert cf.collect(root) == []
    assert (root / "CHANGELOG.md").read_text() == before


def test_a_changelog_without_unreleased_is_an_error():
    with pytest.raises(ValueError, match="Unreleased"):
        cf.insert_entries("# Changelog\n\n## [0.0.1]\n", ["- X."])


def test_check_flags_direct_changelog_edits_except_on_release_branches():
    changed = [
        "src/nooa/x.py",
        "CHANGELOG.md",
        "packages/nooa-atom/CHANGELOG.md",
        "changelog.d/b.md",
    ]
    assert cf.edited_changelogs(changed, "fix/thing") == [
        "CHANGELOG.md",
        "packages/nooa-atom/CHANGELOG.md",
    ]
    assert cf.edited_changelogs(changed, "release/v0.0.10") == []
    assert cf.edited_changelogs(["changelog.d/b.md", "src/nooa/x.py"], "fix/thing") == []


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True)


def test_changed_paths_compares_with_where_the_branch_left_its_base(tmp_path):
    _git(tmp_path, "init", "-q", "-b", "main")
    _git(tmp_path, "config", "user.email", "t@example.com")
    _git(tmp_path, "config", "user.name", "T")
    (tmp_path / "CHANGELOG.md").write_text("a\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "base")
    _git(tmp_path, "switch", "-q", "-c", "topic")
    (tmp_path / "changelog.d").mkdir()
    (tmp_path / "changelog.d" / "topic.md").write_text("- T.\n")
    _git(tmp_path, "add", ".")
    _git(tmp_path, "commit", "-q", "-m", "topic")
    _git(tmp_path, "switch", "-q", "main")
    (tmp_path / "CHANGELOG.md").write_text("b\n")  # main moves on; not the topic's edit
    _git(tmp_path, "commit", "-q", "-am", "main")
    _git(tmp_path, "switch", "-q", "topic")
    assert cf.changed_paths("main", tmp_path) == ["changelog.d/topic.md"]


def test_the_repository_follows_the_layout():
    for rel in cf.CHANGELOG_DIRS:
        assert (REPO / rel / "CHANGELOG.md").read_text(encoding="utf-8").count(cf.UNRELEASED) == 1
        assert (REPO / rel / cf.FRAGMENT_DIR / "README.md").is_file()
