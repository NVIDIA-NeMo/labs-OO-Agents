# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Changelog entries as one file per pull request.

Pull requests do not edit ``CHANGELOG.md``: each one adds its entries in a
new file in the ``changelog.d/`` folder next to the changelog it belongs to
(``changelog.d/`` for the root changelog, ``packages/nooa-atom/changelog.d/``
for ``nooa-atom``). New files never conflict, so merging one pull request no
longer makes every other one conflict.

``collect`` moves the entries into the changelogs at release time::

    uv run python scripts/changelog_fragments.py collect [--dry-run]

``check`` is the CI guard: it fails when a pull request edits a
``CHANGELOG.md`` directly. A release branch (``release/...``) is exempt,
since it is where ``collect`` runs::

    uv run python scripts/changelog_fragments.py check --base origin/main --head-ref BRANCH
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

# Folder holding a changelog and its ``changelog.d/`` fragments, relative to the repository.
CHANGELOG_DIRS = (Path("."), Path("packages/nooa-atom"))
FRAGMENT_DIR = "changelog.d"
UNRELEASED = "## [Unreleased]"
RELEASE_BRANCH_PREFIX = "release/"


def fragments(changelog_dir: Path) -> list[Path]:
    """The fragment files of one changelog, in name order (the README is not one)."""
    folder = changelog_dir / FRAGMENT_DIR
    if not folder.is_dir():
        return []
    return sorted(p for p in folder.glob("*.md") if p.name.lower() != "readme.md")


def insert_entries(changelog: str, entries: Iterable[str]) -> str:
    """``changelog`` with ``entries`` added at the top of its ``[Unreleased]`` section."""
    text = "\n".join(e.strip("\n") for e in entries if e.strip())
    if not text:
        return changelog
    lines = changelog.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if line.strip() == UNRELEASED:
            at = i + 1
            while at < len(lines) and not lines[at].strip():
                at += 1
            rest = lines[at:]
            gap = "\n" if rest and not rest[0].startswith("## ") else "\n\n"
            return "".join(lines[: i + 1]) + "\n" + text + gap + "".join(rest)
    raise ValueError(f"no {UNRELEASED!r} heading in the changelog")


def collect(root: Path = REPO, *, dry_run: bool = False) -> list[Path]:
    """Move every fragment into its changelog; return the fragments moved."""
    moved: list[Path] = []
    for rel in CHANGELOG_DIRS:
        folder = root / rel
        found = fragments(folder)
        if not found:
            continue
        changelog = folder / "CHANGELOG.md"
        updated = insert_entries(
            changelog.read_text(encoding="utf-8"),
            (p.read_text(encoding="utf-8") for p in found),
        )
        if not dry_run:
            changelog.write_text(updated, encoding="utf-8")
            for p in found:
                p.unlink()
        moved.extend(found)
    return moved


def edited_changelogs(changed: Iterable[str], head_ref: str = "") -> list[str]:
    """The changed paths that are a ``CHANGELOG.md``; none for a release branch."""
    if head_ref.startswith(RELEASE_BRANCH_PREFIX):
        return []
    return sorted(p for p in changed if Path(p).name == "CHANGELOG.md")


def changed_paths(base: str, root: Path = REPO) -> list[str]:
    """Paths changed on ``HEAD`` since it left ``base``."""
    out = subprocess.run(
        ["git", "diff", "--name-only", f"{base}...HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [line for line in out.splitlines() if line]


def _check(base: str, head_ref: str) -> int:
    edited = edited_changelogs(changed_paths(base), head_ref)
    if not edited:
        print("No CHANGELOG.md edits.")
        return 0
    print("This pull request edits " + ", ".join(edited) + ".", file=sys.stderr)
    print(
        "Do not edit CHANGELOG.md in a pull request: it makes every other open pull\n"
        "request conflict. Put your entries in a new file next to it instead, e.g.\n"
        "changelog.d/<your-branch>.md (packages/nooa-atom/changelog.d/ for\n"
        "nooa-atom), and undo the CHANGELOG.md change. See changelog.d/README.md.",
        file=sys.stderr,
    )
    return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    c = sub.add_parser("collect", help="move the fragments into the changelogs")
    c.add_argument("--dry-run", action="store_true", help="list them, change nothing")
    k = sub.add_parser("check", help="fail if a CHANGELOG.md was edited directly")
    k.add_argument("--base", default="origin/main", help="branch the pull request targets")
    k.add_argument("--head-ref", default="", help="the pull request's branch name")
    args = parser.parse_args(argv)
    if args.command == "check":
        return _check(args.base, args.head_ref)
    moved = collect(dry_run=args.dry_run)
    verb = "Would move" if args.dry_run else "Moved"
    print(f"{verb} {len(moved)} fragment(s):")
    for p in moved:
        print(f"  {p.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
