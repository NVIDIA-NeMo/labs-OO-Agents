# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Conventional Commits pull request titles, and the changelog made from them.

Every pull request title follows Conventional Commits
(https://www.conventionalcommits.org/en/v1.0.0/)::

    <type>(<scope>)!: <description>

``type`` is one of ``TYPES``; ``(scope)`` is optional and names the package or
area (``nooa-atom``, ``unifiedllm``...); ``!`` marks a breaking change. Pull
requests do not edit ``CHANGELOG.md``: at release, ``notes`` turns the titles of
the pull requests merged since the last tag into the new changelog section, so
merging one pull request no longer makes every other one conflict.

Commands::

    uv run python scripts/conventional_changelog.py check-title "fix(atom): keep the session"
    uv run python scripts/conventional_changelog.py check-changelog --base origin/main --head-ref BRANCH
    uv run python scripts/conventional_changelog.py notes --since v0.0.13 [--until HEAD]

``notes`` reads only the commits made on ``main`` itself (``git log
--first-parent``): one squash commit per pull request, titled with the pull
request title and its number, "<title> (#N)". Older pull requests were merged
with merge commits titled "Merge pull request #N from ..."; those carry the
title on their first body line, which is used instead.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent

TYPES = (
    "feat",
    "fix",
    "perf",
    "refactor",
    "docs",
    "test",
    "build",
    "ci",
    "chore",
    "style",
    "revert",
)
TITLE_RE = re.compile(
    r"^(?P<type>[a-z]+)(?:\((?P<scope>[^()\s][^()]*)\))?(?P<bang>!)?: (?P<desc>\S.*)$"
)
MERGE_RE = re.compile(r"^Merge pull request #(?P<pr>\d+) from \S+$")
PR_SUFFIX_RE = re.compile(r"\s*\(#(?P<pr>\d+)\)$")
RELEASE_BRANCH_PREFIX = "release/"

# Changelog sections, in order; types not listed go under "Other changes".
SECTIONS = (
    ("Breaking changes", None),
    ("Features", ("feat",)),
    ("Fixes", ("fix",)),
    ("Performance", ("perf",)),
    ("Documentation", ("docs",)),
)
OTHER = "Other changes"


@dataclass(frozen=True)
class Entry:
    """One merged pull request (or direct commit on main) for the changelog."""

    title: str
    type: str | None = None
    scope: str | None = None
    breaking: bool = False
    description: str = ""
    pr: int | None = None


def title_problem(title: str) -> str | None:
    """Why ``title`` is not a Conventional Commits title, or ``None`` when it is."""
    m = TITLE_RE.match(title.strip())
    if m is None:
        return "it must look like '<type>(<scope>): <description>', e.g. 'fix(nooa-atom): keep the session'"
    if m["type"] not in TYPES:
        return f"type {m['type']!r} is not one of: {', '.join(TYPES)}"
    if title != title.strip():
        return "it has leading or trailing spaces"
    return None


def parse(title: str, body: str = "", pr: int | None = None) -> Entry:
    """An ``Entry`` for a commit title; one that does not follow the format keeps only its text."""
    title = title.strip()
    suffix = PR_SUFFIX_RE.search(title)
    if suffix:
        pr = pr or int(suffix["pr"])
        title = title[: suffix.start()]
    m = TITLE_RE.match(title)
    if m is None or m["type"] not in TYPES:
        return Entry(title=title, pr=pr)
    breaking = bool(m["bang"]) or bool(re.search(r"^BREAKING[ -]CHANGE: ", body, re.M))
    return Entry(title, m["type"], m["scope"], breaking, m["desc"], pr)


def entry_for_commit(subject: str, body: str) -> Entry:
    """The ``Entry`` of one first-parent commit on main (a squash commit, or an old merge commit)."""
    merge = MERGE_RE.match(subject.strip())
    if merge:
        lines = [line for line in body.splitlines() if line.strip()]
        title = lines[0] if lines else subject
        return parse(title, "\n".join(lines[1:]), int(merge["pr"]))
    return parse(subject, body)


def render(entries: Iterable[Entry], repo_url: str = "") -> str:
    """Markdown bullets grouped by section; empty sections are left out."""

    def bullet(e: Entry) -> str:
        text = (e.description or e.title).replace("\N{ROBOT FACE}", "").strip()
        if e.scope:
            text = f"**{e.scope}:** {text}"
        if e.pr is not None:
            text += f" ([#{e.pr}]({repo_url}/pull/{e.pr}))" if repo_url else f" (#{e.pr})"
        return f"- {text}"

    entries = list(entries)
    groups: dict[str, list[Entry]] = {name: [] for name, _ in SECTIONS}
    groups[OTHER] = []
    for e in entries:
        if e.breaking:
            groups["Breaking changes"].append(e)
            continue
        for name, types in SECTIONS[1:]:
            if e.type in types:
                groups[name].append(e)
                break
        else:
            groups[OTHER].append(e)
    out: list[str] = []
    for name, items in groups.items():
        if items:
            out.append(f"### {name}\n")
            out.extend(bullet(e) for e in items)
            out.append("")
    return "\n".join(out)


def first_parent_commits(
    since: str, until: str = "HEAD", root: Path = REPO
) -> list[tuple[str, str]]:
    """``(subject, body)`` of the commits made on the branch itself, oldest first."""
    out = subprocess.run(
        ["git", "log", "--first-parent", "--reverse", "--format=%s%x1f%b%x1e", f"{since}..{until}"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    commits = []
    for record in out.split("\x1e"):
        if record.strip():
            subject, _, body = record.strip("\n").partition("\x1f")
            commits.append((subject, body))
    return commits


def edited_changelogs(changed: Iterable[str], head_ref: str = "") -> list[str]:
    """The changed paths that are a ``CHANGELOG.md``; none for a release branch."""
    if head_ref.startswith(RELEASE_BRANCH_PREFIX):
        return []
    return sorted(p for p in changed if Path(p).name == "CHANGELOG.md")


def changed_paths(base: str, root: Path = REPO) -> list[str]:
    """Paths changed on ``HEAD`` since it left ``base``, verbatim.

    ``--no-renames`` lists both sides of a rename, so renaming ``CHANGELOG.md``
    away still shows as a change to it; ``-z`` keeps paths unquoted.
    """
    out = subprocess.run(
        ["git", "diff", "--name-only", "--no-renames", "-z", f"{base}...HEAD"],
        cwd=root,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return [path for path in out.split("\0") if path]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    t = sub.add_parser("check-title", help="fail unless the title follows Conventional Commits")
    t.add_argument("title")
    c = sub.add_parser("check-changelog", help="fail if a CHANGELOG.md was edited directly")
    c.add_argument("--base", default="origin/main", help="branch the pull request targets")
    c.add_argument("--head-ref", default="", help="the pull request's branch name")
    n = sub.add_parser("notes", help="print the changelog section for the commits since a tag")
    n.add_argument("--since", required=True, help="previous release tag, e.g. v0.0.13")
    n.add_argument("--until", default="HEAD")
    n.add_argument("--repo-url", default="https://github.com/NVIDIA-NeMo/labs-OO-Agents")
    args = parser.parse_args(argv)

    if args.command == "check-title":
        problem = title_problem(args.title)
        if problem is None:
            print(f"OK: {args.title}")
            return 0
        print(
            f"Pull request title {args.title!r} is not a Conventional Commits title: {problem}.",
            file=sys.stderr,
        )
        print(
            "Rename the pull request, e.g. 'feat(nooa-atom): ...', 'fix: ...', or 'feat!: ...' for a "
            "breaking change. The title becomes its changelog entry. See CONTRIBUTING.md.",
            file=sys.stderr,
        )
        return 1
    if args.command == "check-changelog":
        edited = edited_changelogs(changed_paths(args.base), args.head_ref)
        if not edited:
            print("No CHANGELOG.md edits.")
            return 0
        print("This pull request edits " + ", ".join(edited) + ".", file=sys.stderr)
        print(
            "Do not edit CHANGELOG.md in a pull request: it makes every other open pull request\n"
            "conflict. The pull request title is the changelog entry (Conventional Commits; see\n"
            "CONTRIBUTING.md); put details in the description. Undo the CHANGELOG.md change.",
            file=sys.stderr,
        )
        return 1
    entries = [entry_for_commit(s, b) for s, b in first_parent_commits(args.since, args.until)]
    print(render(entries, args.repo_url), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
