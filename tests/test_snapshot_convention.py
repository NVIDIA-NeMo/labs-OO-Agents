# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Text and values are bounded through ``nooa.snapshot`` (AGENTS.md, "Bounding text and values").

``nooa.snapshot`` is the one place that cuts text and bounds values: ``cut`` for a
string, ``TextStream`` for a stream, ``capture`` plus a renderer for a value. This
check reads the source (it imports nothing from the code under test) and fails on
three ways of going around it:

1. **Private imports.** ``nooa.snapshot._*`` is imported only inside
   ``src/nooa/snapshot``, and ``nooa._bounded_text`` only inside ``src/nooa``.
   Everything else uses the public names in ``nooa.snapshot``.
2. **Hand-rolled truncation.** A slice joined to a marker (``text[:200] + "..."``,
   ``f"{text[:200]}… (truncated)"``), ``textwrap.shorten`` and ``reprlib``.
3. **Literal limits.** A number written at a call site as ``head=``, ``tail=`` or a
   ``Limits(...)`` argument. Limits are configuration: a ``TruncationConfig`` field
   or a named constant.

Rule 1 has no exceptions. In rules 2 and 3 a line that limits size for another
reason (a protocol ceiling, rejecting an oversized upload) is exempt when it ends
with ``# snapshot: allow <reason>``; the reason is required.

Rule 2 found existing sites when it was added. They are frozen per file in
``HAND_ROLLED_BASELINE``. A file may only move down: remove a site and lower its
number (or delete its entry). New code does not get an entry. Rule 3 found none,
so ``LITERAL_LIMIT_BASELINE`` is empty and should stay empty.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Production source trees. Tests, examples and docs are free to slice strings.
SOURCE_ROOTS = ("src", "packages", "util")
SNAPSHOT_DIR = "src/nooa/snapshot/"
CORE_DIR = "src/nooa/"

# Words that mark a cut when they sit next to a slice.
MARKERS = ("...", "…", "truncated", "omitted", "more chars", "more characters")

# AGENTS.md, "Bounded values and output": a limit for another reason carries this marker.
ALLOW_MARKER = "# snapshot: allow"

USE_SNAPSHOT = (
    "Bound text and values with nooa.snapshot: cut() for a string, TextStream for a "
    "stream, capture() plus render_python()/render_json() for a value. "
    "See docs/snapshot-model.md. A size limit that is not a cut for a reader takes "
    "`# snapshot: allow <reason>` on its line."
)
USE_CONFIG = (
    "Limits are configuration. Read the number from a TruncationConfig field "
    "(nooa.config.effective(TruncationConfig)) or a named module constant."
)

# path -> number of hand-rolled truncation sites that existed when the rule was added.
HAND_ROLLED_BASELINE: dict[str, int] = {
    "packages/nooa-atom/src/nooa_atom/acp/event_bridge.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/agent.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/base.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/jobs.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/work_manager.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/work_shell.py": 2,
    "packages/nooa-atom/src/nooa_atom/session/session.py": 1,
    "packages/nooa-atom/src/nooa_atom/session/store.py": 1,
    "packages/nooa-atom/src/nooa_atom/skills/manager.py": 1,
    "packages/nooa-atom/src/nooa_atom/skills/mcp_servers.py": 1,
    "packages/nooa-atom/src/nooa_atom/skills/reflection.py": 1,
    "packages/nooa-atom/src/nooa_atom/tools/todo_list.py": 4,
    "packages/nooa-atom/src/nooa_atom/workspace/mcp_approval.py": 1,
    "packages/nooa-cli/src/nooa_cli/commands/_connect_wizard.py": 1,
    "packages/nooa-memory/src/nooa_memory/references.py": 1,
    "src/nooa/agentdoc/_structured.py": 1,
    "src/nooa/context_blocks/exceptions.py": 1,
    "src/nooa/mcp/tool.py": 3,
    "src/nooa/runtime/actor.py": 2,
    "src/nooa/runtime/channels.py": 2,
    "src/nooa/runtime/execution_namespace.py": 1,
    "src/nooa/runtime/harness_metrics.py": 1,
    "src/nooa/strategies/codeact.py": 4,
    "src/nooa/strategies/codeact_errors.py": 2,
    "src/nooa/strategies/codeact_v2.py": 1,
    "src/nooa/strategies/loop_guard.py": 1,
    "src/nooa/strategies/predict.py": 1,
    "src/nooa/strategies/pure_python.py": 1,
    "src/nooa/tools/todo.py": 1,
    "src/nooa/trace_explorer/explorer.py": 30,
    "src/nooa/unifiedllm/errors.py": 1,
    "src/nooa/unifiedllm/retry.py": 2,
    "src/nooa/unifiedllm/unifiedllm.py": 1,
    "util/eval_pipeline/src/eval_pipeline/scoring.py": 2,
}

# path -> number of literal limits that existed when the rule was added: none.
LITERAL_LIMIT_BASELINE: dict[str, int] = {}


def _production_files() -> Iterator[tuple[str, Path]]:
    for root in SOURCE_ROOTS:
        for path in sorted((REPO_ROOT / root).rglob("*.py")):
            relative = path.relative_to(REPO_ROOT).as_posix()
            parts = relative.split("/")
            if "tests" in parts or "node_modules" in parts or ".venv" in parts:
                continue
            yield relative, path


def _parse(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imported_modules(tree: ast.Module) -> Iterator[tuple[int, str]]:
    """Yield ``(line, dotted module)`` for every absolute import, one per imported name."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            yield node.lineno, node.module
            for alias in node.names:
                yield node.lineno, f"{node.module}.{alias.name}"


def _is_private_snapshot(module: str) -> bool:
    parts = module.split(".")
    return parts[:2] == ["nooa", "snapshot"] and len(parts) > 2 and parts[2].startswith("_")


def _is_bounded_text(module: str) -> bool:
    return module.split(".")[:2] == ["nooa", "_bounded_text"]


def _has_marker(node: ast.AST) -> bool:
    for child in ast.walk(node):
        if isinstance(child, ast.Constant) and isinstance(child.value, str):
            lowered = child.value.lower()
            if any(marker in lowered for marker in MARKERS):
                return True
    return False


def _has_slice(node: ast.AST) -> bool:
    return any(
        isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Slice)
        for child in ast.walk(node)
    )


def _hand_rolled_sites(tree: ast.Module) -> list[tuple[int, str]]:
    """Lines that cut text by hand: slice-plus-marker, ``textwrap.shorten``, ``reprlib``."""
    sites: dict[int, str] = {}
    nested: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            module = getattr(node, "module", None) or ""
            if "reprlib" in names or module == "reprlib":
                sites[node.lineno] = "reprlib"
            if module == "textwrap" and "shorten" in names:
                sites[node.lineno] = "textwrap.shorten"
        elif isinstance(node, ast.Attribute):
            if (
                node.attr == "shorten"
                and isinstance(node.value, ast.Name)
                and node.value.id == "textwrap"
            ):
                sites[node.lineno] = "textwrap.shorten"
        elif isinstance(node, ast.JoinedStr) or (
            isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
        ):
            if id(node) in nested:
                continue
            # One site per outermost expression: `a[:5] + "..." + b` is one cut.
            for child in ast.walk(node):
                if child is not node and isinstance(child, (ast.JoinedStr, ast.BinOp)):
                    nested.add(id(child))
            if _has_slice(node) and _has_marker(node):
                sites.setdefault(node.lineno, "slice joined to a marker")
    return sorted(sites.items())


def _is_positive_int(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value > 0  # 0 means "none of this end", not a tuned limit
    )


def _literal_limit_sites(tree: ast.Module) -> list[tuple[int, str]]:
    """Calls that pass a number as ``head=``/``tail=`` or to ``Limits(...)``."""
    sites: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        name = (
            callee.id
            if isinstance(callee, ast.Name)
            else callee.attr
            if isinstance(callee, ast.Attribute)
            else ""
        )
        if name == "Limits":
            literal = [arg for arg in node.args if _is_positive_int(arg)]
            literal += [kw.value for kw in node.keywords if _is_positive_int(kw.value)]
            if literal:
                sites.append((node.lineno, "Limits(...) with a literal number"))
            continue
        for keyword in node.keywords:
            if keyword.arg in ("head", "tail") and _is_positive_int(keyword.value):
                sites.append((node.lineno, f"{keyword.arg}= with a literal number"))
    return sites


def _allowed_lines(text: str) -> set[int]:
    """Lines marked ``# snapshot: allow <reason>``: a size limit that is not a cut for a reader."""
    allowed: set[int] = set()
    for number, line in enumerate(text.splitlines(), start=1):
        _, marker, reason = line.partition(ALLOW_MARKER)
        if marker and reason.strip():  # the reason is required
            allowed.add(number)
    return allowed


def _collect(finder) -> dict[str, list[tuple[int, str]]]:
    found: dict[str, list[tuple[int, str]]] = {}
    for relative, path in _production_files():
        if relative.startswith(SNAPSHOT_DIR):
            continue  # the implementation is where cutting is allowed
        text = path.read_text(encoding="utf-8")
        allowed = _allowed_lines(text)
        sites = [
            site for site in finder(ast.parse(text, filename=relative)) if site[0] not in allowed
        ]
        if sites:
            found[relative] = sites
    return found


def _ratchet_problems(
    found: dict[str, list[tuple[int, str]]], baseline: dict[str, int], name: str, advice: str
) -> list[str]:
    problems: list[str] = []
    counts = Counter({path: len(sites) for path, sites in found.items()})
    for path in sorted(set(counts) | set(baseline)):
        have, allowed = counts.get(path, 0), baseline.get(path, 0)
        if have > allowed:
            lines = ", ".join(f"line {line} ({what})" for line, what in found[path])
            problems.append(
                f"{path}: {have} sites, {allowed} allowed. {advice}\n    sites now: {lines}"
            )
        elif have < allowed:
            fix = f"set it to {have}" if have else "delete the entry"
            problems.append(
                f"{path}: {have} sites, {name} still says {allowed}. "
                f"Well done; now {fix} so the number cannot go back up."
            )
    return problems


def test_private_snapshot_modules_stay_private() -> None:
    problems: list[str] = []
    for relative, path in _production_files():
        for line, module in _imported_modules(_parse(path)):
            if _is_private_snapshot(module) and not relative.startswith(SNAPSHOT_DIR):
                problems.append(
                    f"{relative}:{line}: imports {module}. Private to nooa.snapshot; import the "
                    "public name from nooa.snapshot, or add one to its __init__."
                )
            if _is_bounded_text(module) and not relative.startswith(CORE_DIR):
                problems.append(
                    f"{relative}:{line}: imports {module}. Core-internal; use cut() and "
                    "TextStream from nooa.snapshot."
                )
    assert not problems, "\n".join(problems)


def test_no_new_hand_rolled_truncation() -> None:
    problems = _ratchet_problems(
        _collect(_hand_rolled_sites), HAND_ROLLED_BASELINE, "HAND_ROLLED_BASELINE", USE_SNAPSHOT
    )
    assert not problems, "\n".join(problems)


def test_no_new_literal_limits() -> None:
    problems = _ratchet_problems(
        _collect(_literal_limit_sites),
        LITERAL_LIMIT_BASELINE,
        "LITERAL_LIMIT_BASELINE",
        USE_CONFIG,
    )
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ('x = text[:200] + "..."', 1),
        ('x = f"{text[:200]}… (truncated)"', 1),
        ('x = head[:5] + "..." + tail[-5:]', 1),
        ("import textwrap\nx = textwrap.shorten(text, 80)", 1),
        ("import reprlib", 1),
        ("x = items[:10]", 0),
        ('x = "..." + name', 0),
        ('x = f"{text[:200]}"', 0),
        ("x = cut(text, head=limit, tail=0)", 0),
    ],
)
def test_hand_rolled_detector(source: str, expected: int) -> None:
    assert len(_hand_rolled_sites(ast.parse(source))) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("cut(text, head=80, tail=0)", 1),
        ("cut(text, head=80, tail=40)", 2),
        ("TextStream(unit='chars', head=limit, tail=limit // 2)", 0),
        ("Limits(max_chars=50_000)", 1),
        ("Limits(max_chars=config.max_chars)", 0),
        ("cut(text, head=0, tail=0)", 0),
        ("frame.head(n=5)", 0),
    ],
)
def test_literal_limit_detector(source: str, expected: int) -> None:
    assert len(_literal_limit_sites(ast.parse(source))) == expected


def test_allow_marker_needs_a_reason() -> None:
    text = (
        "a = b[:9] + '...'  # snapshot: allow protocol ceiling\n"
        "c = d[:9] + '...'  # snapshot: allow\n"
    )
    assert _allowed_lines(text) == {1}


@pytest.mark.parametrize(
    ("module", "private"),
    [
        ("nooa.snapshot._stream", True),
        ("nooa.snapshot._stream.TextStream", True),
        ("nooa.snapshot", False),
        ("nooa.snapshot.TextStream", False),
        ("nooa.snapshotting._x", False),
    ],
)
def test_private_snapshot_detector(module: str, private: bool) -> None:
    assert _is_private_snapshot(module) is private
