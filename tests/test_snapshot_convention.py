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
3. **Literal limits.** A positive integer literal written at a call site as ``head=``,
   ``tail=`` or a ``Limits(...)`` argument (``0`` is allowed: it turns that end off).
   Limits are configuration: a ``TruncationConfig`` field, or a field of the
   package's own config, read with ``nooa.config.effective(...)``.

Rule 1 has no exceptions. In rules 2 and 3 a line that limits size for another
reason (a protocol ceiling, rejecting an oversized upload) is exempt when it ends
with the comment ``# snapshot: allow <reason>``; the reason is required. A literal
limit is reported on the line of its argument, so in a multiline call the comment
goes on that argument's line.

Rules 2 and 3 found existing sites when they were added. Those are frozen per file
in ``HAND_ROLLED_BASELINE`` and ``LITERAL_LIMIT_BASELINE``. A file may only move
down: remove a site and lower its number (or delete its entry). New code does not
get an entry.
"""

from __future__ import annotations

import ast
import io
import tokenize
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
    "Limits are configuration. Read the number from a TruncationConfig field, or a "
    "field of the package's own config, with nooa.config.effective(...) "
    "(effective(TruncationConfig), effective(AtomLimits)). Not a module constant."
)

# path -> number of hand-rolled truncation sites that existed when the rule was added.
HAND_ROLLED_BASELINE: dict[str, int] = {
    "packages/nooa-atom/src/nooa_atom/acp/event_bridge.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/agent.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/base.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/jobs.py": 1,
    "packages/nooa-atom/src/nooa_atom/agent/work_manager.py": 1,
    "packages/nooa-atom/src/nooa_atom/session/session.py": 1,
    "packages/nooa-atom/src/nooa_atom/session/store.py": 1,
    "packages/nooa-atom/src/nooa_atom/skills/manager.py": 1,
    "packages/nooa-atom/src/nooa_atom/skills/mcp_servers.py": 1,
    "packages/nooa-atom/src/nooa_atom/skills/reflection.py": 1,
    "packages/nooa-atom/src/nooa_atom/tools/todo_list.py": 4,
    "packages/nooa-atom/src/nooa_atom/workspace/mcp_approval.py": 1,
    "packages/nooa-memory/src/nooa_memory/references.py": 1,
    "src/nooa/agentdoc/_structured.py": 1,
    "src/nooa/context_blocks/exceptions.py": 1,
    "src/nooa/mcp/tool.py": 3,
    "src/nooa/runtime/actor.py": 2,
    "src/nooa/runtime/channels.py": 1,
    "src/nooa/runtime/execution_namespace.py": 1,
    "src/nooa/runtime/harness_metrics.py": 1,
    "src/nooa/strategies/codeact.py": 3,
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

# path -> number of literal limits that existed when the rule was added.
LITERAL_LIMIT_BASELINE: dict[str, int] = {
    "src/nooa/runtime/channels.py": 1,
    "src/nooa/unifiedllm/unifiedllm.py": 2,
}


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


def _package(relative: str) -> list[str]:
    """The package of a source file: its directories below the last ``src``."""
    parts = relative.split("/")[:-1]
    if "src" in parts:
        parts = parts[len(parts) - parts[::-1].index("src") :]
    return parts


def _imported_modules(tree: ast.Module, relative: str) -> Iterator[tuple[int, str]]:
    """Yield ``(line, dotted module)`` for every import, one per imported name.

    A relative import is resolved against the package of ``relative`` (the file's path).
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            parts = node.module.split(".") if node.module else []
            if node.level:
                package = _package(relative)
                parts = package[: len(package) - (node.level - 1)] + parts
            module = ".".join(parts)
            if module:
                yield node.lineno, module
            for alias in node.names:
                yield node.lineno, f"{module}.{alias.name}" if module else alias.name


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


def _slices(node: ast.AST, *, head: bool) -> bool:
    """True if ``node`` holds a slice that keeps a head (``[:n]``) or a tail (``[-n:]``)."""
    for child in ast.walk(node):
        if isinstance(child, ast.Subscript) and isinstance(child.slice, ast.Slice):
            lower, upper = child.slice.lower, child.slice.upper
            if head and upper is not None:
                return True
            if not head and upper is None and isinstance(lower, ast.UnaryOp):
                return isinstance(lower.op, ast.USub)
    return False


def _parts(node: ast.AST) -> list[ast.AST]:
    """The pieces joined in order: the operands of an ``a + b + c`` chain or an f-string."""
    if isinstance(node, ast.JoinedStr):
        return list(node.values)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        return _parts(node.left) + _parts(node.right)
    return [node]


def _is_cut(node: ast.AST) -> bool:
    """A marker right after a head slice (``text[:200] + "..."``) or before a tail slice."""
    parts = _parts(node)
    return any(
        (_slices(left, head=True) and _has_marker(right))
        or (_has_marker(left) and _slices(right, head=False))
        for left, right in zip(parts, parts[1:], strict=False)
    )


def _module_aliases(tree: ast.Module, module: str) -> set[str]:
    """Names bound to ``module`` by ``import module`` or ``import module as name``."""
    return {
        alias.asname or alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
        if alias.name == module
    }


def _hand_rolled_sites(tree: ast.Module) -> list[tuple[int, str]]:
    """Cuts by hand, one per expression: slice-plus-marker, ``textwrap.shorten``, ``reprlib``."""
    sites: dict[tuple[int, int], str] = {}
    nested: set[int] = set()
    textwrap_names = _module_aliases(tree, "textwrap")
    for node in ast.walk(tree):
        where = (getattr(node, "lineno", 0), getattr(node, "col_offset", 0))
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [alias.name for alias in node.names]
            module = getattr(node, "module", None) or ""
            if "reprlib" in names or module == "reprlib":
                sites[where] = "reprlib"
            if module == "textwrap" and "shorten" in names:
                sites[where] = "textwrap.shorten"
        elif isinstance(node, ast.Attribute):
            if (
                node.attr == "shorten"
                and isinstance(node.value, ast.Name)
                and node.value.id in textwrap_names
            ):
                sites[where] = "textwrap.shorten"
        elif isinstance(node, ast.JoinedStr) or (
            isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add)
        ):
            if id(node) in nested or not _is_cut(node):
                continue
            # One site per outermost expression: `a[:5] + "..." + b` is one cut.
            nested.update(id(child) for child in ast.walk(node))
            sites[where] = "slice joined to a marker"
    return [(line, what) for (line, _), what in sorted(sites.items())]


def _is_positive_int(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Constant)
        and type(node.value) is int
        and node.value > 0  # 0 means "none of this end", not a tuned limit
    )


def _literal_limit_sites(tree: ast.Module) -> list[tuple[int, str]]:
    """Positive integer literals passed as ``head=``/``tail=`` or to ``Limits(...)``.

    Each is reported on its own line, so an exemption comment covers one argument.
    """
    sites: list[tuple[int, str]] = []
    limits_names = {"Limits"} | {
        alias.asname
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("nooa.snapshot")
        for alias in node.names
        if alias.name == "Limits" and alias.asname
    }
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
        if name in limits_names:
            literal = [arg for arg in node.args if _is_positive_int(arg)]
            literal += [kw for kw in node.keywords if _is_positive_int(kw.value)]
            # Report a keyword on its value's line: that is where its exemption comment sits.
            sites += [
                (
                    (arg.value if isinstance(arg, ast.keyword) else arg).lineno,
                    "Limits(...) with a literal number",
                )
                for arg in literal
            ]
            continue
        for keyword in node.keywords:
            if keyword.arg in ("head", "tail") and _is_positive_int(keyword.value):
                sites.append((keyword.value.lineno, f"{keyword.arg}= with a literal number"))
    return sites


def _allowed_lines(text: str) -> set[int]:
    """Lines with a ``# snapshot: allow <reason>`` comment: a size limit that is not a cut.

    Only real comments count (not the same text inside a string), and the reason is required.
    """
    allowed: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            _, marker, reason = token.string.partition(ALLOW_MARKER)
            if marker and reason.strip():
                allowed.add(token.start[0])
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
        for line, module in _imported_modules(_parse(path), relative):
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
        # An alias of textwrap is still textwrap; an unrelated `tw` is not.
        ("import textwrap as tw\nx = tw.shorten(text, 80)", 1),
        ("from textwrap import shorten as short", 1),
        ("x = tw.shorten(text, 80)", 0),
        # The marker must label the sliced value, not sit anywhere in the expression.
        ('x = f"Loading ... {path.suffix[1:]}"', 0),
        ('x = "..." + text[-200:]', 1),
        ('x = f"…{text[-200:]}"', 1),
        ("x = f\"{text[:200] + '...'}\"", 1),
        # Two cuts on one line are two sites.
        ('pair = (left[:5] + "...", right[:5] + "...")', 2),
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
        ("Limits(80)", 1),
        ("Limits(\n    80,\n    max_chars=50_000,\n)", 2),
        ("Limits(max_chars=config.max_chars)", 0),
        ("cut(text, head=0, tail=0)", 0),
        ("frame.head(n=5)", 0),
        ("from nooa.snapshot import Limits as SnapshotLimits\nSnapshotLimits(max_chars=50_000)", 1),
        ("SnapshotLimits(max_chars=50_000)", 0),
    ],
)
def test_literal_limit_detector(source: str, expected: int) -> None:
    assert len(_literal_limit_sites(ast.parse(source))) == expected


def test_literal_limit_is_reported_on_its_argument_line() -> None:
    source = "cut(\n    text,\n    head=80,  # snapshot: allow protocol ceiling\n    tail=40,\n)\n"
    sites = _literal_limit_sites(ast.parse(source))
    assert sites == [(3, "head= with a literal number"), (4, "tail= with a literal number")]
    assert [line for line, _ in sites if line not in _allowed_lines(source)] == [4]


def test_split_keyword_is_reported_on_its_value_line() -> None:
    source = (
        "cut(\n    head=\n        80,  # snapshot: allow protocol ceiling\n    tail=40,\n)\n"
        "Limits(\n    max_chars=\n        50_000,  # snapshot: allow protocol ceiling\n)\n"
    )
    sites = _literal_limit_sites(ast.parse(source))
    assert [line for line, _ in sites] == [3, 4, 8]
    assert [line for line, _ in sites if line not in _allowed_lines(source)] == [4]


def test_allow_marker_needs_a_reason() -> None:
    text = (
        "a = b[:9] + '...'  # snapshot: allow protocol ceiling\n"
        "c = d[:9] + '...'  # snapshot: allow\n"
        "e = f[:9] + '... # snapshot: allow example'\n"
        "g = (  # snapshot: allow \n"
        "    h[:9] + '...'\n"
        ")\n"
    )
    assert _allowed_lines(text) == {1}


@pytest.mark.parametrize(
    ("source", "relative", "module"),
    [
        ("from ..snapshot._keys import key_text", "src/nooa/runtime/x.py", "nooa.snapshot._keys"),
        ("from ..snapshot import _keys", "src/nooa/runtime/x.py", "nooa.snapshot._keys"),
        ("from .. import _bounded_text", "src/nooa/runtime/x.py", "nooa._bounded_text"),
        ("from . import _x", "src/nooa/snapshot/__init__.py", "nooa.snapshot._x"),
        ("from .agent import Agent", "packages/a/src/nooa_atom/b.py", "nooa_atom.agent"),
    ],
)
def test_relative_imports_are_resolved(source: str, relative: str, module: str) -> None:
    assert module in [name for _, name in _imported_modules(ast.parse(source), relative)]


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
