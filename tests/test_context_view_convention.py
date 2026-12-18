# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A context view decides what a model request contains (docs/context.md).

A ``ContextView`` yields the items of one request; the runtime collects them and
renders them. This check reads the source (it imports nothing from the code under
test) and fails on three ways of going around that split:

1. **Building a request outside the runtime.** ``render_context()`` and
   ``collect_context_items()`` are called only by the code that sends a request.
   Anything else that wants different request content writes a view.
2. **Placing a cache boundary outside a view.** ``CacheBoundary()`` is constructed
   only by a view, by the renderer for a view, and by the direct-connection client.
3. **A view module that depends on the runtime.** ``nooa.context_view`` and
   ``nooa.default_context_view`` import nothing from ``nooa.runtime``,
   ``nooa.strategies`` or ``nooa.agent`` when they load. A view receives its owner
   and call as arguments; an import under ``TYPE_CHECKING`` or inside a function is
   fine. Relative imports count too.

Each allow-list names a file and says why it is allowed. A new caller does not get
an entry: write a ``ContextView`` instead (skills/nooa-context-views/SKILL.md).
"""

from __future__ import annotations

import ast
from collections.abc import Iterator
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]

# Production source trees. Tests and examples may call anything.
SOURCE_ROOTS = ("src", "packages", "util")

WRITE_A_VIEW = (
    "Only the runtime builds model requests. To change what a request contains, write a "
    "ContextView (docs/context.md, skills/nooa-context-views/SKILL.md)."
)
VIEWS_OWN_CACHE = (
    "Views own cache placement. Yield CacheBoundary() from a ContextView; do not insert one "
    "into rendered messages."
)

# Functions that turn a view into a request -> the files that may call them, and why.
REQUEST_BUILDERS: dict[str, dict[str, str]] = {
    "render_context": {
        "src/nooa/runtime/actor.py": "the runtime renders the collected items of each request",
        "src/nooa/unifiedllm/connect/_session.py": "a direct connection renders its own turn",
    },
    "collect_context_items": {
        "src/nooa/runtime/actor.py": "the runtime collects a view's items for each request",
    },
}

# Files that may construct CacheBoundary(), and why.
CACHE_BOUNDARY_BUILDERS: dict[str, str] = {
    "src/nooa/default_context_view.py": "the default views place the boundary",
    "src/nooa/context_blocks/renderer.py": "renders the boundary a view yielded",
    "src/nooa/unifiedllm/connect/_session.py": "a direct connection has no view; it places its own",
}

# View modules, and the packages they must not import when they load.
VIEW_MODULES = ("src/nooa/context_view.py", "src/nooa/default_context_view.py")
FORBIDDEN_FOR_VIEWS = ("nooa.runtime", "nooa.strategies", "nooa.agent")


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


def _calls(tree: ast.AST, name: str) -> list[int]:
    """Lines that call ``name(...)`` or ``<anything>.name(...)``."""
    lines: list[int] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        callee = node.func
        called = (
            callee.id
            if isinstance(callee, ast.Name)
            else callee.attr
            if isinstance(callee, ast.Attribute)
            else None
        )
        if called == name:
            lines.append(node.lineno)
    return lines


def _is_type_checking(test: ast.expr) -> bool:
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _load_time_imports(tree: ast.Module, package: str = "") -> list[tuple[int, str]]:
    """``(line, module)`` for each import that runs when the module loads.

    Walks module-level statements and the bodies of ``if``/``try``/``with``/loop/
    ``match`` blocks and of classes (a class body runs at load time), skips
    ``if TYPE_CHECKING:``, and does not enter functions. A
    relative import is resolved against ``package``, the package of the module
    being read (``from .runtime import x`` in ``nooa`` is ``nooa.runtime``).
    """
    found: list[tuple[int, str]] = []

    def absolute(node: ast.ImportFrom) -> str | None:
        if node.level == 0:
            return node.module
        parts = package.split(".") if package else []
        if node.level - 1 > len(parts):
            return None  # points above the top-level package
        base = parts[: len(parts) - (node.level - 1)]
        return ".".join([*base, *([node.module] if node.module else [])]) or None

    def visit(statements: list[ast.stmt]) -> None:
        for node in statements:
            if isinstance(node, ast.Import):
                found.extend((node.lineno, alias.name) for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                module = absolute(node)
                if module is not None:
                    found.append((node.lineno, module))
                    found.extend((node.lineno, f"{module}.{a.name}") for a in node.names)
            elif isinstance(node, ast.If):
                if not _is_type_checking(node.test):
                    visit(node.body)
                visit(node.orelse)
            elif isinstance(node, ast.Try):
                visit(node.body)
                for handler in node.handlers:
                    visit(handler.body)
                visit(node.orelse)
                visit(node.finalbody)
            elif isinstance(node, (ast.With, ast.ClassDef)):
                visit(node.body)  # a class body runs when the module loads
            elif isinstance(node, (ast.For, ast.While)):
                visit(node.body)
                visit(node.orelse)
            elif isinstance(node, ast.Match):
                for case in node.cases:
                    visit(case.body)

    visit(tree.body)
    return found


def _package_of(relative: str) -> str:
    """The package a source file belongs to: ``src/nooa/context_view.py`` -> ``nooa``."""
    parts = Path(relative).with_suffix("").parts
    return ".".join(parts[parts.index("src") + 1 : -1])


def _is_under(module: str, package: str) -> bool:
    return module == package or module.startswith(package + ".")


def _unlisted_callers(name: str, allowed: dict[str, str]) -> list[str]:
    problems: list[str] = []
    for relative, path in _production_files():
        if relative in allowed:
            continue
        for line in _calls(_parse(path), name):
            problems.append(f"{relative}:{line}: calls {name}().")
    return problems


def _stale_entries(name: str, allowed: dict[str, str]) -> list[str]:
    """Allow-list entries whose file no longer calls ``name``: remove them."""
    stale: list[str] = []
    for relative in allowed:
        path = REPO_ROOT / relative
        if not path.exists() or not _calls(_parse(path), name):
            stale.append(f"{relative} no longer calls {name}(); remove its allow-list entry.")
    return stale


@pytest.mark.parametrize("name", sorted(REQUEST_BUILDERS))
def test_only_the_runtime_builds_requests(name: str) -> None:
    allowed = REQUEST_BUILDERS[name]
    problems = _unlisted_callers(name, allowed)
    assert not problems, "\n".join([*problems, WRITE_A_VIEW])
    stale = _stale_entries(name, allowed)
    assert not stale, "\n".join(stale)


def test_only_views_place_cache_boundaries() -> None:
    problems = _unlisted_callers("CacheBoundary", CACHE_BOUNDARY_BUILDERS)
    assert not problems, "\n".join([*problems, VIEWS_OWN_CACHE])
    stale = _stale_entries("CacheBoundary", CACHE_BOUNDARY_BUILDERS)
    assert not stale, "\n".join(stale)


@pytest.mark.parametrize("relative", VIEW_MODULES)
def test_view_modules_do_not_import_the_runtime(relative: str) -> None:
    problems = [
        f"{relative}:{line}: imports {module} when the module loads. A view gets its owner "
        "and call as arguments; import under TYPE_CHECKING or inside the function that needs it."
        for line, module in _load_time_imports(_parse(REPO_ROOT / relative), _package_of(relative))
        if any(_is_under(module, package) for package in FORBIDDEN_FOR_VIEWS)
    ]
    assert not problems, "\n".join(problems)


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        ("render_context(items)", 1),
        ("renderer.render_context(items)", 1),
        ("x = await collect(view)\nrender_context(x)", 1),
        ("render_context = 1", 0),
        ("from nooa.context_blocks.renderer import render_context", 0),
        ('"call render_context() here"', 0),
    ],
)
def test_call_detector(source: str, expected: int) -> None:
    assert len(_calls(ast.parse(source), "render_context")) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (
            "from nooa.runtime.actor import Actor",
            ["nooa.runtime.actor", "nooa.runtime.actor.Actor"],
        ),
        ("import nooa.agent", ["nooa.agent"]),
        ("if TYPE_CHECKING:\n    from nooa.agent import Agent", []),
        ("if typing.TYPE_CHECKING:\n    from nooa.agent import Agent", []),
        ("def f():\n    from nooa.agent import Agent", []),
        ("try:\n    import nooa.strategies\nexcept ImportError:\n    pass", ["nooa.strategies"]),
        ("from . import sibling", ["nooa", "nooa.sibling"]),
        ("from .runtime.actor import Actor", ["nooa.runtime.actor", "nooa.runtime.actor.Actor"]),
        ("from . import runtime", ["nooa", "nooa.runtime"]),
        ("from .. import above", []),
        ("class V:\n    from nooa.agent import Agent", ["nooa.agent", "nooa.agent.Agent"]),
        ("class V:\n    def f(self):\n        from nooa.agent import Agent", []),
        ("for _ in range(1):\n    import nooa.runtime", ["nooa.runtime"]),
        ("match 1:\n    case 1:\n        import nooa.strategies", ["nooa.strategies"]),
    ],
)
def test_load_time_import_detector(source: str, expected: list[str]) -> None:
    found = _load_time_imports(ast.parse(source), "nooa")
    assert [module for _, module in found] == expected


@pytest.mark.parametrize(
    ("relative", "package"),
    [
        ("src/nooa/context_view.py", "nooa"),
        ("src/nooa/decisions/context_view.py", "nooa.decisions"),
        ("packages/nooa-atom/src/nooa_atom/agent/agent.py", "nooa_atom.agent"),
    ],
)
def test_package_of(relative: str, package: str) -> None:
    assert _package_of(relative) == package


@pytest.mark.parametrize(
    ("module", "package", "under"),
    [
        ("nooa.runtime", "nooa.runtime", True),
        ("nooa.runtime.actor", "nooa.runtime", True),
        ("nooa.runtime_extras", "nooa.runtime", False),
        ("nooa.agentdoc", "nooa.agent", False),
        ("nooa.agents.summarization", "nooa.agent", False),
    ],
)
def test_package_prefix(module: str, package: str, under: bool) -> None:
    assert _is_under(module, package) is under
