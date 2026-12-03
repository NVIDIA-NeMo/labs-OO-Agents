# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Libraries a host preloads into Atom's ``python_cell``.

A host gives ``AtomAgent(preload=...)`` (or ``atom.preload`` in settings,
``SessionOptions.preload``, ``AtomHarness(preload=...)``) either import
statements::

    ["import numpy as np", "from pxr import Usd, UsdGeom"]

or a mapping of cell names to dotted paths::

    {"np": "numpy", "Usd": "pxr.Usd"}

:func:`resolve_preload` imports them. A name that cannot be imported is
skipped with a warning and the ``harness.atom.preload_failure.count`` metric, so
a missing library never stops a session from starting. Only plain absolute
``import`` and ``from ... import`` statements are accepted, and no star imports.
"""

from __future__ import annotations

import ast
import importlib
import logging
from collections.abc import Mapping, Sequence
from typing import Any

from nooa_atom.agent.metrics import atom_metrics

logger = logging.getLogger(__name__)

__all__ = ["Preload", "normalize_preload", "resolve_preload"]

Preload = Sequence[str] | Mapping[str, str]
"""Import statements, or ``{cell name: dotted path}``."""


def normalize_preload(preload: Preload | str | None) -> list[str] | dict[str, str]:
    """A copy of ``preload`` as a list of statements or a name-to-path dict.

    A single string is one statement. Raise ``TypeError`` for anything else.
    """
    if preload is None:
        return []
    if isinstance(preload, str):
        return [preload]
    if isinstance(preload, Mapping):
        if not all(isinstance(k, str) and isinstance(v, str) for k, v in preload.items()):
            raise TypeError("preload mapping must map cell names to dotted paths (str: str)")
        return dict(preload)
    if isinstance(preload, Sequence) and all(isinstance(entry, str) for entry in preload):
        return list(preload)
    raise TypeError(
        "preload must be import statements (list of str) or {cell name: dotted path}, "
        f"got {type(preload).__name__}"
    )


def _import_path(path: str) -> Any:
    """The module ``path`` names, or the attribute its last part names."""
    try:
        return importlib.import_module(path)
    except ImportError:
        module, _, attribute = path.rpartition(".")
        if not module:
            raise
        try:
            return getattr(importlib.import_module(module), attribute)
        except AttributeError:
            raise ImportError(f"cannot import {attribute!r} from {module!r}") from None


def _bindings(statement: str) -> list[tuple[str, str, str]]:
    """``(cell name, what to import, how to import it)`` for each name a statement binds.

    The third item is ``"module"`` (bind the module), ``"top"`` (``import a.b``
    binds ``a``) or ``"from:<module>"`` (an attribute or submodule of it).
    """
    tree = ast.parse(statement.strip(), mode="exec")
    if not tree.body:
        raise SyntaxError("empty preload statement")
    bindings: list[tuple[str, str, str]] = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    bindings.append((alias.asname, alias.name, "module"))
                else:
                    bindings.append((alias.name.split(".", 1)[0], alias.name, "top"))
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                if alias.name == "*":
                    raise SyntaxError("star imports cannot be preloaded")
                bindings.append((alias.asname or alias.name, alias.name, f"from:{node.module}"))
        else:
            raise SyntaxError("only absolute import statements can be preloaded")
    return bindings


def _resolve_binding(target: str, how: str) -> Any:
    if how == "module":
        return importlib.import_module(target)
    if how == "top":
        importlib.import_module(target)
        return importlib.import_module(target.split(".", 1)[0])
    module = importlib.import_module(how.removeprefix("from:"))
    if hasattr(module, target):
        return getattr(module, target)
    try:
        return importlib.import_module(f"{module.__name__}.{target}")
    except ImportError:
        raise ImportError(f"cannot import name {target!r} from {module.__name__!r}") from None


def _skip(entry: str, error: BaseException, failures: list[str] | None) -> None:
    logger.warning("Preload %r skipped: %s: %s", entry, type(error).__name__, error)
    if failures is None:
        atom_metrics().preload_failed(entry)
    else:
        failures.append(entry)


def resolve_preload(preload: Preload | None, failures: list[str] | None = None) -> dict[str, Any]:
    """Import ``preload``; return ``{cell name: object}`` for every name that imported.

    Each failing name (a syntax error fails its whole statement) is logged
    and skipped. It is counted in this metrics session, or appended to
    ``failures`` when given, for the caller to count later. A later entry
    wins over an earlier one.
    """
    entries = normalize_preload(preload)
    names: dict[str, Any] = {}
    if isinstance(entries, dict):
        for name, path in entries.items():
            try:
                if not name.isidentifier():
                    raise ValueError(f"{name!r} is not a Python name")
                names[name] = _import_path(path)
            except Exception as exc:
                _skip(f"{name}: {path}", exc, failures)
        return names
    for statement in entries:
        try:
            bindings = _bindings(statement)
        except SyntaxError as exc:
            _skip(statement, exc, failures)
            continue
        for name, target, how in bindings:
            try:
                names[name] = _resolve_binding(target, how)
            except Exception as exc:
                _skip(statement if len(bindings) == 1 else f"{statement} ({name})", exc, failures)
    return names
