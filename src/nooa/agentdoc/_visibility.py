# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Visibility control for agent namespace (exec_globals).

Self-contained within agentdoc.

Simplified model: everything (module-level and agent-level) is visible by default.
Explicitly hide with:
- @hidden on functions (module-level or methods)
- Annotated[T, hidden] on variables (module-level or fields)
- ``with hidden:`` for imports and unannotated names at module level.

Deprecated callables are also excluded using PEP 702 metadata rather than an
additional visibility annotation.

filter_module_globals() returns all module names except those hidden by the above.
Blocked modules are still stripped by the runtime after filtering.
"""

from __future__ import annotations

import functools
import inspect
import sys
import threading
import types
import typing
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Annotated, Any

from nooa.agentdoc.markers import _Hidden as _Hidden  # re-exported: the type of ``hidden``
from nooa.agentdoc.markers import hidden


class _TypeHintCache:
    def __init__(self) -> None:
        self.entries: dict[int, tuple[Any, dict[str, Any]]] = {}
        self.active = True
        self.owner_thread = threading.get_ident()

    def is_current(self) -> bool:
        return self.active and self.owner_thread == threading.get_ident()


_type_hints: ContextVar[_TypeHintCache | None] = ContextVar("agentdoc_type_hints", default=None)


@contextmanager
def _type_hint_scope() -> Iterator[None]:
    """Reuse resolved annotations within a formatting call, never across independent calls.

    Recursive and reentrant formatting on this thread share the cache, so resolved
    annotations are stable until the outermost formatting call ends. Instance/class spec()
    overrides remain live. Copied contexts cannot extend the cache's lifetime or
    share it with another thread; calls outside a formatting call resolve without caching.
    """
    current = _type_hints.get()
    if current is not None and current.is_current():
        yield
        return
    cache = _TypeHintCache()
    token = _type_hints.set(cache)
    try:
        yield
    finally:
        # Copied contexts retain this holder even after our ContextVar is reset.
        # Expire it explicitly, and release objects kept alive by its entries.
        cache.active = False
        cache.entries.clear()
        _type_hints.reset(token)


def _resolve_type_hints(obj: Any) -> dict[str, Any]:
    cache = _type_hints.get()
    if cache is None or not cache.is_current():
        return typing.get_type_hints(obj, include_extras=True)
    # Keep the object alive and key by identity: callable instances can be unhashable.
    key = id(obj)
    if key not in cache.entries:
        cache.entries[key] = (obj, typing.get_type_hints(obj, include_extras=True))
    return cache.entries[key][1]


def _is_dunder(name: str) -> bool:
    """True if name is a module/class dunder (e.g. __name__, __file__)."""
    return name.startswith("__") and name.endswith("__")


def _is_deprecated_callable(func: Any) -> bool:
    """Inspect explicit deprecation on routines and supported descriptors only."""
    if not inspect.isroutine(func) and not isinstance(
        func, (property, functools.cached_property, classmethod, staticmethod)
    ):
        return False
    if isinstance(getattr(func, "__dict__", {}).get("__deprecated__"), str):
        return True
    if isinstance(func, property) and func.fget is not None:
        return _is_deprecated_callable(func.fget)
    if isinstance(func, functools.cached_property):
        return _is_deprecated_callable(func.func)
    if isinstance(func, (classmethod, staticmethod)):
        return _is_deprecated_callable(func.__func__)
    return False


def _is_explicitly_hidden_callable(func: Any) -> bool:
    """Check explicit hiding independently from deprecation metadata."""
    if getattr(func, "_agentdoc_hidden", False) is True:
        return True
    if isinstance(func, property) and func.fget is not None:
        return _is_explicitly_hidden_callable(func.fget)
    if isinstance(func, functools.cached_property):
        return _is_explicitly_hidden_callable(func.func)
    if isinstance(func, (classmethod, staticmethod)):
        return _is_explicitly_hidden_callable(func.__func__)
    return False


def is_hidden_method(func: Any) -> bool:
    """Check if a callable is explicitly hidden or deprecated.

    Deprecation is declared through PEP 702's ``__deprecated__`` metadata.
    Docstrings do not affect visibility. Descriptors are inspected through
    their underlying functions without invoking them.
    """
    return _is_explicitly_hidden_callable(func) or _is_deprecated_callable(func)


def explicit_field_visibility(obj: Any, name: str) -> bool | None:
    """The explicit ``spec(..., name, hidden=...)`` value in force for *obj*, or None.

    Same resolution as :func:`is_hidden_field`'s overrides: an instance's own
    declaration first, then the class MRO (leaf to base), most-derived wins.
    """
    from nooa.agentdoc._metadata import get_field_metadata

    if not isinstance(obj, type):
        own = get_field_metadata(obj, name).get("hidden")
        if own is not None:
            return own
        obj = type(obj)
    for klass in obj.__mro__:
        declared = get_field_metadata(klass, name).get("hidden")
        if declared is not None:
            return declared
    return None


def is_hidden_field(cls: Any, name: str) -> bool:
    """Check field visibility, including deprecated properties.

    Deprecated properties are always hidden, including cached values on instances.
    Other fields use Annotated[T, hidden] or spec() imperative annotations.

    Accepts both types and instances. Priority:
    1. Instance-level spec(self, "field", hidden=True/False) — highest priority.
       Allows per-instance opt-in: ``spec(self, "context", hidden=False)`` in __init__.
    2. Class-level spec(MyClass, "field", hidden=True/False) — overrides MRO scan.
    3. MRO annotation scan — stops at the first class that declares the annotation.

    Uses typing.get_type_hints() to resolve string annotations from
    ``from __future__ import annotations`` and forward references.
    When full class resolution fails (e.g. parent annotations reference
    types not importable in the subclass module), falls back to resolving
    just the target field's annotation in the declaring class's module.
    """
    from nooa.agentdoc._metadata import get_field_metadata

    owner = cls if isinstance(cls, type) else type(cls)
    descriptor = inspect.getattr_static(owner, name, None)
    if isinstance(descriptor, (property, functools.cached_property)) and _is_deprecated_callable(
        descriptor
    ):
        return True

    # Instance-level override: spec(self, "field", hidden=False/True) in __init__
    if not isinstance(cls, type):
        instance_hidden = get_field_metadata(cls, name).get("hidden")
        if instance_hidden is True:
            return True
        if instance_hidden is False:
            return False
        cls = type(cls)

    # Class-level imperative override — spec(MyClass, "field", hidden=True/False).
    # Walk the MRO (leaf → base) so an override declared on a parent class is
    # honored on the child; the most-derived declaration wins.  get_field_metadata
    # is intentionally own-dict-only, so we iterate the MRO here.
    for klass in cls.__mro__:
        imperative_hidden = get_field_metadata(klass, name).get("hidden")
        if imperative_hidden is True:
            return True
        if imperative_hidden is False:
            return False

    for klass in cls.__mro__:
        if name not in inspect.get_annotations(klass):
            continue
        # get_type_hints resolves string annotations and forward refs
        try:
            resolved = _resolve_type_hints(klass)
        except (NameError, AttributeError, TypeError):
            resolved = None

        hint = (
            resolved.get(name) if resolved is not None else _resolve_single_annotation(klass, name)
        )

        if hint is None:
            return False
        origin = typing.get_origin(hint)
        if origin is Annotated:
            args = typing.get_args(hint)
            from nooa.agentdoc._docs import SpecAnnotation

            return any(
                arg is hidden
                or (isinstance(arg, SpecAnnotation) and arg.kwargs.get("hidden") is True)
                for arg in args[1:]
            )
        return False
    return False


def _resolve_single_annotation(klass: type, name: str) -> Any:
    """Resolve a single annotation when full get_type_hints fails.

    This handles the case where ``from __future__ import annotations`` stores
    annotations as strings and ``get_type_hints(klass)`` fails because OTHER
    annotations in the MRO reference types not available in the current module.
    """
    raw = inspect.get_annotations(klass).get(name)
    if raw is None or not isinstance(raw, str):
        return raw

    mod = sys.modules.get(klass.__module__)
    ns = vars(mod) if mod else {}
    try:
        return eval(raw, ns)  # noqa: S307
    except (NameError, AttributeError, TypeError, SyntaxError, ValueError):
        return None


def is_hidden_module_variable(module: types.ModuleType, name: str) -> bool:
    """Check if a module-level variable is annotated with Annotated[T, hidden].

    Uses the module's annotations (via inspect.get_annotations) and resolves
    string annotations (e.g. from ``from __future__ import annotations``) via the module's namespace.
    """
    ann = inspect.get_annotations(module).get(name)
    if ann is None:
        return False
    if isinstance(ann, str):
        ns = vars(module).copy()
        try:
            ann = eval(ann, ns)  # noqa: S307
        except (NameError, AttributeError, TypeError, SyntaxError, ValueError):
            return False
    origin = typing.get_origin(ann)
    if origin is not Annotated:
        return False
    args = typing.get_args(ann)
    return any(arg is hidden for arg in args[1:])


def filter_module_globals(module: types.ModuleType) -> dict[str, Any]:
    """Return the module's globals filtered to names visible in documentation.

    All module-level names are visible by default; hide explicitly with
    ``@hidden``, ``Annotated[T, hidden]``, or ``with hidden:``.

    Excludes names added to ``_agentdoc_hidden_names`` (via ``with hidden:``),
    hidden or deprecated callables, variables annotated ``Annotated[T, hidden]``,
    and internal agentdoc/dunder names.
    """
    return _filter_module_globals(module, include_deprecated=False)


def _filter_module_globals(module: types.ModuleType, *, include_deprecated: bool) -> dict[str, Any]:
    """Apply module-local hiding, optionally retaining deprecated bindings for merging."""
    hidden_names: set[str] = getattr(module, "_agentdoc_hidden_names", set())
    result: dict[str, Any] = {}
    # Snapshot items to avoid "dictionary changed size during iteration" (e.g. lazy module attrs)
    items = list(module.__dict__.items())
    for k, v in items:
        if k in hidden_names:
            continue
        if _is_dunder(k) or k.startswith("_agentdoc_"):
            continue
        if callable(v):
            # Preserve module bindings' direct-marker semantics; descriptor
            # unwrapping applies to class-member discovery instead.
            if getattr(v, "_agentdoc_hidden", False) is True:
                continue
            # API types remain available for annotations and generated code.
            if not include_deprecated and not isinstance(v, type) and _is_deprecated_callable(v):
                continue
        if is_hidden_module_variable(module, k):
            continue
        result[k] = v
    return result


def iter_agent_mro_modules(agent_class: type) -> list[types.ModuleType]:
    """Ordered (base -> leaf) list of distinct user-defined modules across the MRO.

    These are the modules whose module-level names contribute to an agent's
    generated-code globals. When an ``Agent`` subclass inherits from a parent
    ``Agent`` (or plain mixin) defined in another module, the parent module's
    module-level functions, constants, and types must also be exposed —
    otherwise the child's ``execute_python()`` REPL hits ``NameError`` on names
    the parent's generation methods rely on.

    Framework base modules (``nooa`` and submodules) and ``builtins``
    are skipped so only user / mixin modules appear — EXCEPT the leaf class's
    own module, which is always included (this preserves prior behavior for
    agents defined inside the framework, e.g. tests and synthesized standalone
    agents). Duplicate modules are de-duplicated, retaining the first
    (base-most) position; ordering is base -> leaf so that callers merging in
    iteration order let the most-derived (leaf) module win on name collisions.
    """
    leaf_module = inspect.getmodule(agent_class)
    modules: list[types.ModuleType] = []
    seen: set[int] = set()
    # reversed(__mro__) => object first, leaf last (base -> leaf order).
    for cls in reversed(agent_class.__mro__):
        module = inspect.getmodule(cls)
        if module is None or id(module) in seen:
            continue
        name = getattr(module, "__name__", "")
        is_framework = name == "builtins" or name == "nooa" or name.startswith("nooa.")
        if module is not leaf_module and is_framework:
            continue
        seen.add(id(module))
        modules.append(module)
    return modules


def filter_mro_module_globals(agent_class: type) -> dict[str, Any]:
    """Merge :func:`filter_module_globals` across the agent class MRO.

    Modules from :func:`iter_agent_mro_modules` are merged base -> leaf so the
    most-derived (leaf) module wins on name collisions, matching Python's own
    name-resolution intuition. This is the multi-module generalization of
    ``filter_module_globals`` used to build generated-code globals for agents
    that inherit across modules.
    """
    return _filter_mro_module_globals(agent_class, include_deprecated=False)


def _filter_mro_module_globals(agent_class: type, *, include_deprecated: bool) -> dict[str, Any]:
    """Overlay module bindings before filtering, preserving name positions and winners."""
    result: dict[str, Any] = {}
    for module in iter_agent_mro_modules(agent_class):
        # Private bindings never replace public parents. Retain otherwise-visible
        # deprecated bindings through the whole merge, so later overrides keep
        # their original insertion position in the execution namespace.
        result.update(_filter_module_globals(module, include_deprecated=True))
    if include_deprecated:
        return result
    return {
        name: value
        for name, value in result.items()
        if not (callable(value) and not isinstance(value, type) and _is_deprecated_callable(value))
    }
