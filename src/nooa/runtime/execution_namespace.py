# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The cell engine: one owned globals dictionary per call or session.

Every in-process cell runs in an :class:`ExecutionNamespace`: it is the only
in-process execution path of ``ActorRuntime.execute_code`` (a call without a
namespace gets a fresh one for that cell). CodeAct and PurePython take theirs
from :func:`enter_call_namespace`. CodeAct asks ``Agent.execution_namespace_for(call)``:
the default is a fresh namespace per call (:func:`default_execution_namespace`);
an agent overrides the hook to share one across calls (Atom's ``handle`` keeps
one per live session). PurePython always gets a fresh namespace per call.
Caller ``_session_locals`` seed the namespace as user globals and are written
back when the call ends: "session_locals seeding and write-back" in
``nooa/runtime/README.md``.

The async wrapper preserves Python's return/await/finally semantics. Only its
bindings are lifted into one authoritative globals dictionary. Runtime names
are resolved through Python's builtin fallback, *after* ordinary lexical and
class-namespace lookup, rather than rewriting identifiers or refreshing old
function objects. No user definition is executed during compilation.
"""

from __future__ import annotations

import ast
import asyncio
import builtins
import contextvars
import itertools
import linecache
import symtable
import types
import weakref
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, cast
from uuid import uuid4

from nooa.runtime import cells
from nooa.snapshot import cut

_INTERNAL = "_nooa_ns_"
_SOURCE = _INTERNAL + "source"
_DELETE = _INTERNAL + "delete"
RUNTIME_NAMES = frozenset(
    {
        "self",
        "_call",
        "print",
        "pprint",
        "show",
        "return_result",
        "python_cell_state",
        "Out",
    }
)
# Runtime names that only write output: a helper that outlives its cell keeps
# them (the output goes to whatever cell runs in the caller's context, else to
# the process's stdout). ``self`` keeps resolving too; the others belong to a call.
OUTPUT_NAMES = frozenset({"print", "pprint", "show"})
# What a call keeps once it ended: the only runtime names that keep working.
AFTERLIFE_NAMES = OUTPUT_NAMES | {"self"}
# Runtime names a call argument never replaces: the engine finishes the call with them.
ENGINE_NAMES = frozenset({"_call", "return_result"})


def framework_name_allowed(name: str, reserved: frozenset[str]) -> bool:
    """Only auto-discovered provider names, never protected runtime facilities."""
    return name not in reserved and not name.startswith(_INTERNAL) and name != "__builtins__"


def _source_decorator(source: str):
    def attach(function):
        function._generated_source = source
        return function

    return attach


class _CellBindings(ast.NodeVisitor):
    """Collect binding syntax in the wrapper, never nested lexical locals.

    symtable alone includes PEP-709 inlined comprehension iteration variables
    on 3.12/3.13. Intersecting it with this scope-aware syntax pass excludes
    those variables while keeping comprehension walrus bindings.
    """

    def __init__(self):
        self.names: set[str] = set()

    def visit_Name(self, node):
        if isinstance(node.ctx, (ast.Store, ast.Del)):
            self.names.add(node.id)

    def visit_Import(self, node):
        for alias in node.names:
            self.names.add(alias.asname or alias.name.split(".")[0])

    def visit_ImportFrom(self, node):
        for alias in node.names:
            self.names.add(alias.asname or alias.name)

    def visit_ExceptHandler(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_MatchAs(self, node):
        if node.name:
            self.names.add(node.name)
        self.generic_visit(node)

    def visit_MatchStar(self, node):
        if node.name:
            self.names.add(node.name)

    def visit_MatchMapping(self, node):
        if node.rest:
            self.names.add(node.rest)
        self.generic_visit(node)

    def _defaults(self, args):
        for value in [*args.defaults, *args.kw_defaults]:
            if value is not None:
                self.visit(value)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        self.names.add(node.name)
        self._defaults(node.args)
        for decorator in node.decorator_list:
            self.visit(decorator)
        # Function annotations are expressions in the enclosing scope (unlike
        # variable annotations). The compiler handles future annotations.
        for arg in [
            *node.args.posonlyargs,
            *node.args.args,
            *node.args.kwonlyargs,
            node.args.vararg,
            node.args.kwarg,
        ]:
            if arg is not None and arg.annotation is not None:
                self.visit(arg.annotation)
        if node.returns is not None:
            self.visit(node.returns)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Lambda(self, node):
        self._defaults(node.args)

    def visit_ClassDef(self, node):
        self.names.add(node.name)
        for value in [*node.bases, *node.keywords, *node.decorator_list]:
            self.visit(value)

    def visit_comprehension(self, node):
        # The target belongs to the comprehension, not to the cell.
        self.visit(node.iter)
        for condition in node.ifs:
            self.visit(condition)

    def visit_AnnAssign(self, node):
        self.visit(node.target)
        if node.value is not None:
            self.visit(node.value)
        # Local variable annotations are intentionally unevaluated.


class _LocalAnnotations(ast.NodeTransformer):
    """Normalize only cell-local name annotations before global lifting."""

    def visit_FunctionDef(self, node: ast.AST):
        return node

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef
    visit_Lambda = visit_FunctionDef

    def visit_AnnAssign(self, node):
        if not isinstance(node.target, ast.Name):
            return node  # attribute/subscript annotations already have local semantics
        if node.value is None:
            return ast.copy_location(ast.Pass(), node)
        return ast.copy_location(ast.Assign(targets=[node.target], value=node.value), node)


class _ScopeGlobals(ast.NodeVisitor):
    """Global declarations in exactly one statement scope, including branches."""

    def __init__(self):
        self.names: set[str] = set()

    def visit_Global(self, node):
        self.names.update(node.names)

    def visit_FunctionDef(self, node: ast.AST):
        pass

    visit_AsyncFunctionDef = visit_FunctionDef
    visit_ClassDef = visit_FunctionDef


class _GlobalDeletes(ast.NodeTransformer):
    """Tombstone executed global del, not locals/class attributes/nonlocals.

    The wrapper already declares all cell bindings global. In nested scopes,
    a deleted Name is local unless explicitly declared global (Python's own
    rule). This needs no name-load rewriting or global-store interception.
    """

    def __init__(self):
        self.global_names: set[str] = set()
        self.class_name: str | None = None

    def _binding_name(self, name: str) -> str:
        # CPython mangles identifier operands, but not the string constant in
        # our deletion callback. Keep that constant in the same binding space.
        if self.class_name and name.startswith("__") and not name.endswith("__"):
            prefix = self.class_name.lstrip("_")
            if prefix:  # an all-underscore class name disables mangling
                return "_" + prefix + name
        return name

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
        previous = self.global_names
        declarations = _ScopeGlobals()
        for statement in node.body:
            declarations.visit(statement)
        self.global_names = {self._binding_name(name) for name in declarations.names}
        try:
            return self.generic_visit(node)
        finally:
            self.global_names = previous

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node):
        previous = self.class_name
        self.class_name = node.name
        try:
            return self.visit_FunctionDef(node)
        finally:
            self.class_name = previous

    def visit_Delete(self, node):
        statements = []

        def target(value):
            if isinstance(value, (ast.Tuple, ast.List)):
                for item in value.elts:
                    target(item)
            elif isinstance(value, ast.Name) and self._binding_name(value.id) in self.global_names:
                statements.append(
                    ast.copy_location(
                        ast.Expr(
                            value=ast.Call(
                                func=ast.Name(id=_DELETE, ctx=ast.Load()),
                                args=[ast.Constant(self._binding_name(value.id))],
                                keywords=[],
                            )
                        ),
                        value,
                    )
                )
            else:
                statements.append(ast.copy_location(ast.Delete(targets=[self.visit(value)]), value))

        for value in node.targets:
            target(value)
        return statements


class _SourceMetadata(ast.NodeTransformer):
    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef):
        source = ast.unparse(node)
        self.generic_visit(node)
        # Innermost: user decorator expressions still evaluate in source order;
        # metadata is attached before any user decorator (including @strategy).
        node.decorator_list.append(
            ast.copy_location(
                ast.Call(
                    func=ast.Name(id=_SOURCE, ctx=ast.Load()),
                    args=[ast.Constant(source)],
                    keywords=[],
                ),
                node,
            )
        )
        return node

    visit_AsyncFunctionDef = visit_FunctionDef


def _check_reserved(table: symtable.SymbolTable, reserved: frozenset[str]) -> None:
    for symbol in table.get_symbols():
        name = symbol.get_name()
        if name.startswith(_INTERNAL) or name == "__builtins__":
            raise SyntaxError(f"{name!r} is reserved for the cell runtime")
        if (
            name in reserved
            and symbol.is_global()
            and (symbol.is_assigned() or symbol.is_imported() or symbol.is_namespace())
        ):
            raise SyntaxError(f"Cannot write or delete reserved runtime global {name!r}")
    for child in table.get_children():
        _check_reserved(child, reserved)


@dataclass(frozen=True)
class CompiledCell:
    code: types.CodeType
    wrapper_name: str
    bindings: frozenset[str]
    dependencies: frozenset[str]


def compile_cell(source: str, filename: str, reserved: frozenset[str]) -> CompiledCell:
    """Compile once; definitions/defaults/decorators run only on cell execution."""
    name = _INTERNAL + "cell_" + uuid4().hex
    # Parse before wrapping: indenting source text changes multiline literals
    # and escaped newlines. Move the original nodes, including their locations,
    # into a synthetic async function so await/return keep function semantics.
    tree = ast.parse(source, filename=filename)
    wrapper = cast(
        ast.AsyncFunctionDef,
        ast.parse("async def " + name + "(): pass", filename=filename).body[0],
    )
    wrapper.body = tree.body or wrapper.body
    wrapper.end_lineno = wrapper.body[-1].end_lineno
    wrapper.end_col_offset = wrapper.body[-1].end_col_offset
    tree.body = [wrapper]
    # First validate genuine Python scoping (including nonlocal and global
    # annotation diagnostics) before normalization changes the compiler input.
    # Unparsed text is only for scope analysis; executable nodes stay original.
    original_table = symtable.symtable(ast.unparse(tree), filename, "exec").get_children()[0]
    bindings = _CellBindings()
    for statement in wrapper.body:
        bindings.visit(statement)
    lifted = sorted(name for name in bindings.names if original_table.lookup(name).is_local())
    normalizer = _LocalAnnotations()
    wrapper.body = [normalizer.visit(statement) for statement in wrapper.body]
    if lifted:
        wrapper.body.insert(0, ast.copy_location(ast.Global(names=lifted), wrapper.body[0]))
    ast.fix_missing_locations(tree)
    # Re-run the actual compiler's scope analysis after lifting. This catches
    # writes in helpers, including explicit globals, without mistaking method
    # parameters/class attributes/comprehension targets for runtime globals.
    table = symtable.symtable(ast.unparse(tree), filename, "exec").get_children()[0]
    _check_reserved(table, reserved)
    dependencies: set[str] = set()
    pending = list(table.get_children())
    while pending:
        scope = pending.pop()
        dependencies.update(
            symbol.get_name() for symbol in scope.get_symbols() if symbol.is_global()
        )
        pending.extend(scope.get_children())
    metadata = _SourceMetadata()
    wrapper.body = [metadata.visit(statement) for statement in wrapper.body]
    _GlobalDeletes().visit(wrapper)
    ast.fix_missing_locations(tree)
    return CompiledCell(
        compile(tree, filename, "exec", dont_inherit=True),
        name,
        frozenset(bindings.names),
        frozenset(dependencies),
    )


@dataclass
class CallBindings:
    owner: ExecutionNamespace
    values: Mapping[str, Any]
    active: bool = True
    cell_task: asyncio.Task | None = None
    # The running cell's context (output capture included), for threads that
    # do not inherit it (``run_in_executor``, ``threading.Thread``).
    cell_context: contextvars.Context | None = None


_calls: contextvars.ContextVar[tuple[CallBindings, ...]] = contextvars.ContextVar(
    "execution_namespace_calls", default=()
)


class _RuntimeBuiltins(dict):
    """Use Python's own scope lookup; never replace names by their spelling.

    An ordinary globals dict is essential: CPython's class LOAD_NAME bypasses
    dict.__missing__ on globals. Builtin fallback supports a mapping for both
    LOAD_NAME and LOAD_GLOBAL, including adaptive specialization.
    """

    def __init__(self, owner: ExecutionNamespace):
        super().__init__((k, v) for k, v in builtins.__dict__.items() if k not in owner.reserved)
        self.owner = owner

    def __getitem__(self, name):
        # Auto-discovered framework classes are fallback availability, never
        # user globals. A normal Python global store (even same-object rebind)
        # therefore wins without instrumentation or object-graph repair.
        if name not in self.owner.deleted_names and name in self.owner.framework:
            return self.owner.framework[name]
        return super().__getitem__(name)

    def __missing__(self, name):
        if name in self.owner.reserved:
            calls = _calls.get()
            for call in reversed(calls):
                if call.owner is self.owner:
                    # A task that inherited this call keeps its originating
                    # call's bindings, also after the call ended.
                    if name in call.values:
                        return call.values[name]
                    break
            else:
                # No call of this namespace in this context: a thread that did not inherit it.
                return self.owner._thread_fallback(name)
            raise RuntimeError(f"Runtime name {name!r} has no originating call context")
        raise KeyError(name)


def _in_context(context: contextvars.Context, function):
    """``function`` run in a copy of ``context``: its output goes to that cell's capture."""

    def run(*args, **kwargs):
        # A Context can be entered by one thread at a time; a copy per call
        # shares the same capture buffers, so output still lands in the cell.
        return context.copy().run(function, *args, **kwargs)

    run.__dict__["__wrapped__"] = function
    run.__doc__ = getattr(function, "__doc__", None)
    return run


_default_cell_numbers = itertools.count(1)


def _discard_source(entries: dict[str, tuple], filename: str, entry: tuple) -> None:
    # A reused filename may now belong to a later cell or to another owner
    # (even with identical contents): only this cell's own entry is removed.
    if entries.get(filename) is entry:
        entries.pop(filename, None)
    if linecache.cache.get(filename) is entry:
        linecache.cache.pop(filename, None)


def _discard_sources(entries: dict[str, tuple]) -> None:
    # Entries contain only source text/metadata, never the namespace.
    for filename, entry in list(entries.items()):
        _discard_source(entries, filename, entry)


def _code_objects(code: types.CodeType) -> Iterator[types.CodeType]:
    """``code`` and every code object nested in it (functions, lambdas, class bodies)."""
    pending = [code]
    while pending:
        code = pending.pop()
        yield code
        pending.extend(const for const in code.co_consts if isinstance(const, types.CodeType))


def _code_released(
    alive: set[int], index: int, entries: dict[str, tuple], filename: str, entry: tuple
) -> None:
    alive.discard(index)
    if not alive:
        _discard_source(entries, filename, entry)


def _discard_source_with_code(
    code: types.CodeType, entries: dict[str, tuple], filename: str, entry: tuple
) -> None:
    """Remove a cell's source entry once no code object compiled from the cell is alive.

    A traceback or ``inspect.getsource`` can only ask for the cell's lines
    through one of those code objects. They are kept alive by exactly what can
    still run or show the cell: the running cell itself, a function, method,
    generator or coroutine it left behind, and a retained traceback. A cell
    that leaves none of these keeps no source after it ends.
    """
    alive: set[int] = set()
    for index, nested in enumerate(_code_objects(code)):
        alive.add(index)
        release = weakref.finalize(nested, _code_released, alive, index, entries, filename, entry)
        release.atexit = False  # nothing to release at interpreter exit


def default_execution_namespace(call: Any) -> ExecutionNamespace:
    """A fresh namespace for one call: its arguments and the runtime names are reserved."""
    return ExecutionNamespace(reserved=RUNTIME_NAMES | frozenset(call.kwargs))


@contextmanager
def enter_call_namespace(
    agent: Any, call: Any, *, arguments: Mapping[str, Any] | None = None
) -> Iterator[ExecutionNamespace]:
    """Enter the namespace a call's in-process cells run in, then seed it.

    CodeAct (no ``arguments``): ``agent.execution_namespace_for(call)`` picks
    the namespace (an object that is not an Agent, or a hook returning None,
    gets :func:`default_execution_namespace`); the arguments are reserved
    runtime names. PurePython passes its ``arguments``: it always gets a fresh
    namespace where they are ordinary user names, and the hook is not
    consulted (a shared namespace cannot hold one call's locals).

    Seeding and write-back follow "session_locals seeding and write-back" in
    ``nooa/runtime/README.md``; :func:`write_back_session_locals` completes it.
    """
    if arguments is None:
        selector = getattr(agent, "execution_namespace_for", None)
        namespace = selector(call) if selector is not None else None
        if namespace is None:
            namespace = default_execution_namespace(call)
    else:
        # PurePython: the call's own arguments are ordinary globals the cell may
        # rebind or delete (``show = True``, ``del show``), even when they share a
        # runtime name; only the engine's names stay reserved.
        namespace = ExecutionNamespace(
            reserved=RUNTIME_NAMES - (frozenset(arguments) - ENGINE_NAMES)
        )
    # Entering first: a namespace another call occupies raises before it changes.
    with namespace.enter({}):
        allowed = namespace.reserved
        seeds = {
            name: value
            for name, value in (call.session_locals or {}).items()
            if framework_name_allowed(name, allowed)
        }
        # A call argument wins over a runtime name (``show=False`` stays the
        # caller's False, as on main); only the names the engine itself needs
        # to finish the call are never rebound.
        own = {
            name: value
            for name, value in (arguments or {}).items()
            if name not in ENGINE_NAMES and framework_name_allowed(name, frozenset())
        }
        # An argument wins over a same-named seed.
        for values in (seeds, own):
            namespace.globals.update(values)
            namespace.user_names.update(values)
        call.seeded_locals = seeds
        call.argument_names = frozenset(arguments or ())
        call.namespace_before = namespace.snapshot()
        yield namespace


def write_back_session_locals(call: Any) -> None:
    """Write what the call's cells changed back to the caller's ``session_locals``.

    The rules are "session_locals seeding and write-back" in
    ``nooa/runtime/README.md``. What changed also joins the namespace's user
    names (``inventory``). A call without an execution namespace
    never writes back. Called once, when the call ends: it clears the entry
    snapshot.
    """
    namespace = call.execution_namespace
    if namespace is None:
        return
    changed = namespace.changed_since(call.namespace_before)
    namespace.user_names.update(changed)
    session_locals = call.session_locals
    if session_locals is not None:
        for name, seed in call.seeded_locals.items():
            if (
                name not in call.argument_names
                and name not in namespace.globals
                and name in session_locals
                and session_locals[name] is seed
            ):
                del session_locals[name]
        for name, value in changed.items():
            if name not in call.argument_names:
                session_locals[name] = value
    call.seeded_locals = {}
    call.namespace_before = {}


def helper_summary(value: Any, *, max_chars: int = 100) -> str:
    """The first docstring line of a ``def`` or ``class`` bound in a cell, else ``""``.

    Reads only the value's real type and, through the built-in descriptors,
    the function's ``__doc__`` or the class's own ``__dict__``: no
    ``__class__``, metaclass property or ``__getattr__`` of the value runs.
    Unreadable metadata gives ``""``. The line is cut with ``nooa.snapshot.cut``.
    """
    kind = type(value)
    try:
        if kind is types.FunctionType:
            doc = _FUNCTION_DOC.__get__(value, kind)
        elif issubclass(kind, type):
            doc = _CLASS_DICT.__get__(value, kind).get("__doc__")
        else:
            return ""
    except Exception:
        return ""
    if not isinstance(doc, str):
        return ""
    line = next((part.strip() for part in doc.strip().splitlines() if part.strip()), "")
    text = cut(line, head=max(max_chars - 1, 0), tail=0)
    return text.head if text.complete else f"{text.head}…"


# The built-in descriptors themselves, so a subclass or metaclass cannot replace them.
_FUNCTION_DOC = types.FunctionType.__dict__["__doc__"]
_CLASS_DICT = type.__dict__["__dict__"]


class ExecutionNamespace:
    """Experimental per-owner namespace. Values are never snapshot state.

    Lifecycle selection and output/completion capabilities belong to the
    runtime integration; this module does not enable them automatically.
    """

    __nosnapshot__ = True

    def __init__(self, *, reserved: frozenset[str], initial: Mapping[str, Any] | None = None):
        self.reserved = reserved
        self.identity = uuid4().hex
        self._source_entries: dict[str, tuple] = {}
        # Helpers retain globals -> builtins -> owner, so their traceback source
        # stays available. Discarded owners release only their own cache entries.
        weakref.finalize(self, _discard_sources, self._source_entries)
        self.globals = {k: v for k, v in dict(initial or {}).items() if k not in reserved}
        self.globals["__builtins__"] = _RuntimeBuiltins(self)
        # A module name for what cells define (``__module__``), so their
        # instances snapshot under a stable, importable name (not builtins).
        self.globals.setdefault("__name__", cells.__name__)
        cells.register(self)
        self.globals[_SOURCE] = _source_decorator
        self.globals[_DELETE] = self.delete_global
        self.framework: dict[str, Any] = {}
        self._framework_names: set[str] = set()
        self.deleted_names: set[str] = set()
        self._foreground: CallBindings | None = None
        # The last call's runtime bindings: what output names and ``self``
        # resolve to once no cell of this namespace is running.
        self._last_values: Mapping[str, Any] = {}
        self._initialized = False
        self.user_names: set[str] = set()
        # The cell number that last bound each name: inventory lists newest first.
        self._bound_in: dict[str, int] = {}
        # What :meth:`initialize` seeded: not a call's change while unchanged.
        self._environment: dict[str, Any] = {}
        self.dependency_names: set[str] = set()
        self.epoch = 0

    def update_framework(self, values: Mapping[str, Any]) -> None:
        """Replace only explicitly identified dynamic-class availability.

        Removal never touches user globals/aliases. Historical provider names
        stay excluded from initial seeding, including deactivation before the
        first cell. Static module/core seeds are never refreshed here.
        """
        self.framework = {
            name: value
            for name, value in values.items()
            if framework_name_allowed(name, self.reserved)
        }
        self._framework_names.update(self.framework)

    def initialize(self, values: Mapping[str, Any], *, static_names=()) -> None:
        """Seed the initial non-dynamic environment once, never refresh it.

        Core runtime spellings remain static even if an instance's class name
        happens to collide with one. Explicit initial/user globals always win.
        """
        if not self._initialized:
            for name, value in values.items():
                if (
                    name not in self.reserved
                    and name != "__builtins__"
                    and (name not in self._framework_names or name in static_names)
                    and name not in self.globals
                ):
                    self.globals[name] = value
                    self._environment[name] = value
            self._initialized = True

    def delete_global(self, name: str) -> None:
        """Executed explicit global del suppresses future framework fallback.

        A user store/import can still bind the name normally. Ordinary Python
        builtins are unaffected; deleting a local/class name never calls this.
        Failed deletion has no effect. Implicit exception-alias cleanup remains
        normal Python cleanup, not an explicit provider tombstone.
        """
        if name in self.globals:
            del self.globals[name]
        elif name in self.deleted_names or name not in self.framework:
            raise NameError(f"name {name!r} is not defined", name=name)
        self.deleted_names.add(name)

    def advertised_framework(
        self, values: Mapping[str, Any], *, dynamic_names=()
    ) -> dict[str, Any]:
        """Advertise availability, never an obsolete provider over user state.

        Static seeds are intentionally not refreshed: new/replaced module
        exports must not be advertised as though that refresh happened. Dynamic
        additions are supplied before the next cell executes. Identity checks
        here never inspect/repr a user value.
        """
        visible = {}
        for name, value in values.items():
            if not framework_name_allowed(name, self.reserved):
                continue
            if name in self.globals:
                if self.globals[name] is value:
                    visible[name] = value
            elif name not in self.deleted_names and (
                not self._initialized or name in dynamic_names or name in self.reserved
            ):
                visible[name] = value
        return visible

    def bind_call(self, values: Mapping[str, Any]) -> None:
        call = self._foreground
        if call is None or not call.active or not _calls.get() or _calls.get()[-1] is not call:
            raise RuntimeError("No originating active namespace call in this task context")
        bound = {name: value for name, value in values.items() if name in self.reserved}
        if "return_result" in bound:
            from nooa.runtime.actor import _current_call_var

            # None is the honest identity of a direct low-level execute_code
            # call, not a wildcard allowing entry into an actual generation.
            generation = _current_call_var.get()
            submit = bound["return_result"]

            def authorized_return(*args, **kwargs):
                try:
                    task = asyncio.current_task()
                except RuntimeError:
                    task = None
                if (
                    not call.active
                    or call is not self._foreground
                    or not _calls.get()
                    or _calls.get()[-1] is not call
                    or _current_call_var.get() is not generation
                    or task is not call.cell_task
                    or call.cell_task is None
                ):
                    raise RuntimeError(
                        "return_result belongs to an active foreground cell; "
                        "nested generations, background tasks and finished-call aliases cannot complete it"
                    )
                return submit(*args, **kwargs)

            bound["return_result"] = authorized_return
        call.values = bound
        self._last_values = {
            name: value for name, value in bound.items() if name in AFTERLIFE_NAMES
        }

    @contextmanager
    def executing_cell(self):
        call = self._foreground
        if call is None or not call.active or not _calls.get() or _calls.get()[-1] is not call:
            raise RuntimeError("No originating active namespace call in this task context")
        if call.cell_task is not None:
            raise RuntimeError("Concurrent/reentrant cell execution in the same namespace")
        call.cell_task = asyncio.current_task()
        call.cell_context = contextvars.copy_context()
        try:
            yield
        finally:
            call.cell_task = None
            call.cell_context = None

    def _thread_fallback(self, name: str) -> Any:
        """A runtime name used where no call of this namespace is in context.

        ``loop.run_in_executor`` and ``threading.Thread`` do not copy
        contextvars, and a helper defined in one call can be used after its
        cell ended (in another call's cell, or with no cell at all). While this
        namespace's cell runs, the name resolves to that call's binding, and
        callables (``print``, ``pprint``, ``show``) run in the cell's context,
        so their output is captured for that cell. Otherwise the output names
        resolve to their last binding unchanged: output goes to the cell
        running in the caller's context, if any, else to the process's stdout.
        ``self`` resolves to the last bound agent. Every other runtime name
        (``return_result``, CodeAct's reserved arguments...) belongs to a call
        and raises; PurePython's arguments are ordinary globals, not runtime names.
        """
        call = self._foreground
        context = call.cell_context if call is not None and call.active else None
        # A caller with a call of its own (another namespace's cell) keeps its
        # output; only a thread or executor without one joins this cell.
        caller_has_call = any(other.active for other in _calls.get())
        if call is not None and context is not None and not caller_has_call:
            if name not in call.values:
                raise RuntimeError(f"Runtime name {name!r} has no originating call context")
            value = call.values[name]
            if name != "self" and callable(value):
                return _in_context(context, value)
            return value
        values = self._last_values
        if call is not None and call.active:
            # Between ``enter`` and ``bind_call`` the active call has no values
            # yet: a retained helper keeps the last bindings until it binds.
            values = {**self._last_values, **call.values}
        return self._after_call(name, values)

    @staticmethod
    def _after_call(name: str, values: Mapping[str, Any]) -> Any:
        """``name`` used outside its call: only the output names and ``self`` resolve."""
        if name in AFTERLIFE_NAMES and name in values:
            return values[name]
        raise RuntimeError(
            f"Runtime name {name!r} belongs to a cell that has ended (or is not running): "
            "only print, pprint, show and self keep working in a helper that outlives its "
            "cell or runs in a thread or executor. Wait for thread and run_in_executor work "
            "before the cell ends (or use asyncio.to_thread, which keeps the cell's context)."
        )

    def snapshot(self) -> dict[str, Any]:
        """Every global a cell can own (not protected), dunders included: the entry state."""
        return {
            name: value
            for name, value in self.globals.items()
            if framework_name_allowed(name, self.reserved)
        }

    def changed_since(self, before: Mapping[str, Any]) -> dict[str, Any]:
        """The globals a call changed since :meth:`snapshot` returned ``before``.

        A name in ``before`` changed if it holds another object now. A new name
        counts unless it is a dunder (``__annotations__``...) or the environment
        :meth:`initialize` seeded (modules, tools) still holding its seeded object.
        """
        environment = self._environment
        changed = {}
        for name, value in self.snapshot().items():
            if name in before:
                if before[name] is not value:
                    changed[name] = value
            elif not (name.startswith("__") and name.endswith("__")) and not (
                name in environment and environment[name] is value
            ):
                changed[name] = value
        return changed

    def inventory(self) -> dict[str, Any]:
        """Bounded names/types, newest binding first; no repr, deep walks or callbacks.

        A ``def`` or ``class`` with a docstring shows as ``"function: <first
        docstring line>"`` so the model can find its own helpers again.
        """
        bound_in = self._bound_in
        names = sorted(
            (name for name in self.user_names if name in self.globals),
            key=lambda name: (-bound_in.get(name, 0), name),
        )
        visible: dict[str, str] = {}
        budget = 1800  # leaves room for dict punctuation and omitted count (<2 KB)
        for index, name in enumerate(names[:20]):
            label = name if len(name) <= 80 else name[:70] + f"…#{index}"
            value = self.globals[name]
            kind = type.__getattribute__(type(value), "__name__")[:80]
            summary = helper_summary(value)
            if summary:
                kind = f"{kind}: {summary}"
            cost = len(label) + len(kind) + 8
            if cost > budget:
                break
            visible[label] = kind
            budget -= cost
        return {"names": visible, "omitted": len(names) - len(visible)}

    def cleanup_snapshot(self) -> tuple[int, dict[str, Any]]:
        # Bound the work too: a large/uncertain namespace is retained wholesale.
        names = self.user_names
        if len(names) > 200:
            return self.epoch, {}
        return self.epoch, {name: self.globals[name] for name in names if name in self.globals}

    def cleanup_candidates(self, snapshot: tuple[int, dict[str, Any]]) -> list[str]:
        """Only primitive bindings with demonstrably absent helper dependencies.

        Any opaque retained object (classes, decorated helpers, containers,
        modules, async helpers) makes dependency analysis uncertain: retain all.
        This intentionally favors false negatives over breaking live helpers.
        """
        _, values = snapshot
        primitive = (str, bytes, int, float, bool, type(None))
        dependencies = set(self.dependency_names)
        if dependencies & {"getattr", "globals", "locals", "vars", "eval", "exec", "__globals__"}:
            return []
        for value in values.values():
            if type(value) in primitive:
                continue
            if type(value) is not types.FunctionType or value.__globals__ is not self.globals:
                return []
            if value.__closure__ or value.__code__.co_flags & (0x20 | 0x80 | 0x200):
                return []  # generators/coroutines may still be running
            pending = [value.__code__]
            visited = 0
            while pending:
                code = pending.pop()
                visited += 1
                if visited > 100:
                    return []
                dependencies.update(code.co_names)
                if set(code.co_names) & {
                    "getattr",
                    "globals",
                    "locals",
                    "vars",
                    "eval",
                    "exec",
                    "create_task",
                    "ensure_future",
                    "call_later",
                    "call_soon",
                }:
                    return []
                pending.extend(c for c in code.co_consts if type(c) is types.CodeType)
        return sorted(
            name
            for name, value in values.items()
            if type(value) in primitive and name not in dependencies and len(name) <= 80
        )[:20]

    def apply_cleanup(
        self, snapshot: tuple[int, dict[str, Any]], names: list[str], *, active_work: bool
    ) -> bool:
        epoch, values = snapshot
        if active_work or self._foreground is not None or self.epoch != epoch:
            return False
        current = {name: self.globals[name] for name in self.user_names if name in self.globals}
        if current.keys() != values.keys() or any(
            current[name] is not value for name, value in values.items()
        ):
            return False
        if not set(names) <= set(self.cleanup_candidates(snapshot)):
            return False
        for name in names:
            self.delete_global(name)  # no close/cancel; also prevent provider resurrection
        if names:
            self.epoch += 1
        return True

    @contextmanager
    def enter(self, values: Mapping[str, Any]) -> Iterator[CallBindings]:
        if self._foreground is not None:
            raise RuntimeError("Concurrent/reentrant foreground entry into the same namespace")
        call = CallBindings(self, dict(values))
        token = _calls.set((*_calls.get(), call))
        self._foreground = call
        try:
            yield call
        finally:
            call.active = False
            self._foreground = None
            _calls.reset(token)

    def cell(self, source: str, filename: str | None = None):
        # Each default-named cell gets its own linecache key. A caller reusing
        # an explicit filename keeps the source only while the newest cell
        # compiled under it has live code.
        if filename is None:
            filename = f"<experimental-cell-{next(_default_cell_numbers)}>"
        compiled = compile_cell(source, filename, self.reserved)
        # Publish only after successful compilation, but before execution so
        # runtime failures and retained tracebacks can still recover the source.
        # The entry lives as long as code compiled from this cell, not as long
        # as the namespace: see ``_discard_source_with_code``.
        entry = (len(source), None, source.splitlines(keepends=True), filename)
        self._source_entries[filename] = entry
        linecache.cache[filename] = entry
        _discard_source_with_code(compiled.code, self._source_entries, filename, entry)
        self.user_names.update(compiled.bindings)
        self.dependency_names.update(compiled.dependencies)
        self.epoch += 1
        self._bound_in.update(dict.fromkeys(compiled.bindings, self.epoch))
        exec(compiled.code, self.globals)
        function = self.globals.pop(compiled.wrapper_name)
        return function()
