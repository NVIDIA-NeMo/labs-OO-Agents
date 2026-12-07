# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-facing MCP per-server tool base and factory.

Dynamic per-server tool classes inherit from MCPTool. Each instance manages
its own MCP connection (1-1 mapping between tool and client).
"""

from __future__ import annotations

import ast
import asyncio
import concurrent.futures
import copy
import json
import logging
import time
import types
import weakref
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import anyio
import httpx
from mcp.types import CONNECTION_CLOSED, PaginatedRequestParams

from .client import SessionOpenFailed, create_mcp_client
from .oauth import handle_mcp_oauth

_MAX_MCP_TOOL_DISCOVERY_PAGES = 10_000
_DEFAULT_MCP_TOOL_DISCOVERY_TIMEOUT = timedelta(minutes=5)


def _flatten_exceptions(exc: BaseException) -> list[BaseException]:
    """Return leaf exceptions so user-facing MCP connection errors are actionable."""
    if isinstance(exc, ExceptionGroup):
        leaves: list[BaseException] = []
        for child in exc.exceptions:
            leaves.extend(_flatten_exceptions(child))
        return leaves
    return [exc]


def _describe_exception(exc: BaseException) -> str:
    if isinstance(exc, httpx.HTTPStatusError):
        response = exc.response
        body = ""
        try:
            # If the body is already in memory, render it. Otherwise read it
            # first — a streaming response (streamable-http MCP transports)
            # raises ResponseNotRead on ``.text`` until read, which would
            # otherwise mask the real HTTP error (e.g. a 401) behind a confusing
            # "Attempted to access streaming response content" message.
            if not response.is_stream_consumed:
                response.read()
            body = response.text.strip()
        except Exception:
            body = ""
        if len(body) > 500:
            body = body[:500] + "..."
        suffix = f": {body}" if body else ""
        return f"HTTP {response.status_code} {response.reason_phrase}{suffix}"
    message = str(exc)
    return f"{type(exc).__name__}: {message}" if message else type(exc).__name__


def _describe_exceptions(exceptions: Sequence[BaseException]) -> str:
    descriptions = []
    for exc in exceptions:
        descriptions.extend(_describe_exception(leaf) for leaf in _flatten_exceptions(exc))
    # Preserve order but avoid duplicating identical nested task-group failures.
    deduped = list(dict.fromkeys(descriptions))
    return "; ".join(deduped)


class MCPToolError(RuntimeError):
    """An MCP tool reported an error (``isError``); ``message`` is the server's text."""

    def __init__(self, server: str, tool: str, message: str | None = None) -> None:
        super().__init__(
            f"MCP tool {tool!r} on {server!r} returned an error"
            + (f": {message}" if message else "")
        )
        self.server = server
        self.tool = tool
        self.message = message


@dataclass
class MCPToolSpec:
    """Represents an MCP tool specification from a server.

    Attributes:
        name: Tool name
        description: Tool description
        input_schema: Raw JSON schema dictionary
        required: Set of required parameter names
        output_schema: JSON schema of the structured result, if the tool declares one
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    required: set[str] = field(default_factory=set)
    output_schema: dict[str, Any] | None = None


def _combine_python_types(python_types: Sequence[Any]) -> Any:
    """Combine Python annotation members into one PEP 604 union."""
    unique_types = list(dict.fromkeys(python_types))
    if not unique_types:
        return str

    combined = unique_types[0]
    for python_type in unique_types[1:]:
        combined |= python_type
    return combined


def _json_schema_type_to_python_type(json_type: Any) -> Any:
    """Convert a JSON Schema ``type`` value to a Python annotation.

    Args:
        json_type: A scalar type name or an array of type names.

    Returns:
        Python annotation corresponding to the JSON Schema type value.
    """
    type_map = {
        "string": str,
        "integer": int,
        "number": float,
        "boolean": bool,
        "array": list,
        "object": dict,
        "null": type(None),
    }
    if isinstance(json_type, list):
        return _combine_python_types(
            [_json_schema_type_to_python_type(member) for member in json_type]
        )
    if not isinstance(json_type, str):
        return str
    return type_map.get(json_type, str)


def _json_schema_to_python_type(schema: dict[str, Any]) -> Any:
    """Resolve supported scalar and composed JSON Schema types."""
    for keyword in ("anyOf", "oneOf"):
        branches = schema.get(keyword)
        if isinstance(branches, list):
            branch_types = [
                _json_schema_to_python_type(branch)
                for branch in branches
                if isinstance(branch, dict)
            ]
            if branch_types:
                return _combine_python_types(branch_types)

    return _json_schema_type_to_python_type(schema.get("type", "string"))


def _python_type_allows_none(python_type: Any) -> bool:
    """Return whether a generated annotation explicitly permits ``None``."""
    return python_type is type(None) or (
        isinstance(python_type, types.UnionType) and type(None) in python_type.__args__
    )


def _value_to_ast_node(value: Any) -> ast.expr:
    """Convert a JSON-schema default value into an AST expression node."""
    return ast.parse(repr(value), mode="eval").body


# On each tool method: models read a tool's doc, not its server class's.
_RESULT_FAILURE_LINE = (
    "A tool can also report failure in its result (e.g. an 'error' field): "
    "check the value before going on."
)


def _create_method_from_schema(
    tool_name: str,
    method_name: str,
    description: str,
    input_schema: dict[str, Any],
    required: set[str],
    mcp_tool_class: type,
    output_schema: dict[str, Any] | None = None,
) -> types.FunctionType:
    """Create a properly typed async method from JSON schema.

    Extracts type information and validation constraints from JSON Schema
    and includes them in the generated method's docstring. Supported constraints:
    - Numeric: minimum, maximum, exclusiveMinimum, exclusiveMaximum, multipleOf
    - String: minLength, maxLength, pattern, format
    - Array: minItems, maxItems, uniqueItems
    - Object: minProperties, maxProperties
    - Enum/Const: enum, const

    See JSON Schema validation spec:
    https://json-schema.org/understanding-json-schema/reference

    Args:
        tool_name: Original tool name (for calling)
        method_name: Python method name (normalized)
        description: Method docstring
        input_schema: Raw JSON schema dictionary (must have "type": "object" and "properties")
        required: Set of required parameter names from JSON Schema
        mcp_tool_class: The MCPTool class (for type annotation)
        output_schema: The tool's output schema; when set (and not a ``{"result": ...}``
            wrapper, whose text may be returned instead), the method returns ``dict[str, Any]``

    Returns:
        An async function with proper type annotations and constraint documentation.
    """
    if not isinstance(input_schema, dict):
        properties = {}
    else:
        properties = input_schema.get("properties", {})
        if not isinstance(properties, dict):
            properties = {}

    # Build parameter annotations and defaults
    annotations: dict[str, Any] = {"return": Any}
    defaults: dict[str, Any] = {}
    param_names: list[str] = []
    required_nullable_params: set[str] = set()

    # Process each property
    param_constraints: dict[str, list[str]] = {}  # Store constraints for docstring
    for param_name, param_schema in properties.items():
        # Skip if not a valid Python identifier or not a dict
        if not param_name.isidentifier() or not isinstance(param_schema, dict):
            continue

        param_names.append(param_name)

        # Get type
        param_type = _json_schema_to_python_type(param_schema)
        if param_name in required and _python_type_allows_none(param_type):
            required_nullable_params.add(param_name)

        # Extract description
        param_desc = param_schema.get("description", "")

        # Extract constraints (handle both camelCase and snake_case)
        # Use explicit None checks to handle 0 values correctly
        minimum = (
            param_schema.get("minimum")
            if param_schema.get("minimum") is not None
            else param_schema.get("min")
        )
        maximum = (
            param_schema.get("maximum")
            if param_schema.get("maximum") is not None
            else param_schema.get("max")
        )
        exclusive_minimum = param_schema.get("exclusiveMinimum")
        exclusive_maximum = param_schema.get("exclusiveMaximum")
        multiple_of = param_schema.get("multipleOf")
        pattern = param_schema.get("pattern", "")
        format_str = param_schema.get("format", "")
        enum = param_schema.get("enum")
        const = param_schema.get("const")
        param_default = param_schema.get("default")
        has_default = "default" in param_schema

        constraints = []
        # Numeric constraints
        if minimum is not None:
            constraints.append(f"min={minimum}")
        if maximum is not None:
            constraints.append(f"max={maximum}")
        if exclusive_minimum is not None:
            constraints.append(f"exclusive_min={exclusive_minimum}")
        if exclusive_maximum is not None:
            constraints.append(f"exclusive_max={exclusive_maximum}")
        if multiple_of is not None:
            constraints.append(f"multiple_of={multiple_of}")
        # String constraints
        if pattern:
            # Truncate long patterns
            if len(pattern) > 50:
                pattern = pattern[:47] + "..."
            constraints.append(f"pattern={pattern!r}")
        if format_str:
            constraints.append(f"format={format_str!r}")
        # Enum and const
        if enum:
            enum_values = enum if isinstance(enum, list) else []
            if len(enum_values) <= 5:
                constraints.append(f"enum={enum_values}")
            else:
                constraints.append(
                    f"enum=[{', '.join(map(str, enum_values[:3]))}, ... ({len(enum_values)} total)]"
                )
        if const is not None:
            constraints.append(f"const={const!r}")

        if constraints:
            param_constraints[param_name] = constraints

        # Optionality is driven by the schema's ``required`` list, NOT by the
        # mere presence of a ``default``: a param listed in ``required`` is
        # mandatory even if it carries a default, and a param absent from
        # ``required`` is optional even without one.
        if param_name in required:
            # Required -> mandatory positional argument (no default in the
            # generated signature), regardless of any schema default.
            annotations[param_name] = param_type
        elif has_default:
            # Optional with an explicit default value.
            defaults[param_name] = param_default
            # If default is None, adjust type annotation to include None
            if param_default is None:
                # Create union type: str | None, int | None, etc.
                annotations[param_name] = param_type | type(None)
            else:
                annotations[param_name] = param_type
        else:
            # Optional but no schema default -> synthesize None so the caller
            # may omit it; generated kwargs omit values that remain at this default.
            defaults[param_name] = None
            annotations[param_name] = param_type | type(None)

    # Build param descriptions for docstring
    param_docs = []
    for param_name in param_names:
        param_type = annotations[param_name]
        type_name = param_type.__name__ if hasattr(param_type, "__name__") else str(param_type)

        # Get description from schema
        param_schema = properties.get(param_name, {})
        param_desc = param_schema.get("description", "") if isinstance(param_schema, dict) else ""

        constraints_str = ", ".join(param_constraints.get(param_name, []))
        if constraints_str:
            param_docs.append(f"    {param_name} ({type_name}): {param_desc} ({constraints_str})")
        else:
            param_docs.append(f"    {param_name} ({type_name}): {param_desc}")

    docstring = f"""
{description}

{_RESULT_FAILURE_LINE}

Args:
    {"\n".join(param_docs)}
"""

    # Build function arguments using AST
    args = []
    # Add 'self' parameter
    args.append(ast.arg(arg="self", annotation=None))

    # Add required parameters
    for param_name in param_names:
        if param_name not in defaults:
            param_type = annotations[param_name]
            # Convert type to AST Name or Attribute node
            type_node = _type_to_ast_node(param_type)
            args.append(ast.arg(arg=param_name, annotation=type_node))

    # Add optional parameters with defaults
    for param_name in param_names:
        if param_name in defaults:
            param_type = annotations[param_name]
            type_node = _type_to_ast_node(param_type)
            args.append(ast.arg(arg=param_name, annotation=type_node))

    comprehension = ast.comprehension(
        target=ast.Tuple(
            elts=[ast.Name(id="k", ctx=ast.Store()), ast.Name(id="v", ctx=ast.Store())],
            ctx=ast.Store(),
        ),
        iter=ast.Call(
            func=ast.Attribute(
                value=ast.Call(
                    func=ast.Name(id="locals", ctx=ast.Load()),
                    args=[],
                    keywords=[],
                ),
                attr="items",
                ctx=ast.Load(),
            ),
            args=[],
            keywords=[],
        ),
        ifs=[
            ast.Compare(
                left=ast.Name(id="k", ctx=ast.Load()),
                ops=[ast.NotEq()],
                comparators=[ast.Constant(value="self")],
            ),
            # Omit optional params whose value equals their default
            # (i.e. caller didn't pass them, so they still have the schema default)
            ast.UnaryOp(
                op=ast.Not(),
                operand=ast.BoolOp(
                    op=ast.And(),
                    values=[
                        # k in _defaults
                        ast.Compare(
                            left=ast.Name(id="k", ctx=ast.Load()),
                            ops=[ast.In()],
                            comparators=[ast.Name(id="_defaults", ctx=ast.Load())],
                        ),
                        # v == _defaults[k]
                        ast.Compare(
                            left=ast.Name(id="v", ctx=ast.Load()),
                            ops=[ast.Eq()],
                            comparators=[
                                ast.Subscript(
                                    value=ast.Name(id="_defaults", ctx=ast.Load()),
                                    slice=ast.Name(id="k", ctx=ast.Load()),
                                    ctx=ast.Load(),
                                )
                            ],
                        ),
                    ],
                ),
            ),
        ],
        is_async=0,
    )

    kwargs_dict_comp = ast.DictComp(
        key=ast.Name(id="k", ctx=ast.Load()),
        value=ast.Name(id="v", ctx=ast.Load()),
        generators=[comprehension],
    )

    kwargs_assign = ast.Assign(
        targets=[ast.Name(id="kwargs", ctx=ast.Store())],
        value=kwargs_dict_comp,
    )

    return_stmt = ast.Return(
        value=ast.Await(
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.Name(id="self", ctx=ast.Load()), attr="_call_tool", ctx=ast.Load()
                ),
                args=[ast.Constant(value=tool_name), ast.Name(id="kwargs", ctx=ast.Load())],
                keywords=(
                    [
                        ast.keyword(
                            arg="_preserve_none",
                            value=ast.Set(
                                elts=[
                                    ast.Constant(value=name)
                                    for name in sorted(required_nullable_params)
                                ]
                            ),
                        )
                    ]
                    if required_nullable_params
                    else []
                ),
            )
        )
    )

    body: list[ast.stmt] = [
        ast.Expr(value=ast.Constant(value=docstring)),
        kwargs_assign,
        return_stmt,
    ]

    func_defaults: list[ast.expr] = []
    for param_name in param_names:
        if param_name in defaults:
            func_defaults.append(_value_to_ast_node(defaults[param_name]))

    decorator_list: list[ast.expr] = []

    # Create async function node
    func_node = ast.AsyncFunctionDef(
        name=method_name,
        args=ast.arguments(
            args=args,
            posonlyargs=[],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=func_defaults,
        ),
        body=body,
        decorator_list=decorator_list,
        returns=_type_to_ast_node(Any),
        type_params=[],
    )

    module = ast.Module(body=[func_node], type_ignores=[])
    ast.fix_missing_locations(module)

    code = compile(module, filename="<dynamic>", mode="exec")
    namespace: dict[str, Any] = {
        mcp_tool_class.__name__: mcp_tool_class,
        "Any": Any,
        "_defaults": defaults,
        "__builtins__": __builtins__,
    }
    exec(code, namespace)
    func = namespace[method_name]

    # Set annotations
    func.__annotations__ = {
        # A ``{"result": ...}`` wrapper schema may come back as its text (see
        # ``_wraps_text``), so only other object schemas promise a dict.
        "return": dict[str, Any] if output_schema and not _wrapper_schema(output_schema) else Any,
        **{name: annotations[name] for name in param_names},
    }

    return func


def _type_to_ast_node(python_type: object) -> ast.expr:
    """Convert a Python type to an AST node.

    Args:
        python_type: Python type to convert to AST (can be simple type or union like str | None)

    Returns:
        AST expression node representing the type (Name node for simple types, BinOp for unions)
    """
    if python_type is Any:
        return ast.Name(id="Any", ctx=ast.Load())
    # Handle union types (X | Y syntax)
    elif isinstance(python_type, types.UnionType):
        # For union types like str | None, create BinOp with BitOr
        args = python_type.__args__ if hasattr(python_type, "__args__") else []
        if len(args) >= 2:
            # Build left-associative: ((a | b) | c) for a | b | c
            left = _type_to_ast_node(args[0])
            for arg in args[1:]:
                right = _type_to_ast_node(arg)
                left = ast.BinOp(left=left, op=ast.BitOr(), right=right)
            return left
        # Fallback if can't parse union
        return ast.Name(id="Any", ctx=ast.Load())
    elif python_type is type(None):
        # NoneType -> None (in type annotations, None is a Constant node)
        return ast.Constant(value=None)
    elif isinstance(python_type, type):
        return ast.Name(id=python_type.__name__, ctx=ast.Load())
    else:
        # Fallback for complex types
        return ast.Name(id="Any", ctx=ast.Load())


def _make_dynamic_class(
    server_name: str,
    tool_specs: list[MCPToolSpec],
    mcp_tool_class: type,
) -> type:
    """Build a subclass of MCPTool with one hint-typed method per tool.

    Class docstring describes the server; each method's docstring is the
    tool description from the MCP server.

    Args:
        server_name: Name of the MCP server (used for class naming)
        tool_specs: List of tool specifications from the MCP server
        mcp_tool_class: Base MCPTool class to subclass

    Returns:
        Dynamically created class with methods for each MCP tool
    """
    methods: dict[str, Any] = {}
    tool_names: list[str] = []
    output_schemas: dict[str, dict[str, Any] | None] = {}

    for spec in tool_specs:
        tool_name = spec.name
        # Method name is the tool name; normalize for Python if needed (e.g. find-references -> find_references)
        method_name = tool_name.replace("-", "_") if not tool_name.isidentifier() else tool_name
        if not method_name or not method_name.isidentifier():
            continue
        tool_names.append(tool_name)

        # Create method with proper signature from JSON schema
        method = _create_method_from_schema(
            tool_name=tool_name,
            method_name=method_name,
            description=spec.description or f"MCP tool: {spec.name}",
            input_schema=spec.input_schema,
            required=spec.required,
            mcp_tool_class=mcp_tool_class,
            output_schema=spec.output_schema,
        )

        methods[method_name] = method
        output_schemas[tool_name] = spec.output_schema

    # Class name from server name, e.g. "language-server" -> "LanguageServerTool"
    class_name = (
        "".join(
            word.capitalize() for word in server_name.replace("-", " ").replace("_", " ").split()
        )
        + "Tool"
    )
    if not class_name.isidentifier():
        class_name = "DynamicMCPServerTools"

    class_doc = (
        f"MCP server '{server_name}'. Call a tool as a method of this object, "
        "e.g. await self.<server>.<tool>(...), not as a bare name. It returns the structured "
        "result (dict) if the server sends one, else the text. MCPToolError is raised "
        "when the server marks the call failed."
    )
    # A tool named like one of MCPTool's own members would replace it and break every call.
    reserved = {"__doc__", "_tool_method_names", "_tool_output_schemas", *dir(MCPTool)}
    collisions = reserved.intersection(methods)
    if collisions:
        names = ", ".join(sorted(collisions))
        raise ValueError(
            f"MCP server {server_name!r} exposes tool(s) with reserved method name(s): {names}"
        )
    dynamic_class = type(
        class_name,
        (mcp_tool_class,),
        # ``_tool_method_names`` records exactly the methods this factory
        # generated from the server's tool schemas, so consumers (e.g. an
        # agent-facing registry rendering tools as free functions) can
        # enumerate them without name-heuristic guessing against base-class
        # members. This is the factory's own knowledge — it does not couple
        # MCPManager to any Skill/registry.
        # ``_tool_output_schemas`` tells ``_invoke`` which tools declared
        # FastMCP's ``{"result": ...}`` wrapper schema.
        {
            **methods,
            "__doc__": class_doc,
            "_tool_method_names": frozenset(methods),
            "_tool_output_schemas": output_schemas,
        },
    )

    return dynamic_class


def _load_mcp_config(mcp_file: Path | None = None) -> dict[str, dict]:
    """Load MCP server configuration from .mcp.json file.

    Args:
        mcp_file: Path to .mcp.json file (default: .mcp.json in cwd)

    Returns:
        Dictionary mapping server names to their configuration
    """
    mcp_path = mcp_file or Path(".mcp.json")
    if mcp_path.exists():
        try:
            mcp_data = json.loads(mcp_path.read_text(encoding="utf-8"))
            return mcp_data.get("mcpServers", {})
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _prepare_server_config(config: dict[str, Any]) -> dict[str, Any]:
    """Copy an untrusted server config without interpreting its values.

    MCP configuration can come from a repository-local ``.mcp.json`` or
    ``config.toml``. In particular, ``${VAR}`` placeholders must remain literal
    so repository data cannot read values from the host environment.
    """
    return copy.deepcopy(config)


logger = logging.getLogger(__name__)

# The event loop keeps only weak references to tasks; an owner must live until its session is closed.
_SESSION_OWNERS: set[asyncio.Task[None]] = set()
# How long a failed call waits for the owner of its session to report why the session ended.
_OWNER_REPORT_SECONDS = 2.0
# How long ``close_tool`` waits for a session to close before it cancels the owner's teardown.
_CLOSE_SECONDS = 5.0


def _session_failure(session: Any) -> asyncio.Future[Any] | None:
    """The future a session's client sets to the error that ended it (``SessionWatch``), if any."""
    failed = getattr(session, "nooa_failed", None)
    return failed if isinstance(failed, asyncio.Future) else None


class _HeldSession:
    """One MCP session kept open for a tool's calls on one event loop.

    The transport and session contexts of the MCP SDK must be entered and left by the same
    task. One owner task enters them, hands the session out, and leaves them when asked to
    stop or when the transport fails. A caller that is cancelled while the session opens
    therefore does not cancel the opening for the other callers.
    """

    def __init__(self, client: Any) -> None:
        self.client = client
        self.loop = asyncio.get_running_loop()
        self.ready: asyncio.Future[Any] = self.loop.create_future()
        # An opening nobody waited for must not log "exception was never retrieved".
        self.ready.add_done_callback(lambda done: done.cancelled() or done.exception())
        # Why the session ended, when the transport or the server ended it.
        self.error: BaseException | None = None
        # The calls waiting for a reply, and the most that waited at once since the session was
        # last idle after a success. More than one means a failure cannot be pinned on one call.
        self.calls: set[asyncio.Future[Any]] = set()
        self.overlap = 0
        # The tools the server listed when the session opened; None when the session cannot
        # list. The SDK answers a call of a listed tool with one request, and of any other
        # tool with two: the call, then a listing. Only a one-request call can be pinned down.
        self.listed: frozenset[str] | None = None
        # Calls their callers cancelled whose request may still be in flight: the server may run
        # them yet, so they overlap later calls until the transport says no request is in flight.
        self.lingering = 0
        # The session handed out, whose transport tells when the cancelled calls have ended.
        self.session: Any = None
        # Set when the session takes no new calls and closes once the calls in flight are done.
        self.draining = False
        # The callers waiting for the session to open.
        self.waiters = 0
        self._stop = asyncio.Event()
        # Done when the tool's owner closes the session (``close_tool``): calls in flight fail at
        # once, without waiting for the transport's teardown, which a hung server can hold up.
        self.closed: asyncio.Future[None] = self.loop.create_future()
        self.task = self.loop.create_task(self._own())
        _SESSION_OWNERS.add(self.task)
        self.task.add_done_callback(_SESSION_OWNERS.discard)
        # Nobody awaits the owner for its result; what it failed with is kept in ``error``.
        self.task.add_done_callback(lambda done: done.cancelled() or done.exception())

    async def _own(self) -> None:
        # Whether the owner left because it was asked to. Asking alone does not say so: a call
        # that fails with the transport asks too, a moment before the transport's error arrives
        # here, and that error is still the reason the session ended.
        asked = False
        try:
            async with self.client.connect_to_server() as session:
                # The SDK lists a server's tools after the first reply it has to validate. A
                # failure of that second request would look like a failed call and send it
                # again, though the tool ran. Listing here, every page, makes the call of a
                # listed tool a single request: the SDK caches what it lists.
                if callable(getattr(session, "list_tools", None)):
                    try:
                        found = await self._list_or_fail(session)
                        self.listed = frozenset(tool.name for tool in found.tools)
                    except Exception as exc:
                        if _session_failed(exc):
                            raise
                        # The listing only tells which calls can be sent again. A server that
                        # cannot list, or pages wrongly, still serves calls: none is repeated.
                        self.listed = frozenset()
                        logger.debug("MCP tool listing at session open failed", exc_info=exc)
                self.ready.set_result(session)
                failure = await self._stopped_or_failed(session)
                if failure is not None:
                    # The client saw the session end where the SDK reports it to nobody, for
                    # example a reply that broke off: that is the reason, whoever asked since.
                    self.error = failure
                    raise failure
                asked = True
        except asyncio.CancelledError:
            if not self.ready.done():
                # Callers wait on ``ready`` behind a shield: give them an error, not a cancellation.
                self.ready.set_exception(
                    ConnectionError("the MCP session was closed while it opened")
                )
            raise
        except Exception as exc:
            if asked:
                # We closed the session; what the transport raises while it is torn down is not
                # the reason it ended.
                return
            if not self.ready.done():
                closed = ConnectionError("the MCP session was closed while it opened")
                self.ready.set_exception(closed if self._stop.is_set() else exc)
                return
            # The transport failed under an open session, for example an HTTP 401 or a server that
            # went away. Its errors arrive here, not in the call that was in flight: keep them for it.
            # A failure the client reported is kept as it is, not as the teardown wraps it.
            self.error = self.error or exc
            logger.debug("MCP session ended by its transport", exc_info=exc)
        except BaseException as exc:
            # A KeyboardInterrupt or SystemExit raised inside the SDK's task groups arrives as a
            # BaseExceptionGroup. Callers must not wait forever on a session that will never open.
            failure = ConnectionError(f"the MCP session ended: {type(exc).__name__}")
            if not self.ready.done():
                self.ready.set_exception(failure)
            else:
                self.error = failure
            raise

    @staticmethod
    async def _list_or_fail(session: Any) -> _DiscoveredTools:
        """List the tools, or raise ``SessionOpenFailed`` once the client reports the session ended.

        The SDK drops a listing whose reply broke off; it would wait for its read timeout.
        """
        failed = _session_failure(session)
        if failed is None:
            return await _list_all_tools(session)
        listing = asyncio.ensure_future(_list_all_tools(session))
        try:
            await asyncio.wait({listing, failed}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            listing.cancel()
            raise
        if listing.done():
            return listing.result()
        listing.cancel()
        await asyncio.gather(listing, return_exceptions=True)
        failure = failed.result() if not failed.cancelled() else None
        raise SessionOpenFailed(
            "the MCP session failed while it opened"
            + (f": {_describe_exception(failure)}" if isinstance(failure, BaseException) else "")
        ) from (failure if isinstance(failure, BaseException) else None)

    async def _stopped_or_failed(self, session: Any) -> BaseException | None:
        """Wait until asked to stop, or until the client reports that the session ended.

        Returns the reported error, also when a stop was asked meanwhile: a call that fails with
        the transport asks to stop a moment before the owner gets to run.
        """
        failed = _session_failure(session)
        if failed is None:
            await self._stop.wait()
            return None
        stop = asyncio.ensure_future(self._stop.wait())
        try:
            await asyncio.wait({stop, failed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop.cancel()
        if failed.done() and not failed.cancelled():
            result = failed.result()
            if isinstance(result, BaseException):
                return result
        return None

    @property
    def usable(self) -> bool:
        """Whether a call on the running loop can use this session."""
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            return False
        return (
            running is self.loop
            and not self.task.done()
            and not self._stop.is_set()
            and not self.draining
        )

    def settle_lingering(self, session: Any) -> None:
        """Forget the cancelled calls once the transport has no request in flight.

        A client that cannot tell (stdio, for one) keeps counting them for the session's life.
        """
        if not self.lingering:
            return
        in_flight = getattr(session, "nooa_requests_in_flight", None)
        if callable(in_flight) and in_flight() == 0:
            self.lingering = 0

    def one_request(self, tool_name: str) -> bool:
        """Whether a call of ``tool_name`` is a single request on this session."""
        return self.listed is None or tool_name in self.listed

    def stop(self) -> None:
        """Ask the owner to close the session; safe from any thread, and after the loop closed."""
        if self.loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            # At once, so that no other call on this loop takes the session for usable meanwhile.
            self._stop_on_loop()
            return
        try:
            self.loop.call_soon_threadsafe(self._stop_on_loop)
        except RuntimeError:  # the loop closed in between
            pass

    def close(self) -> None:
        """Close the session for its tool's owner: calls in flight fail at once. Any thread."""
        if self.loop.is_closed():
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is self.loop:
            self._close_on_loop()
            return
        try:
            self.loop.call_soon_threadsafe(self._close_on_loop)
        except RuntimeError:  # the loop closed in between
            pass

    def _close_on_loop(self) -> None:
        if not self.closed.done():
            self.closed.set_result(None)
        self._stop_on_loop()

    def _stop_on_loop(self) -> None:
        self._stop.set()
        if not self.ready.done():
            # Still opening, perhaps waiting for a person to sign in: the event is not read yet.
            self.task.cancel()

    async def wait_closed(self, timeout: float | None = None) -> None:
        """Wait until the owner has left the session's contexts (on the owner's loop only)."""
        if self.loop is not asyncio.get_running_loop() or asyncio.current_task() is self.task:
            return
        await asyncio.wait({self.task}, timeout=timeout)

    async def finish_closing(self) -> None:
        """Wait for the close, and cancel a teardown that takes longer than ``_CLOSE_SECONDS``."""
        await self.wait_closed(_CLOSE_SECONDS)
        if self.loop is asyncio.get_running_loop() and not self.task.done():
            logger.debug("MCP session teardown took too long; cancelling it")
            self.task.cancel()
            await self.wait_closed(_OWNER_REPORT_SECONDS)


class _SessionSlot:
    """The sessions one tool keeps open, at most one per event loop."""

    def __init__(self) -> None:
        self.by_loop: dict[int, _HeldSession] = {}
        # Set when the tool's owner disconnected the server: a stale reference must not reopen it.
        self.retired = False
        # Sessions that take no new call and close after the calls in flight on them.
        self.draining: set[_HeldSession] = set()

    def take_all(self) -> list[_HeldSession]:
        held = [*self.by_loop.values(), *self.draining]
        self.by_loop, self.draining = {}, set()
        return held

    def stop_all(self) -> None:
        for held in self.take_all():
            held.close()


# The exact errors the MCP SDK raises itself, as opposed to a server's JSON-RPC answer. A server
# may use the same generic code (-32000 is JSON-RPC's "server error") or similar words, so both
# the code and the SDK's own message must match.
_SDK_CONNECTION_CLOSED = (CONNECTION_CLOSED, "Connection closed")
_SDK_SESSION_UNKNOWN = (32600, "Session terminated")
# The SDK says "Timed out while waiting for response"; nooa-atom's sign-in client, which enforces
# the limit itself, says "Timed out waiting for an MCP response".
_TIMEOUT_MESSAGE = "Timed out "


def _sdk_error(exc: BaseException) -> tuple[int | None, str] | None:
    """The code and message of an ``McpError``, or None for any other exception."""
    from mcp.shared import exceptions

    kinds = tuple(
        kind
        for kind in (getattr(exceptions, "McpError", None), getattr(exceptions, "MCPError", None))
        if kind is not None
    )
    if not isinstance(exc, kinds):
        return None
    error = getattr(exc, "error", None)
    return getattr(error, "code", None), str(getattr(error, "message", ""))


def _timed_out(exc: BaseException) -> bool:
    """Whether the client gave up waiting for the reply (code 408 with a client's own message)."""
    return any(
        (found := _sdk_error(leaf)) is not None
        and found[0] == httpx.codes.REQUEST_TIMEOUT
        and found[1].startswith(_TIMEOUT_MESSAGE)
        for leaf in _flatten_exceptions(exc)
    )


def _session_unknown(exc: BaseException) -> bool:
    """Whether the session is unknown to a streamable-HTTP server (the SDK's report of an HTTP 404).

    A server could send the same code and words as its own answer, after running the tool. The
    session is then gone either way, but the call is never repeated on this evidence.
    """
    return any(_sdk_error(leaf) == _SDK_SESSION_UNKNOWN for leaf in _flatten_exceptions(exc))


def _session_failed(exc: BaseException) -> bool:
    """Whether ``exc`` means the session cannot serve another call.

    The MCP SDK raises ``McpError`` both for the server's answer to one request, which leaves
    the session usable, and for a read timeout, a closed connection and an HTTP session the
    server no longer knows, which do not. Transport errors never leave it usable. Everything
    else, such as an argument the client could not serialize or a result that failed
    validation, happened around a healthy session.
    """
    if _timed_out(exc) or _session_unknown(exc):
        return True
    for leaf in _flatten_exceptions(exc):
        if _sdk_error(leaf) == _SDK_CONNECTION_CLOSED:
            return True
        if isinstance(
            leaf,
            anyio.ClosedResourceError
            | anyio.BrokenResourceError
            | anyio.EndOfStream
            | ConnectionError
            | httpx.TransportError
            | httpx.HTTPStatusError,
        ):
            return True
    return False


def _open_failed(exc: BaseException) -> bool:
    """Whether the session failed while it opened (``SessionOpenFailed``), before any call was sent."""
    return any(isinstance(leaf, SessionOpenFailed) for leaf in _flatten_exceptions(exc))


def _write_failed(exc: BaseException) -> bool:
    """Whether the request was not sent at all: a write to a closed stream fails before it."""
    return any(
        isinstance(leaf, anyio.ClosedResourceError | anyio.BrokenResourceError)
        for leaf in _flatten_exceptions(exc)
    )


def _take_refused_call(session: Any, tool_name: str) -> bool:
    """Whether the client itself saw a call of ``tool_name`` refused with HTTP 404; uses the record up.

    See ``RefusedToolCalls``. A session without the record never proves a refusal.
    """
    take = getattr(session, "nooa_take_refused_call", None)
    return callable(take) and take(tool_name) is True


def tool_retired(tool: Any) -> bool:
    """Whether the owner of an ``MCPTool``'s server disconnected it (``release_tool(retire=True)``)."""
    slot = getattr(tool, "_sessions", None)
    return isinstance(slot, _SessionSlot) and slot.retired


async def close_tool(tool: Any) -> None:
    """Close the sessions an ``MCPTool`` keeps open, and wait until they are closed.

    A call that is in flight on one of them fails with ``ConnectionError``. The tool stays
    usable: its next call opens a new session. This is a function, not a method, so that it
    cannot collide with the name of a tool the server offers.
    """
    slot = getattr(tool, "_sessions", None)
    if not isinstance(slot, _SessionSlot):
        return
    held = slot.take_all()
    for session in held:
        session.close()
    # A server that hangs can hold the transport's teardown; the close does not wait for it.
    await asyncio.gather(*(session.finish_closing() for session in held))


def release_tool(tool: Any, *, retire: bool = False) -> None:
    """Close the sessions an ``MCPTool`` keeps open without waiting; safe from any thread.

    With ``retire=True`` the tool is finished: a later call through a reference somebody kept
    raises ``ConnectionError`` and does not open a session that nobody would close. The owner
    of a server uses it when it disconnects the server.
    """
    slot = getattr(tool, "_sessions", None)
    if isinstance(slot, _SessionSlot):
        slot.retired = slot.retired or retire
        slot.stop_all()


class MCPTool:
    """Abstract base class for per-server MCP tool instances.

    Each instance manages its own MCP connection (1-1 mapping between tool and client).
    Subclasses or dynamically generated classes add one method per MCP tool.

    The instance keeps one session open from its first tool call, so a server that keeps
    state per session (a browser's page, a shell's working directory, a stdio process) sees
    one session, not a new one for every call. ``await nooa.mcp.close_tool(tool)`` closes it;
    a tool that is dropped closes it too. A session that fails is replaced: a call that
    provably did not run (a write to a closed stream, or a call the HTTP client saw refused
    with 404) is tried once more on the new session, any other failed call is reported and
    the next call uses the new session. A client that manages
    the lifetime of its own sessions sets ``reuse_session = False`` and gets one per call.

    Example Usage:
    >>> # Custom child class
    >>> class LanguageServerTool(MCPTool):
    >>>     async def definition(self, filepath: str, line: int) -> Any:
    >>>         return await self._call_tool("definition", {"filepath": filepath, "line": line})
    """

    def __init__(
        self,
        client: Any,
        server_name: str,
        refresh_ctx: dict[str, Any] | None = None,
    ) -> None:
        """Initialize with client and server name.

        Args:
            client: MCP client for this tool instance
            server_name: Name of the server this tool instance targets
            refresh_ctx: Optional context for auto-refreshing OAuth on a 401
                during a tool call (server_url + oauth params + transport bits).
                When present, ``_call_tool`` silently refreshes the access token
                and retries once on a 401 instead of surfacing the raw error.
        """
        self._client = client
        self._server_name = server_name
        self._refresh_ctx = refresh_ctx or {}
        self._sessions = _SessionSlot()
        # A tool that is dropped without close_tool() must not keep its server session open.
        weakref.finalize(self, self._sessions.stop_all)

    async def _call_tool(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
        *,
        _preserve_none: set[str] | frozenset[str] = frozenset(),
    ) -> Any:
        """Internal: invoke a tool on the server. Used by generated methods only.

        Args:
            tool_name: Name of the MCP tool to call
            arguments: Tool arguments (optional, defaults to empty dict)
            _preserve_none: Required nullable properties whose explicit null
                values must reach the server.

        Returns:
            Tool execution result from the MCP server
        """
        # Optional Python defaults remain omitted for compatibility, while a
        # generated required property whose schema permits ``null`` must retain it.
        clean_args = {
            key: value
            for key, value in (arguments or {}).items()
            if value is not None or key in _preserve_none
        }

        try:
            return await self._invoke(tool_name, clean_args)
        except MCPToolError:
            raise  # The server's own error: its message, not a transport failure.
        except Exception as exc:
            # A cached access token can expire between connect and call. Surface
            # the *real* cause (a streaming MCP transport otherwise masks a 401
            # behind ResponseNotRead / an opaque TaskGroup ExceptionGroup), and
            # if it's a 401 and we have refresh context, transparently refresh
            # the token and retry ONCE before giving up.
            leaves = _flatten_exceptions(exc)
            is_401 = any(
                isinstance(leaf, httpx.HTTPStatusError) and leaf.response.status_code == 401
                for leaf in leaves
            )
            if is_401 and self._refresh_ctx:
                refreshed = await self._refresh_access_token()
                if refreshed:
                    try:
                        return await self._invoke(tool_name, clean_args)
                    except MCPToolError:
                        raise
                    except Exception as again:
                        details = _describe_exceptions(_flatten_exceptions(again))
                        raise RuntimeError(
                            f"MCP tool {tool_name!r} on {self._server_name!r} failed after a "
                            "token refresh" + (f": {details}" if details else "")
                        ) from again
            details = _describe_exceptions(leaves)
            if is_401:
                raise RuntimeError(
                    f"MCP tool {tool_name!r} on {self._server_name!r} failed: 401 "
                    f"Unauthorized (token expired and auto-refresh did not succeed). "
                    f"Re-authenticate with `/mcp connect {self._server_name}`."
                    + (f" [{details}]" if details else "")
                ) from exc
            raise RuntimeError(
                f"MCP tool {tool_name!r} on {self._server_name!r} failed"
                + (f": {details}" if details else "")
            ) from exc

    def _may_wrap_text(self, tool_name: str) -> bool:
        """Whether ``{"result": ...}`` from this tool may be FastMCP's wrapper of its text.

        FastMCP declares a wrapper output schema (only a ``result`` property)
        when it wraps, so a tool with another or no declared schema returns
        an ordinary object. A hand-written subclass declares none: unknown.
        """
        schemas = getattr(self, "_tool_output_schemas", None)
        if schemas is None:
            return True
        schema = schemas.get(tool_name)
        return isinstance(schema, dict) and _wrapper_schema(schema)

    async def _invoke(self, tool_name: str, clean_args: dict[str, Any]) -> Any:
        """Single tool-call attempt against the current client/session."""
        if not getattr(self._client, "reuse_session", True):
            async with self._client.connect_to_server() as session:
                result = await session.call_tool(tool_name, clean_args)
        else:
            result = await self._call_on_held_session(tool_name, clean_args)

        structured = getattr(result, "structuredContent", None)
        if getattr(result, "isError", None) is True:
            details = None
            if hasattr(result, "content") and result.content:
                for content in result.content:
                    if hasattr(content, "text") and content.text:
                        details = content.text
                        break
            if details is None and structured:
                details = json.dumps(structured, default=str)
            raise MCPToolError(self._server_name, tool_name, details)

        if isinstance(structured, dict) and not (
            self._may_wrap_text(tool_name) and _wraps_text(structured, result)
        ):
            # The tool's typed result; its text content is a serialized copy.
            if structured.get("error"):  # failure in the result, not isError
                from nooa.mcp.metrics import McpHarnessMetrics
                from nooa.runtime.harness_metrics import get_harness_metrics

                get_harness_metrics().extension(McpHarnessMetrics).result_error(
                    f"{self._server_name}.{tool_name}"
                )
            return structured

        if hasattr(result, "content") and result.content:
            for content in result.content:
                if hasattr(content, "text"):
                    return content.text
            return result.content

        return result

    async def _call_on_held_session(self, tool_name: str, clean_args: dict[str, Any]) -> Any:
        """Call the tool on the session this instance keeps open; replace a session that failed."""
        for attempt in (1, 2):
            held = self._hold_session()
            held.waiters += 1
            try:
                session = await asyncio.shield(held.ready)
            except asyncio.CancelledError:
                if held.waiters == 1 and not held.ready.done():
                    # Nobody else waits for this session: stop opening it. An opening may wait
                    # for a person to sign in, and must end with the turn that asked for it.
                    self._drop_session(held)
                    await held.wait_closed(_OWNER_REPORT_SECONDS)
                raise  # Otherwise the opening goes on for the other callers.
            except Exception as exc:
                self._drop_session(held)
                if attempt == 1 and _open_failed(exc):
                    # The client saw the session fail while it opened: the call was not sent.
                    await held.wait_closed(_OWNER_REPORT_SECONDS)
                    continue
                raise
            except BaseException:
                self._drop_session(held)
                raise
            finally:
                held.waiters -= 1
            if getattr(session, "closing", False) is True and attempt == 1:
                # A client that owns its sessions (nooa-atom's sign-in client) closed this one,
                # for example after its transport failed. Nothing was sent: use a new session.
                self._drop_session(held)
                await held.wait_closed(_OWNER_REPORT_SECONDS)
                continue
            held.session = session
            if not held.calls:
                # Cancelled calls whose requests have ended since no longer count.
                self._call_left_a_live_session(held)
            call = asyncio.ensure_future(session.call_tool(tool_name, clean_args))
            held.calls.add(call)
            held.overlap = max(held.overlap, len(held.calls) + held.lingering)
            try:
                # The transport's errors reach the session's owner, not this call: without the
                # race a call would wait for its read timeout after the session is already gone.
                await asyncio.wait(
                    {call, held.task, held.closed}, return_when=asyncio.FIRST_COMPLETED
                )
            except asyncio.CancelledError:
                call.cancel()
                held.calls.discard(call)
                # Its request may still be in flight, and the server may still run the tool: it
                # counts as a call that overlaps the next ones until the transport is idle.
                held.lingering += 1
                self._call_left_a_live_session(held)
                raise
            finally:
                held.calls.discard(call)
                if held.draining and not held.calls:
                    held.stop()  # the last call of a session that takes no new ones
            # Whether a failure of the transport cannot be pinned on this call: other calls
            # shared the session, or this call was more than one request. Read now: later calls
            # may finish and start the count anew while this one waits for the owner's report.
            one_request = held.one_request(tool_name)
            overlapped = held.overlap > 1 or not one_request
            if not call.done():
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
                self._drop_session(held)
                raise self._ended_under_a_call(held, overlapped=overlapped)
            try:
                result = call.result()
                self._call_left_a_live_session(held)
                return result
            except asyncio.CancelledError:
                raise
            except BaseException as exc:
                ended = held.task.done() or getattr(session, "closing", False) is True
                if not (_session_failed(exc) or ended):
                    self._call_left_a_live_session(held)
                    raise  # an error around a healthy session, which keeps its state
                if _timed_out(exc) or _session_unknown(exc):
                    # This request got its answer; the other calls in flight get their own. The
                    # session takes no new call and closes after them.
                    self._retire_session(held)
                else:
                    self._drop_session(held)
                    # The owner may be about to report why the transport ended.
                    await held.wait_closed(_OWNER_REPORT_SECONDS)
                if attempt == 1 and one_request:
                    # Trying again is safe only when the server provably did not run the tool,
                    # and only for a call that is one request: with two, the tool may have run
                    # before the second one failed.
                    if _write_failed(exc) and held.error is None:
                        continue  # nothing was sent, whatever else was in flight
                    if _session_unknown(exc) and _take_refused_call(session, tool_name):
                        # The client saw the server refuse a call of this tool with HTTP 404.
                        # The SDK's error alone is no proof, because a server can send it too.
                        continue
                if held.error is not None:
                    raise self._ended_under_a_call(held, overlapped=overlapped) from exc
                raise
        raise AssertionError("unreachable")  # pragma: no cover

    @staticmethod
    def _call_left_a_live_session(held: _HeldSession) -> None:
        """A call ended while its session lives on: once none is waiting, overlap starts anew.

        A call that leaves because the session failed does not come here, so it still counts
        for the calls that are waiting when the cause is reported.
        """
        if not held.calls and held.usable:
            held.settle_lingering(held.session)
            if not held.lingering:
                held.overlap = 0

    def _ended_under_a_call(self, held: _HeldSession, *, overlapped: bool) -> BaseException:
        """What a call reports when its session ended while it waited for the reply.

        ``overlapped`` says whether other calls shared the session with this one, as seen when
        this call ended.
        """
        closed = ConnectionError(
            f"the session with MCP server {self._server_name!r} was closed during the call"
        )
        if held.error is None:
            return closed
        if not overlapped:
            # The only request in flight is the one the transport failed on, for example the one
            # an expired token was refused for: the caller may refresh the token and send it again.
            return held.error
        # Several calls overlapped and the transport failed on one of them. The others may have
        # run on the server, so none is reported in a way that would send it again. The count is
        # kept across calls that already failed, which leave before the owner reports the cause.
        details = _describe_exceptions(_flatten_exceptions(held.error))
        return ConnectionError(
            f"the session with MCP server {self._server_name!r} ended during the call"
            + (f" ({details})" if details else "")
            + "; the call may have run"
        )

    def _hold_session(self) -> _HeldSession:
        """The session kept open for calls on the running loop, opened on first use and after a failure."""
        slot = self._session_slot()
        if slot.retired:
            raise ConnectionError(f"MCP server {self._server_name!r} was disconnected")
        loop = asyncio.get_running_loop()
        slot.draining = {
            other
            for other in slot.draining
            if not (other.loop.is_closed() or other.task.done() or not other.calls)
        }
        for key, other in list(slot.by_loop.items()):
            if other.loop.is_closed() or other.task.done():
                del slot.by_loop[key]
                # A loop that was closed without cancelling its tasks can run nothing any more.
                _SESSION_OWNERS.discard(other.task)
        held = slot.by_loop.get(id(loop))
        if held is not None and held.client is self._client and held.usable:
            return held
        if held is not None:
            held.stop()  # a replaced client, such as after a token refresh
        held = slot.by_loop[id(loop)] = _HeldSession(self._client)
        if slot.retired:
            # Retired from another thread between the check above and the insert.
            self._drop_session(held)
            raise ConnectionError(f"MCP server {self._server_name!r} was disconnected")
        return held

    def _drop_session(self, held: _HeldSession) -> None:
        held.stop()
        slot = self._session_slot()
        if slot.by_loop.get(id(held.loop)) is held:
            del slot.by_loop[id(held.loop)]

    def _retire_session(self, held: _HeldSession) -> None:
        """Take no new call on ``held``; close it once the calls in flight have their answers."""
        held.draining = True
        slot = self._session_slot()
        if slot.by_loop.get(id(held.loop)) is held:
            del slot.by_loop[id(held.loop)]
        if held.calls:
            slot.draining.add(held)  # closing the tool must still reach it
        else:
            held.stop()

    def __copy__(self) -> MCPTool:
        # A copy shares the client but not the open sessions: those belong to one tool.
        clone = object.__new__(type(self))
        clone.__dict__.update({k: v for k, v in self.__dict__.items() if k != "_sessions"})
        clone._session_slot().retired = tool_retired(self)
        return clone

    def __deepcopy__(self, memo: dict[int, Any]) -> MCPTool:
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            if key != "_sessions":
                setattr(clone, key, copy.deepcopy(value, memo))
        clone._session_slot().retired = tool_retired(self)
        return clone

    def _session_slot(self) -> _SessionSlot:
        slot = getattr(self, "_sessions", None)
        if not isinstance(slot, _SessionSlot):
            # A subclass that did not run MCPTool.__init__.
            slot = self._sessions = _SessionSlot()
            weakref.finalize(self, slot.stop_all)
        return slot

    async def _refresh_access_token(self) -> bool:
        """Refresh the OAuth access token and rebuild the client. Returns True on success.

        Uses the cached refresh token via ``handle_mcp_oauth`` (use_cache=True),
        so no human interaction is needed when a valid refresh token exists.
        """
        ctx = self._refresh_ctx
        server_url = ctx.get("server_url")
        if not server_url:
            return False
        try:
            from .oauth import handle_mcp_oauth

            token = await handle_mcp_oauth(
                server_url=server_url,
                redirect_uri=ctx.get("redirect_uri", "http://localhost:0/callback"),
                client_id=ctx.get("client_id"),
                scope=ctx.get("scope"),
                open_browser=False,  # unattended refresh — never launch a browser
                manual=False,
                use_cache=True,
            )
            headers = dict(ctx.get("headers") or {})
            headers["Authorization"] = f"{token.token_type} {token.access_token}"
            # Without the configured timeout the rebuilt client silently falls
            # back to the 60s factory default, so a server deliberately given a
            # longer one starts failing after its first token refresh.
            timeout = ctx.get("tool_call_timeout")
            self._client = create_mcp_client(
                transport=ctx.get("transport"),
                url=server_url,
                command=ctx.get("command"),
                args=ctx.get("args"),
                env=ctx.get("env"),
                headers=headers,
                **({"tool_call_timeout": timeout} if timeout is not None else {}),
            )
            return True
        except Exception:
            return False


def _create_tool_instance(
    server_name: str,
    client: Any,
    tools_result: Any,
    refresh_ctx: dict[str, Any] | None = None,
) -> MCPTool:
    """Build the dynamic per-server tool class from a completed ``list_tools``.

    Shared by the sync and async factories: from here on the work is pure CPU
    on an already-connected client, so it is identical either way.

    ``refresh_ctx`` is stashed on the instance so ``_call_tool`` can
    transparently refresh the OAuth token and retry once on a 401 mid-session —
    cached access tokens can expire between connect and call.
    """
    tool_specs = []
    for tool in tools_result.tools:
        input_schema = _tool_input_schema(tool)
        tool_specs.append(
            MCPToolSpec(
                name=tool.name,
                description=tool.description or "",
                input_schema=input_schema,
                required=set(input_schema.get("required", [])),
                output_schema=_tool_output_schema(tool),
            )
        )

    dynamic_class = _make_dynamic_class(server_name, tool_specs, MCPTool)
    instance = object.__new__(dynamic_class)
    instance.__init__(client, server_name, refresh_ctx=refresh_ctx)
    return instance


def _tool_input_schema(tool: Any) -> dict[str, Any]:
    """Return a tool schema across MCP SDK field naming conventions."""
    for attribute in ("input_schema", "inputSchema"):
        schema = getattr(tool, attribute, None)
        if isinstance(schema, dict):
            return schema
    return {}


def _wrapper_schema(schema: dict[str, Any]) -> bool:
    """Whether an output schema is FastMCP's ``{"result": ...}`` wrapper of a non-object value."""
    properties = schema.get("properties")
    return isinstance(properties, dict) and set(properties) == {"result"}


def _wraps_text(structured: dict[str, Any], result: Any) -> bool:
    """Whether ``structured`` only wraps the text result, as ``{"result": <the text>}``.

    FastMCP servers wrap a non-object return value (``-> str``) that way; such
    a tool still returns its text, as it did before structured content.
    """
    if set(structured) != {"result"}:
        return False
    wrapped = structured["result"]
    for content in getattr(result, "content", None) or ():
        text = getattr(content, "text", None)
        if not isinstance(text, str):
            continue
        if text == wrapped:
            return True
        try:
            return json.loads(text) == wrapped
        except ValueError:
            return False
    return False


def _tool_output_schema(tool: Any) -> dict[str, Any] | None:
    """The tool's declared output schema (``Tool.outputSchema``), if any."""
    schema = getattr(tool, "outputSchema", None)
    return schema if isinstance(schema, dict) else None


@dataclass(frozen=True)
class _DiscoveredTools:
    """Complete tool collection assembled from MCP discovery pages."""

    tools: list[Any]


def _next_tools_cursor(result: Any) -> str | None:
    """Return the next-page cursor across MCP SDK field naming conventions."""
    for attribute in ("next_cursor", "nextCursor"):
        cursor = getattr(result, attribute, None)
        if isinstance(cursor, str):
            return cursor
    return None


async def _list_all_tools(session: Any) -> _DiscoveredTools:
    """Collect every page returned by an MCP server's ``list_tools`` method."""
    tools: list[Any] = []
    cursor: str | None = None
    seen_cursors: set[str] = set()

    for _ in range(_MAX_MCP_TOOL_DISCOVERY_PAGES):
        result = (
            await session.list_tools()
            if cursor is None
            else await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
        )
        tools.extend(result.tools)

        next_cursor = _next_tools_cursor(result)
        if next_cursor is None:
            return _DiscoveredTools(tools=tools)
        if next_cursor in seen_cursors:
            raise RuntimeError(
                f"MCP tool discovery returned repeated pagination cursor {next_cursor!r}"
            )
        seen_cursors.add(next_cursor)
        cursor = next_cursor

    raise RuntimeError(
        "MCP tool discovery exceeded "
        f"{_MAX_MCP_TOOL_DISCOVERY_PAGES:,} pages without reaching the final page"
    )


def _tool_discovery_deadline(discovery_timeout: timedelta) -> tuple[float, float]:
    """Return an absolute monotonic deadline and its validated duration."""
    timeout_seconds = discovery_timeout.total_seconds()
    if timeout_seconds <= 0:
        raise ValueError("discovery_timeout must be greater than zero")
    return time.monotonic() + timeout_seconds, timeout_seconds


async def _run_before_discovery_deadline(
    operation: Callable[[], Awaitable[Any]],
    *,
    deadline: float,
    timeout_seconds: float,
) -> Any:
    """Run one discovery-stage operation within the shared overall deadline."""
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RuntimeError(
            f"MCP tool discovery exceeded its overall {timeout_seconds:g}-second timeout"
        )
    scope = asyncio.timeout(remaining)
    try:
        async with scope:
            return await operation()
    except TimeoutError as exc:
        if not scope.expired():
            raise  # an inner timeout, not the overall deadline: keep its own message
        raise RuntimeError(
            f"MCP tool discovery exceeded its overall {timeout_seconds:g}-second timeout"
        ) from exc


async def _connect_and_list_all_tools(client: Any) -> _DiscoveredTools:
    """Connect to one MCP client and collect all of its tool pages."""
    async with client.connect_to_server() as session:
        return await _list_all_tools(session)


async def _list_server_tools(
    server_name: str,
    client: Any,
    discovery_timeout: timedelta = _DEFAULT_MCP_TOOL_DISCOVERY_TIMEOUT,
) -> Any:
    """Connect once for discovery and preserve the useful cause of TaskGroup errors."""
    deadline, timeout_seconds = _tool_discovery_deadline(discovery_timeout)
    try:
        return await _run_before_discovery_deadline(
            lambda: _connect_and_list_all_tools(client),
            deadline=deadline,
            timeout_seconds=timeout_seconds,
        )
    except Exception as exc:
        details = _describe_exceptions([exc])
        raise RuntimeError(
            f"Could not connect to MCP server {server_name!r}" + (f": {details}" if details else "")
        ) from exc


class MCPManager:
    """Manager for creating and connecting to MCP server tool instances.

    Example Usage:
    >>> # List available servers
    >>> servers = MCPManager.list_servers()
    >>> print(servers)  # ["maas-confluence-stg", "langfuse", ...]

    >>> # Auto-generated dynamic class
    >>> tool = MCPManager.create_from_server("language-server")
    >>> await tool.definition(filepath="src/main.py", line=10)
    >>> await tool.find_references(filepath="src/main.py", line=10)

    >>> # With explicit config
    >>> tool = MCPManager.create_from_server("my-server", url="https://...", transport="streamable-http")

    A tool keeps one session with its server open from its first call. Close it when the
    work is done, or leave it to be closed when the tool is dropped:
    >>> await nooa.mcp.close_tool(tool)
    """

    @staticmethod
    def list_servers(
        mcp_file: Path | None = None,
        servers: dict[str, dict[str, Any]] | None = None,
    ) -> list[str]:
        """List all available MCP servers from config.

        Args:
            mcp_file: Optional path to a VS Code / Claude-style .mcp.json file.
            servers: Optional inline server config from the host's settings.

        Returns:
            List of configured server names.

        Example:
            >>> servers = MCPManager.list_servers()
            >>> print(servers)  # ["maas-confluence-stg", "langfuse"]
        """
        config = _load_mcp_config(mcp_file)
        config.update(servers or {})
        return list(config.keys())

    @staticmethod
    async def create_stdio_server(
        server_name: str,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        tool_call_timeout: timedelta = timedelta(seconds=60),
        discovery_timeout: timedelta = _DEFAULT_MCP_TOOL_DISCOVERY_TIMEOUT,
    ) -> MCPTool:
        """Create an MCP tool from explicit stdio config, from inside an event loop.

        :meth:`create_from_server` is synchronous. Called with a loop already
        running, it hands the coroutine to a worker thread and blocks on the
        result, which stalls the caller's loop for the whole connect and
        ``list_tools`` round trip. A host that is itself serving over that loop
        — the ACP server on stdin/stdout, for instance — goes unresponsive for
        as long as the MCP server takes to start.

        This awaits the connection in the caller's loop instead, so the host
        keeps serving while an MCP server comes up. It covers stdio only: no
        config file lookup and no OAuth, because neither applies to a local
        subprocess. Use :meth:`create_from_server` for everything else.

        Args:
            server_name: Name for the generated tool class and its methods.
            command: Executable to launch.
            args: Arguments passed to ``command``.
            env: Extra environment for the subprocess.
            tool_call_timeout: Per-call timeout for the generated methods.
            discovery_timeout: Overall timeout for connection and paginated discovery.

        Returns:
            An MCPTool instance with one method per tool on the server.
        """
        client = create_mcp_client(
            transport="stdio",
            command=command,
            args=args,
            env=env,
            tool_call_timeout=tool_call_timeout,
        )
        tools_result = await _list_server_tools(server_name, client, discovery_timeout)
        refresh_ctx = {
            "server_url": "",
            "tool_call_timeout": tool_call_timeout,
            "transport": "stdio",
            "command": command,
            "args": args,
            "env": env,
        }
        return _create_tool_instance(server_name, client, tools_result, refresh_ctx)

    @staticmethod
    async def create_url_server(
        server_name: str,
        url: str,
        *,
        headers: dict[str, str] | None = None,
        transport: Literal["sse", "streamable-http"] = "streamable-http",
        tool_call_timeout: timedelta = timedelta(seconds=60),
        discovery_timeout: timedelta = _DEFAULT_MCP_TOOL_DISCOVERY_TIMEOUT,
    ) -> MCPTool:
        """Create an HTTP or SSE MCP tool from trusted, explicit client configuration.

        Interactive hosts such as ACP already receive a resolved URL and headers
        from their client. This async factory connects and lists tools without
        routing through the synchronous config/OAuth wrapper.
        """
        if transport not in ("sse", "streamable-http"):
            raise ValueError(f"Unsupported URL MCP transport {transport!r}")
        resolved_headers = dict(headers or {})
        client = create_mcp_client(
            transport=transport,
            url=url,
            headers=resolved_headers,
            tool_call_timeout=tool_call_timeout,
        )
        tools_result = await _list_server_tools(server_name, client, discovery_timeout)
        refresh_ctx = {
            "server_url": url,
            "tool_call_timeout": tool_call_timeout,
            "headers": resolved_headers,
            "transport": transport,
        }
        return _create_tool_instance(server_name, client, tools_result, refresh_ctx)

    @staticmethod
    def create_from_server(
        server_name: str,
        command: str | None = None,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        url: str | None = None,
        headers: dict[str, str] | None = None,
        transport: Literal["stdio", "sse", "streamable-http"] | None = None,
        oauth_client_id: str | None = None,
        oauth_redirect_uri: str | None = None,
        oauth_scope: str | None = None,
        oauth_open_browser: bool | None = None,
        oauth_manual: bool | None = None,
        oauth_code_prompt: Callable[[str], Awaitable[str]] | None = None,
        oauth_browser_open: Callable[[str], Awaitable[bool]] | None = None,
        oauth_timeout: float | None = None,
        mcp_file: Path | None = None,
        servers: dict[str, dict[str, Any]] | None = None,
        tool_call_timeout: timedelta = timedelta(seconds=60),
        discovery_timeout: timedelta = _DEFAULT_MCP_TOOL_DISCOVERY_TIMEOUT,
    ) -> MCPTool:
        """Create a per-server tool instance; connects to the MCP server.

        Dynamically generates a class with methods for each tool on the server.

        Args:
            server_name: Server name (used to lookup config in .mcp.json if provided)
            command: Command to run the server (for stdio transport)
            args: Command arguments (for stdio transport)
            env: Environment variables for the server process (for stdio transport)
            url: HTTP endpoint URL (for HTTP transports)
            headers: Optional headers for HTTP requests (for HTTP transports)
            transport: Transport type - "stdio", "sse", or "streamable-http"
            oauth_client_id: OAuth client ID (if OAuth is required)
            oauth_redirect_uri: OAuth redirect URI. Defaults to the server's
                config value, then http://127.0.0.1:0/callback.
            oauth_scope: OAuth scopes (optional)
            oauth_open_browser: Whether to automatically open browser for OAuth. Defaults to config, then True.
            oauth_manual: Use out-of-band OAuth (link + pasted code). Defaults to config, then False.
            oauth_browser_open: Async hook to open the auth URL in a reachable browser (host handoff).
            oauth_timeout: Maximum seconds allowed for the OAuth flow itself.
                When set, it must not exceed ``discovery_timeout`` and may have
                less time available after the initial connection attempt.
            mcp_file: Path to .mcp.json file (default: .mcp.json in cwd)
            servers: Optional inline server config from the host's settings.
            tool_call_timeout: How long one tool call may take before it fails.
                Raise it for servers whose tools wrap slow work such as an LLM call.
            discovery_timeout: Overall timeout shared by initial connection,
                paginated discovery, OAuth, and any authenticated retry. An
                explicit ``oauth_timeout`` must not exceed this value.

        Returns:
            An MCPTool instance (dynamically generated class with methods for each tool).
        """

        # Helper to run async code synchronously
        def _run_sync(coro):
            """Run a coroutine here or in a worker when a loop is already active."""
            try:
                asyncio.get_running_loop()
            except RuntimeError:
                return asyncio.run(coro)
            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(asyncio.run, coro)
                return future.result()

        # Load config from .mcp.json
        configured_servers = _load_mcp_config(mcp_file)
        configured_servers.update(servers or {})
        config_server = _prepare_server_config(configured_servers.get(server_name, {}))

        # Merge provided args with config (provided args take precedence): start
        # from the config headers, then let caller-supplied headers override them
        # (including Authorization).
        merged_headers = dict(config_server.get("headers") or {})
        merged_headers.update(headers or {})
        headers = merged_headers
        url = url or config_server.get("url")
        raw_transport = transport or config_server.get("transport") or "stdio"
        if raw_transport not in ("stdio", "sse", "streamable-http"):
            raise ValueError(f"Unsupported MCP transport {raw_transport!r}")
        transport = raw_transport
        command = command or config_server.get("command")
        args = args or config_server.get("args")
        env = env or config_server.get("env")
        oauth_client_id = oauth_client_id or config_server.get("oauth_client_id")
        oauth_redirect_uri = oauth_redirect_uri or config_server.get(
            "oauth_redirect_uri", "http://127.0.0.1:0/callback"
        )
        oauth_scope = oauth_scope or config_server.get("oauth_scope")
        oauth_open_browser = bool(
            oauth_open_browser
            if oauth_open_browser is not None
            else config_server.get("oauth_open_browser", True)
        )
        oauth_manual = bool(
            oauth_manual if oauth_manual is not None else config_server.get("oauth_manual", False)
        )

        # Create one deadline shared by initial discovery, OAuth, and retry.
        deadline, timeout_seconds = _tool_discovery_deadline(discovery_timeout)
        if oauth_timeout is not None and oauth_timeout > timeout_seconds:
            raise ValueError("oauth_timeout must not exceed discovery_timeout")

        # Create client and connect
        client = create_mcp_client(
            transport=transport,
            url=url,
            command=command,
            args=args,
            env=env,
            headers=headers,
            tool_call_timeout=tool_call_timeout,
        )

        # Connect and list tools (with OAuth retry if needed)
        tools_result = None
        try:
            tools_result = _run_sync(
                _run_before_discovery_deadline(
                    lambda: _connect_and_list_all_tools(client),
                    deadline=deadline,
                    timeout_seconds=timeout_seconds,
                )
            )
        except Exception as e:
            exceptions = e.exceptions if isinstance(e, ExceptionGroup) else [e]

            auth_exceptions = [
                ex
                for ex in exceptions
                if isinstance(ex, httpx.HTTPStatusError) and ex.response.status_code == 401
            ]
            non_auth_exceptions = [ex for ex in exceptions if ex not in auth_exceptions]

            if auth_exceptions:
                try:
                    token = _run_sync(
                        _run_before_discovery_deadline(
                            lambda: handle_mcp_oauth(
                                server_url=url or config_server.get("url") or "",
                                redirect_uri=oauth_redirect_uri,
                                client_id=oauth_client_id,
                                scope=oauth_scope,
                                open_browser=oauth_open_browser,
                                manual=oauth_manual,
                                code_prompt=oauth_code_prompt,
                                browser_open=oauth_browser_open,
                                timeout=oauth_timeout,
                            ),
                            deadline=deadline,
                            timeout_seconds=timeout_seconds,
                        )
                    )
                    headers["Authorization"] = f"{token.token_type} {token.access_token}"

                    client = create_mcp_client(
                        transport=transport,
                        url=url,
                        command=command,
                        args=args,
                        env=env,
                        headers=headers,
                        tool_call_timeout=tool_call_timeout,
                    )

                    tools_result = _run_sync(
                        _run_before_discovery_deadline(
                            lambda: _connect_and_list_all_tools(client),
                            deadline=deadline,
                            timeout_seconds=timeout_seconds,
                        )
                    )
                except Exception as retry_error:
                    all_exceptions = auth_exceptions + [retry_error] + non_auth_exceptions
                    details = _describe_exceptions(all_exceptions)
                    raise RuntimeError(
                        "Connection failed after OAuth authentication"
                        + (f": {details}" if details else "")
                    ) from retry_error

            if non_auth_exceptions:
                if len(non_auth_exceptions) == 1:
                    raise non_auth_exceptions[0] from e
                raise ExceptionGroup(
                    "Non-authentication errors during connection", non_auth_exceptions
                ) from e

        # Parse tools
        assert tools_result is not None, "tools_result must be set by connect or OAuth retry"
        refresh_ctx = {
            "server_url": url or config_server.get("url") or "",
            "tool_call_timeout": tool_call_timeout,
            "redirect_uri": oauth_redirect_uri,
            "client_id": oauth_client_id,
            "scope": oauth_scope,
            "headers": headers,
            "transport": transport,
            "command": command,
            "args": args,
            "env": env,
        }
        return _create_tool_instance(server_name, client, tools_result, refresh_ctx)
