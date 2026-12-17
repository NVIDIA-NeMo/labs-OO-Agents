# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-facing MCP per-server tool base and factory.

Dynamic per-server tool classes inherit from MCPTool. Each instance keeps its own sessions with
its server, opened through its client (a token refresh replaces the client; copies share it).
"""

from __future__ import annotations

import ast
import asyncio
import collections
import concurrent.futures
import contextlib
import contextvars
import copy
import enum
import inspect
import json
import logging
import threading
import time
import types
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal, Protocol, assert_never

import anyio
import httpx2
import mcp.client.stdio as sdk_stdio
from mcp.shared.exceptions import MCPError
from mcp.types import CONNECTION_CLOSED, REQUEST_TIMEOUT, PaginatedRequestParams

from .client import SessionExpired, create_mcp_client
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
    if isinstance(exc, httpx2.HTTPStatusError):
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
    """An MCP tool reported an error (``is_error``); ``message`` is the server's text."""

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
        read_only: The server marked the tool read-only (``annotations.readOnlyHint``)
    """

    name: str
    description: str
    input_schema: dict[str, Any]
    required: set[str] = field(default_factory=set)
    output_schema: dict[str, Any] | None = None
    read_only: bool = False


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
    read_only: set[str] = set()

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
        if spec.read_only:
            read_only.add(tool_name)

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
    reserved = {
        "__doc__",
        "_tool_method_names",
        "_tool_output_schemas",
        "_tool_read_only",
        "_server_name",  # these three: what MCPTool.__init__ sets on the instance
        "_refresh_ctx",
        "_session_owner",
        *dir(MCPTool),
    }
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
        # FastMCP's ``{"result": ...}`` wrapper schema; ``_tool_read_only`` which tools the
        # server marked read-only (a session lost under such a call may resend it once).
        {
            **methods,
            "__doc__": class_doc,
            "_tool_method_names": frozenset(methods),
            "_tool_output_schemas": output_schemas,
            "_tool_read_only": frozenset(read_only),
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

# How long a failed call waits for its session's holder to report why the session ended.
_OWNER_REPORT_SECONDS = 2.0
# A call to an HTTP session (SSE or streamable HTTP; stdio is never pinged: a dead process shows
# as "Connection closed") idle longer than this (no call in flight and none ended since) waits
# for a ping first: a transport may have lost an idle session and told nobody. Only a ping that
# fails as a broken transport (``_breaks_session``) ends the session, and the call, not sent yet,
# goes to a new one. A ping with no answer within ``_PING_SECONDS`` keeps it (a busy server is
# alive): the calls go out on it, under their own timeout. A server's error answer to a ping (it
# may not know ``ping``) keeps it too. A ping whose HTTP 401 the client's auth flow took over
# (``SessionWatch.refused``: a refresh, perhaps a person's sign-in) has no deadline, as an opening
# has none: its callers or a close end it.
_IDLE_PING_SECONDS = 60.0
_PING_SECONDS = 10.0
# A legacy SSE session idle this long is pinged in the background, so that its stream does not
# go quiet for the SDK's ``sse_read_timeout`` (5 minutes), which ends it. The same rules apply.
_KEEPALIVE_SECONDS = 120.0
# How long a close waits at least for a session to close before it cancels the teardown
# (``_close_seconds``).
_CLOSE_SECONDS = 5.0


def _close_seconds() -> float:
    """How long ``close_tool`` waits for a teardown: longer than the SDK's worst stdio teardown.

    The SDK flushes the writer, waits for the server to exit, sends SIGTERM to its process group,
    waits, sends SIGKILL and reaps it, each step bounded by a constant of ``mcp.client.stdio``.
    A cancel before the end would stop that escalation and leave the server running.
    """
    worst = (
        sdk_stdio._WRITER_FLUSH_TIMEOUT
        + sdk_stdio.PROCESS_TERMINATION_TIMEOUT
        + sdk_stdio.FORCE_KILL_TIMEOUT
        + sdk_stdio._KILL_REAP_TIMEOUT
    )
    return max(_CLOSE_SECONDS, worst + 1.0)


# --- what a failed call reports: at most three wordings ------------------------------------------
#
# Not sent (``MCPCallNotSent``): the session could not open, or the call was closed before it
# was sent. Outcome unknown (``MCPCallOutcomeUnknown``): the call was sent and failed; it is never
# repeated, a 401 under an open session included. A 401 refused on an opening after the token's
# refresh: the server's refusal as it is.


class MCPCallNotSent(ConnectionError, RuntimeError):
    """A tool call was not sent: its session could not open, or it was closed first."""

    def __init__(self, server: str, tool: str, cause: str | BaseException) -> None:
        details = cause if isinstance(cause, str) else _describe_exceptions([cause])
        super().__init__(f"MCP server {server!r}: the call to {tool!r} was not sent ({details}).")
        if isinstance(cause, BaseException):
            self.__cause__ = cause


class MCPCallOutcomeUnknown(ConnectionError, RuntimeError):
    """A tool call was sent and failed without an answer: it may have run, and is not repeated."""

    def __init__(
        self, server: str, tool: str, cause: str | BaseException, *, broke: bool = False
    ) -> None:
        details = cause if isinstance(cause, str) else _describe_exceptions([cause])
        if isinstance(cause, MCPError) and cause.error.code == REQUEST_TIMEOUT:
            details += "; it may still be running, and the session goes on"
        # ``broke``: the call's session ended under it (and takes no further call).
        reachable = (
            " The server is probably still reachable: the next call opens a new session."
            if broke
            else ""
        )
        super().__init__(
            f"MCP server {server!r}: the call to {tool!r} failed ({details}); its outcome is "
            f"unknown, so it was not repeated.{reachable} Check whether it took effect before "
            "calling it again."
        )
        if isinstance(cause, BaseException):
            self.__cause__ = cause


def _session_failure(session: Any) -> asyncio.Future[Any] | None:
    """The future a session's client sets to the error that ended it (``SessionWatch``), if any."""
    failed = getattr(session, "nooa_failed", None)
    return failed if isinstance(failed, asyncio.Future) else None


def _failed_with(session: Any) -> BaseException | None:
    """The error the session's client reported it ended with (``SessionWatch``), if it did yet."""
    failed = _session_failure(session)
    if failed is None or not failed.done() or failed.cancelled():
        return None
    result = failed.result()
    return result if isinstance(result, BaseException) else None


def _type_and_status(exc: BaseException) -> str:
    """``exc``'s type, with the status of an HTTP error: nothing of its text."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return type(exc).__name__ + (f" (HTTP {status})" if isinstance(status, int) else "")


def _is_401(leaf: BaseException) -> bool:
    return isinstance(leaf, httpx2.HTTPStatusError) and leaf.response.status_code == 401


def _unauthorized(exc: BaseException | None) -> bool:
    """Whether the server refused with HTTP 401 (somewhere in ``exc``'s groups)."""
    return exc is not None and any(_is_401(leaf) for leaf in _flatten_exceptions(exc))


# Errors after which a session takes no further call: its transport broke. A server's own JSON-RPC
# error answer (``MCPError``) and a call's timeout keep the session, but for the SDK's own
# "Connection closed" (``_closed``).
_BREAKING = (
    anyio.ClosedResourceError,
    anyio.BrokenResourceError,
    anyio.EndOfStream,
    ConnectionError,
    httpx2.TransportError,
    httpx2.HTTPStatusError,
)


# The error the SDK raises itself when its writer ended ("Connection closed": every later call
# fails at once with it; the session's task says why). A server's own -32000 ("server error") with
# other words keeps the session.
def _closed(exc: BaseException | None) -> bool:
    return exc is not None and any(
        isinstance(leaf, MCPError)
        and (leaf.error.code, leaf.error.message) == (CONNECTION_CLOSED, "Connection closed")
        for leaf in _flatten_exceptions(exc)
    )


def _breaks_session(exc: BaseException) -> bool:
    return _closed(exc) or any(isinstance(leaf, _BREAKING) for leaf in _flatten_exceptions(exc))


# --- what the owner needs of a client ------------------------------------------------------------


class Session(Protocol):
    """The part of the MCP SDK's ``ClientSession`` a session owner uses."""

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> Any: ...

    async def send_ping(self) -> Any: ...


class Client(Protocol):
    """What a session owner needs of an MCP client (``MCPBaseClient`` and its subclasses).

    ``connect_to_server()`` opens one session, entered and left by one task; calls share it.
    """

    def connect_to_server(self) -> AbstractAsyncContextManager[Session]: ...


# Refresh the access token after an opening was refused with HTTP 401: a client that carries the
# new token (the same client when the token lives in it), or None when the refresh failed.
Refresh = Callable[[], Awaitable["Client | None"]]


# --- the messages: what callers submit, and what the owner's own tasks report --------------------


def _answer() -> concurrent.futures.Future[object]:
    return concurrent.futures.Future()


@dataclass(eq=False)
class _Call:
    """Call the tool ``name`` with ``args``; the answer is the SDK's result.

    The attempt runs in a copy of ``context``, the caller's. ``read_only``: the server marked
    the tool read-only (``readOnlyHint``), so a session the server lost under it may resend it.
    """

    name: str
    args: dict[str, Any] = field(default_factory=dict)
    context: contextvars.Context = field(default_factory=contextvars.Context)
    read_only: bool = False
    future: concurrent.futures.Future[object] = field(default_factory=_answer, init=False)


@dataclass(eq=False)
class _Close:
    """Close the tool for good (``close_tool``, ``release_tool``): calls in flight fail (outcome
    unknown), waiting ones "not sent", every later call is answered at once ("not sent"), and the
    answer comes once nothing of the owner runs any more."""

    future: concurrent.futures.Future[object] = field(default_factory=_answer, init=False)


@dataclass(eq=False)
class _ReplaceClient:
    """New sessions open on ``client`` (a token refresh); the old sessions finish their calls."""

    client: Client
    future: concurrent.futures.Future[object] = field(default_factory=_answer, init=False)


# What callers submit (``_SessionOwner.submit``).
Message = _Call | _Close | _ReplaceClient


@dataclass(frozen=True, eq=False)
class _CallCancelled:
    """The caller of ``call`` cancelled its future."""

    call: _Call


@dataclass(frozen=True, eq=False)
class _Opened:
    """``conn``'s session opened."""

    conn: _Conn
    session: Session


@dataclass(frozen=True, eq=False)
class _SessionLeft:
    """``conn``'s task left the session's contexts; ``error`` is why it ended, if it failed."""

    conn: _Conn
    error: BaseException | None


@dataclass(frozen=True, eq=False)
class _CallFinished:
    """The attempt of ``record``'s call ended; ``outcome`` None: it was cancelled."""

    record: _CallRecord
    outcome: _Outcome | None


@dataclass(frozen=True, eq=False)
class _Pinged:
    """The ping of ``conn``'s idle session ended (``ping``: its task, ``_ping``), or, ``late``,
    reached its deadline (``_PING_SECONDS``) unanswered."""

    conn: _Conn
    ping: asyncio.Task[BaseException | None]
    late: bool = False


@dataclass(frozen=True, eq=False)
class _Refreshed:
    """The token refresh after ``refusal`` ended: the client to open on, or None if it failed."""

    client: Client | None
    refusal: BaseException


@dataclass(frozen=True, eq=False)
class _KeepAlive:
    """``conn``'s legacy SSE session may be idle long enough for a background ping."""

    conn: _Conn


_Event = _CallCancelled | _Opened | _SessionLeft | _CallFinished | _Pinged | _KeepAlive | _Refreshed


# --- what an attempt says, and the owner's records -----------------------------------------------


class _Kind(enum.Enum):
    """What one attempt of a call got (``_Outcome``)."""

    ANSWERED = "answered"  # ``value`` is the server's answer
    FAILED = "failed"  # sent and failed; its session takes further calls
    BROKEN = "broken"  # sent and failed; its session takes no further call
    EXPIRED = "expired"  # sent; the server no longer knows the session (``SessionExpired``)


@dataclass(frozen=True)
class _Outcome:
    """What one attempt of a call says (``_attempt``): its ``kind``, and the
    server's answer (``ANSWERED``) or the error (any other kind) as ``value``."""

    kind: _Kind
    value: object

    @property
    def breaks(self) -> bool:
        """Whether its session takes no further call."""
        return self.kind in (_Kind.BROKEN, _Kind.EXPIRED)


@dataclass(eq=False)
class _Conn:
    """One session, entered and left by its own task (``_SessionOwner._hold``)."""

    client: Client
    task: asyncio.Task[BaseException | None] = field(init=False)
    stop: asyncio.Event = field(default_factory=asyncio.Event)
    session: Session | None = None  # once it opened
    calls: set[_CallRecord] = field(default_factory=set)  # in flight on it
    used: float = 0.0  # the owner loop's time it opened or its last call ended: idle since then
    ping: asyncio.Task[BaseException | None] | None = None  # pinged before calls go out
    refusals: int = 0  # the 401s its auth flow took over before the ping (``_refusals``)
    keepalive: asyncio.TimerHandle | None = None  # the next background ping (legacy SSE)


@dataclass(eq=False)
class _CallRecord:
    """The owner's record of one call: its running attempt, and what it used up."""

    call: _Call
    task: asyncio.Task[_Outcome] | None = None
    conn: _Conn | None = None
    # It waited once for a new opening: its opening was refused with 401 and the token refreshed,
    # or its client was replaced while it opened. A second such opening is not waited for.
    reopened: bool = False
    resent: bool = False  # resent once after the server lost its session (rule 3)


class _State(enum.Enum):
    IDLE = "idle"  # no session: the next call opens one
    OPENING = "opening"  # ``_conn`` opens; calls wait
    REFRESHING = "refreshing"  # an opening was refused with 401: the token refreshes; calls wait
    OPEN = "open"  # calls go to ``_conn``
    RETIRING = "retiring"  # a close waits for the sessions, calls and refresh to end
    RETIRED = "retired"


def _settle(
    future: concurrent.futures.Future[object],
    *,
    result: object = None,
    error: BaseException | None = None,
) -> None:
    """Answer ``future`` unless it is answered or cancelled already (by its caller, any thread)."""
    with contextlib.suppress(concurrent.futures.InvalidStateError):
        future.set_exception(error) if error is not None else future.set_result(result)


class _Inbox[T]:
    """A queue any thread may put into, served on its own daemon thread and event loop.

    The thread starts with the first item put with ``start`` and ends once the queue is empty
    and ``busy()`` says nothing is left to do; the next such item starts a new one. The loop
    runs in an empty context: it must not keep a caller's context variables alive.
    """

    def __init__(self, name: str, take: Callable[[T], None], busy: Callable[[], bool]) -> None:
        self._name, self._take, self._busy = name, take, busy
        # Reentrant: a finalizer (``_SessionOwner._dropped``) may run in a garbage collection
        # inside a locked section and put an item.
        self._lock = threading.RLock()
        self._items: collections.deque[T] = collections.deque()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake = asyncio.Event()
        self.thread: threading.Thread | None = None  # while it runs

    def put(self, item: T, *, start: bool = False) -> bool:
        """Queue ``item``; False (dropped) when the thread does not run and ``start`` is false."""
        with self._lock:
            if self._loop is None:
                if not start:
                    return False
                self._loop, self._wake = asyncio.new_event_loop(), asyncio.Event()
                self.thread = threading.Thread(
                    target=self._run, args=(self._loop,), name=self._name, daemon=True
                )
                self.thread.start()
            self._items.append(item)
            self._loop.call_soon_threadsafe(self._wake.set)
            return True

    def _run(self, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        try:
            contextvars.Context().run(loop.run_until_complete, self._serve())
            # Whatever is left (the SDK's teardown tasks) gets to finish or is cancelled.
            leftover = asyncio.all_tasks(loop)
            for task in leftover:
                task.cancel()
            loop.run_until_complete(asyncio.gather(*leftover, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    async def _serve(self) -> None:
        while True:
            with self._lock:
                if not self._items and not self._busy():
                    self._loop = self.thread = None  # the next item starts anew
                    return
                item = self._items.popleft() if self._items else None
                self._wake.clear()
            if item is None:
                await self._wake.wait()
            else:
                self._take(item)


class _SessionOwner:
    """The one owner of an ``MCPTool``'s sessions with its server, and of its client and auth.

    Every input is a message in one inbox (``submit``), from any thread or event loop, answered
    through a ``concurrent.futures.Future``. The owner runs on its own daemon thread with its
    own event loop (``mcp-<server>``), started by the first call and ended once nothing is left
    to do: nothing outside that thread touches a session.

    The owner's own tasks (a session's, a call attempt's, a token refresh) report through the
    same inbox. ``_handle`` takes one message at a time and is the only place the state changes;
    ``_advance`` then moves the state machine on.

    Fire and forget: a call is sent once its session is open. An opening that fails sends
    nothing (``_not_opened``; a 401 refreshes the token once, for all waiting calls). A sent call
    is never sent again (``_finished``), but for one case: the server lost a stateful session
    under a call to a tool it marked read-only, which goes once to a new session.
    """

    def __init__(
        self, server: str, client: Client, refresh: Refresh | None = None, *, retired: bool = False
    ) -> None:
        self.server = server
        # The tool and its shallow copies (``adopt``), weakly: by default a token refresh goes
        # through any of them still alive (``_refresher``).
        # By identity: a subclass may define ``__eq__`` without ``__hash__``, and equal shallow
        # copies are still users of their own.
        self._tools: weakref.WeakValueDictionary[int, MCPTool] = weakref.WeakValueDictionary()
        self._refresh = refresh if refresh is not None else _refresher(self._tools)
        self._inbox: _Inbox[Message | _Event] = _Inbox(f"mcp-{server}", self._take, self._busy)
        self._lock = threading.RLock()  # for ``_shut`` and ``_users``, which any thread uses
        self._shut = retired  # a close was submitted: later calls are answered at once
        self._users = 0  # the tool and its shallow copies: the last one dropped closes it
        # The state: only ``_handle`` changes it, on the owner's thread.
        self._state = _State.RETIRED if retired else _State.IDLE
        self._client = client
        self._conn: _Conn | None = None  # the session new calls go to (opening or open)
        self._conns: set[_Conn] = set()  # every session not left yet, draining ones too
        self._pending: collections.deque[_CallRecord] = collections.deque()  # wait for a session
        self._records: dict[_Call, _CallRecord] = {}  # every call not answered yet
        self._refreshing: asyncio.Task[Client | None] | None = None
        # Every ping not ended yet, also one given up (late, or its callers left) that still
        # cleans up: a close waits for them.
        self._pings: set[asyncio.Task[BaseException | None]] = set()
        self._closes: list[concurrent.futures.Future[object]] = []  # answered once closed

    # --- any thread --------------------------------------------------------------------------

    @property
    def client(self) -> Client:
        return self._client

    @property
    def retired(self) -> bool:
        return self._shut

    @property
    def state(self) -> str:
        """The state's name (``_State``), for reading: ``retired`` once the owner took a close."""
        return self._state.value

    @property
    def thread(self) -> threading.Thread | None:
        """The owner's thread while it runs."""
        return self._inbox.thread

    def adopt(self, tool: MCPTool) -> None:
        """Count ``tool`` as a user; once every user is dropped, the session is closed."""
        with self._lock:
            self._users += 1
            self._tools[id(tool)] = tool
        weakref.finalize(tool, self._dropped)

    def _dropped(self) -> None:
        with self._lock:
            self._users -= 1
            last = self._users <= 0
        if last:
            self.submit(_Close())

    def submit(self, message: Message) -> concurrent.futures.Future[object]:
        """Queue ``message``; any thread, any loop. Returns its answer's future.

        After a close a call fails at once, not sent. A close while the owner is not running
        is answered at once: nothing runs.
        """
        with self._lock:
            if self._shut and isinstance(message, _Call):
                error = MCPCallNotSent(self.server, message.name, "the server was disconnected")
                _settle(message.future, error=error)
                return message.future
            closing = isinstance(message, _Close)
            self._shut |= closing
            if not self._inbox.put(message, start=not closing):
                _settle(message.future)
                return message.future
        if isinstance(message, _Call):
            message.future.add_done_callback(
                lambda answer: answer.cancelled() and self._inbox.put(_CallCancelled(message))
            )
        return message.future

    # --- the owner's thread: the one place the state changes ----------------------------------

    def _busy(self) -> bool:
        return bool(self._conns or self._records or self._refreshing or self._pings or self._closes)

    def _take(self, item: Message | _Event) -> None:
        try:
            self._handle(item)
        except Exception as exc:  # a bug: answer, keep serving
            logger.exception("MCP session owner failed on %s", type(item).__name__)
            bug: ConnectionError = ConnectionError(f"MCP session owner bug: {exc!r}")
            if isinstance(item, _CallFinished):  # the call was sent: it may have run
                self._records.pop(item.record.call, None)
                item, bug = (
                    item.record.call,
                    MCPCallOutcomeUnknown(self.server, item.record.call.name, bug),
                )
            if isinstance(item, _Call | _Close | _ReplaceClient):
                _settle(item.future, error=bug)

    def _handle(self, item: Message | _Event) -> None:
        """Take one input: the only place the owner's state changes (with what it calls)."""
        match item:
            case _Call():
                if not item.future.done():  # else cancelled before it was taken
                    self._records[item] = record = _CallRecord(item)
                    self._pending.append(record)
            case _CallCancelled(call=call):
                self._cancel(call)
            case _ReplaceClient(client=client):
                self._replace(client)
                _settle(item.future)
            case _Close():
                self._close(item.future)
            case _Opened(conn=conn, session=session):
                if conn is self._conn:  # else replaced or stopped while it opened
                    conn.session, conn.used = session, asyncio.get_running_loop().time()
                    self._state = _State.OPEN
                    if _transport(conn.client) == "sse":
                        self._keep_alive(conn)
            case _SessionLeft(conn=conn, error=error):
                self._left(conn, error)
            case _CallFinished(record=record, outcome=outcome):
                self._finished(record, outcome)
            case _Pinged(conn=conn, ping=ping, late=late):
                self._pinged(conn, ping, late=late)
            case _KeepAlive(conn=conn):
                self._keep_alive(conn, due=True)
            case _Refreshed(client=client, refusal=refusal):
                self._refreshed(client, refusal)
            case _:
                assert_never(item)
        self._advance()

    def _advance(self) -> None:
        """Move on from the state the last input left: open, send, or end a close."""
        match self._state:
            case _State.IDLE if self._pending:
                self._conn = conn = _Conn(self._client)
                self._conns.add(conn)
                conn.task = self._spawn(
                    _hold(conn, lambda session: self._inbox.put(_Opened(conn, session))),
                    lambda done: _SessionLeft(conn, _left(done)),
                )
                self._state = _State.OPENING
            case _State.OPEN if self._pending:
                self._send_pending()
            case _State.RETIRING | _State.RETIRED if not (
                self._conns
                or self._refreshing
                or self._pings
                or any(r.task for r in self._records.values())
            ):
                for future in self._closes:
                    _settle(future)
                self._closes.clear()
                self._state = _State.RETIRED

    def _send_pending(self) -> None:
        conn = self._conn
        assert conn is not None and conn.session is not None
        failure = _failed_with(conn.session)
        if failure is not None:
            # Its client reported it ended before the calls went out: nothing was sent on it.
            self._drain(conn)
            for record in list(self._pending):
                self._fail(record, MCPCallNotSent(self.server, record.call.name, failure))
            return
        if conn.ping is not None:
            return  # the calls wait for the ping's answer (``_pinged``)
        idle = asyncio.get_running_loop().time() - conn.used > _IDLE_PING_SECONDS
        if not conn.calls and idle and _transport(conn.client) != "stdio":
            # Idle: a transport may have lost the session and told nobody. Nothing is sent on it
            # before its ping ended.
            self._ping(conn)
            return
        while self._pending:
            record = self._pending.popleft()
            record.conn = conn
            conn.calls.add(record)
            self._start_attempt(record, _attempt(conn, conn.session, record.call))

    def _cancel(self, call: _Call) -> None:
        """Its caller gave up: forget a waiting call, cancel a running one (the SDK tells the
        server). An opening nobody waits for any more stops: it may wait for a person to sign in,
        and must end with the turn that asked for it."""
        record = self._records.pop(call, None)
        if record is None:
            return
        if record.task is not None:
            self._records[call] = record  # answered when its attempt ends
            record.task.cancel()
            return
        self._pending.remove(record)
        if not self._pending and self._state is _State.OPENING:
            self._drain(self._conn)
        elif not self._pending and self._conn is not None and self._conn.ping is not None:
            # Nobody waits for the ping any more: it stops (it may wait for a person to sign
            # in), and the session stays; the next call pings it again.
            _cancel_once(self._conn.ping)
            self._conn.ping = None

    def _replace(self, client: Client) -> None:
        """New sessions open on ``client``: an opening stops (nothing was sent on it, and its
        calls wait for the next one); an open session finishes its calls."""
        if client is not self._client:
            self._client = client
            if self._conn is not None:
                if self._state is _State.OPENING:
                    for record in list(self._pending):
                        if record.reopened:
                            reason = "its client was replaced twice while the session opened"
                            self._fail(
                                record, MCPCallNotSent(self.server, record.call.name, reason)
                            )
                        record.reopened = True
                self._drain(self._conn)

    def _close(self, future: concurrent.futures.Future[object]) -> None:
        """For good: calls in flight fail at once (outcome unknown), waiting ones as not sent; a
        token refresh stops; the sessions close (a bounded wait)."""
        self._closes.append(future)
        waiting = "the session was closed while it " + (
            "waited for a token refresh"
            if self._refreshing
            else "was pinged"
            if self._conn is not None and self._conn.ping is not None
            else "opened"
        )
        if self._refreshing is not None:
            self._refreshing.cancel()
        for record in list(self._records.values()):
            if record.task is None:
                self._fail(record, MCPCallNotSent(self.server, record.call.name, waiting))
            else:
                name = record.call.name
                if not _started(record.task):  # not begun: nothing was sent
                    gone = "the session was closed before the call"
                    _settle(record.call.future, error=MCPCallNotSent(self.server, name, gone))
                else:
                    gone = "the session was closed during the call"
                    _settle(
                        record.call.future, error=MCPCallOutcomeUnknown(self.server, name, gone)
                    )
                record.task.cancel()
        for conn in self._conns:
            self._stop(conn)
            # A server that hangs can hold the teardown: a bounded wait, then it is cancelled.
            asyncio.get_running_loop().call_later(_close_seconds(), conn.task.cancel)
        for ping in self._pings:
            _cancel_once(ping)
            # The same bound for a ping's cleanup (one given up on before is cancelled already).
            asyncio.get_running_loop().call_later(_close_seconds(), ping.cancel)
        self._conn = None
        self._state = _State.RETIRING

    def _left(self, conn: _Conn, error: BaseException | None) -> None:
        self._conns.discard(conn)
        if conn.ping is not None:
            _cancel_once(conn.ping)  # its waiting calls go to the next session
        if conn is not self._conn:
            return  # stopped or drained before: its calls had their answers or get them
        opening = self._state is _State.OPENING
        self._conn, self._state = None, _State.IDLE
        if opening:  # failed while it opened: nothing was sent
            failure = error or ConnectionError("the session closed while it opened")
            for record in list(self._pending):
                self._not_opened(record, failure)

    def _finished(self, record: _CallRecord, outcome: _Outcome | None) -> None:
        """The one place a sent call is answered: never sent again, but for rule 3."""
        conn, record.task, record.conn = record.conn, None, None
        if conn is not None:
            conn.calls.discard(record)
            conn.used = asyncio.get_running_loop().time()
            if conn is not self._conn or (outcome is not None and outcome.breaks):
                self._drain(conn)  # it takes no new call, and closes after its last one
        name = record.call.name
        if record.call.future.done():  # answered already: by a close, or its caller gave up
            self._records.pop(record.call, None)
            return
        match outcome:
            case None:  # cancelled by its caller
                self._fail(record, MCPCallOutcomeUnknown(self.server, name, "it was cancelled"))
            case _Outcome(kind=_Kind.ANSWERED, value=result):
                self._records.pop(record.call, None)
                _settle(record.call.future, result=result)
            case _Outcome(kind=_Kind.EXPIRED) if record.call.read_only and not record.resent:
                # The server lost the session under a read-only call: once more, on a new one.
                record.resent = True
                self._pending.appendleft(record)
            case _Outcome(value=error) as failed:
                unknown = MCPCallOutcomeUnknown(
                    self.server, name, _error(error), broke=failed.breaks
                )
                self._fail(record, unknown)

    def _pinged(
        self, conn: _Conn, ping: asyncio.Task[BaseException | None], *, late: bool = False
    ) -> None:
        """The ping of ``conn``'s idle session ended: the waiting calls go to it, or, when it
        failed, to a new session (nothing was sent on this one). ``late``: it reached its
        deadline, which fails it but while its auth flow handles a 401 (a sign-in)."""
        if not late:
            self._pings.discard(ping)
        if ping is not conn.ping:
            return  # given up on before: it only cleaned up
        if late:
            if ping.done():
                return  # it ended in time: its own report follows
            if _refusals(conn.session) > conn.refusals:
                return  # its auth flow took over a 401: no deadline, as for an opening
            conn.ping = None
            _cancel_once(ping)  # its cleanup is not waited for here (a close waits for it)
            # A busy server is alive: the calls go out on the session, under their own timeout.
            logger.warning(
                "MCP server %r: no answer to a ping in %ss; the session is kept",
                self.server,
                _PING_SECONDS,
            )
        else:
            conn.ping = None
            if ping.cancelled():  # stopped: closed, drained or left
                return
            error = ping.result()
            if error is not None and (_breaks_session(error) or _failed_with(conn.session)):
                # The drain takes it off the call path now, before its teardown ends: the
                # waiting calls go to a new session (``_advance``).
                logger.warning(
                    "MCP server %r: its idle session is gone (%s); a new session replaces it",
                    self.server,
                    _type_and_status(error),
                )
                self._drain(conn)
                return
            if error is not None:  # the SDK's own timeout: the server is alive
                logger.warning(
                    "MCP server %r: a ping got no answer (%s); the session is kept",
                    self.server,
                    _type_and_status(error),
                )
        conn.used = asyncio.get_running_loop().time()
        if conn.keepalive is not None:
            self._keep_alive(conn)

    def _ping(self, conn: _Conn) -> None:
        """Ping ``conn``'s session; the calls that arrive meanwhile wait for it (``_pinged``)."""
        loop = asyncio.get_running_loop()
        conn.ping = ping = self._spawn(_ping(conn.session), lambda done: _Pinged(conn, done))
        conn.refusals = _refusals(conn.session)
        self._pings.add(ping)
        # The owner's deadline, not the ping's: a ping given up on is cancelled, and its cleanup
        # (which a close waits for) does not hold the calls back.
        deadline = loop.call_later(
            _PING_SECONDS, lambda: self._inbox.put(_Pinged(conn, ping, late=True))
        )
        ping.add_done_callback(lambda _: deadline.cancel())

    def _keep_alive(self, conn: _Conn, *, due: bool = False) -> None:
        """Legacy SSE: ping ``conn``'s session once it was idle ``_KEEPALIVE_SECONDS`` (``due``:
        its timer fired), and set the timer again; a stopped session has none."""
        if conn.keepalive is not None:
            conn.keepalive.cancel()
        conn.keepalive = None
        if conn is not self._conn or conn.session is None or conn.stop.is_set():
            return
        loop = asyncio.get_running_loop()
        wait = conn.used + _KEEPALIVE_SECONDS - loop.time()
        if due and wait <= 0:
            if conn.ping is None and not conn.calls:
                self._ping(conn)  # its answer (``_pinged``) sets the timer again
            wait = _KEEPALIVE_SECONDS
        conn.keepalive = loop.call_later(max(wait, 0.0), lambda: self._inbox.put(_KeepAlive(conn)))

    def _not_opened(self, record: _CallRecord, error: BaseException) -> None:
        """``record``'s session could not open: the call was not sent.

        Refused with HTTP 401, it waits for one token refresh (one for all waiting calls).
        """
        if not _unauthorized(error):
            self._fail(record, MCPCallNotSent(self.server, record.call.name, error))
            return
        if record.reopened:
            self._fail(record, error)  # refused again after a refresh: the server's refusal
            return
        record.reopened = True
        if record not in self._pending:
            self._pending.appendleft(record)
        self._state = _State.REFRESHING
        if self._refreshing is None:
            self._refreshing = self._spawn(
                _refreshed(self._refresh), lambda done: _Refreshed(_result(done), error)
            )

    def _refreshed(self, client: Client | None, refusal: BaseException) -> None:
        self._refreshing = None
        if client is not None:
            self._replace(client)
        if self._state is _State.REFRESHING:
            self._state = _State.IDLE
            for record in list(self._pending) if client is None else []:
                self._fail(record, refusal)

    # --- sessions and attempts, as tasks that report through the inbox ------------------------

    def _spawn[T](
        self,
        work: Coroutine[Any, Any, T],
        report: Callable[[asyncio.Task[T]], _Event],
        context: contextvars.Context | None = None,
    ) -> asyncio.Task[T]:
        """Run ``work`` as a task (in an empty context by default); its end is a message."""
        task = asyncio.get_running_loop().create_task(
            work, context=context or contextvars.Context()
        )
        task.add_done_callback(lambda done: self._inbox.put(report(done)))
        return task

    def _start_attempt(self, record: _CallRecord, work: Coroutine[Any, Any, _Outcome]) -> None:
        record.task = self._spawn(
            work, lambda done: _CallFinished(record, _result(done)), record.call.context.copy()
        )

    def _stop(self, conn: _Conn) -> None:
        conn.stop.set()
        if conn.keepalive is not None:
            conn.keepalive.cancel()
            conn.keepalive = None
        if conn.ping is not None:
            _cancel_once(conn.ping)
        if conn.session is None:
            conn.task.cancel()  # still opening, perhaps waiting for a person to sign in

    def _drain(self, conn: _Conn) -> None:
        """Take no new call on ``conn``; it closes after the calls in flight on it."""
        if conn is self._conn:
            self._conn = None
            self._state = _State.IDLE
        if not conn.calls:
            self._stop(conn)

    def _fail(self, record: _CallRecord, error: BaseException) -> None:
        if record in self._pending:
            self._pending.remove(record)
        self._records.pop(record.call, None)
        _settle(record.call.future, error=error)


def _error(value: object) -> BaseException:
    """An outcome's error (every kind but ``ANSWERED`` carries one)."""
    assert isinstance(value, BaseException)
    return value


def _result[T](task: asyncio.Task[T]) -> T | None:
    """A finished task's result; None when it was cancelled."""
    return None if task.cancelled() else task.result()


def _left(task: asyncio.Task[BaseException | None]) -> BaseException | None:
    """Why a session's task (``_SessionOwner._hold``) ended, once it has: None if it was stopped."""
    return task.result() if task.done() and not task.cancelled() else None


def _started(task: asyncio.Task[_Outcome]) -> bool:
    """Whether an attempt's task began: from then on its call may have run."""
    return inspect.getcoroutinestate(task.get_coro()) != inspect.CORO_CREATED


async def _stopped_or_failed(stop: asyncio.Event, session: Any) -> BaseException | None:
    """Wait until stopped, or until the session's client reports that it ended."""
    failed = _session_failure(session)
    if failed is None:
        await stop.wait()
        return None
    stopping = asyncio.ensure_future(stop.wait())
    try:
        await asyncio.wait({stopping, failed}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        stopping.cancel()
    return _failed_with(session)


def _cancel_once(task: asyncio.Task[Any]) -> None:
    """Cancel ``task`` unless it was cancelled already: a second cancellation would cut its
    cleanup short (``_close``'s bound does that on purpose)."""
    if not task.cancelling():
        task.cancel()


def _refusals(session: Any) -> int:
    """How many 401s ``session``'s auth flow took over so far (``SessionWatch.refusals``)."""
    refusals = getattr(session, "nooa_refusals", None)
    count = refusals() if callable(refusals) else 0
    return count if isinstance(count, int) else 0


def _transport(client: Client) -> str | None:
    """``client``'s transport (``MCPBaseClient.transport``), if it says."""
    transport = getattr(client, "transport", None)
    return transport if isinstance(transport, str) else None


async def _ping(session: Session) -> BaseException | None:
    """Ping ``session``: None when the server answered, an error answer too; else why not.

    No deadline of its own: the owner gives up on it after ``_PING_SECONDS`` (``_pinged``).
    """
    try:
        await session.send_ping()
    except MCPError as exc:
        return exc if _closed(exc) or exc.error.code == REQUEST_TIMEOUT else None
    except Exception as exc:  # the transport failed
        return exc
    return None


# --- the owner's tasks: a session's and a call attempt's; they report, they change no state ---


async def _hold(conn: _Conn, opened: Callable[[Session], None]) -> BaseException | None:
    """Enter one session, report it ``opened``, leave it when stopped or failed; return why it
    ended (None when it was stopped). The SDK needs one task to enter and leave it."""
    stopped = False
    try:
        async with conn.client.connect_to_server() as session:
            opened(session)
            failure = await _stopped_or_failed(conn.stop, session)
            if failure is not None:
                raise failure  # the client saw it end where the SDK tells nobody
            stopped = True
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        if stopped:
            return None  # we closed it; what the teardown raises is not why it ended
        # Types and statuses only: an HTTP error's text holds the server's URL, whose query may
        # carry a secret.
        logger.debug(
            "MCP session ended by its transport: %s",
            ", ".join(_type_and_status(leaf) for leaf in _flatten_exceptions(exc)),
        )
        return exc
    except BaseException as exc:
        # A KeyboardInterrupt or SystemExit inside the SDK's task groups arrives as a
        # BaseExceptionGroup. It must not end the owner's loop; the callers get an error.
        return ConnectionError(f"the MCP session ended: {type(exc).__name__}")
    return None


async def _attempt(conn: _Conn, session: Session, call: _Call) -> _Outcome:
    """The one attempt of ``call`` on ``conn``'s open ``session``: send, await, say what it got.

    A failed call breaks its session when the session ended, its client reported it ended, or
    its error says the transport broke (``_breaks_session``); the session's task then says why it
    ended. A server's own error answer and a timeout keep the session.
    """
    request = asyncio.ensure_future(session.call_tool(call.name, call.args))
    try:  # the race: a transport's error reaches the session's task, not the call
        await asyncio.wait({request, conn.task}, return_when=asyncio.FIRST_COMPLETED)
    finally:
        request.cancel()  # cancelled or cut off; the session stays open for the next calls
        # Also when a close cancelled this attempt: its cleanup (the SDK tells the server) ends
        # before the attempt does, so the close waits for it (bounded: ``_close`` cancels the
        # session's teardown after ``_close_seconds``, which ends the request too). A second
        # cancellation (a close after the caller's) does not cut that wait short.
        await _settled(request)
    if not request.cancelled() and request.exception() is None:
        return _Outcome(_Kind.ANSWERED, request.result())
    error = None if request.cancelled() else request.exception()
    ended = conn.task.done() or _failed_with(session) is not None or _closed(error)
    if error is not None and not ended:
        # The session's other calls in flight may still finish, even on one it breaks.
        return _Outcome(_Kind.BROKEN if _breaks_session(error) else _Kind.FAILED, error)
    conn.stop.set()  # the session's task learns why it ended (a transport error, a 401)
    await asyncio.wait({conn.task}, timeout=_OWNER_REPORT_SECONDS)
    reason = _failed_with(session) or _left(conn.task)
    cause = reason or error or ConnectionError("the session ended during the call")
    return _Outcome(_Kind.EXPIRED if isinstance(reason, SessionExpired) else _Kind.BROKEN, cause)


async def _settled(task: asyncio.Future[Any]) -> None:
    """Wait until ``task`` (cancelled already) is done, however often this wait is cancelled;
    then re-raise that cancellation. Its cleanup is not cut short."""
    cancelled = False
    while not task.done():
        try:
            await asyncio.wait({task})
        except asyncio.CancelledError:
            cancelled = True
    if cancelled:
        raise asyncio.CancelledError


async def _refreshed(refresh: Refresh | None) -> Client | None:
    """Run ``refresh``; a failed refresh (or none) is None: the calls get the refusal."""
    try:
        return None if refresh is None else await refresh()
    except Exception:
        return None


def _owner_of(tool: Any) -> _SessionOwner | None:
    owner = getattr(tool, "_session_owner", None)
    return owner if isinstance(owner, _SessionOwner) else None


def tool_retired(tool: Any) -> bool:
    """Whether an ``MCPTool`` was closed (``close_tool``, ``release_tool``): it takes no call."""
    owner = _owner_of(tool)
    return owner is not None and owner.retired


async def close_tool(tool: Any) -> None:
    """Close an ``MCPTool`` for good, and wait until nothing of it runs any more.

    A call in flight fails (its outcome unknown); a call still waiting for the session, and every
    later call (also through a shallow copy), fails at once as not sent, and opens no session that
    nobody would close. Once this returns, its sessions are closed and no call or token refresh of
    it is left, so nothing uses or writes its tokens afterwards: a sign-out deletes the token cache
    after it. A deep copy made before is a tool of its own. This is a function, not a method, so
    that it cannot collide with the name of a tool the server offers.
    """
    owner = _owner_of(tool)
    if owner is not None:
        await asyncio.wrap_future(owner.submit(_Close()))


# The same close: the name the owner of a server's tools uses when it forgets them.
forget_tool = close_tool


def release_tool(tool: Any) -> None:
    """``close_tool`` without waiting; safe from any thread."""
    owner = _owner_of(tool)
    if owner is not None:
        owner.submit(_Close())


class MCPTool:
    """Base class of the per-server MCP tool instances.

    Subclasses or dynamically generated classes add one method per MCP tool.

    The instance keeps one session open from its first tool call, so a server that keeps
    state per session (a browser's page, a shell's working directory, a stdio process) sees
    one session, not a new one for every call, from whichever thread or event loop the calls
    come: the session belongs to the tool's owner (``_SessionOwner``), which runs on a thread of
    its own. ``await nooa.mcp.close_tool(tool)`` closes it; a tool that is dropped closes it too.
    Fire and forget: a call is sent once its session is open, and never sent again. A call whose
    session could not open fails with ``MCPCallNotSent``; one that failed after it was sent fails
    with ``MCPCallOutcomeUnknown`` (it may have run), and the next call opens a new session if
    that one broke. The one exception: a call to a tool the server marked read-only whose
    stateful session the server lost (HTTP 404) goes once to a new session. A call's timeout fails
    that call alone: the session goes on.
    A shallow copy shares the owner and its session; a deep copy gets a fresh one and a deep copy
    of the client: a client that cannot be copied (nooa-atom's signed-in ``AuthorizedHTTPClient``,
    whose sign-in holds a lock) makes ``copy.deepcopy`` raise ``TypeError``.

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
                When present, a session refused with 401 while it opens refreshes the
                access token and opens again; the call had not been sent.
        """
        self._server_name = server_name
        self._refresh_ctx = refresh_ctx or {}
        self._session_owner = _SessionOwner(server_name, client)
        self._session_owner.adopt(self)

    @property
    def _client(self) -> Any:
        """The client sessions open on: its owner's (a token refresh replaces it)."""
        return self._owner().client

    @_client.setter
    def _client(self, client: Client) -> None:
        """Replace the client: new sessions open on it, once the owner took the message."""
        owner = _owner_of(self)
        if owner is None:
            # A subclass that did not run MCPTool.__init__.
            name = getattr(self, "_server_name", type(self).__name__)
            self._session_owner = owner = _SessionOwner(name, client)
            owner.adopt(self)
            return
        owner.submit(_ReplaceClient(client))

    def _owner(self) -> _SessionOwner:
        owner = _owner_of(self)
        if owner is None:
            raise AttributeError(f"{type(self).__name__} has no MCP client")
        return owner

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
        except (MCPToolError, MCPCallNotSent, MCPCallOutcomeUnknown):
            raise  # The server's own error, or the owner's wording: passed on as it is.
        except Exception as exc:
            # Surface the *real* cause: a streaming MCP transport otherwise masks a 401 behind
            # ResponseNotRead / an opaque TaskGroup ExceptionGroup.
            details = _describe_exceptions(_flatten_exceptions(exc))
            if _unauthorized(exc):
                # The owner reports a 401 after sending as outcome unknown: this one refused the
                # opening (after a refresh, or with none), so the call was not sent.
                raise MCPCallNotSent(
                    self._server_name,
                    tool_name,
                    "401 Unauthorized: token expired and auto-refresh did not succeed. "
                    f"Re-authenticate with `/mcp connect {self._server_name}`. [{details}]",
                ) from exc
            raise RuntimeError(
                f"MCP tool {tool_name!r} on {self._server_name!r} failed: {details}"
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
        """One tool call through the tool's session owner, and what its result means."""
        read_only = tool_name in getattr(self, "_tool_read_only", frozenset())
        call = _Call(tool_name, clean_args, contextvars.copy_context(), read_only)
        result = await asyncio.wrap_future(self._owner().submit(call))

        structured = getattr(result, "structured_content", None)
        if getattr(result, "is_error", None) is True:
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
            if structured.get("error"):  # failure in the result, not is_error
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

    def __copy__(self) -> MCPTool:
        # A shallow copy shares the owner: the same client and the same session.
        clone = object.__new__(type(self))
        for key, value in self.__dict__.items():
            setattr(clone, key, value)
        owner = _owner_of(self)
        if owner is not None:
            owner.adopt(clone)
        return clone

    def __deepcopy__(self, memo: dict[int, Any]) -> MCPTool:
        # A deep copy gets the configuration (a copy of the client) and a fresh, unstarted owner,
        # retired if this one is.
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        owner = _owner_of(self)
        for key, value in self.__dict__.items():
            if key != "_session_owner":
                setattr(clone, key, copy.deepcopy(value, memo))
        if owner is not None:
            fresh = _SessionOwner(
                owner.server, copy.deepcopy(owner.client, memo), retired=owner.retired
            )
            clone._session_owner = fresh
            fresh.adopt(clone)
        return clone

    async def _refresh_access_token(self) -> Client | None:
        """Refresh the OAuth access token: a client that carries it, or None if that failed.

        Uses the cached refresh token via ``handle_mcp_oauth`` (use_cache=True),
        so no human interaction is needed when a valid refresh token exists. The tool's owner
        calls it after an opening was refused with HTTP 401 (``_refresher``) and opens on it.
        """
        ctx = self._refresh_ctx
        server_url = ctx.get("server_url")
        if not server_url:
            return None
        try:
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
            return create_mcp_client(
                transport=ctx.get("transport"),
                url=server_url,
                command=ctx.get("command"),
                args=ctx.get("args"),
                env=ctx.get("env"),
                headers=headers,
                **({"tool_call_timeout": timeout} if timeout is not None else {}),
            )
        except Exception:
            return None


def _refresher(tools: weakref.WeakValueDictionary[int, MCPTool]) -> Refresh:
    """An owner's ``refresh``: ``_refresh_access_token`` of any of its ``tools`` still alive that
    has a refresh context (a shallow copy that outlived the original too). Weakly: the owner must
    not keep its tools alive, as a dropped tool closes its session."""

    async def refresh() -> Client | None:
        for tool in list(tools.values()):
            if tool._refresh_ctx:
                return await tool._refresh_access_token()
        return None

    return refresh


def _create_tool_instance(
    server_name: str,
    client: Any,
    tools_result: Any,
    refresh_ctx: dict[str, Any] | None = None,
) -> MCPTool:
    """Build the dynamic per-server tool class from a completed ``list_tools``.

    Shared by the sync and async factories: from here on the work is pure CPU
    on an already-connected client, so it is identical either way.

    ``refresh_ctx`` is stashed on the instance so that a 401 can refresh the OAuth token:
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
                read_only=getattr(getattr(tool, "annotations", None), "read_only_hint", None)
                is True,
            )
        )

    dynamic_class = _make_dynamic_class(server_name, tool_specs, MCPTool)
    instance = object.__new__(dynamic_class)
    instance.__init__(client, server_name, refresh_ctx=refresh_ctx)
    return instance


def _tool_input_schema(tool: Any) -> dict[str, Any]:
    """The tool's input schema (``Tool.input_schema``), or ``{}``."""
    schema = getattr(tool, "input_schema", None)
    return schema if isinstance(schema, dict) else {}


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
    """The tool's declared output schema (``Tool.output_schema``), if any."""
    schema = getattr(tool, "output_schema", None)
    return schema if isinstance(schema, dict) else None


@dataclass(frozen=True)
class _DiscoveredTools:
    """Complete tool collection assembled from MCP discovery pages."""

    tools: list[Any]


def _next_tools_cursor(result: Any) -> str | None:
    """The next-page cursor of a ``list_tools`` result, if any."""
    cursor = getattr(result, "next_cursor", None)
    return cursor if isinstance(cursor, str) else None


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
        use_oauth_cache: bool = True,
    ) -> MCPTool:
        """Create an HTTP or SSE MCP tool from trusted, explicit client configuration.

        Interactive hosts such as ACP already receive a resolved URL and headers
        from their client. This async factory connects and lists tools without
        routing through the synchronous config/OAuth wrapper.

        ``use_oauth_cache=False`` gives the tool no token refresh: a 401 reaches the caller
        as the server's refusal, and the process's OAuth cache is never looked up. Use it
        when ``headers`` carry an identity the calls must never leave (a grant for one
        principal, such as a Gym rollout's).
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
        if not use_oauth_cache:
            return _create_tool_instance(server_name, client, tools_result, None)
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
                if isinstance(ex, httpx2.HTTPStatusError) and ex.response.status_code == 401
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
