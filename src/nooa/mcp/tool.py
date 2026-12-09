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
import contextvars
import copy
import enum
import json
import logging
import re
import threading
import time
import types
import weakref
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any, Literal

import anyio
import httpx2
import mcp.client.stdio as sdk_stdio
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CONNECTION_CLOSED,
    INTERNAL_ERROR,
    INVALID_REQUEST,
    PARSE_ERROR,
    REQUEST_TIMEOUT,
    PaginatedRequestParams,
)

from .client import SessionOpenFailed, SessionOpenRefused, create_mcp_client, not_sent_by_watch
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
        status = f"HTTP {response.status_code} {response.reason_phrase}{suffix}"
        if isinstance(exc, SessionOpenRefused):
            return f"the MCP session could not open ({status}); the call was not sent"
        return status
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

# How long a failed call waits for its session's holder to report why the session ended.
_OWNER_REPORT_SECONDS = 2.0
# How long a close waits at least for a session to close before it cancels the teardown
# (``_close_seconds``).
_CLOSE_SECONDS = 5.0
# What calls waiting for a session to open get when the tool is closed first.
_CLOSED_WHILE_OPENING = "the MCP session was closed while it opened; the call was not sent"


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


# How often one call goes to a new session because nothing of it left (``_SessionOwner._unsent``):
# its own request provably did not leave (``_NotSent``), the session it waited for ended or its
# client was replaced before the call was sent. A failed opening has its own budget of one resend.
_MAX_OPENINGS_REPLACED = 3


@dataclass
class _Attempt:
    """One attempt of a tool call on a session: whether its own request has gone out yet."""

    sent: bool = False


# The tool call whose task is running, if any (``_patch_send``).
_CALL: contextvars.ContextVar[_Attempt | None] = contextvars.ContextVar(
    "nooa_mcp_call", default=None
)


class _NotSent(ConnectionError):
    """A call's own request did not leave: the call was not sent (``_patch_send``)."""

    def __init__(self, failure: BaseException) -> None:
        super().__init__(
            f"the MCP session ended before the call was sent: {type(failure).__name__}: {failure}"
        )
        self.failure = failure


def _patch_send(session: Any) -> None:
    """Make ``session`` raise ``_NotSent`` when a call's own request provably did not leave.

    That is so when the session's client reported it ended (``SessionWatch``), when the SDK's
    session refuses requests because its connection is gone (its dispatcher closed, for example a
    stdio server that died while idle), and when the write of the request found the stream closed
    (the SDK says "Connection closed" then, the words of a reply lost later: only the stream's
    error tells them apart). Only the call's first request counts: the SDK's ``call_tool`` may
    list the tools after the reply (to validate the result), and that comes after the call ran.
    """
    send = getattr(session, "send_request", None)
    if not callable(send):
        return

    async def first_request_or_not_sent(*args: Any, **kwargs: Any) -> Any:
        call = _CALL.get()
        if call is None or call.sent:
            return await send(*args, **kwargs)
        call.sent = True
        failure = _failed_with(session)
        if failure is not None:
            raise _NotSent(failure)
        if getattr(getattr(session, "_dispatcher", None), "_closed", False) is True:
            raise _NotSent(anyio.ClosedResourceError("the MCP session's connection is closed"))
        try:
            return await send(*args, **kwargs)
        except (MCPError, anyio.ClosedResourceError, anyio.BrokenResourceError) as exc:
            if not_sent_by_watch(exc):
                raise _NotSent(exc) from exc  # no connection to the server: nothing left
            write = exc.__context__ if isinstance(exc, MCPError) else exc
            if isinstance(write, anyio.ClosedResourceError | anyio.BrokenResourceError) and (
                write is exc or _sdk_error(exc) == (CONNECTION_CLOSED, "Connection closed")
            ):
                raise _NotSent(write) from exc
            raise

    try:
        session.send_request = first_request_or_not_sent
    except (AttributeError, TypeError):  # a session that takes no attributes: nothing is told
        pass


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


class _OpeningReplaced(SessionOpenFailed):
    """A session that had not opened yet was stopped because its tool's client was replaced."""


# --- the messages a session owner takes (``_SessionOwner.submit``) -------------------------------


@dataclass(eq=False)
class _Message:
    """One input of a session owner; ``future`` is its answer, for any thread or loop."""

    future: concurrent.futures.Future[Any] = field(
        default_factory=concurrent.futures.Future, init=False
    )


@dataclass(eq=False)
class _CallMessage(_Message):
    """Call the tool ``name`` with ``args``; the answer is the SDK's result.

    ``tool`` is the calling ``MCPTool``: a refresh after a 401 uses its ``_refresh_access_token``
    and ``_refresh_ctx``. ``context`` is the caller's: the call's task runs in a copy of it.
    """

    tool: Any = None
    name: str = ""
    args: dict[str, Any] = field(default_factory=dict)
    context: contextvars.Context | None = None
    # Owner-side bookkeeping (only the owner's thread reads and writes these).
    task: asyncio.Task[None] | None = None
    # Whether an attempt went to a session: from then on the call may have run.
    started: bool = False
    # How often it went to a new session because nothing of it left (``_unsent``).
    unsent: int = 0
    # Whether it went to a new session once already because its session failed to open.
    reopened: bool = False


@dataclass(eq=False)
class _Close(_Message):
    """Close the session: calls in flight fail ("may have run"), queued ones "not sent"."""


@dataclass(eq=False)
class _Retire(_Close):
    """Close for good (the server was disconnected): every later submit fails at once."""


@dataclass(eq=False)
class _Forget(_Retire):
    """Retire, awaited by ``forget_tool``: once answered, nothing of the owner runs any more."""


@dataclass(eq=False)
class _ReplaceClient(_Message):
    """The tool's client was replaced (a token refresh): new sessions open on the new one."""


def _settle(
    future: concurrent.futures.Future[Any],
    *,
    result: Any = None,
    error: BaseException | None = None,
) -> None:
    """Answer ``future`` unless it is answered or cancelled already (by its caller, any thread)."""
    if future.done():
        return
    try:
        if error is not None:
            future.set_exception(error)
        else:
            future.set_result(result)
    except concurrent.futures.InvalidStateError:  # cancelled by its caller meanwhile
        pass


class _Holder:
    """One MCP session, entered and left by its own task on the owner's loop.

    The transport and session contexts of the MCP SDK must be entered and left by the same
    task. The holder enters them, hands the session out (``ready``), and leaves them when it is
    stopped or when the transport fails. It runs in an empty context: it outlives the call that
    opened it and must not keep that caller's context variables (an Agent, for example) alive.
    """

    def __init__(self, client: Any) -> None:
        self.client = client
        loop = asyncio.get_running_loop()
        self.ready: asyncio.Future[Any] = loop.create_future()
        # An opening nobody waited for must not log "exception was never retrieved".
        self.ready.add_done_callback(lambda done: done.cancelled() or done.exception())
        # Why the session ended, when the transport or the server ended it.
        self.error: BaseException | None = None
        # The calls in flight on it.
        self.calls: set[_CallMessage] = set()
        # Set when the session takes no new calls and closes once the calls in flight are done.
        self.draining = False
        self._stop = asyncio.Event()
        self.task = loop.create_task(self._own(), context=contextvars.Context())
        self.task.add_done_callback(self._left)

    def _left(self, task: asyncio.Task[None]) -> None:
        if not self.ready.done():
            # Cancelled before it started: its waiters must not wait for an opening that never
            # comes.
            self.ready.set_exception(ConnectionError(_CLOSED_WHILE_OPENING))

    async def _own(self) -> None:
        # Whether the holder left because it was stopped. Being stopped alone does not say so: a
        # call that fails with the transport stops it too, a moment before the transport's error
        # arrives here, and that error is still the reason the session ended.
        asked = False
        try:
            async with self.client.connect_to_server() as session:
                _patch_send(session)
                self.ready.set_result(session)
                failure = await self._stopped_or_failed(session)
                if failure is not None:
                    # The client saw the session end where the SDK reports it to nobody, for
                    # example a reply that broke off: that is the reason, whoever stopped it.
                    self.error = failure
                    raise failure
                asked = True
        except asyncio.CancelledError:
            if not self.ready.done():
                self.ready.set_exception(ConnectionError(_CLOSED_WHILE_OPENING))
            raise
        except Exception as exc:
            if asked:
                return  # we closed it; what the teardown raises is not why it ended
            if not self.ready.done():
                closed = ConnectionError(_CLOSED_WHILE_OPENING)
                self.ready.set_exception(closed if self._stop.is_set() else exc)
                return
            # The transport failed under an open session, for example an HTTP 401 or a server that
            # went away. Its errors arrive here, not in the call that was in flight: keep them.
            self.error = self.error or exc
            # Types and statuses only, no traceback: an HTTP error's text holds the server's URL,
            # whose query may carry a secret.
            logger.debug(
                "MCP session ended by its transport: %s",
                ", ".join(_type_and_status(leaf) for leaf in _flatten_exceptions(exc)),
            )
        except BaseException as exc:
            # A KeyboardInterrupt or SystemExit raised inside the SDK's task groups arrives as a
            # BaseExceptionGroup. It must not end the owner's loop; the callers get an error.
            failure = ConnectionError(f"the MCP session ended: {type(exc).__name__}")
            if not self.ready.done():
                self.ready.set_exception(failure)
            else:
                self.error = failure

    async def _stopped_or_failed(self, session: Any) -> BaseException | None:
        """Wait until stopped, or until the client reports that the session ended."""
        failed = _session_failure(session)
        if failed is None:
            await self._stop.wait()
            return None
        stop = asyncio.ensure_future(self._stop.wait())
        try:
            await asyncio.wait({stop, failed}, return_when=asyncio.FIRST_COMPLETED)
        finally:
            stop.cancel()
        return _failed_with(session)

    @property
    def opened(self) -> bool:
        ready = self.ready
        return ready.done() and not ready.cancelled() and ready.exception() is None

    def failed_with(self) -> BaseException | None:
        """The error the client reported this open session ended with (``SessionWatch``), if any."""
        return _failed_with(self.ready.result()) if self.opened else None

    @property
    def usable(self) -> bool:
        """Whether a new call may go to this open session."""
        return (
            self.opened
            and not self.task.done()
            and not self._stop.is_set()
            and not self.draining
            and self.failed_with() is None
        )

    def stop(self) -> None:
        self._stop.set()
        if not self.ready.done():
            # Still opening, perhaps waiting for a person to sign in: the event is not read yet.
            self.task.cancel()

    def replace(self) -> None:
        """Stop an opening whose client was replaced: nothing was sent on it."""
        if not self.ready.done():
            self.ready.set_exception(
                _OpeningReplaced("the MCP session was replaced while it opened (a new client)")
            )
        self.stop()
        self.task.cancel()

    async def wait_left(self, timeout: float) -> None:
        """Wait until the holder has left the session's contexts, at most ``timeout``."""
        if not self.task.done():
            await asyncio.wait({self.task}, timeout=timeout)

    async def finish_closing(self) -> None:
        """Wait for the close; cancel a teardown that takes longer than ``_close_seconds()``."""
        await self.wait_left(_close_seconds())
        if not self.task.done():
            logger.debug("MCP session teardown took too long; cancelling it")
            self.task.cancel()
            await self.wait_left(_OWNER_REPORT_SECONDS)


# Returned by a call's attempt that went back to the queue (``_SessionOwner._unsent``).
_REQUEUED = object()


class _SessionOwner:
    """The one owner of an ``MCPTool``'s sessions with its server, and of its client and auth.

    Every input is a message in one inbox (``submit``), from any thread or event loop, answered
    through a ``concurrent.futures.Future``. The owner runs on its own daemon thread with its
    own event loop (``mcp-<server>``), started by the first message and ended once nothing is
    left to do (no session, no call, no refresh): nothing outside that thread touches a session.

    Control messages (``_Close``, ``_Retire``, ``_Forget``, ``_ReplaceClient``) run strictly in
    the order they came; calls run as tasks on the owner's loop, several at a time on one session.
    A session opens on the first call, and after a failure on the next one; a token refresh after
    a 401 while it opens runs here too, once for all the calls that wait. Whether a failed call
    goes to a new session is decided in one place (``_unsent`` and ``_opening_failed``): only a
    call that provably was not sent, a bounded number of times.
    """

    def __init__(self, server: str, client: Any) -> None:
        self.server = server
        # The state shared with other threads, under ``_lock``. Reentrant: a finalizer
        # (``_dropped``) may run in a garbage collection inside a locked section.
        self._lock = threading.RLock()
        self._client = client
        self._retired = False
        self._inbox: collections.deque[_Message] = collections.deque()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._wake: asyncio.Event | None = None
        self._thread: threading.Thread | None = None
        # How many tools use this owner (a tool and its shallow copies): the last one dropped
        # closes the session.
        self._users = 0
        # The owner loop's state: only the owner's thread reads and writes it.
        self._holder: _Holder | None = None  # the session new calls go to (opening or open)
        self._holders: set[_Holder] = set()  # every session not left yet, draining ones too
        self._pending: collections.deque[_CallMessage] = collections.deque()  # wait for a session
        self._running: set[_CallMessage] = set()  # calls whose task runs
        self._opening: asyncio.Task[None] | None = None
        self._refreshing: asyncio.Task[bool] | None = None

    # --- any thread --------------------------------------------------------------------------

    @property
    def client(self) -> Any:
        return self._client

    @client.setter
    def client(self, client: Any) -> None:
        with self._lock:
            if client is self._client:
                return
            self._client = client
        self.submit(_ReplaceClient())

    @property
    def retired(self) -> bool:
        return self._retired

    @property
    def state(self) -> str:
        """``idle``, ``opening``, ``open`` or ``retired``: derived, for reading (the owner's own
        state is its holder, its opening and its retired flag; a broken session is dropped and
        the next call opens again, a close returns to ``idle``)."""
        if self._retired:
            return "retired"
        if self._opening is not None:
            return "opening"
        holder = self._holder
        return "open" if holder is not None and holder.usable else "idle"

    @property
    def thread(self) -> threading.Thread | None:
        """The owner's thread while it runs."""
        return self._thread

    def adopt(self, tool: Any) -> None:
        """Count ``tool`` as a user; once every user is dropped, the session is closed."""
        with self._lock:
            self._users += 1
        weakref.finalize(tool, self._dropped)

    def _dropped(self) -> None:
        with self._lock:
            self._users -= 1
            last = self._users <= 0
        if last:
            self.submit(_Close())

    def submit(self, message: _Message) -> concurrent.futures.Future[Any]:
        """Queue ``message``; any thread, any loop. Returns its answer's future.

        After a retire, a call fails at once. A control message while the owner is not running
        (no session, nothing in flight) is answered at once: there is nothing to stop.
        """
        with self._lock:
            if isinstance(message, _CallMessage) and self._retired:
                message.future.set_exception(self.disconnected())
                return message.future
            if isinstance(message, _Retire):
                self._retired = True
            if self._loop is None:
                if not isinstance(message, _CallMessage):
                    message.future.set_result(None)
                    return message.future
                self._start()
            self._inbox.append(message)
            self._poke_threadsafe()
        if isinstance(message, _CallMessage):
            message.future.add_done_callback(self._cancelled_by_caller(message))
        return message.future

    def _cancelled_by_caller(
        self, message: _CallMessage
    ) -> Callable[[concurrent.futures.Future[Any]], None]:
        def done(future: concurrent.futures.Future[Any]) -> None:
            if future.cancelled():
                self._on_owner_loop(lambda: self._cancel(message))

        return done

    def _on_owner_loop(self, step: Callable[[], None]) -> None:
        with self._lock:
            if self._loop is not None:
                self._loop.call_soon_threadsafe(step)

    def _poke_threadsafe(self) -> None:
        assert self._loop is not None and self._wake is not None
        self._loop.call_soon_threadsafe(self._wake.set)

    def _start(self) -> None:
        """Start the owner's thread and loop (under ``_lock``)."""
        loop = asyncio.new_event_loop()
        self._loop, self._wake = loop, asyncio.Event()
        self._thread = threading.Thread(
            target=self._run, args=(loop,), name=f"mcp-{self.server}", daemon=True
        )
        self._thread.start()

    def _run(self, loop: asyncio.AbstractEventLoop) -> None:
        asyncio.set_event_loop(loop)
        try:
            # An empty context: the owner must not keep a caller's context variables alive.
            contextvars.Context().run(loop.run_until_complete, self._serve())
            # Whatever is left (the SDK's teardown tasks) gets to finish or is cancelled.
            leftover = asyncio.all_tasks(loop)
            for task in leftover:
                task.cancel()
            if leftover:
                loop.run_until_complete(asyncio.gather(*leftover, return_exceptions=True))
            loop.run_until_complete(loop.shutdown_asyncgens())
        finally:
            asyncio.set_event_loop(None)
            loop.close()

    def disconnected(self) -> ConnectionError:
        return ConnectionError(f"MCP server {self.server!r} was disconnected")

    # --- the owner's thread ----------------------------------------------------------------------

    def _poke(self) -> None:
        if self._wake is not None:
            self._wake.set()

    def _idle(self) -> bool:
        return not (
            self._holders
            or self._pending
            or self._running
            or self._opening is not None
            or (self._refreshing is not None and not self._refreshing.done())
        )

    async def _serve(self) -> None:
        wake = self._wake
        assert wake is not None
        while True:
            with self._lock:
                message = self._inbox.popleft() if self._inbox else None
                if message is None and self._idle():
                    # Nothing left: the next message starts a new thread.
                    self._loop = self._wake = None
                    self._thread = None
                    return
            if message is None:
                wake.clear()
                await wake.wait()
                continue
            try:
                await self._handle(message)
            except BaseException as exc:  # pragma: no cover - a bug: answer, keep serving
                logger.exception("MCP session owner failed on %s", type(message).__name__)
                _settle(
                    message.future, error=ConnectionError(f"the MCP session owner failed: {exc!r}")
                )

    async def _handle(self, message: _Message) -> None:
        if isinstance(message, _CallMessage):
            if message.future.done():
                return  # cancelled before it was taken
            if not getattr(self._client, "reuse_session", True):
                self._start_task(message, self._call_per_session(message))
            else:
                self._pending.append(message)
                self._pump()
        elif isinstance(message, _ReplaceClient):
            self._client_replaced()
            _settle(message.future)
        elif isinstance(message, _Close):
            await self._shut_down(retire=isinstance(message, _Retire))
            _settle(message.future)

    def _start_task(self, call: _CallMessage, work: Coroutine[Any, Any, Any]) -> None:
        loop = asyncio.get_running_loop()
        context = call.context.copy() if call.context is not None else contextvars.Context()
        call.task = task = loop.create_task(self._answer(call, work), context=context)
        self._running.add(call)
        task.add_done_callback(lambda _: self._call_done(call, task, work))

    def _call_done(
        self, call: _CallMessage, task: asyncio.Task[None], work: Coroutine[Any, Any, Any]
    ) -> None:
        # Also for a task cancelled before it started, which ran nothing of ``_answer``.
        if task.cancelled():
            work.close()  # never started: no "coroutine was never awaited"
            _settle(call.future, error=self._closed_during_the_call(call))
        self._running.discard(call)
        if call.task is task:
            call.task = None
        for holder in list(self._holders):
            if call in holder.calls:
                holder.calls.discard(call)
                if holder.draining and not holder.calls:
                    holder.stop()
        self._poke()

    async def _answer(self, call: _CallMessage, work: Coroutine[Any, Any, Any]) -> None:
        """Run one attempt of ``call`` and answer it, unless it went back to the queue."""
        try:
            result = await work
        except asyncio.CancelledError:
            # Cancelled by its caller (answered: cancelled), by a close (answered: closed during
            # the call), or by the loop's end.
            _settle(call.future, error=self._closed_during_the_call(call))
            raise
        except BaseException as exc:
            _settle(call.future, error=exc)
        else:
            if result is not _REQUEUED:
                _settle(call.future, result=result)

    def _cancel(self, call: _CallMessage) -> None:
        """Its caller gave up: forget a queued call, cancel a running one (the SDK tells the
        server). An opening nobody waits for any more stops: it may wait for a person to sign in,
        and must end with the turn that asked for it."""
        if call in self._pending:
            self._pending.remove(call)
            if not self._pending and self._opening is not None:
                self._opening.cancel()
        if call.task is not None:
            call.task.cancel()
        self._poke()

    # --- sessions ------------------------------------------------------------------------------

    def _pump(self) -> None:
        """Send the queued calls to the session, opening one when there is none to use."""
        while self._pending:
            if self._opening is not None:
                return  # they wait for it
            holder = self._holder
            if holder is not None and holder.usable and holder.client is self._client:
                call = self._pending.popleft()
                holder.calls.add(call)
                self._start_task(call, self._call_on(call, holder))
                continue
            if holder is not None:
                # It opened, but it ended, its client reported it failed (``failed_with``), or
                # its client was replaced (a token refresh): nothing of the queued calls was sent
                # on it. They go to a new session, a bounded number of times.
                failure = holder.failed_with()
                self._retire(holder)
                for call in list(self._pending):
                    self._count_unsent(call, failure)
                continue
            self._opening = opening = asyncio.get_running_loop().create_task(
                self._open(), context=contextvars.Context()
            )
            opening.add_done_callback(self._opened)

    def _opened(self, opening: asyncio.Task[None]) -> None:
        # Also for an opening cancelled before it started, which ran nothing of ``_open``.
        if self._opening is opening:
            self._opening = None
        self._pump()
        self._poke()

    async def _open(self) -> None:
        """Open a session for the queued calls; on a failure decide whether they wait for another."""
        holder = _Holder(self._client)
        self._holder = holder
        self._holders.add(holder)
        holder.task.add_done_callback(lambda _: self._left(holder))
        try:
            await asyncio.shield(holder.ready)
        except asyncio.CancelledError:
            # Closed, or every caller gave up: stop the opening (its teardown goes on alone).
            self._drop(holder)
            raise
        except _OpeningReplaced:
            self._drop(holder)
            for call in list(self._pending):
                self._count_unsent(call, None)
        except Exception as exc:
            self._drop(holder)
            await self._opening_failed(holder, exc)
        # ``_opened`` sends the queued calls.

    async def _opening_failed(self, holder: _Holder, exc: BaseException) -> None:
        """The queued calls were not sent: they wait for another opening when it may help.

        Once when the client saw the opening fail (``SessionOpenFailed``), or when the server
        refused it with HTTP 401 and the access token could be refreshed (once for all of them).
        An opening refused after the client was replaced opens on the new one.
        """
        if holder.client is not self._client:
            return  # replaced while it opened: the queued calls open on the new client
        failure = _classify(exc)
        retry = failure is _Failure.OPEN_FAILED
        if failure is _Failure.UNAUTHORIZED and self._pending:
            tool = self._pending[0].tool
            if getattr(tool, "_refresh_ctx", None):
                retry = await self._refresh(tool, holder.client)
        for call in list(self._pending):
            if retry and not call.reopened:
                call.reopened = True
            else:
                self._pending.remove(call)
                _settle(call.future, error=exc)

    async def _refresh(self, tool: Any, refused: Any) -> bool:
        """Refresh the access token once for every call refused on ``refused``; True on success.

        A refresh in progress is shared; a client replaced since the refusal is used as it is.
        The refresh is shielded: a close does not cut it off halfway (a server that rotates its
        refresh tokens would refuse the next one); a retire does.
        """
        if self._client is not refused:
            return True
        if self._refreshing is None or self._refreshing.done():
            self._refreshing = asyncio.get_running_loop().create_task(
                self._refresh_with(tool), context=contextvars.Context()
            )
            self._refreshing.add_done_callback(lambda _: self._poke())
        return await asyncio.shield(self._refreshing)

    @staticmethod
    async def _refresh_with(tool: Any) -> bool:
        try:
            return bool(await tool._refresh_access_token())
        except Exception:
            return False

    def _client_replaced(self) -> None:
        holder = self._holder
        if holder is None or holder.client is self._client:
            return
        if not holder.ready.done():
            # Opening on the old client: nothing was sent on it. The queued calls open again on
            # the new client (``_OpeningReplaced``).
            holder.replace()
            return
        self._retire(holder)  # the calls in flight on it get their answers first
        # Calls still queued for it (it opened, ``_opened`` has not run yet) open again.
        for call in list(self._pending):
            self._count_unsent(call, None)
        self._pump()

    def _left(self, holder: _Holder) -> None:
        self._holders.discard(holder)
        if self._holder is holder:
            self._holder = None
        self._poke()

    def _retire(self, holder: _Holder) -> None:
        """Take no new call on ``holder``; close it once the calls in flight have their answers."""
        holder.draining = True
        if self._holder is holder:
            self._holder = None
        if not holder.calls:
            holder.stop()

    def _drop(self, holder: _Holder) -> None:
        holder.stop()
        if self._holder is holder:
            self._holder = None

    def _count_unsent(self, call: _CallMessage, failure: BaseException | None) -> bool:
        """Nothing of ``call`` left: let it go to a new session, a bounded number of times.

        Returns whether it may; otherwise it is answered, saying it was not sent.
        """
        call.unsent += 1
        if call.unsent <= _MAX_OPENINGS_REPLACED:
            return True
        if call in self._pending:
            self._pending.remove(call)
        error: BaseException = (
            self._replaced_too_often(call.unsent)
            if failure is None
            else self._failed_too_often(call.unsent, failure)
        )
        if failure is not None:
            error.__cause__ = failure
        _settle(call.future, error=error)
        return False

    async def _unsent(self, call: _CallMessage, holder: _Holder, failure: BaseException) -> Any:
        """The call's own request provably did not leave ``holder``: queue it for a new session.

        This is the no-resend rule's only resend on an open session (``_NotSent``): the client
        reported the session ended, the SDK's dispatcher is closed, the write found the stream
        closed, or the request could not connect. Anything else may have run and is not sent again.
        """
        self._drop(holder)
        if not self._count_unsent(call, failure):
            return _REQUEUED  # answered: failed too often
        await holder.wait_left(_OWNER_REPORT_SECONDS)
        if call.future.done():
            return _REQUEUED  # cancelled or closed meanwhile
        self._pending.appendleft(call)
        self._pump()
        return _REQUEUED

    async def _call_on(self, call: _CallMessage, holder: _Holder) -> Any:
        """One attempt of ``call`` on the open session of ``holder``."""
        session = holder.ready.result()
        _CALL.set(_Attempt())  # this task's own context: whether its request has left
        call.started = True
        request = asyncio.ensure_future(session.call_tool(call.name, call.args))
        try:
            try:
                # The transport's errors reach the holder, not this call: without the race a call
                # would wait for its read timeout after the session is already gone.
                await asyncio.wait({request, holder.task}, return_when=asyncio.FIRST_COMPLETED)
            except asyncio.CancelledError:
                request.cancel()  # the session stays open for the next calls
                raise
        finally:
            holder.calls.discard(call)
            if holder.draining and not holder.calls:
                holder.stop()  # the last call of a session that takes no new ones
        if not request.done():
            request.cancel()
            await asyncio.gather(request, return_exceptions=True)
            self._drop(holder)
            raise self._ended_under_a_call(holder) from holder.error
        if request.cancelled():
            # Nobody cancelled this call: the SDK cancelled it because its transport died (mcp
            # 2.x does so for a transport error outside its own catches, such as a JSON reply that
            # breaks off). That is not the caller's cancellation.
            self._drop(holder)
            await holder.wait_left(_OWNER_REPORT_SECONDS)
            raise self._ended_under_a_call(holder) from holder.error
        try:
            return request.result()
        except Exception as exc:
            failure = _classify(exc)
            if failure is _Failure.NOT_SENT:
                unsent = next(e for e in _flatten_exceptions(exc) if isinstance(e, _NotSent))
                return await self._unsent(call, holder, unsent.failure)
            reported = _failed_with(session) is not None
            if failure is _Failure.HEALTHY and not (holder.task.done() or reported):
                raise  # an error around a healthy session, which keeps its state
            # No new call on this session; the calls in flight on it get their answers.
            self._retire(holder)
            if (reported or failure is _Failure.ENDED) and not holder.calls:
                # The session ended under the call: its holder reports why (an error of the
                # transport or of the HTTP client's auth) once it has left it.
                await holder.wait_left(_OWNER_REPORT_SECONDS)
            raise self._ended_under_a_call(holder, exc) from (holder.error or exc)

    async def _call_per_session(self, call: _CallMessage) -> Any:
        """One call on a session of its own (``reuse_session = False``, such as SSE).

        An opening refused with HTTP 401 was not sent: the token is refreshed and the call goes
        once more. A 401 once the session opened may come after the call ran: not sent again.
        """
        attempt = _Attempt()
        client = self._client
        try:
            async with client.connect_to_server() as session:
                attempt.sent = call.started = True
                return await session.call_tool(call.name, call.args)
        except Exception as exc:
            refusal = _classify(exc) is _Failure.UNAUTHORIZED and not attempt.sent
            if not (refusal and getattr(call.tool, "_refresh_ctx", None)):
                raise
            if not await self._refresh(call.tool, client):
                raise
        try:
            async with self._client.connect_to_server() as session:
                call.started = True
                return await session.call_tool(call.name, call.args)
        except Exception as again:
            raise _FailedAfterRefresh(again) from again

    async def _shut_down(self, *, retire: bool) -> None:
        """Close: no new session; calls in flight fail at once, queued ones as not sent; the
        sessions close (a bounded wait). A retire also stops a token refresh, and waits for it."""
        refreshing = self._refreshing is not None and not self._refreshing.done()
        opening = self._opening
        if opening is not None:
            opening.cancel()
        queued = self._closed_while_refreshing() if refreshing else None
        for call in list(self._pending):
            _settle(call.future, error=queued or ConnectionError(_CLOSED_WHILE_OPENING))
        self._pending.clear()
        for call in list(self._running):
            _settle(call.future, error=self._closed_during_the_call(call))
            if call.task is not None:
                call.task.cancel()
        holders = list(self._holders)
        self._holder = None
        for holder in holders:
            holder.stop()
        if opening is not None:
            await asyncio.wait({opening})
        if retire and self._refreshing is not None and not self._refreshing.done():
            self._refreshing.cancel()
            await asyncio.wait({self._refreshing})
        # Each is waited for, also one stopped before (retired or failed) that still tears down.
        # A server that hangs can hold the teardown: the close waits a bounded time.
        await asyncio.gather(*(holder.finish_closing() for holder in holders))

    # --- what calls report ------------------------------------------------------------------

    def _closed_during_the_call(self, call: _CallMessage) -> ConnectionError:
        """What a call reports when the tool was closed while its task ran."""
        if not call.started:
            return ConnectionError(
                f"the session with MCP server {self.server!r} was closed before the call was "
                "sent; the call was not sent"
            )
        return ConnectionError(
            f"the session with MCP server {self.server!r} was closed during the call; "
            "the call may have run"
        )

    def _closed_while_refreshing(self) -> ConnectionError:
        """What a call reports when the tool was closed while its opening's refresh ran."""
        return ConnectionError(
            f"the session with MCP server {self.server!r} was closed while it waited for "
            "a token refresh to open; the call was not sent"
        )

    def _replaced_too_often(self, times: int) -> _OpeningReplaced:
        """What a call reports when its session was replaced each time before it was sent."""
        return _OpeningReplaced(
            f"the session with MCP server {self.server!r} was replaced {times} times "
            "before the call could be sent (a new client each time); the call was not sent"
        )

    def _failed_too_often(self, times: int, failure: BaseException) -> SessionOpenFailed:
        """What a call reports when each session it opened failed before the call was sent."""
        details = _describe_exceptions(_flatten_exceptions(failure))
        return SessionOpenFailed(
            f"the session with MCP server {self.server!r} failed {times} times before "
            "the call could be sent"
            + (f" ({details})" if details else "")
            + "; the call was not sent"
        )

    def _ended_under_a_call(
        self, holder: _Holder, exc: BaseException | None = None
    ) -> ConnectionError:
        """What a call reports when its session ended under it: the server may have run it."""
        error = holder.error or exc
        if error is None:
            return ConnectionError(
                f"the session with MCP server {self.server!r} was closed during the call; "
                "the call may have run"
            )
        details = _describe_exceptions(_flatten_exceptions(error))
        return ConnectionError(
            f"the session with MCP server {self.server!r} ended during the call"
            + (f" ({details})" if details else "")
            + "; the call may have run"
        )


class _FailedAfterRefresh(Exception):
    """A call on a session of its own failed again after the token refresh its opening needed."""

    def __init__(self, error: BaseException) -> None:
        super().__init__(str(error))
        self.error = error


# The errors the MCP SDK (2.x) makes itself, as opposed to a server's JSON-RPC answer, by code
# and message. The SDK hands both to the caller the same way, so only the words tell them apart:
# a server may use the same generic codes (-32000 is JSON-RPC's "server error", -32001 a common
# timeout code) with words of its own, so each message must be the SDK's whole fixed message, or
# its fixed start followed by the detail the SDK appends (an exception's text, a URL).
# The reply to a request was lost: the connection closed, an SSE reply ended without it (and was
# not resumable, or resuming it failed), the reply could not be parsed, or the HTTP answer was not
# a reply. The server may have run the request; the SDK fails the waiting call at once.
_SDK_REPLY_LOST: tuple[tuple[int, re.Pattern[str]], ...] = tuple(
    (code, re.compile(pattern, re.DOTALL))
    for code, pattern in (
        (CONNECTION_CLOSED, r"Connection closed"),
        (CONNECTION_CLOSED, r"SSE stream ended without a response"),
        (CONNECTION_CLOSED, r"SSE stream ended and reconnection attempts were exhausted"),
        (CONNECTION_CLOSED, r"SSE stream failed: .*"),
        (PARSE_ERROR, r"Failed to parse JSON response: .*"),
        (PARSE_ERROR, r"Failed to parse SSE message: .*"),
        # A non-2xx answer to a request without a JSON-RPC error in its body (``SessionWatch``
        # reports an HTTP 401 and a lost session itself, and turns any other refusal into an
        # answer), a 202 to a request, a reply of another content type, an unfollowed redirect.
        (INTERNAL_ERROR, r"Server returned an error response"),
        (INVALID_REQUEST, r"server answered a request with 202 Accepted"),
        (INVALID_REQUEST, r"Unexpected content type: .*"),
        (INVALID_REQUEST, r"Redirect to \S+ not followed\b.*"),
    )
)
_SDK_SESSION_UNKNOWN = (INVALID_REQUEST, "Session terminated")
# The SDK says "Request 'tools/call' timed out"; nooa-atom's sign-in client, which enforces
# the limit itself, says "Timed out waiting for an MCP response after N seconds ...".
_TIMEOUT_MESSAGES = re.compile(
    r"Request (?:'[^']*'|\"[^\"]*\") timed out|Timed out waiting for an MCP response after .*",
    re.DOTALL,
)


def _sdk_error(exc: BaseException) -> tuple[int | None, str] | None:
    """The code and message of an ``MCPError``, or None for any other exception."""
    if not isinstance(exc, MCPError):
        return None
    return exc.error.code, str(exc.error.message)


class _Failure(enum.Enum):
    """What a failed opening or call says about its session and the call (``_classify``)."""

    HEALTHY = "an error around a healthy session, such as the server's answer to the request"
    NOT_SENT = "the call's own request did not leave (``_NotSent``)"
    OPEN_FAILED = "the session failed while it opened (``SessionOpenFailed``): nothing was sent"
    UNAUTHORIZED = "the server refused a request with HTTP 401"
    # The session ended under the call: its owner reports why once it has left it.
    ENDED = "the session's connection closed under the call; the call may have run"
    MAY_HAVE_RUN = "the session cannot serve another call, and the call may have run"


def _classify(exc: BaseException) -> _Failure:
    """What ``exc`` (from opening a session or from a call on it) says; the first that holds.

    The MCP SDK raises ``MCPError`` both for the server's answer to one request, which leaves
    the session usable, and for a read timeout, a closed connection and an HTTP session the
    server no longer knows, which do not: only its code and its whole fixed message tell them
    apart. Transport errors never leave a session usable. Anything else, such as an argument the
    client could not serialize or a result that failed validation, happened around a healthy
    session.
    """
    leaves = _flatten_exceptions(exc)
    for kind, holds in (
        (_Failure.NOT_SENT, lambda leaf: isinstance(leaf, _NotSent)),
        (_Failure.OPEN_FAILED, lambda leaf: isinstance(leaf, SessionOpenFailed)),
        (
            _Failure.UNAUTHORIZED,
            lambda leaf: (
                isinstance(leaf, httpx2.HTTPStatusError) and leaf.response.status_code == 401
            ),
        ),
        (_Failure.ENDED, lambda leaf: _sdk_error(leaf) == (CONNECTION_CLOSED, "Connection closed")),
        (_Failure.MAY_HAVE_RUN, _session_ended),
    ):
        if any(holds(leaf) for leaf in leaves):
            return kind
    return _Failure.HEALTHY


def _session_ended(leaf: BaseException) -> bool:
    """Whether one error means the session cannot serve another call (see ``_classify``)."""
    found = _sdk_error(leaf)
    if found is not None:
        code, message = found
        return (
            not_sent_by_watch(leaf)  # a later request of the call, after the call ran
            or (code == REQUEST_TIMEOUT and _TIMEOUT_MESSAGES.fullmatch(message) is not None)
            or found == _SDK_SESSION_UNKNOWN
            or any(code == c and p.fullmatch(message) is not None for c, p in _SDK_REPLY_LOST)
        )
    return isinstance(
        leaf,
        anyio.ClosedResourceError
        | anyio.BrokenResourceError
        | anyio.EndOfStream
        | ConnectionError
        | httpx2.TransportError
        | httpx2.HTTPStatusError,
    )


def _owner_of(tool: Any) -> _SessionOwner | None:
    owner = getattr(tool, "_session_owner", None)
    return owner if isinstance(owner, _SessionOwner) else None


def tool_retired(tool: Any) -> bool:
    """Whether the owner of an ``MCPTool``'s server disconnected it (``release_tool(retire=True)``)."""
    owner = _owner_of(tool)
    return owner is not None and owner.retired


async def close_tool(tool: Any) -> None:
    """Close the session an ``MCPTool`` keeps open, and wait until it is closed.

    A call that is in flight on it fails with ``ConnectionError``; a call still waiting for the
    session fails, saying it was not sent. The tool stays usable: its next call opens a new
    session. This is a function, not a method, so that it cannot collide with the name of a tool
    the server offers.
    """
    owner = _owner_of(tool)
    if owner is not None:
        await asyncio.wrap_future(owner.submit(_Close()))


def release_tool(tool: Any, *, retire: bool = False) -> None:
    """Close the session an ``MCPTool`` keeps open without waiting; safe from any thread.

    With ``retire=True`` the tool is finished: a later call through a reference somebody kept
    raises ``ConnectionError`` at once and opens no session that nobody would close. The owner
    of a server uses it when it disconnects the server.
    """
    owner = _owner_of(tool)
    if owner is not None:
        owner.submit(_Retire() if retire else _Close())


async def forget_tool(tool: Any) -> None:
    """Retire an ``MCPTool`` and wait until nothing of it runs any more.

    Once this returns, its sessions are closed and no call or token refresh of it is left, so
    nothing uses or writes its tokens afterwards: a sign-out deletes the token cache after it.
    """
    owner = _owner_of(tool)
    if owner is not None:
        await asyncio.wrap_future(owner.submit(_Forget()))


class MCPTool:
    """Base class of the per-server MCP tool instances.

    Subclasses or dynamically generated classes add one method per MCP tool.

    The instance keeps one session open from its first tool call, so a server that keeps
    state per session (a browser's page, a shell's working directory, a stdio process) sees
    one session, not a new one for every call, from whichever thread or event loop the calls
    come: the session belongs to the tool's owner (``_SessionOwner``), which runs on a thread of
    its own. ``await nooa.mcp.close_tool(tool)`` closes it; a tool that is dropped closes it too.
    A call whose session fails under it fails with ``ConnectionError`` as its cause, saying that
    it may have run; it is not sent again, and the next call opens a new session. Only a call
    that provably was not sent (its session failed while it opened, or its own request never
    left: ``_patch_send``) goes to a new session (a later request, such as the SDK's listing
    after the reply, does not count). One call's timeout ends its session too, once the other
    calls in flight on it are done: the server's state for the session (a stdio server's
    process) goes with it. A client sets ``reuse_session = False`` to get a session per call.
    A shallow copy shares the owner and its session; a deep copy gets a fresh one.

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
        """The client sessions open on; its owner's (a token refresh replaces it)."""
        return self._owner().client

    @_client.setter
    def _client(self, client: Any) -> None:
        owner = _owner_of(self)
        if owner is None:
            # A subclass that did not run MCPTool.__init__.
            self._session_owner = owner = _SessionOwner(
                getattr(self, "_server_name", type(self).__name__), client
            )
            owner.adopt(self)
            return
        owner.client = client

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
        except MCPToolError:
            raise  # The server's own error: its message, not a transport failure.
        except _FailedAfterRefresh as failed:
            again = failed.error
            if isinstance(again, MCPToolError):
                raise again from None
            details = _describe_exceptions(_flatten_exceptions(again))
            raise RuntimeError(
                f"MCP tool {tool_name!r} on {self._server_name!r} failed after a "
                "token refresh" + (f": {details}" if details else "")
            ) from again
        except Exception as exc:
            # Surface the *real* cause: a streaming MCP transport otherwise masks a 401 behind
            # ResponseNotRead / an opaque TaskGroup ExceptionGroup.
            details = _describe_exceptions(_flatten_exceptions(exc))
            if _classify(exc) is _Failure.UNAUTHORIZED:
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
        """One tool call through the tool's session owner, and what its result means."""
        call = _CallMessage(
            tool=self, name=tool_name, args=clean_args, context=contextvars.copy_context()
        )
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
            fresh = _SessionOwner(owner.server, copy.deepcopy(owner.client, memo))
            if owner.retired:
                fresh.submit(_Retire())
            clone._session_owner = fresh
            fresh.adopt(clone)
        return clone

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
