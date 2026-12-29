# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""NeMo Relay integration via the ``intercept()`` middleware API.

When ``nemo_relay`` is installed, this module provides three middleware functions
that route LLM calls, code execution, and agent method calls through the NeMo Relay
pipeline (guardrails, intercepts, event subscribers, ATIF export).

Usage::

    from nooa.nemo_relay_middleware import install_nemo_relay

    # Inside an async context where nemo_relay scope is active:
    uninstall = install_nemo_relay(agent.event_manager)
    try:
        result = await agent.my_method()
    finally:
        uninstall()

Or use ``nemo_relay_scope()`` which handles install/uninstall automatically::

    from nooa.nemo_relay_middleware import nemo_relay_scope

    async with nemo_relay_scope(agent, "my-agent"):
        result = await agent.my_method()

Requirements:
    ``nemo_relay`` must be installed (``uv sync --extra nemo-relay``).
    If not installed, ``install_nemo_relay()`` and ``nemo_relay_scope()`` raise
    ``ImportError`` with install instructions.

Redaction:
    Relay sanitize-response guardrails affect telemetry; execution intercepts
    select the actual return. Event sanitizers must cover both canonical
    ``data.parts`` and derived ``category_profile.annotated_response``.
    See ``docs/relay.md`` for the integration contract and wire format.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from nooa._relay_atif import export_nemo_relay_atif as export_nemo_relay_atif
from nooa._relay_callback import execute_callback
from nooa._relay_codec import (
    LocalValues,
    NooaCodec,
    decode_execution,
    decode_message,
    decode_response,
    encode_message,
    encode_response,
    tool_payload,
)
from nooa.runtime.middleware import (
    MIDDLEWARE_AGENT_CALL,
    MIDDLEWARE_EXECUTE_PYTHON,
    MIDDLEWARE_LLM_CALL,
)

_logger = logging.getLogger(__name__)


if TYPE_CHECKING:
    from nooa.runtime.event_manager import EventManager
    from nooa.runtime.middleware import (
        AgentCallContext,
        AgentCallNext,
        ExecutePythonContext,
        ExecutePythonNext,
        LLMCallContext,
        LLMCallNext,
    )

try:
    import nemo_relay  # type: ignore[import]
    from nemo_relay import LLMRequest  # type: ignore[import]

    _HAS_NEMO_RELAY = True
except ImportError:
    _HAS_NEMO_RELAY = False
    nemo_relay = None  # type: ignore[assignment]
    LLMRequest = None  # type: ignore[assignment,misc]


@dataclass(frozen=True)
class _ScopeState:
    handle: Any
    owner: asyncio.Task[Any] | None
    propagation: Any


_relay_context: ContextVar[_ScopeState | None] = ContextVar("_nooa_relay_context", default=None)


@contextmanager
def _relay_stack() -> Iterator[None]:
    assert nemo_relay is not None
    state = _relay_context.get()
    if state is not None and state.owner is asyncio.current_task():
        yield
        return
    propagation = (
        state.propagation if state is not None else nemo_relay.capture_propagation_context()
    )
    binding = nemo_relay.use_scope_stack(
        nemo_relay.create_scope_stack_from_propagation(propagation)
    )
    binding.__enter__()
    try:
        yield
    finally:
        try:
            binding.__exit__(None, None, None)
        except Exception:
            _logger.warning(
                "NeMo Relay stack binding exit failed for parent %s",
                state.handle.uuid if state else None,
            )


@contextmanager
def _method_scope(name: str, scope_type: Any, parent: Any = None) -> Iterator[Any]:
    """Balance a scope without replacing the operation's outcome on pop failure."""
    assert nemo_relay is not None
    handle = nemo_relay.scope.push(name, scope_type, handle=parent)
    status = "OK"
    token = None
    try:
        token = _relay_context.set(
            _ScopeState(handle, asyncio.current_task(), nemo_relay.capture_propagation_context())
        )
        yield handle
    except asyncio.CancelledError:
        status = "UNSET"
        raise
    except BaseException:
        status = "ERROR"
        raise
    finally:
        if token is not None:
            _relay_context.reset(token)
        try:
            nemo_relay.scope.pop(handle, metadata={"otel.status_code": status})
        except Exception:
            _logger.warning("NeMo Relay pop failed for %s (%s)", name, handle.uuid)


_INSTALL_MSG = (
    "nemo_relay is required for NeMo Relay integration. Install it with "
    "`uv sync --extra nemo-relay` (or `uv add 'nooa[nemo-relay]'`)."
)


def _require_relay() -> None:
    if not _HAS_NEMO_RELAY:
        raise ImportError(_INSTALL_MSG)


# Keys stripped from params before exposing to NeMo Relay guardrails/events.
_SENSITIVE_KEYS: frozenset[str] = frozenset({"api_key", "api_base", "base_url"})


def _extract_model_name(agent: Any) -> str:
    """Return the model name from an agent's LLM client, if available."""
    if agent is None:
        return ""
    llm = getattr(agent, "_llm", None)
    if llm is None:
        return ""
    return getattr(llm, "model", "")


# ---------------------------------------------------------------------------
# Middleware functions
# ---------------------------------------------------------------------------


async def nemo_relay_llm_middleware(ctx: LLMCallContext, nxt: LLMCallNext) -> LLMCallContext:
    """Translate a model operation through Relay; its selected outcome is authoritative.

    Conversation parts include opaque provider continuation data. Live Python
    parameters/results use operation-local references. See ``docs/relay.md``.
    """
    _require_relay()
    assert nemo_relay is not None
    relay = nemo_relay
    with LocalValues() as values:
        params = dict(ctx.params)
        model = params.pop(
            "model", ctx.client.model if ctx.client else _extract_model_name(ctx.agent)
        )
        defaults = getattr(ctx.client, "config", {}) if ctx.client is not None else {}
        headers = params.pop("extra_headers", defaults.get("extra_headers", {})) or {}
        credentials = {key: params.pop(key) for key in _SENSITIVE_KEYS if key in params}
        tools = params.get("tools") or []
        output_model = params.get("output_model")
        request = relay.LLMRequest(
            headers,
            {
                "model": model,
                "messages": [encode_message(message) for message in ctx.messages],
                "params": {key: values.encode(value) for key, value in params.items()},
                "event_ids": sorted(ctx.event_ids),
                "schemas": {
                    "tools": [
                        {
                            "name": tool.name,
                            "description": tool.description,
                            "parameters": tool.get_parameter_schema(),
                        }
                        for tool in tools
                    ],
                    "output": output_model.model_json_schema() if output_model else None,
                },
            },
        )

        async def execute(request):
            content = request.content
            invocation = ctx.model_copy(
                update={
                    "messages": [decode_message(message) for message in content["messages"]],
                    "event_ids": frozenset(content["event_ids"]),
                    "params": {
                        **credentials,
                        **{key: values.decode(value) for key, value in content["params"].items()},
                        "model": content["model"],
                        "extra_headers": request.headers,
                    },
                    "response": None,
                }
            )
            completed = await nxt(invocation)
            response = encode_response(completed.response, values)
            response["model_name"] = response["model_name"] or content["model"]
            response["_nooa_context"] = values.reference(completed)
            return response

        result = await execute_callback(
            lambda callback: relay.llm.execute(
                model,
                request,
                callback,
                model_name=model,
                response_codec=NooaCodec(),
            ),
            execute,
        )
        selected = values.decode(result["_nooa_context"]) if "_nooa_context" in result else ctx
        selected.response = decode_response(result, values)
        return selected


async def nemo_relay_tool_middleware(
    ctx: ExecutePythonContext, nxt: ExecutePythonNext
) -> ExecutePythonContext:
    """Translate a Python cell through Relay, preserving live values by reference."""
    _require_relay()
    assert nemo_relay is not None
    relay = nemo_relay
    with LocalValues() as values:

        async def execute(request):
            invocation = ctx.model_copy(
                update={
                    "code": request["code"],
                    "params": {
                        key: values.decode(value) for key, value in request["params"].items()
                    },
                    "result": None,
                }
            )
            completed = await nxt(invocation)
            payload = tool_payload(completed.result, values)
            payload["_nooa_context"] = values.reference(completed)
            annotation = {
                key: value
                for key, value in payload.items()
                if key.startswith("nooa.output.preview.") or key == "is_error"
            }
            return relay.ToolExecutionResult(payload, annotation=annotation)

        call_id = ctx.params.get("tool_call_id") or None
        if isinstance(call_id, str) and call_id.startswith("prefill_"):
            call_id = None
        result = await execute_callback(
            lambda callback: relay.tools.execute(
                "execute_python",
                {
                    "code": ctx.code,
                    "params": {key: values.encode(value) for key, value in ctx.params.items()},
                },
                callback,
                tool_call_id=call_id,
            ),
            execute,
        )
        payload = result.result
        selected = values.decode(payload["_nooa_context"]) if "_nooa_context" in payload else ctx
        selected.result = decode_execution(payload["result"], values)
        return selected


def _ambient_handle() -> Any:
    """Return the current top-of-stack scope handle, or ``None`` if unavailable."""
    try:
        return nemo_relay.scope.get_handle()  # type: ignore[union-attr]
    except Exception:
        _logger.debug("nemo_relay: scope.get_handle() failed", exc_info=True)
        return None


async def nemo_relay_agent_call_middleware(
    ctx: AgentCallContext,
    nxt: AgentCallNext,
) -> AgentCallContext:
    """Wrap each agent method call in a NeMo Relay Function scope.

    Pushes a ``ScopeType.Function`` scope named ``"AgentClass.method_name"``
    before the method executes and pops it after, giving ATIF per-method
    granularity.

    Same-task calls reuse the managed stack, preserving ancestor scope-local
    guardrails, redactors and subscribers. Calls dispatched to child tasks get
    independent stacks with the caller's propagation root and parent identity.
    Scope-local registrations do not cross that task boundary; register shared
    policies and application-wide telemetry exporters globally.
    """
    _require_relay()
    assert nemo_relay is not None

    state = _relay_context.get()
    parent = (
        state.handle
        if state is not None and state.owner is not asyncio.current_task()
        else _ambient_handle()
    )
    with (
        _relay_stack(),
        _method_scope(
            f"{type(ctx.agent).__name__}.{ctx.method_name}", nemo_relay.ScopeType.Function, parent
        ),
    ):
        return await nxt(ctx)


# ---------------------------------------------------------------------------
# Install / uninstall helpers
# ---------------------------------------------------------------------------


@dataclass
class _RelayInstallation:
    users: int
    unsubscribe: tuple[Callable[[], None], ...]


def install_nemo_relay(event_manager: EventManager) -> Callable[[], None]:
    """Register NeMo Relay middleware on an event manager.

    Overlapping installations share one middleware chain. The last uninstall
    removes it; each returned uninstall function is idempotent.

    Raises:
        ImportError: If ``nemo_relay`` is not installed.
    """
    _require_relay()

    installation = getattr(event_manager, "_nooa_relay_installation", None)
    if not isinstance(installation, _RelayInstallation):
        # If any registration fails, undo the ones already installed.
        with ExitStack() as rollback:
            unsubscribe = []
            for kind, middleware in (
                (MIDDLEWARE_AGENT_CALL, nemo_relay_agent_call_middleware),
                (MIDDLEWARE_LLM_CALL, nemo_relay_llm_middleware),
                (MIDDLEWARE_EXECUTE_PYTHON, nemo_relay_tool_middleware),
            ):
                remove = event_manager.intercept(kind, middleware)
                unsubscribe.append(remove)
                rollback.callback(remove)
            installation = _RelayInstallation(0, tuple(unsubscribe))
            setattr(event_manager, "_nooa_relay_installation", installation)  # noqa: B010
            rollback.pop_all()
    installation.users += 1
    active = True

    def uninstall() -> None:
        nonlocal active
        if not active:
            return
        active = False
        installation.users -= 1
        if installation.users == 0:
            for unsubscribe in installation.unsubscribe:
                unsubscribe()
            delattr(event_manager, "_nooa_relay_installation")

    return uninstall


@asynccontextmanager
async def nemo_relay_scope(
    agent: Any,
    scope_name: str,
) -> AsyncIterator[Any]:
    """Async context manager that activates NeMo Relay for an agent.

    Pushes a NeMo Relay scope, installs middleware on the agent's event manager,
    and cleans up on exit::

        async with nemo_relay_scope(agent, "research-agent") as handle:
            result = await agent.research("quantum computing")
            # handle.uuid available for ATIF export

    Args:
        agent: The Agent instance whose event_manager will get middleware.
        scope_name: Human-readable name for the NeMo Relay scope.

    The outermost managed scope adopts ambient propagation on an isolated stack;
    ambient scope-local registrations stay on the ambient stack.
    Nested scopes and methods in the same task retain scope-local registrations.
    Child tasks isolate their stacks and preserve trace roots and parent links,
    but do not inherit ancestor scope-local rules or subscribers. Register
    application-wide telemetry exporters and shared policies globally.

    Yields:
        The NeMo Relay scope handle (has ``.uuid`` for ATIF correlation).

    Raises:
        ImportError: If ``nemo_relay`` is not installed.
    """
    _require_relay()

    uninstall = install_nemo_relay(agent.event_manager)
    try:
        with (
            _relay_stack(),
            _method_scope(  # type: ignore[union-attr]
                scope_name,
                nemo_relay.ScopeType.Agent,  # type: ignore[union-attr]
            ) as handle,
        ):
            yield handle
    finally:
        uninstall()
