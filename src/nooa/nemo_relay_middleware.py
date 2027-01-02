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
    ``data.output.parts`` and derived ``category_profile.annotated_response``.
    See ``docs/relay.md`` for the integration contract and wire format.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from nooa._relay_atif import export_nemo_relay_atif as export_nemo_relay_atif
from nooa._relay_callback import execute_callback
from nooa._relay_codec import (
    LocalValues,
    NooaCodec,
    decode_execution,
    decode_request,
    decode_response,
    encode_request,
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


@contextmanager
def _relay_stack() -> Iterator[None]:
    """Fork active scope membership and local registrations at entry."""
    relay = _require_relay()
    relay.get_scope_stack()
    binding = relay.use_scope_stack(relay.fork_scope_stack())
    binding.__enter__()
    try:
        yield
    finally:
        try:
            binding.__exit__(None, None, None)
        except Exception:
            _logger.warning("NeMo Relay stack binding exit failed")


@contextmanager
def _method_scope(name: str, scope_type: Any) -> Iterator[Any]:
    """Balance a scope without replacing the operation's outcome on pop failure."""
    relay = _require_relay()
    handle = relay.scope.push(name, scope_type)
    status = "OK"
    try:
        yield handle
    except asyncio.CancelledError:
        status = "UNSET"
        raise
    except BaseException:
        status = "ERROR"
        raise
    finally:
        try:
            relay.scope.pop(handle, metadata={"otel.status_code": status})
        except Exception:
            _logger.warning("NeMo Relay pop failed for %s (%s)", name, handle.uuid)


_INSTALL_MSG = (
    "nemo_relay is required for NeMo Relay integration. Install it with "
    "`uv sync --extra nemo-relay` (or `uv add 'nooa[nemo-relay]'`)."
)


def _require_relay() -> Any:
    try:
        import nemo_relay  # type: ignore[import]
    except ImportError as exc:
        raise ImportError(_INSTALL_MSG) from exc
    return nemo_relay


def _extract_model_name(ctx: Any) -> str:
    """The provider model id of the loaded LLM this call goes to."""
    client = ctx.client or getattr(ctx.agent, "_llm", None)
    return getattr(client, "model", "") or ""


# ---------------------------------------------------------------------------
# Middleware functions
# ---------------------------------------------------------------------------


async def nemo_relay_llm_middleware(ctx: LLMCallContext, nxt: LLMCallNext) -> LLMCallContext:
    """Translate a model operation through Relay; its selected outcome is authoritative.

    Conversation parts include opaque provider continuation data. Live Python
    parameters/results use operation-local references. See ``docs/relay.md``.
    """
    relay = _require_relay()
    with LocalValues() as values:
        model = _extract_model_name(ctx)
        content: dict[str, Any] = {
            "request": encode_request(ctx.request, values),
            "event_ids": sorted(ctx.event_ids),
        }
        request = relay.LLMRequest({}, content)

        async def execute(request):
            content = request.content
            invocation = ctx.model_copy(
                update={
                    "request": decode_request(content["request"], values),
                    "event_ids": frozenset(content["event_ids"]),
                    "response": None,
                }
            )
            completed = await nxt(invocation)
            response = encode_response(completed.response, values)
            response["model_name"] = response["model_name"] or model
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
    relay = _require_relay()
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


async def nemo_relay_agent_call_middleware(
    ctx: AgentCallContext,
    nxt: AgentCallNext,
) -> AgentCallContext:
    """Wrap each agent method call in a NeMo Relay Function scope.

    Pushes a ``ScopeType.Function`` scope named ``"AgentClass.method_name"``
    before the method executes and pops it after, giving ATIF per-method
    granularity.

    Each entry forks the active scope stack, inheriting identities and local
    registrations while isolating membership changes from its parent and siblings.
    The snapshot is taken at entry, not when an asyncio task is scheduled.
    """
    relay = _require_relay()

    with (
        _relay_stack(),
        _method_scope(f"{type(ctx.agent).__name__}.{ctx.method_name}", relay.ScopeType.Function),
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

    Each managed entry forks the active native stack, inheriting parent scopes
    and scope-local registrations. Nested calls and child tasks isolate membership
    changes. Membership is captured at entry; applications requiring a snapshot
    when scheduling a task can explicitly bind a native fork before scheduling.

    Yields:
        The NeMo Relay scope handle (has ``.uuid`` for ATIF correlation).

    Raises:
        ImportError: If ``nemo_relay`` is not installed.
    """
    relay = _require_relay()

    uninstall = install_nemo_relay(agent.event_manager)
    try:
        with (
            _relay_stack(),
            _method_scope(
                scope_name,
                relay.ScopeType.Agent,
            ) as handle,
        ):
            yield handle
    finally:
        uninstall()
