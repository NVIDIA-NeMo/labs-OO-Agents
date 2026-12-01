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
    Use Relay LLM sanitize-response guardrails to redact output before response
    decoding. A scope-end event sanitizer runs later and must redact both the
    raw ``data.choices[0].message`` and ``category_profile.annotated_response``.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from functools import cache
from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING, Any

from packaging.specifiers import SpecifierSet
from packaging.version import InvalidVersion, Version

from nooa._relay_atif import export_nemo_relay_atif as export_nemo_relay_atif
from nooa._relay_telemetry import inspection_snapshot
from nooa.llm_types import CacheBoundary, LLMResponse
from nooa.runtime.middleware import (
    MIDDLEWARE_AGENT_CALL,
    MIDDLEWARE_EXECUTE_PYTHON,
    MIDDLEWARE_LLM_CALL,
)

_logger = logging.getLogger(__name__)


def _reconcile_messages(originals, public):
    """Only unchanged JSON entries at the same position recover their turn.

    Insertions/deletions conservatively demote shifted turns to portable dicts.
    No native fields cross the relay's JSON boundary.
    """
    return [
        originals[index]
        if index < len(originals)
        and isinstance(originals[index], (LLMResponse, CacheBoundary))
        and message == originals[index].public_message()
        else message
        for index, message in enumerate(public)
    ]


def _relay_response(response: LLMResponse, model_name: str = "") -> dict[str, Any]:
    """Project a bounded OpenAI chat completion for Relay's response codec."""
    result: dict[str, Any] = {"object": "chat.completion"}
    if model := response.model_name or model_name:
        result["model"] = model
    if response.usage is not None:
        result["usage"] = {
            "prompt_tokens": response.usage.input_tokens,
            "completion_tokens": response.usage.output_tokens,
            "total_tokens": response.usage.total_tokens,
            "prompt_tokens_details": {"cached_tokens": response.usage.cached_input_tokens},
            "completion_tokens_details": {"reasoning_tokens": response.usage.reasoning_tokens},
            "cache_creation_input_tokens": response.usage.cache_write_input_tokens,
        }
        if response.usage.cost_usd:
            result["usage"]["cost_usd"] = response.usage.cost_usd
    choice: dict[str, Any] = {"index": 0, "finish_reason": response.finish_reason}
    if response.content or response.tool_calls or response.reasoning:
        message = response.public_message()
        choice["message"] = {
            **{key: message[key] for key in ("role", "tool_calls") if key in message},
            **message,
        }
    result["choices"] = [choice]
    return result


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

# Immutable parent identity and stack ownership are copied into child contexts.
# Only the owning task may reuse a mutable stack; children must isolate theirs.
_current_relay_scope: ContextVar[Any] = ContextVar("_nooa_relay_scope", default=None)


@dataclass(frozen=True)
class _RelayContext:
    owner: asyncio.Task[Any] | None
    propagation: Any


_relay_context: ContextVar[_RelayContext | None] = ContextVar("_nooa_relay_context", default=None)


def _reset_scope(token, previous) -> None:
    try:
        _current_relay_scope.reset(token)
    except ValueError:
        _current_relay_scope.set(previous)
        _logger.warning(
            "NeMo Relay context reset failed for scope %s; telemetry may be incomplete",
            getattr(previous, "uuid", None),
        )


@contextmanager
def _relay_stack() -> Iterator[None]:
    assert nemo_relay is not None
    task = asyncio.current_task()
    previous_context = _relay_context.get()
    if task is not None and previous_context is not None and previous_context.owner is task:
        # Sequential nesting keeps ancestor scope-local policies and subscribers.
        yield
        return
    propagation = (
        previous_context.propagation
        if previous_context is not None
        else nemo_relay.capture_propagation_context()
    )
    stack = nemo_relay.create_scope_stack_from_propagation(propagation)
    binding = nemo_relay.use_scope_stack(stack)
    binding.__enter__()
    owner_token = _relay_context.set(_RelayContext(task, propagation))
    try:
        yield
    finally:
        try:
            _relay_context.reset(owner_token)
        except ValueError:
            _relay_context.set(previous_context)
        try:
            binding.__exit__(None, None, None)
        except Exception:
            _logger.warning(
                "NeMo Relay stack binding exit failed for stack %s; telemetry may be incomplete",
                id(stack),
            )


@contextmanager
def _method_scope(name: str, scope_type: Any, parent: Any = None) -> Iterator[Any]:
    """Record status without copying exception text or masking method outcomes."""
    assert nemo_relay is not None
    handle = nemo_relay.scope.push(name, scope_type, handle=parent)
    status = "OK"
    context_token = None
    previous_context = _relay_context.get()
    try:
        context_token = _relay_context.set(
            _RelayContext(asyncio.current_task(), nemo_relay.capture_propagation_context())
        )
        yield handle
    except asyncio.CancelledError:
        status = "UNSET"
        raise
    except BaseException:
        status = "ERROR"
        raise
    finally:
        if context_token is not None:
            try:
                _relay_context.reset(context_token)
            except ValueError:
                _relay_context.set(previous_context)
        try:
            nemo_relay.scope.pop(handle, metadata={"otel.status_code": status})
        except Exception:
            _logger.warning(
                "NeMo Relay pop failed for %s (%s); telemetry may be incomplete", name, handle.uuid
            )


_INSTALL_MSG = (
    "nemo_relay is required for NeMo Relay integration. Install it with "
    "`uv sync --extra nemo-relay` (or `uv add nemo-relay`)."
)


def _require_relay() -> None:
    if not _HAS_NEMO_RELAY:
        raise ImportError(_INSTALL_MSG)
    _check_relay_version()


@cache
def _check_relay_version() -> None:
    """Validate once per process; installing packages requires a restart."""
    try:
        installed = version("nemo-relay")
    except PackageNotFoundError:
        raise ImportError(_INSTALL_MSG) from None
    try:
        supported = SpecifierSet(">=0.11.2,<0.12").contains(Version(installed), prereleases=False)
    except InvalidVersion:
        supported = False
    if not supported:
        raise ImportError(
            f"NOOA requires nemo-relay >=0.11.2,<0.12; found {installed}. " + _INSTALL_MSG
        )


# Keys stripped from params before exposing to NeMo Relay guardrails/events.
_SENSITIVE_KEYS: frozenset[str] = frozenset({"api_key", "api_base", "base_url"})

# Keys that hold non-JSON-serializable objects (Tool instances, Pydantic models).
# These are converted or removed before constructing LLMRequest.
_NON_SERIALIZABLE_KEYS: frozenset[str] = frozenset({"tools", "output_model"})

# Keys from LLMRequest.content that map directly to ctx.params.
# If a NeMo Relay request intercept modifies these, we propagate them.
# NOTE: "tools" is intentionally excluded — they are non-serializable Tool
# instances and must not be overwritten with JSON from the Rust boundary.
_PROPAGATABLE_LLM_PARAMS: frozenset[str] = frozenset(
    {
        "temperature",
        "top_p",
        "max_tokens",
        "stop",
        "frequency_penalty",
        "presence_penalty",
        "seed",
    }
)

# Tool execution args that NeMo Relay intercepts may modify.
_PROPAGATABLE_TOOL_PARAMS: frozenset[str] = frozenset({"timeout"})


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


async def nemo_relay_llm_middleware(
    ctx: LLMCallContext,
    nxt: LLMCallNext,
) -> LLMCallContext:
    """Route LLM calls through the NeMo Relay LLM pipeline.

    Strips sensitive keys, wraps the call through ``nemo_relay.llm.execute()``,
    and returns the original ``LLMResponse`` to the caller.  The JSON-serialized
    response is what flows through NeMo Relay guardrails and ATIF export.
    """
    _require_relay()
    assert nemo_relay is not None

    # Method-level overrides live on the effective client, not agent._llm.
    model_name = ctx.client.model if ctx.client is not None else _extract_model_name(ctx.agent)
    safe_params = {
        k: v
        for k, v in ctx.params.items()
        if k not in _SENSITIVE_KEYS and k not in _NON_SERIALIZABLE_KEYS
    }
    original_messages = list(ctx.messages)
    safe_params["messages"] = [
        dict(message) if isinstance(message, (LLMResponse, CacheBoundary)) else message
        for message in original_messages
    ]
    # Tools are excluded via _NON_SERIALIZABLE_KEYS.  Do NOT re-add them:
    # including a "tools" key in request.content triggers an AttributeError
    # ('dict' object has no attribute 'name') inside NeMo Relay's native pipeline.
    # The old hooks-based integration avoided this because it intercepted at
    # unifiedllm's layer, where api_params never contained a tools key.
    request = LLMRequest({}, safe_params)  # type: ignore[misc]

    captured_ctx: LLMCallContext | None = None

    async def _wrapper(req: Any) -> Any:
        nonlocal captured_ctx
        assert nemo_relay is not None
        # Apply request intercept modifications back to ctx.
        # NeMo Relay request intercepts can transform the LLMRequest (e.g. inject
        # system messages, modify headers).  The modified request is passed
        # here as `req`; we must propagate those changes to ctx so the rest
        # of the nooa middleware chain (and the actual LLM call) sees them.
        if hasattr(req, "content") and isinstance(req.content, dict):
            intercepted = req.content
            intercepted_msgs = intercepted.get("messages")
            if intercepted_msgs is not None:
                ctx.messages = _reconcile_messages(original_messages, intercepted_msgs)
            # Propagate any supported param changes from the intercept.
            for key in _PROPAGATABLE_LLM_PARAMS:
                if key in intercepted:
                    ctx.params[key] = intercepted[key]
        # Call the rest of the middleware chain → eventually hits acall()
        captured_ctx = await nxt(ctx)
        # Return JSON to NeMo Relay (guardrails, events, ATIF).
        resp = captured_ctx.response
        if resp is None:
            return {}
        data, attributes = inspection_snapshot(_relay_response(resp, model_name))
        if isinstance(data, dict) and attributes["nooa.output.preview.incomplete"]:
            data.update(attributes)
        return data

    # Note: nemo_relay.llm.execute() returns the pre-guardrail response.
    # Sanitize-response guardrails transform data for NeMo Relay internals
    # (ATIF export, event subscribers) but the caller always receives
    # the original response.  Conditional-execution guardrails that
    # reject raise GuardrailRejected, which propagates naturally.
    from nooa._relay_callback import execute_callback

    execute = nemo_relay.llm.execute
    response_codec = nemo_relay.codecs.OpenAIChatCodec()
    await execute_callback(
        lambda callback: execute(
            model_name,
            request,
            callback,
            model_name=model_name,
            response_codec=response_codec,
        ),
        _wrapper,
    )

    if captured_ctx is not None:
        return captured_ctx
    # An execution intercept/cache bypassed NOOA (never invoked _wrapper).
    # Raise an explicit error instead of returning ctx without a response,
    # which would trigger a confusing generic RuntimeError downstream.
    raise RuntimeError(
        "NeMo Relay short-circuited the LLM call. NOOA does not support cached or "
        "replacement responses; disable response caching/execution short circuits."
    )


async def nemo_relay_tool_middleware(
    ctx: ExecutePythonContext,
    nxt: ExecutePythonNext,
) -> ExecutePythonContext:
    """Route code execution through the NeMo Relay tool pipeline.

    Capture a bounded inspection snapshot of the meaningful return value.
    The original ``ExecutionResult`` still reaches the caller unchanged.
    """
    _require_relay()
    assert nemo_relay is not None

    args = {
        "code": ctx.code,
        **{k: v for k, v in ctx.params.items() if k in _PROPAGATABLE_TOOL_PARAMS},
    }

    captured_ctx: ExecutePythonContext | None = None

    async def _wrapper(inner_args: Any) -> Any:
        nonlocal captured_ctx
        assert nemo_relay is not None
        # Apply request intercept modifications back to ctx.
        # NeMo Relay tool request intercepts can transform args (e.g. rewrite code,
        # modify timeout).  The modified args are passed here as `inner_args`;
        # we must propagate changes to ctx so the actual execution sees them.
        if isinstance(inner_args, dict):
            if "code" in inner_args:
                ctx.code = inner_args["code"]
            for key in _PROPAGATABLE_TOOL_PARAMS:
                if key in inner_args:
                    ctx.params[key] = inner_args[key]
        # Call the rest of the middleware chain → eventually executes code
        captured_ctx = await nxt(ctx)
        result = captured_ctx.result
        # Extract meaningful return value (returned_value > signal > stdout)
        from nooa.events import _NO_RETURN

        rv = getattr(result, "returned_value", _NO_RETURN)
        if rv is _NO_RETURN:
            sig = getattr(result, "signal", None)
            if sig is not None:
                sig_data = getattr(sig, "result", None)
                if isinstance(sig_data, dict) and "result" in sig_data:
                    rv = sig_data["result"]
                else:
                    rv = None
            else:
                rv = getattr(result, "stdout", None) or None

        error = getattr(result, "error", None)
        cancelled = getattr(result, "cancelled", False)
        if error is not None:
            rv = error
        elif cancelled:
            rv = "Execution cancelled"
        # Keep the legacy value shape for bounded inspection JSON. Display
        # formatting happens only after response/event sanitizers, at export.
        data, attributes = inspection_snapshot(rv)
        # Response sanitizers do not see annotations. Avoid retaining private
        # mapping keys there after a sanitizer replaces the visible result.
        attributes["nooa.output.preview.paths"] = (
            [""] if attributes["nooa.output.preview.incomplete"] else []
        )
        return nemo_relay.ToolExecutionResult(
            data, annotation={"is_error": error is not None or bool(cancelled), **attributes}
        )

    # Note: nemo_relay.tools.execute() returns the pre-guardrail result.
    # Sanitize-response guardrails transform data for NeMo Relay internals
    # (ATIF export, event subscribers) but the caller always receives
    # the original result.  Conditional-execution guardrails that reject
    # raise GuardrailRejected, which propagates naturally.
    from nooa._relay_callback import execute_callback

    execute = nemo_relay.tools.execute
    call_id = ctx.params.get("tool_call_id") or None
    if isinstance(call_id, str) and call_id.startswith("prefill_"):
        call_id = None
    await execute_callback(
        lambda callback: execute("execute_python", args, callback, tool_call_id=call_id),
        _wrapper,
    )

    if captured_ctx is not None:
        return captured_ctx
    # An execution intercept/cache bypassed NOOA (never invoked _wrapper).
    raise RuntimeError(
        "NeMo Relay short-circuited Python execution. NOOA does not support cached or "
        "replacement execution results; disable response caching/execution short circuits."
    )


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

    prev = _current_relay_scope.get()
    if prev is None:
        # install_nemo_relay() used without nemo_relay_scope(): adopt whatever
        # scope is currently active as the parent.
        parent = _ambient_handle()
    else:
        parent = prev

    scope_name = f"{type(ctx.agent).__name__}.{ctx.method_name}"
    with (
        _relay_stack(),
        _method_scope(  # type: ignore[union-attr]
            scope_name, nemo_relay.ScopeType.Function, parent=parent
        ) as handle,
    ):
        token = _current_relay_scope.set(handle)
        try:
            return await nxt(ctx)
        finally:
            _reset_scope(token, prev)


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
    previous = _current_relay_scope.get()
    try:
        with (
            _relay_stack(),
            _method_scope(  # type: ignore[union-attr]
                scope_name,
                nemo_relay.ScopeType.Agent,  # type: ignore[union-attr]
            ) as handle,
        ):
            token = _current_relay_scope.set(handle)
            try:
                yield handle
            finally:
                _reset_scope(token, previous)
    finally:
        uninstall()
