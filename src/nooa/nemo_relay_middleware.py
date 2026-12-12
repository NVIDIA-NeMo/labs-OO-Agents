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
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any

from nooa.llm.types import (
    Input,
    Instructions,
    LLMResponse,
    Output,
    Reasoning,
    Text,
    ToolCall,
    ToolResult,
)
from nooa.runtime.middleware import (
    MIDDLEWARE_AGENT_CALL,
    MIDDLEWARE_EXECUTE_PYTHON,
    MIDDLEWARE_LLM_CALL,
)

_logger = logging.getLogger(__name__)


def _output_message(turn: Output) -> dict[str, Any]:
    """The public OpenAI-shaped message of a model turn; no native data."""
    from nooa.llm_types import assistant_message

    text = "".join(part.text for part in turn.parts if isinstance(part, Text))
    reasoning = "".join(part.text for part in turn.parts if isinstance(part, Reasoning))
    calls = [part for part in turn.parts if isinstance(part, ToolCall)]
    return assistant_message(text, tool_calls=calls, reasoning=reasoning or None)


def _turn_messages(turn: Any) -> list[dict[str, Any]]:
    """The OpenAI-shaped JSON messages Relay sees for one turn.

    Media become their content blocks; the cache boundary (a hint) is not shown.
    """
    from nooa.runtime.media_capture import media_to_content_block

    if isinstance(turn, Instructions):
        return [{"role": "system", "content": turn.text}]
    if isinstance(turn, Output):
        return [_output_message(turn)]
    if not isinstance(turn, Input):
        return []
    messages: list[dict[str, Any]] = []
    pending: list[Any] = []

    def flush() -> None:
        if not pending:
            return
        if all(isinstance(part, str) for part in pending):
            messages.append({"role": "user", "content": "".join(pending)})
        else:
            blocks = [
                {"type": "text", "text": part}
                if isinstance(part, str)
                else media_to_content_block(part)
                for part in pending
            ]
            messages.append({"role": "user", "content": blocks})
        pending.clear()

    # A tool message carries text only (OpenAI chat), so the media of the tool
    # results follow them in one user message (a changed request gets them
    # back as media of the input, next to the results).
    tool_media: list[Any] = []
    for part in turn.parts:
        if isinstance(part, ToolResult):
            flush()
            content = part.content
            if not isinstance(content, str):
                tool_media.extend(item for item in content if not isinstance(item, str))
                content = "".join(item for item in content if isinstance(item, str))
            messages.append({"role": "tool", "tool_call_id": part.tool_call_id, "content": content})
        else:
            if tool_media:
                pending.extend(tool_media)
                tool_media.clear()
                flush()
            pending.append(part)
    pending.extend(tool_media)
    flush()
    return messages


def _project(turns: tuple[Any, ...]) -> tuple[list[dict[str, Any]], list[Any]]:
    """Relay's messages for ``turns``, and for each message the turn it came from."""
    messages: list[dict[str, Any]] = []
    sources: list[Any] = []
    for turn in turns:
        for message in _turn_messages(turn):
            messages.append(message)
            sources.append(turn)
    return messages, sources


def _message_turn(message: dict[str, Any]) -> Any:
    """A turn for one message a Relay intercept wrote (public fields only)."""
    from nooa.runtime.media_capture import content_block_to_media

    role = message.get("role")
    content = message.get("content")
    if role in ("system", "developer"):
        return Instructions(text=content if isinstance(content, str) else str(content or ""))
    if role == "tool":
        return Input(
            parts=(
                ToolResult(
                    tool_call_id=str(message.get("tool_call_id") or "relay_call"),
                    content=content if isinstance(content, str) else str(content or ""),
                ),
            )
        )
    if role == "assistant":
        parts: list[Any] = []
        if message.get("reasoning_content"):
            parts.append(Reasoning(text=str(message["reasoning_content"])))
        parts.append(Text(text=content if isinstance(content, str) else str(content or "")))
        for index, call in enumerate(message.get("tool_calls") or ()):
            function = call.get("function", {})
            parts.append(
                ToolCall(
                    id=str(call.get("id") or f"relay_call_{index}"),
                    name=str(function.get("name") or "unknown_tool"),
                    arguments=str(function.get("arguments") or "{}"),
                )
            )
        return Output(parts=tuple(parts))
    if isinstance(content, list):
        items: list[Any] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                items.append(str(block.get("text", "")))
            else:
                items.append(content_block_to_media(block))
        return Input(parts=tuple(items))
    return Input(parts=(content if isinstance(content, str) else str(content or ""),))


def _reconcile_turns(originals: tuple[Any, ...], public: list[Any]) -> tuple[Any, ...]:
    """The turns for the messages a Relay intercept returned.

    Unchanged messages give back the request's turns as they were. Otherwise
    only an unchanged model turn at the same position keeps its turn (with its
    provider data); every other message becomes a plain turn, and consecutive
    tool results and user messages join into one input. The cache boundary
    is dropped from a changed request (it is a hint only).
    """
    projected, sources = _project(originals)
    if public == projected:
        return originals
    turns: list[Any] = []
    for index, message in enumerate(public):
        source = sources[index] if index < len(sources) else None
        if isinstance(source, Output) and index < len(projected) and message == projected[index]:
            turns.append(source)
            continue
        if not isinstance(message, dict):
            continue
        turn = _message_turn(message)
        last = turns[-1] if turns else None
        if isinstance(turn, Input) and isinstance(last, Input):
            turns[-1] = Input(parts=(*last.parts, *turn.parts))
        else:
            turns.append(turn)
    return tuple(turns)


def _relay_response(response: LLMResponse, model_name: str = "") -> dict[str, Any]:
    """Project the response as the OpenAI chat completion that Relay's
    ``OpenAIChatCodec`` decodes."""
    # A returned reply is complete: a cut-off or refused one raises instead.
    calls = any(isinstance(part, ToolCall) for part in response.output.parts)
    choice: dict[str, Any] = {"index": 0, "finish_reason": "tool_calls" if calls else "stop"}
    message = _output_message(response.output)
    if message.get("content") or message.get("tool_calls") or message.get("reasoning_content"):
        choice["message"] = message
    result: dict[str, Any] = {"object": "chat.completion", "choices": [choice]}
    if model := response.model_name or model_name:
        result["model"] = model
    if response.usage is not None:
        usage = response.usage
        # A count the provider did not report (None) is left out, never sent as 0.
        counts: dict[str, Any] = {
            "prompt_tokens": usage.input_tokens,
            "completion_tokens": usage.output_tokens,
        }
        if usage.input_tokens is not None and usage.output_tokens is not None:
            counts["total_tokens"] = usage.input_tokens + usage.output_tokens
        if usage.cached_input_tokens is not None:
            counts["prompt_tokens_details"] = {"cached_tokens": usage.cached_input_tokens}
        if usage.reasoning_tokens is not None:
            counts["completion_tokens_details"] = {"reasoning_tokens": usage.reasoning_tokens}
        counts["cache_creation_input_tokens"] = usage.cache_write_input_tokens
        result["usage"] = {key: value for key, value in counts.items() if value is not None}
        if usage.cost_usd:
            result["usage"]["cost_usd"] = usage.cost_usd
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

# The ContextVar holding NeMo Relay's mutable ScopeStack. It is private
# upstream (not in ``nemo_relay.__all__``), so resolve it defensively: if a
# future release renames it we degrade to the old shared-stack behaviour —
# correct for sequential nesting, broken only for overlapping calls, which is
# exactly where we are today. ``tests/test_nemo_relay_middleware.py`` asserts
# the attribute still exists so an upstream rename fails in CI rather than
# silently reverting. See nemo_relay_agent_call_middleware for why it matters.
_SCOPE_STACK_VAR = getattr(nemo_relay, "_scope_stack_var", None) if _HAS_NEMO_RELAY else None

# Current NeMo Relay scope as ``(handle, owning asyncio task)``. Unlike the
# upstream ScopeStack this holds an *immutable* handle, so a child task that
# sets it cannot disturb its parent or its siblings.
_current_relay_scope: ContextVar[tuple[Any, Any] | None] = ContextVar(
    "_nooa_relay_scope", default=None
)

_INSTALL_MSG = (
    "nemo_relay is required for NeMo Relay integration. Install it with "
    "`uv sync --extra nemo-relay` (or `uv add nemo-relay`)."
)

# Tool execution args that NeMo Relay intercepts may modify.
_PROPAGATABLE_TOOL_PARAMS: frozenset[str] = frozenset({"timeout"})


def _extract_model_name(ctx: Any) -> str:
    """The provider model id of the LLM this call goes to, if available."""
    client = getattr(ctx, "client", None)
    if client is None:
        client = getattr(getattr(ctx, "agent", None), "_llm", None)
    return getattr(client, "model", "") or ""


# ---------------------------------------------------------------------------
# Middleware functions
# ---------------------------------------------------------------------------


async def nemo_relay_llm_middleware(
    ctx: LLMCallContext,
    nxt: LLMCallNext,
) -> LLMCallContext:
    """Route LLM calls through the NeMo Relay LLM pipeline.

    Relay sees the request as OpenAI-shaped JSON messages (public fields only,
    no provider data), wraps the call through ``nemo_relay.llm.execute()``,
    and the caller gets the original response. The JSON-serialized response
    is what flows through NeMo Relay guardrails and ATIF export. Messages a
    request intercept changes go back into the request's turns; model
    settings are fixed when the LLM is loaded, so intercepts can't change them.
    """
    assert nemo_relay is not None

    model_name = _extract_model_name(ctx)
    original_turns = ctx.request.turns
    messages, _ = _project(original_turns)
    # Tools are not sent: including a "tools" key in request.content triggers an
    # AttributeError ('dict' object has no attribute 'name') inside NeMo Relay's
    # native pipeline.
    request = LLMRequest({}, {"messages": messages})  # type: ignore[misc]

    captured_ctx: LLMCallContext | None = None

    async def _wrapper(req: Any) -> Any:
        nonlocal captured_ctx
        # Apply request intercept modifications back to ctx.
        # NeMo Relay request intercepts can transform the request (e.g. inject
        # system messages). The modified request is passed here as `req`; we
        # propagate its messages to ctx.request so the rest of the nooa
        # middleware chain (and the actual LLM call) sees them.
        if hasattr(req, "content") and isinstance(req.content, dict):
            intercepted_msgs = req.content.get("messages")
            if intercepted_msgs is not None:
                turns = _reconcile_turns(original_turns, list(intercepted_msgs))
                if turns is not original_turns:
                    ctx.request = ctx.request.model_copy(update={"turns": turns})
        # Call the rest of the middleware chain → eventually hits acall()
        captured_ctx = await nxt(ctx)
        # Return JSON to NeMo Relay (guardrails, events, ATIF).
        resp = captured_ctx.response
        if resp is None:
            return {}
        return _relay_response(resp, model_name)

    # Note: nemo_relay.llm.execute() returns the pre-guardrail response.
    # Sanitize-response guardrails transform data for NeMo Relay internals
    # (ATIF export, event subscribers) but the caller always receives
    # the original response.  Conditional-execution guardrails that
    # reject raise GuardrailRejected, which propagates naturally.
    # No request codec: with one, Relay rejects intercepts that change request.content.
    await nemo_relay.llm.execute(  # type: ignore[union-attr]
        model_name,
        request,
        _wrapper,
        model_name=model_name,
        response_codec=nemo_relay.codecs.OpenAIChatCodec(),  # type: ignore[union-attr]
    )

    if captured_ctx is not None:
        return captured_ctx
    # NeMo Relay guardrails blocked the LLM call (never invoked _wrapper).
    # Raise an explicit error instead of returning ctx without a response,
    # which would trigger a confusing generic RuntimeError downstream.
    raise RuntimeError(
        "NeMo Relay guardrail blocked the LLM call — the request was rejected "
        "before reaching the LLM. Check your NeMo Relay guardrail configuration."
    )


# Relay 0.9 re-raises a tool callback's exception as a new RuntimeError with this
# message and no cause, and wraps it the same way in each tool execution intercept
# it passes through.
_RELAY_RERAISE = "internal error: {}: {}"
_RELAY_WRAP = _RELAY_RERAISE.format("RuntimeError", "")


def _is_relay_reraise(error: Exception, reraise: str) -> bool:
    text = str(error)
    while text != reraise and text.startswith(_RELAY_WRAP):
        text = text.removeprefix(_RELAY_WRAP)
    return text == reraise


def _error_message(error: BaseException) -> str:
    try:
        message = str(error)
    except Exception:
        message = "<exception str() failed>"
    # Relay replaces lone surrogates, so its re-raise would no longer match.
    return message.encode(errors="backslashreplace").decode()


async def nemo_relay_tool_middleware(
    ctx: ExecutePythonContext,
    nxt: ExecutePythonNext,
) -> ExecutePythonContext:
    """Route code execution through the NeMo Relay tool pipeline.

    Extracts the meaningful return value from ``ExecutionResult``, serializes
    it via ``BestEffortAnyCodec`` for NeMo Relay inspection, and returns the
    original ``ExecutionResult`` to the caller.
    """
    assert nemo_relay is not None

    args = {
        "code": ctx.code,
        **{k: v for k, v in ctx.params.items() if k in _PROPAGATABLE_TOOL_PARAMS},
    }
    codec = nemo_relay.typed.BestEffortAnyCodec()  # type: ignore[union-attr]

    captured_ctx: ExecutePythonContext | None = None
    reraise: str | None = None

    async def _wrapper(inner_args: Any) -> Any:
        nonlocal captured_ctx, reraise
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
        if result is None:
            return nemo_relay.ToolExecutionResult(codec.to_json(None))  # type: ignore[union-attr]
        if result.error is not None:
            # Relay ends the span as an error only if this callback raises.
            name, message = type(result.error).__name__, _error_message(result.error)
            reraise = _RELAY_RERAISE.format(name, message)
            raise type(name, (Exception,), {})(message)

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

        return nemo_relay.ToolExecutionResult(codec.to_json(rv))  # type: ignore[union-attr]

    # Note: nemo_relay.tools.execute() returns the pre-guardrail result.
    # Sanitize-response guardrails transform data for NeMo Relay internals
    # (ATIF export, event subscribers) but the caller always receives
    # the original result.  Conditional-execution guardrails that reject
    # raise GuardrailRejected, which propagates naturally.
    # Only a model's call id: NOOA's own prefill cells (``prefill_*``) answer no call.
    call_id = ctx.params.get("tool_call_id")
    if isinstance(call_id, str) and call_id.startswith("prefill_"):
        call_id = None
    try:
        await nemo_relay.tools.execute(  # type: ignore[union-attr]
            "execute_python", args, _wrapper, tool_call_id=call_id
        )
    except Exception as error:
        if reraise is None or not _is_relay_reraise(error, reraise):
            raise

    if captured_ctx is not None:
        return captured_ctx
    # NeMo Relay guardrails blocked code execution (never invoked _wrapper).
    raise RuntimeError(
        "NeMo Relay guardrail blocked code execution — the request was rejected "
        "before running. Check your NeMo Relay guardrail configuration."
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

    Concurrency
    -----------
    NeMo Relay keeps a single mutable LIFO scope stack in a ContextVar, and
    child asyncio tasks inherit it *by reference*.  Two agent calls that
    overlap in time (e.g. ``asyncio.gather(self.a(), self.b())`` in generated
    code) therefore interleave their pushes on one stack, and whichever
    finishes first cannot pop — ``pop()`` rejects any handle that is not on
    top.  The stack is then permanently desynchronised: scopes never emit end
    events, later scopes reparent under the leaked one, and the root pop
    raises out of :func:`nemo_relay_scope`.

    The fix is to give a concurrently-dispatched call its own scope stack, so
    its pushes and pops can never interleave with a sibling's.  Parent linkage
    survives isolation because ``scope.push(handle=...)`` accepts an explicit
    parent handle from another stack.  A call that runs in the *same* task as
    its parent keeps the shared stack — sequential nesting is already correct,
    and staying on the shared stack preserves ``scope_local`` registrations
    made on ancestor scopes.

    Known limitation: a concurrently-dispatched call runs on its own stack, so
    ``nemo_relay.scope_local`` registrations made on an *ancestor* scope do not
    apply to it.  Global guardrails/intercepts/subscribers are unaffected, as
    are scope-locals registered on the call's own scope.  Overlapping calls
    previously corrupted the stack outright, so this is strictly an
    improvement, but it is a real behavioural difference worth knowing.
    """
    assert nemo_relay is not None

    prev = _current_relay_scope.get()
    if prev is None:
        # install_nemo_relay() used without nemo_relay_scope(): adopt whatever
        # scope is currently active as the parent.
        parent, owner_task = _ambient_handle(), None
    else:
        parent, owner_task = prev

    task = asyncio.current_task()
    stack_token = None
    if owner_task is not task and _SCOPE_STACK_VAR is not None:
        # Concurrent sibling — isolate its stack so pops stay in order.
        stack_token = _SCOPE_STACK_VAR.set(nemo_relay.create_scope_stack())  # type: ignore[union-attr]

    scope_name = f"{type(ctx.agent).__name__}.{ctx.method_name}"
    handle = nemo_relay.scope.push(  # type: ignore[union-attr]
        scope_name, nemo_relay.ScopeType.Function, handle=parent
    )
    token = _current_relay_scope.set((handle, task))
    try:
        return await nxt(ctx)
    finally:
        try:
            _current_relay_scope.reset(token)
        except ValueError:
            # Token created in a different Context (manual __aenter__/__aexit__
            # across a task boundary). Fall back to restoring the value.
            _current_relay_scope.set(prev)
        try:
            nemo_relay.scope.pop(handle)  # type: ignore[union-attr]
        except Exception:
            # With per-task isolation this is genuinely exceptional — it means
            # the stack is out of sync, so log loudly rather than hiding it.
            _logger.warning(
                "nemo_relay_agent_call_middleware: scope.pop() failed for %r; "
                "the NeMo Relay scope stack may be out of sync",
                scope_name,
                exc_info=True,
            )
        # Must happen AFTER the pop: restoring the stack var first makes the
        # handle unreachable and the pop fails with "scope handle not found".
        if stack_token is not None and _SCOPE_STACK_VAR is not None:
            _SCOPE_STACK_VAR.reset(stack_token)


# ---------------------------------------------------------------------------
# Install / uninstall helpers
# ---------------------------------------------------------------------------


def install_nemo_relay(event_manager: EventManager) -> Callable[[], None]:
    """Register NeMo Relay middleware on an event manager.

    Returns an uninstall function that removes all three middleware.

    Raises:
        ImportError: If ``nemo_relay`` is not installed.
    """
    if not _HAS_NEMO_RELAY:
        raise ImportError(_INSTALL_MSG)

    unsub_agent = event_manager.intercept(MIDDLEWARE_AGENT_CALL, nemo_relay_agent_call_middleware)
    unsub_llm = event_manager.intercept(MIDDLEWARE_LLM_CALL, nemo_relay_llm_middleware)
    unsub_exec = event_manager.intercept(MIDDLEWARE_EXECUTE_PYTHON, nemo_relay_tool_middleware)

    def uninstall() -> None:
        unsub_agent()
        unsub_llm()
        unsub_exec()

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

    Yields:
        The NeMo Relay scope handle (has ``.uuid`` for ATIF correlation).

    Raises:
        ImportError: If ``nemo_relay`` is not installed.
    """
    if not _HAS_NEMO_RELAY:
        raise ImportError(_INSTALL_MSG)

    uninstall = install_nemo_relay(agent.event_manager)
    try:
        with nemo_relay.scope.scope(  # type: ignore[union-attr]
            scope_name,
            nemo_relay.ScopeType.Agent,  # type: ignore[union-attr]
        ) as handle:
            # Seed the root so agent calls parent off it explicitly rather than
            # off whatever happens to be on top of the shared stack.  The pop
            # of this scope is deliberately NOT guarded: with per-task stack
            # isolation it can only fail if the stack is genuinely corrupt, and
            # that must surface rather than leave every later trace misrooted.
            token = _current_relay_scope.set((handle, asyncio.current_task()))
            try:
                yield handle
            finally:
                try:
                    _current_relay_scope.reset(token)
                except ValueError:
                    _current_relay_scope.set(None)
    finally:
        uninstall()
