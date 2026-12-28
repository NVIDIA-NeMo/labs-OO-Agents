# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Hook-based instrumentation for nooa.

Provides optional callbacks at key execution points, enabling external
instrumentation (OpenTelemetry, logging, etc.) without coupling to core runtime.

Design principles:
- Protocol-based (type-safe, no runtime dependencies)
- Context objects passed between before/after pairs
- Simple types only (no OpenTelemetry imports in core)
- Fast context variable lookup (<1% overhead when not installed)

Usage:
    from nooa.runtime.hooks import set_hooks, get_hooks, InstrumentationHooks

    class MyHooks:
        def before_agent_call(self, agent, method_name, args, kwargs, call_id, parent_call_id):
            return {"start_time": time.time()}

        def after_agent_call(self, agent, method_name, result, exception, context):
            elapsed = time.time() - context["start_time"]
            print(f"{method_name} took {elapsed:.2f}s")
        # ... implement other hooks

    set_hooks(MyHooks())
"""

import asyncio
import logging
import sys
import time
from collections.abc import Iterator
from contextlib import AbstractContextManager, contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)


@runtime_checkable
class AgentCallContextActivator(Protocol):
    """Optional hook extension for methods that suspend and later resume."""

    def activate_agent_call(self, context: Any) -> AbstractContextManager[None]:
        """Restore the native tracing context represented by ``context``."""
        ...


@runtime_checkable
class InstrumentationHooks(Protocol):
    """Optional instrumentation hooks for nooa operations.

    All hook methods are called defensively - exceptions in hooks
    never affect agent execution.

    The context object returned by before_* methods is passed to the
    corresponding after_* method, enabling stateful instrumentation
    (span tracking, timing, etc.) without globals.
    """

    def before_agent_call(
        self,
        agent: Any,
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        call_id: str,
        parent_call_id: str | None,
        **extra_kwargs: Any,
    ) -> Any:
        """Called before @strategy method execution.

        Args:
            agent: Agent instance
            method_name: Name of the method being called
            args: Positional arguments
            kwargs: Keyword arguments
            call_id: Unique ID for this call
            parent_call_id: Parent call ID (if nested), or None
            **extra_kwargs: Additional context for trace correlation

        Returns:
            Context object passed to after_agent_call
        """
        ...

    def after_agent_call(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        **kwargs: Any,
    ) -> None:
        """Called after @strategy method completes.

        Args:
            agent: Agent instance
            method_name: Name of the method that was called
            result: Return value (if successful)
            exception: Exception (if failed)
            context: Context object from before_agent_call, or ``None``
                     when middleware short-circuits before ``before_agent_call``
                     has a chance to run.
            **kwargs: Additional context for trace correlation
        """
        ...

    def before_generation(
        self,
        agent: Any,
        method_name: str,
        strategy: str,
        generation_id: str,
        parent_generation_id: str | None,
        **kwargs: Any,
    ) -> Any:
        """Called before LLM generation session.

        Args:
            agent: Agent instance
            method_name: Name of the method being generated
            strategy: Strategy name (e.g., "PurePythonStrategy")
            generation_id: Unique ID for this generation session
            parent_generation_id: Parent generation ID (if nested), or None
            **kwargs: Additional context for trace correlation

        Returns:
            Context object passed to after_generation
        """
        ...

    def after_generation(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        generation_id: str,
        **kwargs: Any,
    ) -> None:
        """Called after LLM generation completes.

        Args:
            agent: Agent instance
            method_name: Name of the method that was generated
            result: Return value (if successful)
            exception: Exception (if failed)
            context: Context object from before_generation
            generation_id: Generation session ID
            **kwargs: Additional context for trace correlation
        """
        ...

    def before_code_execution(
        self,
        agent: Any,
        code: str,
        execution_id: str,
        generation_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Called before executing generated code.

        Args:
            agent: Agent instance
            code: Python code to execute
            execution_id: Unique ID for this execution
            generation_id: ID of the generation session this execution belongs to
            **kwargs: Additional context (e.g., tool_call_id for trace correlation)

        Returns:
            Context object passed to after_code_execution
        """
        ...

    def after_code_execution(
        self,
        agent: Any,
        code: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        execution_id: str,
        **kwargs: Any,
    ) -> None:
        """Called after code execution completes.

        Args:
            agent: Agent instance
            code: Python code that was executed
            result: Return value (if successful)
            exception: Exception (if failed)
            context: Context object from before_code_execution
            execution_id: Execution ID
            **kwargs: Additional context (e.g., tool_call_id for trace correlation)
        """
        ...

    def before_method_invocation(
        self,
        agent: Any,
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        invocation_id: str,
        **extra_kwargs: Any,
    ) -> Any:
        """Called before invoking a generated method.

        This is called when the generated method is actually invoked with arguments,
        after it has been defined via code_execution.

        Args:
            agent: Agent instance
            method_name: Name of the method being invoked
            args: Positional arguments to the method
            kwargs: Keyword arguments to the method
            invocation_id: Unique ID for this invocation
            **extra_kwargs: Additional context for trace correlation

        Returns:
            Context object passed to after_method_invocation
        """
        ...

    def after_method_invocation(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        invocation_id: str,
        **kwargs: Any,
    ) -> None:
        """Called after method invocation completes.

        Args:
            agent: Agent instance
            method_name: Name of the method that was invoked
            result: Return value (if successful)
            exception: Exception (if failed)
            context: Context object from before_method_invocation
            invocation_id: Invocation ID
            **kwargs: Additional context for trace correlation
        """
        ...

    def before_tool_execution(
        self,
        agent: Any,
        tool_name: str,
        arguments: dict[str, Any],
        execution_id: str,
        generation_id: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Called before executing a tool (other than code execution).

        This is used for tools like return_result, or any custom tools
        that are not Python code execution.

        Args:
            agent: Agent instance
            tool_name: Name of the tool being executed (e.g., "return_result")
            arguments: Tool arguments as a dictionary
            execution_id: Unique ID for this execution
            generation_id: ID of the generation session this execution belongs to
            **kwargs: Additional context (e.g., tool_call_id for trace correlation)

        Returns:
            Context object passed to after_tool_execution
        """
        ...

    def after_tool_execution(
        self,
        agent: Any,
        tool_name: str,
        arguments: dict[str, Any],
        result: Any,
        exception: BaseException | None,
        context: Any,
        execution_id: str,
        **kwargs: Any,
    ) -> None:
        """Called after tool execution completes.

        Args:
            agent: Agent instance
            tool_name: Name of the tool that was executed
            arguments: Tool arguments that were passed
            result: Return value (if successful)
            exception: Exception (if failed)
            context: Context object from before_tool_execution
            execution_id: Execution ID
            **kwargs: Additional context (e.g., tool_call_id for trace correlation)
        """
        ...

    def on_messages_built(
        self,
        agent: Any,
        method_name: str,
        messages: list[dict[str, Any]],
        generation_id: str,
        **kwargs: Any,
    ) -> None:
        """Called after messages are built, before LLM call.

        Captures the rendered message list for tracing (e.g., system message
        snapshots). This is a point-in-time observation, not a before/after pair.

        Args:
            agent: Agent instance
            method_name: Name of the method being generated
            messages: The rendered messages list (OpenAI format)
            generation_id: ID of the current generation session
            **kwargs: Additional context
        """
        ...


def call_on_llm_call(**kwargs: Any) -> None:
    """Notify the installed hooks of one finished LLM call (success or failure).

    ``on_llm_call`` is an optional hook, outside :class:`InstrumentationHooks`
    so existing implementations stay conforming: hooks that do not define it
    are skipped. It is a point-in-time observation after the call returns,
    like ``on_messages_built``, called with ``agent``, ``method_name``,
    ``generation_id``, ``start_time_ns``/``end_time_ns`` (``time.time_ns()``),
    ``response`` (the ``LLMResponse``, or ``None`` on failure),
    ``exception_type`` (class name on failure), ``turn_number``, ``strategy``,
    ``llm_client`` and ``purpose`` (``""`` for an agent turn, ``"compaction"``
    for a summary call). Callers use :class:`LLMCallObservation`.
    """
    hooks = get_hooks()
    callback = getattr(hooks, "on_llm_call", None) if hooks else None
    if callback is None:
        return
    t0 = time.perf_counter()
    try:
        callback(**kwargs)
    except (Exception, asyncio.CancelledError):
        logger.warning("Hook on_llm_call failed", exc_info=True)
    finally:
        _record_tracing_overhead(time.perf_counter() - t0)


# Why an LLM call is made, for observers: "" for an agent's own turn,
# "compaction" for a summarizer's call that compacts the agent's history.
_llm_call_purpose_var: ContextVar[str] = ContextVar("llm_call_purpose", default="")


@contextmanager
def llm_call_purpose(purpose: str) -> Iterator[None]:
    """Mark the LLM calls made in this context (``on_llm_call``'s ``purpose``)."""
    token = _llm_call_purpose_var.set(purpose)
    try:
        yield
    finally:
        _llm_call_purpose_var.reset(token)


class LLMCallObservation:
    """One logical LLM call reported to ``on_llm_call``: ``start()``, then ``finish()`` once.

    Shared by every caller that sends a model request on an agent's behalf so
    their observations carry the same fields: ``agent``, ``method_name``,
    ``generation_id``, timing, ``response`` or ``exception_type``, ``llm_client``,
    and ``purpose`` (default: the one set by :func:`llm_call_purpose`).
    Additional keyword arguments are passed through to the hook.
    """

    def __init__(
        self,
        *,
        agent: Any,
        method_name: str,
        generation_id: str = "",
        llm_client: Any = None,
        purpose: str | None = None,
        **extra: Any,
    ) -> None:
        self.meta: dict[str, Any] = {
            "agent": agent,
            "method_name": method_name,
            "generation_id": generation_id,
            "llm_client": llm_client,
            "purpose": _llm_call_purpose_var.get() if purpose is None else purpose,
            **extra,
        }
        self.start_time_ns = time.time_ns()
        self.finished = False

    def start(self) -> None:
        """Start (or restart) the call's clock."""
        self.start_time_ns = time.time_ns()

    def finish(self, response: Any = None, exception_type: str | None = None) -> None:
        """Report the call once, with its response or the failure's exception type."""
        if self.finished:
            return
        self.finished = True
        call_on_llm_call(
            **self.meta,
            start_time_ns=self.start_time_ns,
            end_time_ns=time.time_ns(),
            response=response,
            exception_type=exception_type,
        )


def call_on_trace_event(**kwargs: Any) -> None:
    """Notify the installed hooks of a recorded event worth showing in a trace.

    ``on_trace_event`` is optional, like ``on_llm_call``: hooks without it are
    skipped. Called with ``event`` (the ``EventBase``), ``name`` (the trace
    event name) and ``attributes`` (flat str/bool/int/float values or lists
    of them). A point-in-time observation; it never affects execution.
    """
    hooks = get_hooks()
    callback = getattr(hooks, "on_trace_event", None) if hooks else None
    if callback is None:
        return
    t0 = time.perf_counter()
    try:
        callback(**kwargs)
    except (Exception, asyncio.CancelledError):
        logger.warning("Hook on_trace_event failed", exc_info=True)
    finally:
        _record_tracing_overhead(time.perf_counter() - t0)


# Global hooks storage using context variable
# This allows different hooks per async context (e.g., testing)
_instrumentation_hooks_var: ContextVar[InstrumentationHooks | None] = ContextVar(
    "instrumentation_hooks", default=None
)


def set_hooks(hooks: InstrumentationHooks | None) -> None:
    """Install or remove instrumentation hooks.

    Args:
        hooks: InstrumentationHooks implementation, or None to remove

    Example:
        from nooa.runtime.hooks import set_hooks

        # Install hooks
        set_hooks(MyOpenTelemetryHooks())

        # Remove hooks
        set_hooks(None)
    """
    _instrumentation_hooks_var.set(hooks)


def get_hooks() -> InstrumentationHooks | None:
    """Get current instrumentation hooks.

    Returns:
        Current InstrumentationHooks implementation, or None if not installed

    Note:
        This is a fast context variable lookup with <1% overhead.
    """
    return _instrumentation_hooks_var.get()


@dataclass(frozen=True, slots=True)
class _OwnedHookContext:
    owner: InstrumentationHooks
    child: Any


@dataclass(frozen=True, slots=True)
class _CompositeHookContext:
    owner: "CompositeInstrumentationHooks"
    children: tuple[Any, ...]


class CompositeInstrumentationHooks:
    """Dispatch instrumentation callbacks to multiple independent hooks.

    Before callbacks return one context per child. Matching after callbacks
    receive only their child's context. A failing child is isolated so it cannot
    prevent the remaining observers from seeing the lifecycle event.
    """

    def __init__(self, *hooks: InstrumentationHooks) -> None:
        self.hooks = hooks

    def _before(self, hook_name: str, **kwargs: Any) -> _CompositeHookContext:
        contexts: list[Any] = []
        for hook in self.hooks:
            try:
                contexts.append(getattr(hook, hook_name)(**kwargs))
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook %s failed", hook_name, exc_info=True)
                contexts.append(None)
        return _CompositeHookContext(self, tuple(contexts))

    def _after(self, hook_name: str, context: Any, **kwargs: Any) -> None:
        contexts = (
            context.children
            if isinstance(context, _CompositeHookContext) and context.owner is self
            else ()
        )
        for index, hook in enumerate(self.hooks):
            try:
                child_context = contexts[index] if index < len(contexts) else None
                getattr(hook, hook_name)(context=child_context, **kwargs)
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook %s failed", hook_name, exc_info=True)

    @contextmanager
    def activate_agent_call(self, context: Any) -> Iterator[None]:
        """Reactivate each child's matching agent-call context."""

        contexts = (
            context.children
            if isinstance(context, _CompositeHookContext) and context.owner is self
            else ()
        )
        managers: list[AbstractContextManager[None]] = []
        for index, hook in enumerate(self.hooks):
            child_context = contexts[index] if index < len(contexts) else None
            if not isinstance(hook, AgentCallContextActivator) or child_context is None:
                continue
            try:
                manager = hook.activate_agent_call(child_context)
                manager.__enter__()
                managers.append(manager)
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook activate_agent_call failed", exc_info=True)

        try:
            yield
        except BaseException:
            exception_info = sys.exc_info()
            for manager in reversed(managers):
                try:
                    manager.__exit__(*exception_info)
                except (Exception, asyncio.CancelledError):
                    logger.warning("Hook activate_agent_call cleanup failed", exc_info=True)
            raise
        else:
            for manager in reversed(managers):
                try:
                    manager.__exit__(None, None, None)
                except (Exception, asyncio.CancelledError):
                    logger.warning("Hook activate_agent_call cleanup failed", exc_info=True)

    def before_agent_call(
        self,
        agent: Any,
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        call_id: str,
        parent_call_id: str | None,
        **extra_kwargs: Any,
    ) -> _CompositeHookContext:
        return self._before(
            "before_agent_call",
            agent=agent,
            method_name=method_name,
            args=args,
            kwargs=kwargs,
            call_id=call_id,
            parent_call_id=parent_call_id,
            **extra_kwargs,
        )

    def after_agent_call(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        **kwargs: Any,
    ) -> None:
        self._after(
            "after_agent_call",
            context,
            agent=agent,
            method_name=method_name,
            result=result,
            exception=exception,
            **kwargs,
        )

    def before_generation(
        self,
        agent: Any,
        method_name: str,
        strategy: str,
        generation_id: str,
        parent_generation_id: str | None,
        **kwargs: Any,
    ) -> _CompositeHookContext:
        return self._before(
            "before_generation",
            agent=agent,
            method_name=method_name,
            strategy=strategy,
            generation_id=generation_id,
            parent_generation_id=parent_generation_id,
            **kwargs,
        )

    def after_generation(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        generation_id: str,
        **kwargs: Any,
    ) -> None:
        self._after(
            "after_generation",
            context,
            agent=agent,
            method_name=method_name,
            result=result,
            exception=exception,
            generation_id=generation_id,
            **kwargs,
        )

    def before_code_execution(
        self,
        agent: Any,
        code: str,
        execution_id: str,
        generation_id: str | None = None,
        **kwargs: Any,
    ) -> _CompositeHookContext:
        return self._before(
            "before_code_execution",
            agent=agent,
            code=code,
            execution_id=execution_id,
            generation_id=generation_id,
            **kwargs,
        )

    def after_code_execution(
        self,
        agent: Any,
        code: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        execution_id: str,
        **kwargs: Any,
    ) -> None:
        self._after(
            "after_code_execution",
            context,
            agent=agent,
            code=code,
            result=result,
            exception=exception,
            execution_id=execution_id,
            **kwargs,
        )

    def before_method_invocation(
        self,
        agent: Any,
        method_name: str,
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
        invocation_id: str,
        **extra_kwargs: Any,
    ) -> _CompositeHookContext:
        return self._before(
            "before_method_invocation",
            agent=agent,
            method_name=method_name,
            args=args,
            kwargs=kwargs,
            invocation_id=invocation_id,
            **extra_kwargs,
        )

    def after_method_invocation(
        self,
        agent: Any,
        method_name: str,
        result: Any,
        exception: BaseException | None,
        context: Any,
        invocation_id: str,
        **kwargs: Any,
    ) -> None:
        self._after(
            "after_method_invocation",
            context,
            agent=agent,
            method_name=method_name,
            result=result,
            exception=exception,
            invocation_id=invocation_id,
            **kwargs,
        )

    def before_tool_execution(
        self,
        agent: Any,
        tool_name: str,
        arguments: dict[str, Any],
        execution_id: str,
        generation_id: str | None = None,
        **kwargs: Any,
    ) -> _CompositeHookContext:
        return self._before(
            "before_tool_execution",
            agent=agent,
            tool_name=tool_name,
            arguments=arguments,
            execution_id=execution_id,
            generation_id=generation_id,
            **kwargs,
        )

    def after_tool_execution(
        self,
        agent: Any,
        tool_name: str,
        arguments: dict[str, Any],
        result: Any,
        exception: BaseException | None,
        context: Any,
        execution_id: str,
        **kwargs: Any,
    ) -> None:
        self._after(
            "after_tool_execution",
            context,
            agent=agent,
            tool_name=tool_name,
            arguments=arguments,
            result=result,
            exception=exception,
            execution_id=execution_id,
            **kwargs,
        )

    def on_messages_built(
        self,
        agent: Any,
        method_name: str,
        messages: list[dict[str, Any]],
        generation_id: str,
        **kwargs: Any,
    ) -> None:
        callback_kwargs = {
            "agent": agent,
            "method_name": method_name,
            "messages": messages,
            "generation_id": generation_id,
            **kwargs,
        }
        for hook in self.hooks:
            try:
                hook.on_messages_built(**callback_kwargs)
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook on_messages_built failed", exc_info=True)

    def on_llm_call(self, **kwargs: Any) -> None:
        for hook in self.hooks:
            callback = getattr(hook, "on_llm_call", None)
            if callback is None:
                continue
            try:
                callback(**kwargs)
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook on_llm_call failed", exc_info=True)

    def on_trace_event(self, **kwargs: Any) -> None:
        for hook in self.hooks:
            callback = getattr(hook, "on_trace_event", None)
            if callback is None:
                continue
            try:
                callback(**kwargs)
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook on_trace_event failed", exc_info=True)


def compose_hooks(*hooks: InstrumentationHooks | None) -> InstrumentationHooks | None:
    """Combine hooks without changing callback order or replacing observers."""

    flattened: list[InstrumentationHooks] = []
    for hook in hooks:
        if hook is None:
            continue
        candidates = hook.hooks if isinstance(hook, CompositeInstrumentationHooks) else (hook,)
        for candidate in candidates:
            if not any(candidate is existing for existing in flattened):
                flattened.append(candidate)
    if not flattened:
        return None
    if len(flattened) == 1:
        return flattened[0]
    return CompositeInstrumentationHooks(*flattened)


@contextmanager
def hooks_scope(
    hooks: InstrumentationHooks, *, compose: bool = True
) -> Iterator[InstrumentationHooks]:
    """Install hooks for this context and restore the exact prior value on exit."""

    previous = get_hooks()
    active = compose_hooks(previous, hooks) if compose else hooks
    assert active is not None
    token = _instrumentation_hooks_var.set(active)
    try:
        yield active
    finally:
        _instrumentation_hooks_var.reset(token)


def _record_tracing_overhead(elapsed_s: float) -> None:
    """Record time spent inside tracing hook callbacks, if metrics are active."""
    try:
        from nooa.runtime.harness_metrics import get_harness_metrics

        get_harness_metrics().tracing_overhead(elapsed_s)
    except Exception:
        logger.debug("Failed to record tracing overhead metric", exc_info=True)


def call_before_hook(hook_name: str, **kwargs: Any) -> Any:
    """Defensively call a before_* hook method. Returns context or None.

    Args:
        hook_name: Name of the hook method (e.g., "before_generation")
        **kwargs: Arguments to pass to the hook

    Returns:
        Context object from the hook, or None if no hooks or hook fails

    Example:
        hook_context = call_before_hook("before_generation",
            agent=agent, method_name="process", strategy="PurePython",
            generation_id=gen_id, parent_generation_id=None)
    """
    hooks = get_hooks()
    if not hooks:
        return None
    t0 = time.perf_counter()
    try:
        context = getattr(hooks, hook_name)(**kwargs)
        if isinstance(context, _CompositeHookContext):
            return context
        return _OwnedHookContext(hooks, context)
    except (Exception, asyncio.CancelledError):
        logger.warning("Hook %s failed", hook_name, exc_info=True)
        return None
    finally:
        _record_tracing_overhead(time.perf_counter() - t0)


def call_after_hook(hook_name: str, context: Any, **kwargs: Any) -> None:
    """Defensively call an after_* hook method.

    Args:
        hook_name: Name of the hook method (e.g., "after_generation")
        context: Context object returned by the corresponding before_* hook
        **kwargs: Arguments to pass to the hook (should include result and exception)

    Example:
        call_after_hook("after_generation", hook_context,
            agent=agent, method_name="process", result=result,
            exception=None, generation_id=gen_id)
    """
    if isinstance(context, _OwnedHookContext):
        hooks = context.owner
        child_context = context.child
    elif isinstance(context, _CompositeHookContext):
        hooks = context.owner
        child_context = context
    else:
        hooks = get_hooks()
        child_context = context
    if not hooks:
        return
    t0 = time.perf_counter()
    try:
        getattr(hooks, hook_name)(context=child_context, **kwargs)
    except (Exception, asyncio.CancelledError):
        logger.warning("Hook %s failed", hook_name, exc_info=True)
    finally:
        _record_tracing_overhead(time.perf_counter() - t0)


@contextmanager
def activate_agent_call_context(
    context: Any, *, hooks: InstrumentationHooks | None = None
) -> Iterator[None]:
    """Activate an optional native tracing context during a method resumption.

    Generator methods can resume in a task other than the one that started
    them. Instrumentation backends may implement ``activate_agent_call`` to
    restore their task-local context for each slice of generator execution.
    When the originating ``hooks`` backend is supplied, it is also installed
    for the slice so nested calls use the same trace even if the resuming task
    has an independently rooted :mod:`contextvars` context. Activation remains
    optional and defensive, like the other hook calls.
    """
    hooks_token = _instrumentation_hooks_var.set(hooks) if hooks is not None else None
    try:
        active_hooks = hooks if hooks is not None else get_hooks()
        if isinstance(context, _OwnedHookContext):
            active_hooks = context.owner
            context = context.child
        if not isinstance(active_hooks, AgentCallContextActivator) or context is None:
            yield
            return

        try:
            manager = active_hooks.activate_agent_call(context)
            manager.__enter__()
        except (Exception, asyncio.CancelledError):
            logger.warning("Hook activate_agent_call failed", exc_info=True)
            yield
            return

        try:
            yield
        except BaseException:
            try:
                manager.__exit__(*sys.exc_info())
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook activate_agent_call cleanup failed", exc_info=True)
            raise
        else:
            try:
                manager.__exit__(None, None, None)
            except (Exception, asyncio.CancelledError):
                logger.warning("Hook activate_agent_call cleanup failed", exc_info=True)
    finally:
        if hooks_token is not None:
            _instrumentation_hooks_var.reset(hooks_token)


__all__ = [
    "AgentCallContextActivator",
    "InstrumentationHooks",
    "CompositeInstrumentationHooks",
    "LLMCallObservation",
    "call_on_llm_call",
    "call_on_trace_event",
    "llm_call_purpose",
    "compose_hooks",
    "hooks_scope",
    "set_hooks",
    "get_hooks",
    "call_before_hook",
    "call_after_hook",
    "activate_agent_call_context",
]
