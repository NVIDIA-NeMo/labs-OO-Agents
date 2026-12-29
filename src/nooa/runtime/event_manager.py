# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Event manager - unified event pipeline.

EventManager is a unified event pipeline:
- Recording events (if record=True)
- Notifying subscribers via on()
- Query methods for filtering

Design: phase-2-strategy-middleware.md
"""

import asyncio
import itertools
import logging
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection
from contextvars import ContextVar
from typing import TYPE_CHECKING, Any
from weakref import ReferenceType

from nooa.agentdoc import pformat
from nooa.context_blocks import EventStatus
from nooa.context_blocks.models import Role
from nooa.events import (
    EventBase,
    Summary,
)
from nooa.runtime._context_observation import (
    _archive_token,
    _new_compaction_proof,
    _watch_event_write,
    defer_context_exports,
    observe_context,
)
from nooa.runtime.context_vars import _current_event_format_var, _generation_call_var
from nooa.runtime.event_backend import EventBackend, InMemoryBackend
from nooa.runtime.hooks import call_on_trace_event, get_hooks

if TYPE_CHECKING:
    from nooa.runtime.middleware import (
        AgentCallContext,
        AgentCallMiddleware,
        AgentCallNext,
        DecisionCallContext,
        DecisionCallMiddleware,
        DecisionCallNext,
        ExecutePythonContext,
        ExecutePythonMiddleware,
        ExecutePythonNext,
        LLMCallContext,
        LLMCallMiddleware,
        LLMCallNext,
    )

logger = logging.getLogger(__name__)

# Type alias for event handlers
EventHandler = Callable[[EventBase], None]

# Monotonic counter for stable EventManager identity (middleware re-entry guard).
_em_id_counter = itertools.count(1)

# Cleanup descendants inherit this context, even when a callback uses create_task.
# Track drain tasks rather than managers so a stale child cannot skip a later drain.
_close_drains: ContextVar[tuple[asyncio.Task, ...]] = ContextVar("nooa_close_drains", default=())

# Old rows are migrated at the persistence boundary, but subscriptions are
# executable application code and should be updated instead of silently going
# dead after an event rename.
_REMOVED_EVENT_TYPES = frozenset({"LLMOutput", "LLMComplete"})


def _validate_event_type_name(event_type: str, *, action: str) -> None:
    """Reject event APIs folded into the canonical assistant-turn event."""
    if event_type not in _REMOVED_EVENT_TYPES:
        return
    archive_note = (
        " Stored LLMOutput rows are migrated to LLMResponse automatically when a session is loaded."
        if event_type == "LLMOutput"
        else " LLMComplete was a non-persisted runtime event, so no stored rows require migration."
    )
    raise ValueError(
        f"Cannot {action} removed event type {event_type!r}. Use 'LLMResponse' instead. "
        "LLMResponse is the canonical assistant-turn event and includes content, reasoning, "
        f"tool calls, usage, and replay state.{archive_note}"
    )


def _make_next(
    mw_fn: Callable[..., Awaitable[Any]],
    next_fn: Callable[..., Awaitable[Any]],
) -> Callable[..., Awaitable[Any]]:
    """Build one layer of the middleware chain.

    Standalone function so each call gets its own closure scope.
    """

    async def _next(ctx: Any) -> Any:
        result = await mw_fn(ctx, next_fn)
        if result is None:
            raise RuntimeError(
                "Middleware returned None. Middleware must return the context "
                "object (return await nxt(ctx), or set ctx.result and return ctx)."
            )
        return result

    return _next


class EventManager:
    """Unified event pipeline with string-tagged access.

    All events flow through add() which:
    1. Notifies subscribers via on()
    2. Records event (if record=True)
    3. Assigns a string tag ("1", "2", etc.)

    String tags provide stable access:
    - manager["5"] always returns event 5, even after summarization
    - manager["2..40"] returns the Summary for that range
    - keys() returns only tags visible to the LLM

    Ordering: Events are stored in insert order (``_events`` list in the
    backend). Active tags (``_active_tags``) track display order — which
    may differ after summarization collapses a range into a single tag.

    Events are automatically tagged with the call_id of the active generation call.
    """

    def __init__(
        self,
        backend: EventBackend | None = None,
    ):
        """Initialize EventManager.

        Args:
            backend: Storage backend. Defaults to InMemoryBackend.
        """
        self._archive_state: tuple[EventBackend, object] = (
            backend if backend is not None else InMemoryBackend(),
            object(),
        )
        self._diagnostic_owner: ReferenceType[Any] | None = None
        self._handlers: dict[str, list[EventHandler]] = defaultdict(list)
        self._close_callbacks: list[Callable[[], Awaitable[None]]] = []
        self._close_task: asyncio.Task[None] | None = None

        # Middleware engine — initialized here, methods defined below.
        # Uses lazy import of middleware types to avoid circular dependency
        # (middleware.py imports Agent which imports runtime/__init__ which imports us).
        self._middleware: dict[str, list[Any]] = {
            "agent_call": [],
            "llm_call": [],
            "decision_call": [],
            "execute_python": [],
        }
        self._middleware_id: int = next(_em_id_counter)

        # Methods already reported as being outside agent_call middleware
        # coverage, so the diagnostic is emitted once rather than per call.
        self._agent_call_bypass_reported: set[str] = set()

    # === Core Methods ===

    def add(self, event: EventBase, *, record: bool = True) -> str:
        """Add event to the pipeline.

        Args:
            event: The event to add
            record: If True, store event for LLM context.
                    If False, just notify callbacks.
                    Runtime events (Role.RUNTIME_EVENT) are never recorded regardless.

        Returns:
            The assigned string tag (e.g., "1", "2", or "2..40" for summaries).
        """
        # Tag the event with the active generation call this manager owns.
        # Deterministic helpers record into the enclosing generation call;
        # outside any generation call of this agent, call_id stays None.
        active = _generation_call_var.get()
        if active is not None and active[0] is self and event.call_id is None:
            event.call_id = active[1]
        event_format = _current_event_format_var.get()
        if event_format is not None and "truncation_event_format" not in event.metadata:
            event.metadata["truncation_event_format"] = event_format

        # Emit to handlers
        self._emit(event)
        if get_hooks() is not None:
            self._notify_trace(event)

        # Runtime events are never recorded, regardless of record parameter
        if event._role == Role.RUNTIME_EVENT:
            record = False

        # Optionally store with assigned tag
        if record:
            # Does the event already have a tag? Use it. Otherwise let the
            # backend allocate one — backend-driven allocation guarantees
            # that multiple managers writing through the same backend
            # never hand out the same tag.
            if isinstance(event, Summary) and event.summary_tag:
                tag = event.summary_tag
                self._validate_tag(tag)
            else:
                tag = self._backend.allocate_next_tag()

            # Set tag on event and store via backend
            event.tag = tag
            self._backend.store(tag, event)

            return tag

        return str(event.id)

    @staticmethod
    def _notify_trace(event: EventBase) -> None:
        """Pass an event's trace record, if it has one, to the ``on_trace_event`` hook."""
        try:
            traced = event._trace_event()
        except Exception:
            logger.debug(
                "Could not build the trace record of %s", type(event).__name__, exc_info=True
            )
            return
        if traced is not None:
            name, attributes = traced
            call_on_trace_event(event=event, name=name, attributes=attributes)

    def record_batch(self, events: list[EventBase]) -> list[str]:
        """Atomically append fresh durable events, without observer delivery.

        This explicit recorder path is for mandatory ledger transitions.
        A backend without atomic append support fails rather than degrading
        to partial single-event writes. Runtime events and summaries are not
        accepted. Tags are assigned with the model's own setter before storage;
        a failing setter fails the batch with nothing stored and every tag
        reset to None. Use add() for ordinary context/observer events.
        """
        if any(
            not isinstance(event, EventBase)
            or event._role == Role.RUNTIME_EVENT
            or isinstance(event, Summary)
            for event in events
        ):
            raise ValueError("record_batch requires fresh durable non-summary events")
        append = getattr(self._backend, "append_batch", None)
        if append is None:
            raise TypeError("backend does not support atomic batch recording")
        # The backend validates the whole batch once, under its own lock.
        return append(events)

    def register_event_type(self, cls: type[EventBase]) -> None:
        """Register a custom EventBase subclass for deserialization.

        Delegates to the backend.  Backends that persist to storage (e.g.
        SQLite) use the registered types to reconstruct the correct class on
        read.  Call this once at startup for each custom event type before
        reading from storage.

        Args:
            cls: An EventBase subclass. The registry key is derived from the
                class name or an explicit ``event_type`` field default.

        Raises:
            TypeError: If *cls* is not an EventBase subclass.
        """
        if not (isinstance(cls, type) and issubclass(cls, EventBase)):
            raise TypeError(f"Expected an EventBase subclass, got {cls!r}")
        self._backend.register_event_type(cls)

    def on(self, event_type: str, handler: EventHandler) -> Callable[[], None]:
        """Subscribe to events of a specific type.

        Args:
            event_type: Event type (e.g., "Task", "LLMResponse", "Error")
                       or "*" for all events.
            handler: Callback function receiving Event.

        Returns:
            Unsubscribe function - call to remove handler.

        Raises:
            ValueError: If *event_type* names a removed event API. The error
                identifies its replacement; persisted legacy rows remain
                readable through storage migration.
        """
        _validate_event_type_name(event_type, action="subscribe to")

        self._handlers[event_type].append(handler)

        def unsubscribe() -> None:
            try:
                self._handlers[event_type].remove(handler)
            except ValueError:
                pass  # already removed — idempotent

        return unsubscribe

    def on_close(self, callback: Callable[[], Awaitable[None]]) -> Callable[[], None]:
        """Register asynchronous cleanup; return an idempotent unsubscribe function.

        Background components use this rather than synchronous event handlers
        when shutdown must await their tasks before shared clients are closed.
        """
        self._close_callbacks.append(callback)

        def unsubscribe() -> None:
            if callback in self._close_callbacks:
                self._close_callbacks.remove(callback)

        return unsubscribe

    @property
    def in_close_callback(self) -> bool:
        """Whether this caller is inside the current cleanup drain (including child tasks)."""
        return self._close_task is not None and self._close_task in _close_drains.get()

    async def aclose(self) -> None:
        """Drain background cleanup before propagating caller cancellation.

        Concurrent callers share the drain. Shielding prevents cancellation of an
        owner from interrupting a component while it still uses shared resources.
        This does not close storage.
        """
        if self.in_close_callback:
            return  # A cleanup callback (or its child) may close its owner recursively.
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._drain_close_callbacks())
        task = self._close_task
        cancelled = False
        try:
            while not task.done():
                try:
                    await asyncio.shield(task)
                except asyncio.CancelledError:
                    cancelled = True
            task.result()
        finally:
            if task.done() and self._close_task is task:
                self._close_task = None
        if cancelled:
            raise asyncio.CancelledError

    async def _drain_close_callbacks(self) -> None:
        """Own callbacks until their reverse-order cleanup has finished."""
        task = asyncio.current_task()
        assert task is not None
        token = _close_drains.set((*_close_drains.get(), task))
        try:
            callbacks, self._close_callbacks = self._close_callbacks, []
            for callback in reversed(callbacks):
                try:
                    await callback()
                except asyncio.CancelledError:
                    # Component cancellation is not cancellation of its owners.
                    logger.warning("Background component cleanup was cancelled")
                except Exception:
                    logger.warning("Background component cleanup failed", exc_info=True)
        finally:
            _close_drains.reset(token)

    @property
    def _backend(self) -> EventBackend:
        return self._archive_state[0]

    @_backend.setter
    def _backend(self, backend: EventBackend) -> None:
        if backend is not self._archive_state[0]:
            # One assignment keeps the backend and its diagnostic epoch coherent.
            self._archive_state = (backend, object())

    @property
    def _diagnostic_archive(self) -> object:
        return self._archive_state[1]

    def set_backend(self, backend: EventBackend) -> None:
        """Swap the persistence backend; handlers and middleware are preserved."""
        self._backend = backend

    def _emit(self, event: EventBase) -> None:
        """Emit event to registered handlers.

        Snapshots handler lists before iterating so that handlers can safely
        subscribe or unsubscribe during emission without affecting the
        current cycle.  Exceptions in individual handlers are logged and
        swallowed so one misbehaving handler cannot silence the rest.
        """
        event_type = event.event_type

        for handler in list(self._handlers[event_type]):
            try:
                handler(event)
            except (Exception, asyncio.CancelledError):
                logger.warning("Event handler %r raised", handler, exc_info=True)

        for handler in list(self._handlers["*"]):
            try:
                handler(event)
            except (Exception, asyncio.CancelledError):
                logger.warning("Wildcard handler %r raised", handler, exc_info=True)

    # === Middleware (intercept) ===

    def intercept(
        self,
        kind: str,
        fn: "AgentCallMiddleware | LLMCallMiddleware | DecisionCallMiddleware | ExecutePythonMiddleware",
    ) -> Callable[[], None]:
        """Register middleware that wraps a lifecycle operation.

        ``intercept()`` vs ``on()`` — two complementary APIs:

        - ``intercept(kind, fn)`` — **wraps** a live operation.
          Middleware can transform inputs, modify outputs, or block (guardrail).
        - ``on(event_type, fn)`` — **observes** a recorded event, fire-and-forget.

        Execution order::

            agent_call middleware        ← auth, rate limiting (traced async only)
              → llm_call middleware      ← per-call guardrails
                → acall()
              → decision_call middleware ← decision policies
                → adecide()
              → execute_python middleware ← per-exec guardrails
                → execute_code()
              → result recorded as event
                → on() handlers fire     ← observe only

        Registration order = execution order.  First registered = outermost.

        .. warning::
           ``agent_call`` middleware only wraps async agent methods that the
           metaclass instruments. Sync (``def``) methods, ``@no_trace`` methods
           the metaclass leaves unwrapped, ``staticmethod`` / ``classmethod``,
           and methods inherited from non-Agent bases all execute outside it,
           so a guard registered here will not block them — including when
           generated CodeAct Python calls them. (A ``@no_trace`` method that is
           generated or carries ``@strategy`` keeps its async wrapper and stays
           covered.) Declare such a capability as a traced ``async def`` method
           to bring it under middleware, or enforce the policy inside the
           method body. With ``agent_call`` middleware registered, a
           ``RuntimeWarning`` names the uncovered methods the first time a
           covered method runs, and each traced sync method warns on its own
           first call. See :class:`~nooa.runtime.middleware.AgentCallContext`.

        Args:
            kind: ``"agent_call"``, ``"llm_call"``, ``"decision_call"``, or
                ``"execute_python"``.
            fn: Async middleware ``(ctx, nxt) -> ctx``.

        Returns:
            Unsubscribe callable.

        Raises:
            ValueError: If *kind* is not recognised.
        """
        if kind not in self._middleware:
            raise ValueError(f"Unknown middleware kind {kind!r}, expected {set(self._middleware)}")
        self._middleware[kind].append(fn)

        def _unsubscribe() -> None:
            try:
                self._middleware[kind].remove(fn)
            except ValueError:
                pass

        return _unsubscribe

    async def run_middleware(
        self,
        kind: str,
        ctx: "AgentCallContext | LLMCallContext | DecisionCallContext | ExecutePythonContext",
        core: "AgentCallNext | LLMCallNext | DecisionCallNext | ExecutePythonNext",
    ) -> "AgentCallContext | LLMCallContext | DecisionCallContext | ExecutePythonContext":
        """Execute middleware chain for *kind*, finishing with *core*.

        When no middleware is registered, calls *core* directly (zero overhead).
        """
        entries = self._middleware.get(kind)
        if not entries:
            return await core(ctx)  # type: ignore[arg-type]

        current = core
        for fn in reversed(list(entries)):
            current = _make_next(fn, current)

        return await current(ctx)  # type: ignore[arg-type]

    # === Query Methods ===

    def get(self, key: str) -> EventBase | None:
        """Get event by tag or ID.

        Args:
            key: Event tag (e.g., "1", "2..40") or UUID to look up.

        Returns:
            Event if found, None otherwise.
        """
        # First, check if it's a tag
        event = self._backend.get(key)
        if event is not None:
            return event

        # Fallback: check by UUID
        return self._backend.get_by_id(key)

    def filter(
        self,
        *,
        type: str | None = None,
        call_id: str | None = None,
        related_call_ids: Collection[str] | None = None,
        execution_status: str | None = None,
        query: str | None = None,
        regex: bool = False,
        limit: int | None = None,
    ) -> list[EventBase]:
        """Filter events with AND semantics.

        Args:
            type: Event type filter (e.g., "Task", "PythonOutput")
            call_id: Exact originating call ID.
            related_call_ids: Match any represented call ID, including mixed-call summaries.
                None disables this filter; an empty collection matches nothing.
            execution_status: PythonOutput status filter (e.g. "error" or "complete")
            query: Text search (case-insensitive substring, or regex if regex=True)
            regex: If True, treat query as regex pattern
            limit: Maximum results (most recent first when limit < total)

        Returns:
            List of matching events.
        """
        if type is not None:
            _validate_event_type_name(type, action="query")

        events = list(self._backend.all_events())

        # Apply type filter
        if type is not None:
            events = [e for e in events if e.event_type == type]

        # Apply call_id filter
        if call_id is not None:
            events = [e for e in events if e.call_id == call_id]

        if related_call_ids is not None:
            if isinstance(related_call_ids, (str, bytes)):
                raise TypeError("related_call_ids must be a collection of strings, not a string")
            wanted = frozenset(related_call_ids)
            if any(not isinstance(value, str) for value in wanted):
                raise TypeError("related_call_ids must contain only strings")
            events = [e for e in events if e.related_call_ids & wanted]

        # Apply execution status filter
        if execution_status is not None:
            events = [
                event
                for event in events
                if getattr(getattr(event, "execution_status", None), "value", None)
                == execution_status
            ]

        # Apply text/regex filter
        if query is not None:
            if regex:
                pattern = re.compile(query, re.IGNORECASE)
                events = [e for e in events if pattern.search(self._get_searchable_text(e))]
            else:
                query_lower = query.lower()
                events = [e for e in events if query_lower in self._get_searchable_text(e).lower()]

        # Apply limit (from end = most recent)
        if limit is not None and len(events) > limit:
            events = events[-limit:]

        return events

    def _get_searchable_text(self, event: EventBase) -> str:
        """Extract searchable text from an event's public fields."""
        parts: list[str] = []

        for value in event.searchable_fields().values():
            if value is not None:
                parts.append(pformat(value, unquote_strings=True))

        return " ".join(parts) if parts else event.event_type

    # === Dict-like Methods (active events) ===

    def all_events(self) -> list[EventBase]:
        """Return recorded events in insertion order, including archived history.

        Use for exports and analysis, not prompt rendering. ``items()`` and
        ``values()`` deliberately expose only the active, summarized view.
        """
        return list(self._backend.all_events())

    def items(self) -> list[tuple[str, EventBase]]:
        """Return (tag, event) pairs for active events.

        Uses the keys list to maintain correct ordering, including
        Summaries at their conceptual position.

        Returns:
            List of (tag, event) tuples in view order.
        """
        return [
            (tag, evt)
            for tag in self._backend.active_tags()
            if (evt := self._backend.get(tag)) is not None
        ]

    def keys(self) -> list[str]:
        """Return ordered list of active (non-archived) tags.

        This is what the LLM sees. After summarization:
        ["1", "2..40", "41", "42", ...]

        Returns:
            List of active tags in order.
        """
        return self._backend.active_tags()

    def values(self) -> list[EventBase]:
        """Return only non-archived events in view order (without tags).

        Returns:
            List of active events ordered by view position.
        """
        return [
            evt
            for tag in self._backend.active_tags()
            if (evt := self._backend.get(tag)) is not None
        ]

    # === Mutation Methods ===

    def update(self, key: str, **fields: Any) -> bool:
        """Update event fields. Does NOT re-emit to handlers.

        Args:
            key: Event tag or UUID to update.
            **fields: Fields to update. Use metadata={...} to merge metadata.

        Returns:
            True if found and updated, False if not found.
        """
        # Try as tag first
        if self._backend.update(key, **fields):
            return True

        # Fallback: find tag by UUID, then update
        event = self._backend.get_by_id(key)
        if event is not None:
            tag = self._backend.find_tag(event)
            if tag:
                return self._backend.update(tag, **fields)

        return False

    def remove(self, key: str) -> bool:
        """Remove an event by tag or ID.

        Args:
            key: Event tag or UUID to remove.

        Returns:
            True if found and removed, False if not found.
        """
        # Try as tag first
        if self._backend.remove(key):
            return True

        # Fallback: find tag by UUID, then remove
        event = self._backend.get_by_id(key)
        if event is not None:
            tag = self._backend.find_tag(event)
            if tag:
                return self._backend.remove(tag)

        return False

    def clear(self) -> None:
        """Clear all events and reset counters."""
        # Backend's clear() resets its tag counter; nothing else for the
        # manager to reset since handlers/middleware are
        # subscriber state, not event state.
        self._backend.clear()

    # === Archive Operations ===

    def collapse(self, start_tag: str, end_tag: str, summary_text: str | None = None) -> str:
        """Archive a range of events and create a Summary marker.

        This is the primary method for both truncation and summarization:
        - collapse("2", "40") → truncation (summary_text=None)
        - collapse("2", "40", summary_text="...") → summarization

        After collapse, the range is replaced with a single tag "start..end":
        - keys() changes from ["1", "2", ..., "40", "41"] to ["1", "2..40", "41"]
        - manager["5"] still returns the original event (stable access)
        - manager["2..40"] returns the new Summary

        Args:
            start_tag: First tag to collapse (inclusive), e.g., "2"
            end_tag: Last tag to collapse (inclusive), e.g., "40"
            summary_text: Optional LLM-generated summary. None = truncation for a new
                summary. Re-collapsing an active summary's exact range preserves
                its text when omitted or None; a string replaces its text.
                Pass an empty string to clear an active summary's text.

        Returns:
            The tag of the created or reused Summary (e.g., "2..40").
        """
        archive_token = _archive_token(self)
        # Parse tag numbers for range calculation
        start_num = self._parse_tag_start(start_tag)
        end_num = self._parse_tag_end(end_tag)

        # Find events/tags to collapse
        tags_to_collapse: list[str] = []
        for tag in self._backend.active_tags():
            tag_start = self._parse_tag_start(tag)
            tag_end = self._parse_tag_end(tag)
            # Include if ranges overlap
            if tag_start <= end_num and tag_end >= start_num:
                tags_to_collapse.append(tag)

        if not tags_to_collapse:
            raise ValueError(f"No active events in range '{start_tag}'..'{end_tag}'")

        # Uniform provenance includes nested summaries without traversing archives.
        source_call_ids: set[str] = set()
        for tag in tags_to_collapse:
            source_call_ids.update(self[tag].related_call_ids)

        # Calculate the full range for the new summary (flatten nested summaries)
        actual_start = min(self._parse_tag_start(t) for t in tags_to_collapse)
        actual_end = max(self._parse_tag_end(t) for t in tags_to_collapse)

        # Create the summary tag (flattened range)
        summary_tag = f"{actual_start}..{actual_end}"

        # A range that only one existing summary covers flattens to that summary's own tag.
        # Archiving it and storing a new Summary under the same tag would put two events under one
        # tag; the SQLite backend rejects the second (IntegrityError on events.tag) after the first
        # is already archived, so the summary vanished from history. Decide before changing
        # anything: the summary's exact range rewrites its text in place; a range strictly inside it
        # is an error that leaves history unchanged.
        if tags_to_collapse == [summary_tag]:
            existing = self._backend.get(summary_tag)
            changed = False
            write_confirmed = True
            if (start_num, end_num) != (actual_start, actual_end):
                raise ValueError(
                    f"Events '{start_tag}'..'{end_tag}' are already collapsed into "
                    f"summary '{summary_tag}'. To rewrite its text, "
                    f"collapse('{actual_start}', '{actual_end}', summary_text=...)."
                )
            if (
                summary_text is not None
                and isinstance(existing, Summary)
                and summary_text != existing.summary_text
            ):
                backend = self._backend
                if archive_token is None:
                    updated = backend.update(summary_tag, summary_text=summary_text)
                else:
                    with _watch_event_write(
                        backend, summary_tag, existing.id, expected_status=None
                    ) as receipt:
                        updated = backend.update(summary_tag, summary_text=summary_text)
                    write_confirmed = receipt is not None and receipt.confirmed
                if not updated:
                    # Preserve collapse's return contract, but do not claim a
                    # successful rewrite when storage refused the update.
                    return summary_tag
                changed = True
            if isinstance(existing, Summary):
                observe_context(
                    self,
                    "collapse",
                    summary=existing,
                    action="rewrite" if changed else "noop",
                    archive_token=archive_token,
                    write_confirmed=write_confirmed,
                )
            return summary_tag
        if self._backend.get(summary_tag) is not None:
            raise ValueError(
                f"Cannot collapse '{start_tag}'..'{end_tag}': "
                f"summary tag '{summary_tag}' already exists"
            )

        # Prepare diagnostic child identities before any archive updates. Slow
        # optional storage reads must not separate a commit from notification.
        summary = Summary(
            source_call_ids=sorted(source_call_ids),
            summary_tag=summary_tag,
            replaced_range=(actual_start, actual_end),
            children_tags=tags_to_collapse,
            summary_text=summary_text,
            # Keep recovery instructions independent of the generated summary.
            doc=(
                "Search original events (including archived): "
                'self.events.query(query="keyword", limit=10). '
                f'Read by tag, e.g. self.events["{actual_start}"]. '
                f'Expand this summary: self.events[self.events["{summary_tag}"].children_tags]. '
                "For nested summaries, expand their children_tags again. "
                "Inspect originals when exact wording or omitted details matter."
            ),
        )
        summary.tag = summary_tag
        confirmation = _new_compaction_proof()
        finish = observe_context(
            self,
            "collapse",
            summary=summary,
            action="create",
            defer_export=True,
            archive_token=archive_token,
            confirmation=confirmation,
        )

        # Archive the events and remove from active list
        all_archived = True
        for tag in tags_to_collapse:
            backend = self._backend
            expected_id = confirmation.expected.get(tag) if confirmation is not None else None
            if confirmation is not None and expected_id is not None:
                with _watch_event_write(backend, tag, expected_id) as receipt:
                    confirmed = backend.set_status(tag, EventStatus.ARCHIVED)
                if confirmed is True and receipt is not None and receipt.confirmed:
                    confirmation.confirmed.add(expected_id)
            else:
                confirmed = backend.set_status(tag, EventStatus.ARCHIVED)
            all_archived = all_archived and confirmed is True
            self._backend.remove_active_tag(tag)
        if not all_archived:
            # Keep the existing mutation/return contract, but leave the prepared
            # observation omitted rather than claim unconfirmed archival.
            finish = None

        # Find insertion point (where first collapsed tag was)
        first_collapsed_start = self._parse_tag_start(tags_to_collapse[0])
        insert_idx = 0
        active_tags = self._backend.active_tags()
        for i, tag in enumerate(active_tags):
            if self._parse_tag_start(tag) > first_collapsed_start:
                insert_idx = i
                break
        else:
            insert_idx = len(active_tags)

        # Store via backend (this adds to events list and tag mapping)
        # But we need to insert at specific position, so use lower-level methods
        # First store the event (adds to end of events list)
        self._backend.store(summary_tag, summary)
        # Remove from end of active list (store adds it there)
        self._backend.remove_active_tag(summary_tag)
        # Insert at correct position
        self._backend.insert_active_tag(summary_tag, insert_idx)

        # Emit symmetrically with add() so "Summary" subscribers actually
        # see collapses. Historically collapse() was silent.
        # This also defers diagnostic reads' exports through all nested type
        # and wildcard handlers, without changing their order or error policy.
        if archive_token is not None and archive_token is not self._diagnostic_archive:
            finish = None
        with defer_context_exports(finish):
            self._emit(summary)
        if get_hooks() is not None:
            self._notify_trace(summary)

        return summary_tag

    # === Introspection (internal) ===

    def __getitem__(self, key: str) -> EventBase:
        """Access events by string tag or UUID.

        Supports both:
        - String tags: manager["5"], manager["2..40"]
        - UUIDs: manager["abc123-..."] (the event.id)

        Tags are checked first, then UUID lookup as fallback.

        Args:
            key: String tag (e.g., "5", "2..40") or UUID.

        Returns:
            The event with that tag or UUID.

        Raises:
            KeyError: If no event matches.
        """
        # Try tag first via backend
        event = self._backend.get(key)
        if event is not None:
            return event

        # Fallback to UUID lookup
        event = self._backend.get_by_id(key)
        if event is not None:
            return event

        raise KeyError(f"No event with tag or id '{key}'")

    def __contains__(self, key: str) -> bool:
        """Check if tag or ID exists."""
        return self.get(key) is not None

    def __len__(self) -> int:
        """Number of recorded events."""
        return len(self._backend)

    # === Private Helpers ===

    def _all_originals(self, tag: str) -> list[EventBase]:
        """Recursively expand a Summary to get all original leaf events.

        This fully expands the tree, returning only non-summary events.

        Args:
            tag: The tag of the Summary (e.g., "2..40").

        Returns:
            List of all original (non-summary) events in the tree.
        """
        event = self._backend.get(tag)
        if event is None:
            return []
        if not isinstance(event, Summary):
            return [event]

        result: list[EventBase] = []
        for child_tag in event.children_tags:
            child = self._backend.get(child_tag)
            if child is None:
                continue
            if isinstance(child, Summary):
                result.extend(self._all_originals(child.summary_tag))
            else:
                result.append(child)
        return result

    def _parse_tag_start(self, tag: str) -> int:
        """Get the start number from a tag ("5" -> 5, "2..40" -> 2).

        Raises:
            ValueError: If tag is not a valid numeric tag format.
        """
        try:
            if ".." in tag:
                return int(tag.split("..")[0])
            return int(tag)
        except ValueError as e:
            raise ValueError(
                f"Invalid tag format '{tag}': tags must be numeric (e.g., '5') "
                f"or ranges (e.g., '2..40'); use the number N from <sys tag=\"N\">"
            ) from e

    def _parse_tag_end(self, tag: str) -> int:
        """Get the end number from a tag ("5" -> 5, "2..40" -> 40).

        Raises:
            ValueError: If tag is not a valid numeric tag format.
        """
        try:
            if ".." in tag:
                return int(tag.split("..")[1])
            return int(tag)
        except ValueError as e:
            raise ValueError(
                f"Invalid tag format '{tag}': tags must be numeric (e.g., '5') "
                f"or ranges (e.g., '2..40'); use the number N from <sys tag=\"N\">"
            ) from e

    def _validate_tag(self, tag: str) -> None:
        """Validate that a tag is in correct format.

        Tags must be either:
        - Simple numeric: "1", "42", "100"
        - Range format: "2..40", "1..5"

        Raises:
            ValueError: If tag format is invalid.
        """
        if ".." in tag:
            parts = tag.split("..")
            if len(parts) != 2:
                raise ValueError(f"Invalid range tag '{tag}': must have exactly one '..' separator")
            try:
                start = int(parts[0])
                end = int(parts[1])
            except ValueError as e:
                raise ValueError(
                    f"Invalid range tag '{tag}': start and end must be integers"
                ) from e
            if start > end:
                raise ValueError(
                    f"Invalid range tag '{tag}': start ({start}) must be <= end ({end})"
                )
        else:
            try:
                int(tag)
            except ValueError as e:
                raise ValueError(
                    f"Invalid tag '{tag}': must be a numeric string (e.g., '5')"
                ) from e
