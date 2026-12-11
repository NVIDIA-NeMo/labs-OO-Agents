# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional context-operation observation, without a tracing dependency."""

from __future__ import annotations

import asyncio
import logging
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import Any

from nooa.context_blocks import EventStatus
from nooa.events import EventBase, PythonOutput, Summary, Task

_observer: ContextVar[Callable[..., Callable[[], None] | None] | None] = ContextVar(
    "nooa_context_observer", default=None
)
_log = logging.getLogger(__name__)
# Internal notification-work cap, not a user-content preview or display limit.
_MAX_DEFERRED_SCOPES = 128


@dataclass(frozen=True)
class _ContextReference:
    """Detached identity metadata; never retain an event or its text."""

    id: str
    tag: str
    archived: bool
    summary: bool
    kind: str


def _context_reference(event: EventBase) -> _ContextReference:
    """Use fixed categories; custom type names can contain application text."""
    return _ContextReference(
        id=event.id,
        tag=event.tag,
        archived=event.status == EventStatus.ARCHIVED,
        summary=isinstance(event, Summary),
        kind="Task"
        if isinstance(event, Task)
        else "PythonOutput"
        if isinstance(event, PythonOutput)
        else "Other",
    )


class _CompactionReferences:
    """Bound child metadata during required provenance reads, before mutation."""

    def __init__(self, limit: int):
        self.limit = limit
        self.refs: dict[str, _ContextReference] = {}

    def add(self, event: EventBase) -> None:
        """Collect bounded identity data without affecting required reads."""
        try:
            # snapshot: allow metadata budget; omitted children are counted by the capture.
            if len(self.refs) < self.limit:
                self.refs[event.tag] = _context_reference(event)
        except (Exception, asyncio.CancelledError) as exc:
            _warn_failure(exc)

    def archived(self, tag: str, updated: bool) -> None:
        """Only confirmed archive writes may establish an archived child."""
        if tag in self.refs:
            if updated:
                self.refs[tag] = replace(self.refs[tag], archived=True)
            else:
                self.refs.pop(tag)


def prepare_context_references() -> _CompactionReferences | None:
    """Ask an admitted observer for bounded provenance metadata, without reads."""
    try:
        observer = _observer.get()
        prepare = getattr(observer, "prepare_references", None)
        return prepare() if prepare is not None else None
    except (Exception, asyncio.CancelledError) as exc:
        _warn_failure(exc)
        return None


class _DeferredExports:
    """One notification chain's finite, capture-budgeted completion queue."""

    def __init__(self) -> None:
        """Synchronize propagated threads without holding a lock during export."""
        self.pending: list[Callable[[], None]] | None = []
        self.owners = 1
        self.scopes = 0
        self.lock = threading.Lock()

    def reserve_scope(self) -> bool | None:
        """Reserve before starting a span; None identifies a drained window."""
        with self.lock:
            if self.pending is None:
                return None
            if self.scopes >= _MAX_DEFERRED_SCOPES:
                return False
            self.scopes += 1
            return True

    def release_scope(self) -> None:
        """Refund a reservation that did not start a recording span."""
        with self.lock:
            self.scopes -= 1

    def acquire(self, finish: Callable[[], None] | None) -> bool:
        """Join a still-open notification chain for this notification's lifetime."""
        with self.lock:
            if self.pending is None:
                return False
            self.owners += 1
            if finish is not None:
                self.pending.append(finish)
            return True

    def add(self, finish: Callable[[], None] | None) -> bool:
        """Enqueue while open; inherited contexts cannot revive a drained queue."""
        with self.lock:
            if self.pending is None:
                return False
            if finish is not None:
                self.pending.append(finish)
            return True

    def drain(self) -> None:
        """Only the last notification owner seals and drains the chain."""
        with self.lock:
            if self.pending is None:
                return
            self.owners -= 1
            if self.owners:
                return
            pending, self.pending = self.pending, None
        for finish in pending or ():
            try:
                finish()
            except (Exception, asyncio.CancelledError) as exc:
                _warn_failure(exc)


_deferred_exports: ContextVar[_DeferredExports | None] = ContextVar(
    "nooa_deferred_context_exports", default=None
)


def context_exports_deferred() -> bool:
    """Identify an active notification without reviving inherited closed windows."""
    window = _deferred_exports.get()
    return window is not None and window.add(None)


def reserve_context_scope() -> tuple[bool, Callable[[], None] | None]:
    """Bound deferred recording scopes without starting refused spans."""
    window = _deferred_exports.get()
    admitted = window.reserve_scope() if window is not None else None
    if admitted is None:
        return True, None
    return admitted, window.release_scope if admitted and window is not None else None


def complete_context_export(finish: Callable[[], None]) -> None:
    """Run optional export after every active notification, without masking errors."""
    try:
        window = _deferred_exports.get()
        if window is None or not window.add(finish):
            finish()
    except (Exception, asyncio.CancelledError) as exc:
        _warn_failure(exc)


@contextmanager
def defer_context_exports(finish: Callable[[], None] | None = None) -> Iterator[None]:
    """Defer exports until every participating Summary notification finishes."""
    parent = _deferred_exports.get()
    if parent is not None and parent.acquire(finish):
        try:
            yield
        finally:
            parent.drain()
        return
    # A subscriber may opt in later, even if notification starts without capture.
    window = _DeferredExports()
    window.add(finish)
    token = _deferred_exports.set(window)
    try:
        yield
    finally:
        _deferred_exports.reset(token)
        window.drain()


def _warn_failure(exc: BaseException) -> None:
    """Log only the type, without letting a broken handler affect execution."""
    try:
        _log.warning("Context observer failed (%s)", type(exc).__name__)
    except (Exception, asyncio.CancelledError):
        pass


def metadata_digest(attributes: dict[str, Any]) -> str:
    """Hash identity metadata only, so SDK attribute cuts can be detected."""
    import hashlib
    import json

    return hashlib.sha256(
        json.dumps(attributes, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def observe_context(
    manager: Any,
    operation: str,
    *,
    events: Sequence[EventBase] = (),
    summary: Summary | None = None,
    action: str | None = None,
    status: str = "ok",
    requested_count: int | None = None,
    generation_id: str | None = None,
    turn_number: int | None = None,
    defer_export: bool = False,
    references: _CompactionReferences | None = None,
) -> Callable[[], None] | None:
    """Notify an explicit observer; never change the operation or expose its text.

    ``events`` are values actually returned by one public read, not internal
    lookups. A failed all-or-nothing read passes no events. ``summary`` identifies
    a successful compaction. Requests identify a logical turn, not a provider
    attempt. With no observer this is a single task-local lookup and return.
    A compaction may reserve metadata before notification and defer exporting
    it until afterward; the returned completion callback is also fail-open.
    """
    observer = _observer.get()
    if observer is None:
        return
    try:
        window = _deferred_exports.get()
        finish = observer(
            manager=manager,
            operation=operation,
            events=events,
            summary=summary,
            action=action,
            status=status,
            requested_count=requested_count,
            generation_id=generation_id,
            turn_number=turn_number,
            defer_export=defer_export or window is not None,
            references=references,
        )
        if finish is not None and (defer_export or window is not None):

            def finish_safely() -> None:
                """Optional export cannot mask a subscriber's exception or result."""
                try:
                    finish()
                except (Exception, asyncio.CancelledError) as exc:
                    _warn_failure(exc)

            if defer_export:
                return finish_safely
            complete_context_export(finish_safely)
    except (Exception, asyncio.CancelledError) as exc:
        # Do not log an exception message that could contain source/query text.
        _warn_failure(exc)
