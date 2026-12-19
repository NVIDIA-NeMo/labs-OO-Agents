# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Optional context-operation observation, without a tracing dependency."""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

from nooa.context_blocks import EventStatus
from nooa.events import EventBase, Summary

_observer: ContextVar[Callable[..., Callable[[], None] | None] | None] = ContextVar(
    "nooa_context_observer", default=None
)
_log = logging.getLogger(__name__)
# Internal notification-work cap, not a user-content preview or display limit.
_MAX_DEFERRED_SCOPES = 128


class _CompactionProof:
    """Bounded prepared identities and their confirmed status-write results."""

    def __init__(self) -> None:
        self.expected: dict[str, str] = {}
        self.confirmed: set[str] = set()


def _new_compaction_proof() -> _CompactionProof | None:
    if _observer.get() is None:
        return None
    try:
        return _CompactionProof()
    except (Exception, asyncio.CancelledError) as exc:
        _warn_failure(exc)
        return None


class _EventWriteReceipt:
    def __init__(
        self, backend: Any, tag: str, expected_id: str, expected_status: EventStatus | None
    ) -> None:
        self.backend: Any = backend
        self.tag = tag
        self.expected_id = expected_id
        self.expected_status = expected_status
        self.active = True
        self.seen = False
        self.confirmed = False
        self.lock = threading.Lock()

    def record(self, backend: Any, tag: str, event_id: str, status: EventStatus | None) -> None:
        with self.lock:
            if not self.active or self.backend is not backend or self.tag != tag:
                return
            matches = event_id == self.expected_id and status == self.expected_status
            self.confirmed = matches and (not self.seen or self.confirmed)
            self.seen = True

    def close(self) -> None:
        with self.lock:
            self.active = False
            self.backend = None  # Inherited closed contexts must not retain storage.


_event_receipt: ContextVar[_EventWriteReceipt | None] = ContextVar(
    "nooa_context_event_receipt", default=None
)


@contextmanager
def _watch_event_write(
    backend: Any,
    tag: str,
    expected_id: str,
    *,
    expected_status: EventStatus | None = EventStatus.ARCHIVED,
) -> Iterator[_EventWriteReceipt | None]:
    receipt, token = None, None
    try:
        try:
            receipt = _EventWriteReceipt(backend, tag, expected_id, expected_status)
            token = _event_receipt.set(receipt)
        except (Exception, asyncio.CancelledError) as exc:
            _warn_failure(exc)
        yield receipt
    finally:
        try:
            if receipt is not None:
                receipt.close()
            if token is not None:
                _event_receipt.reset(token)
        except (Exception, asyncio.CancelledError) as exc:
            _warn_failure(exc)


def _event_receipt_requested(
    backend: Any, tag: str, expected_status: EventStatus | None = EventStatus.ARCHIVED
) -> bool:
    receipt = _event_receipt.get()
    return bool(
        receipt is not None
        and receipt.active
        and receipt.backend is backend
        and receipt.tag == tag
        and receipt.expected_status == expected_status
    )


def _record_event_write(backend: Any, tag: str, event_id: str, status: EventStatus | None) -> None:
    receipt = _event_receipt.get()
    if receipt is not None:
        try:
            receipt.record(backend, tag, event_id, status)
        except (Exception, asyncio.CancelledError) as exc:
            _warn_failure(exc)


class _DiagnosticTiming:
    """One timer's union of diagnostic intervals, shared by copied contexts."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active = 0
        self.started = 0.0
        self.elapsed = 0.0
        self.ended = 0.0
        self.closed = False

    def begin(self) -> bool:
        with self.lock:
            if self.closed:
                return False
            if self.active == 0:
                self.started = time.perf_counter()
            self.active += 1
            return True

    def finish(self) -> None:
        with self.lock:
            self.active -= 1
            if self.closed:
                return
            if self.active == 0:
                self.elapsed += max(0.0, time.perf_counter() - self.started)

    def close(self) -> tuple[float, float]:
        with self.lock:
            if not self.closed:
                self.ended = time.perf_counter()
                if self.active:
                    self.elapsed += max(0.0, self.ended - self.started)
                self.closed = True
            return self.ended, self.elapsed


_diagnostic_windows: ContextVar[tuple[_DiagnosticTiming, ...]] = ContextVar(
    "nooa_context_diagnostic_timers", default=()
)


@contextmanager
def _diagnostic_timing() -> Iterator[_DiagnosticTiming]:
    """Close accounting before inherited workers can charge later work."""
    window = _DiagnosticTiming()
    parents = tuple(parent for parent in _diagnostic_windows.get() if not parent.closed)
    token = _diagnostic_windows.set((*parents, window))
    try:
        yield window
    finally:
        window.close()
        _diagnostic_windows.reset(token)


@contextmanager
def _measure_context_observation() -> Iterator[None]:
    """Count nested and concurrent observations once per active timer."""
    admitted = [window for window in _diagnostic_windows.get() if window.begin()]
    try:
        yield
    finally:
        for window in reversed(admitted):
            window.finish()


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
                with _measure_context_observation():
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
            with _measure_context_observation():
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


def _archive_token(manager: Any) -> object | None:
    """Snapshot an observed archive without adding failures to public reads."""
    if _observer.get() is None:
        return None
    try:
        return getattr(manager, "_diagnostic_archive", None)
    except (Exception, asyncio.CancelledError) as exc:
        _warn_failure(exc)
        return None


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
    archive_token: object | None = None,
    confirmation: _CompactionProof | None = None,
    write_confirmed: bool = True,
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
        with _measure_context_observation():
            archive = {"archive_token": archive_token} if archive_token is not None else {}
            if confirmation is not None:
                archive["confirmation"] = confirmation
            if not write_confirmed:
                archive["write_confirmed"] = False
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
                **archive,
            )
        if finish is not None and (defer_export or window is not None):

            def finish_safely() -> None:
                """Optional export cannot mask a subscriber's exception or result."""
                try:
                    with _measure_context_observation():
                        finish()
                except (Exception, asyncio.CancelledError) as exc:
                    _warn_failure(exc)

            if defer_export:
                return finish_safely
            complete_context_export(finish_safely)
    except (Exception, asyncio.CancelledError) as exc:
        # Do not log an exception message that could contain source/query text.
        _warn_failure(exc)
