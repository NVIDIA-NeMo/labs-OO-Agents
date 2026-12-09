# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Opt-in, bounded metadata tracing for compaction and public event reads."""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import ExitStack, contextmanager
from functools import partial
from itertools import islice
from time import time_ns
from typing import Any
from uuid import uuid4
from weakref import WeakKeyDictionary

from opentelemetry import trace

from nooa.config import TruncationConfig, effective
from nooa.events import EventBase, Summary
from nooa.runtime._context_observation import (
    _CompactionReferences,
    _context_reference,
    _observer,
    complete_context_export,
    context_exports_deferred,
    metadata_digest,
    reserve_context_scope,
)

_PREFIX = "nooa.context."
# Protocol work/identity bounds, not previews of user values. Oversize identities
# are omitted and counted rather than cut into possibly ambiguous identifiers.
_MAX_IDENTITY_CHARS = 128


class _Capture:
    """One finite observation window, inherited by awaited child tasks."""

    def __init__(self, tracer: Any, span: Any):
        """Own metadata counters and weak archive identities for one scope."""
        self.tracer = tracer
        self.span = span
        self.id = uuid4().hex
        self.managers: WeakKeyDictionary[Any, str] = WeakKeyDictionary()
        self.total = 0
        self.recorded = 0
        self.errors = 0
        self.closed = False
        self.lock = threading.RLock()

    def prepare_references(self) -> _CompactionReferences | None:
        """Reuse required provenance reads only while another operation fits."""
        with self.lock:
            config = effective(TruncationConfig)
            if not self.closed and self.total < config.trace_context_max_operations:
                return _CompactionReferences(config.trace_context_max_refs)
        return None

    def __call__(
        self, *, defer_export: bool = False, **operation: Any
    ) -> Callable[[], None] | None:
        """Record metadata only; isolate every observation failure from execution."""
        # asyncio.to_thread and explicit copy_context also propagate observers.
        # Serialize identities/counters with close(), never storage or span I/O.
        with self.lock:
            if self.closed:
                return
            self.total += 1
            if operation["operation"] == "collapse" and operation["status"] != "ok":
                # A failed mutation is a coverage gap, never a successful
                # summary row with missing identity/action fields.
                return
            try:
                config = effective(TruncationConfig)
                if self.total > config.trace_context_max_operations:
                    return
                sequence = self.total
                manager = operation["manager"]
                manager_id = self.managers.get(manager)
                if manager_id is None:
                    manager_id = self.managers[manager] = uuid4().hex
            except (Exception, asyncio.CancelledError):
                self.errors += 1
                return
        try:
            finish = self._record(
                config=config, sequence=sequence, manager_id=manager_id, **operation
            )
        except (Exception, asyncio.CancelledError):
            with self.lock:
                if not self.closed:
                    self.errors += 1
            return
        if defer_export:
            return finish
        finish()

    def _record(
        self,
        *,
        config: TruncationConfig,
        sequence: int,
        manager_id: str,
        manager: Any,
        operation: str,
        events: Sequence[EventBase],
        summary: Summary | None,
        action: str | None,
        status: str,
        requested_count: int | None,
        generation_id: str | None,
        turn_number: int | None,
        references: _CompactionReferences | None = None,
    ) -> Callable[[], None]:
        """Prepare a normal span so SDK event-count limits do not discard operations."""
        from nooa.tracing import capture_trace_context

        attrs: dict[str, Any] = {
            _PREFIX + "version": 1,
            _PREFIX + "capture_id": self.id,
            _PREFIX + "sequence": sequence,
            _PREFIX + "manager_id": manager_id,
            _PREFIX + "operation": operation,
            _PREFIX + "status": status,
        }
        if requested_count is not None:
            attrs[_PREFIX + "requested_count"] = requested_count
        if action is not None:
            attrs[_PREFIX + "action"] = action
        # snapshot: allow reject oversized protocol identities; shortening would create false joins
        if self._identity(generation_id):
            attrs["generation.id"] = generation_id
        if type(turn_number) is int and turn_number > 0:
            attrs["nooa.llm.turn_index"] = turn_number
        if summary is not None:
            if not self._identity(summary.id) or not self._identity(summary.tag):
                raise ValueError("Invalid summary identity")
            attrs[_PREFIX + "summary_id"] = summary.id
            attrs[_PREFIX + "summary_tag"] = summary.tag
            total = len(summary.children_tags)
            # snapshot: allow metadata collection budget, not an event-content preview.
            # Nested compaction must not add diagnostic storage I/O between
            # another Summary's handlers. Keep its missing references explicit.
            events = (
                []
                if references is not None or context_exports_deferred()
                else [
                    manager.get(tag)
                    for tag in summary.children_tags[: config.trace_context_max_refs]
                ]
            )
        else:
            total = len(events)
        refs = []
        # snapshot: allow bounded metadata collection, not a preview of event content.
        for event in islice(events, config.trace_context_max_refs):
            if event is None or not self._identity(event.id) or not self._identity(event.tag):
                continue
            refs.append(_context_reference(event))

        def set_references() -> None:
            """Finalize confirmed archive statuses, without any storage I/O."""
            values = refs
            if references is not None:
                # snapshot: allow metadata budget; retain complete IDs and explicit omissions.
                values = [
                    ref
                    for ref in islice(references.refs.values(), config.trace_context_max_refs)
                    if self._identity(ref.id) and self._identity(ref.tag)
                ]
            attrs[_PREFIX + "ref_ids"] = [ref.id for ref in values]
            attrs[_PREFIX + "ref_tags"] = [ref.tag for ref in values]
            attrs[_PREFIX + "ref_archived"] = [ref.archived for ref in values]
            attrs[_PREFIX + "ref_summaries"] = [ref.summary for ref in values]
            attrs[_PREFIX + "ref_kinds"] = [ref.kind for ref in values]
            attrs[_PREFIX + "ref_count"] = total
            attrs[_PREFIX + "omitted_refs"] = total - len(values)

        set_references()
        attrs["openinference.span.kind"] = "CHAIN"
        parent_context = capture_trace_context()
        started = False

        def emit() -> None:
            """Export prepared identity metadata, possibly after Summary notification."""
            nonlocal started
            with self.lock:
                if self.closed or started:
                    return
                started = True
            try:
                if references is not None:
                    set_references()
                attrs[_PREFIX + "digest"] = metadata_digest(
                    {key: value for key, value in attrs.items() if key != "openinference.span.kind"}
                )
                with self.tracer.start_as_current_span(
                    "context_operation",
                    context=parent_context,
                    attributes=attrs,
                    record_exception=False,
                    set_status_on_exception=False,
                ) as span:
                    recording = span.is_recording()
            except (Exception, asyncio.CancelledError):
                with self.lock:
                    if not self.closed:
                        self.errors += 1
            else:
                with self.lock:
                    if (
                        not self.closed
                        and recording
                        and span.get_span_context().trace_id
                        == self.span.get_span_context().trace_id
                    ):
                        self.recorded += 1

        return emit

    @staticmethod
    def _identity(value: Any) -> bool:
        """Accept bounded opaque identifiers without exporting arbitrary values."""
        return isinstance(value, str) and 0 < len(value) <= _MAX_IDENTITY_CHARS

    def close(self) -> None:
        """Seal without waiting for exports; unfinished operations count as omitted."""
        with self.lock:
            if self.closed:
                return
            self.closed = True
            self.managers.clear()
            attrs = {
                _PREFIX + "version": 1,
                _PREFIX + "capture_id": self.id,
                _PREFIX + "expected_operations": self.total,
                _PREFIX + "recorded_operations": self.recorded,
                _PREFIX + "omitted_operations": self.total - self.recorded,
                _PREFIX + "observer_errors": self.errors,
            }
        self.span.set_attributes(attrs)


@contextmanager
def context_diagnostics() -> Iterator[None]:
    """Trace successful compactions, public event reads and logical requests.

    Enable ordinary tracing first, then wrap the work with this scope. It adds
    bounded metadata spans, not model calls or prompt contents. Read limits from
    the current ``TruncationConfig`` at each operation. No-op without a recording
    tracer. Nested scopes are separate captures; a child task must be awaited
    within its scope to remain in that capture's observation window.
    Reads queued by an outer Summary notification count as omitted if this
    scope closes before that notification finishes. Its span context detaches
    immediately; exporting the scope span is also deferred during notification.
    A notification window admits at most 128 recording scopes, including empty
    ones. Additional scopes run their bodies untraced rather than export inline.

    API returns do not establish model delivery, interpretation or correctness.
    Direct backend reads and membership checks are not public evidence returns.
    Nothing here infers the reason for compaction or measures provider cost.
    """
    scope = ExitStack()
    span = None
    recording = False
    capture = None
    token = None
    # Every scope owns its observation window, even when sampling or setup fails.
    mask = _observer.set(None)
    release_scope = None
    try:
        try:
            admitted, release_scope = reserve_context_scope()
            if admitted:
                tracer = trace.get_tracer(__name__)
                span = scope.enter_context(
                    tracer.start_as_current_span(
                        "context_diagnostics",
                        record_exception=False,
                        set_status_on_exception=False,
                        end_on_exit=False,
                    )
                )
                recording = span.is_recording()
                if recording:
                    capture = _Capture(tracer, span)
                    token = _observer.set(capture)
        except (Exception, asyncio.CancelledError):
            pass  # A broken tracing provider must not prevent the work from running.
        yield
    finally:
        if token is not None:
            _observer.reset(token)
        _observer.reset(mask)
        if release_scope is not None and not recording:
            release_scope()
        if capture is not None:
            try:
                capture.close()
            except (Exception, asyncio.CancelledError):
                with capture.lock:
                    capture.closed = True
                    capture.managers.clear()
        try:
            # Do not pass application exceptions to diagnostic span processors.
            scope.close()
        except (Exception, asyncio.CancelledError):
            pass
        if span is not None:
            try:
                # Detach first; only the SDK end/export may wait for notification.
                if recording:
                    complete_context_export(partial(span.end, end_time=time_ns()))
                else:
                    span.end()
            except (Exception, asyncio.CancelledError):
                pass
