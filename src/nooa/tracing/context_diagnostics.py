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

from opentelemetry import context as otel_context
from opentelemetry import trace

from nooa.config import TruncationConfig, effective
from nooa.context_blocks import EventStatus
from nooa.events import EventBase, Summary
from nooa.runtime._context_observation import (
    _CompactionProof,
    _observer,
    complete_context_export,
    context_exports_deferred,
    metadata_digest,
    reserve_context_scope,
)
from nooa.tracing._session import get_session, get_span_attributes

_PREFIX = "nooa.context."
# Protocol work/identity bounds, not previews of user values. Oversize identities
# are omitted and counted rather than cut into possibly ambiguous identifiers.
_MAX_IDENTITY_CHARS = 128


def _routing_identity(context: Any = None) -> tuple[type[Any], Any] | None:
    """Match SessionSpanProcessor's override and both file exporters' routing."""
    value = get_span_attributes(context).get("session.id", get_session(context))
    # Preserve the SDK type: a string length limit treats True and "True"
    # differently even though an unrestricted exporter gives them the same name.
    return (type(value), value) if value else None


class _Capture:
    """One finite observation window, inherited by awaited child tasks."""

    def __init__(self, tracer: Any, span: Any):
        """Own metadata counters and weak archive identities for one scope."""
        self.tracer = tracer
        self.span = span
        self.id = uuid4().hex
        self.managers: WeakKeyDictionary[Any, tuple[Any, str]] = WeakKeyDictionary()
        self.session_id = get_session()
        self.routing_id = _routing_identity()
        self.trace_id = span.get_span_context().trace_id
        self.total = 0
        self.recorded = 0
        self.errors = 0
        self.closed = False
        self.lock = threading.RLock()

    def __call__(
        self,
        *,
        defer_export: bool = False,
        archive_token: object | None = None,
        confirmation: _CompactionProof | None = None,
        write_confirmed: bool = True,
        **operation: Any,
    ) -> Callable[[], None] | None:
        """Record metadata only; isolate every observation failure from execution."""
        # asyncio.to_thread and explicit copy_context also propagate observers.
        # Serialize identities/counters with close(), never storage or span I/O.
        if get_session() != self.session_id:
            return  # A capture's counters and records belong to one trace session.
        with self.lock:
            if self.closed:
                return
            self.total += 1
            try:
                if _routing_identity() != self.routing_id:
                    return  # An extra-attribute routing change is a counted omission.
                if not write_confirmed:
                    return  # A tag-based rewrite cannot name an unconfirmed object.
                if trace.get_current_span().get_span_context().trace_id != self.trace_id:
                    return  # Same-session trace handoffs are counted omissions.
                manager = operation["manager"]
                if archive_token is not None and archive_token is not getattr(
                    manager, "_diagnostic_archive", None
                ):
                    return  # Backend changed during the read; leave a counted omission.
                owner_ref = getattr(manager, "_diagnostic_owner", None)
                owner = owner_ref() if owner_ref is not None else None
                config = effective(TruncationConfig, owner)
                if self.total > config.trace_context_max_operations:
                    return
                sequence = self.total
                archive = (
                    archive_token
                    if archive_token is not None
                    else getattr(manager, "_diagnostic_archive", None)
                )
                previous = self.managers.get(manager)
                if previous is None or previous[0] is not archive:
                    previous = self.managers[manager] = (archive, uuid4().hex)
                manager_id = previous[1]
            except (Exception, asyncio.CancelledError):
                self.errors += 1
                return
        try:
            finish = self._record(
                config=config,
                sequence=sequence,
                manager_id=manager_id,
                confirmation=confirmation,
                **operation,
            )
            if archive_token is not None and archive_token is not getattr(
                operation["manager"], "_diagnostic_archive", None
            ):
                return  # Metadata lookups crossed an archive replacement.
        except (Exception, asyncio.CancelledError):
            with self.lock:
                if not self.closed:
                    self.errors += 1
            return
        if defer_export:
            return finish
        if finish is not None:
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
        confirmation: _CompactionProof | None = None,
    ) -> Callable[[], None] | None:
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
            # snapshot: metadata collection budget, not an event-content preview.
            # Nested compaction must not add diagnostic storage I/O between
            # another Summary's handlers. Keep its missing references explicit.
            events = (
                []
                if action != "create" or context_exports_deferred()
                else [
                    manager.get(tag)
                    for tag in summary.children_tags[: config.trace_context_max_refs]
                ]
            )
        else:
            total = len(events)
        refs = []
        # snapshot: bounded metadata collection, not a preview of event content.
        for event in islice(events, config.trace_context_max_refs):
            if event is None or not self._identity(event.id) or not self._identity(event.tag):
                continue
            refs.append(event)
        attrs[_PREFIX + "ref_ids"] = [event.id for event in refs]
        attrs[_PREFIX + "ref_tags"] = [event.tag for event in refs]
        # Creation metadata is prepared before mutation and emitted only after
        # success. Those children are archived by the committed compaction.
        attrs[_PREFIX + "ref_archived"] = [
            (summary is not None and action == "create") or event.status == EventStatus.ARCHIVED
            for event in refs
        ]
        attrs[_PREFIX + "ref_summaries"] = [isinstance(event, Summary) for event in refs]
        attrs[_PREFIX + "ref_count"] = total
        attrs[_PREFIX + "omitted_refs"] = total - len(refs)
        if confirmation is not None:
            confirmation.expected.update((event.tag, event.id) for event in refs)
        attrs[_PREFIX + "digest"] = metadata_digest(attrs)
        attrs["openinference.span.kind"] = "CHAIN"
        parent_context = capture_trace_context()
        if trace.get_current_span(parent_context).get_span_context().trace_id != self.trace_id:
            parent_context = otel_context.get_current()
            if trace.get_current_span(parent_context).get_span_context().trace_id != self.trace_id:
                return None
        if _routing_identity(parent_context) != self.routing_id:
            return None
        started = False

        def emit() -> None:
            """Export prepared identity metadata, possibly after Summary notification."""
            nonlocal started
            with self.lock:
                if self.closed or started:
                    return
                started = True
            try:
                if summary is not None and action == "create":
                    confirmed = confirmation.confirmed if confirmation is not None else set()
                    indices = [
                        i
                        for i, event_id in enumerate(attrs[_PREFIX + "ref_ids"])
                        if event_id in confirmed
                    ]
                    for field in ("ref_ids", "ref_tags", "ref_archived", "ref_summaries"):
                        attrs[_PREFIX + field] = [attrs[_PREFIX + field][i] for i in indices]
                    attrs[_PREFIX + "omitted_refs"] = total - len(indices)
                    attrs[_PREFIX + "digest"] = metadata_digest(
                        {
                            key: value
                            for key, value in attrs.items()
                            if key not in (_PREFIX + "digest", "openinference.span.kind")
                        }
                    )
                with self.tracer.start_as_current_span(
                    "context_operation",
                    context=parent_context,
                    attributes=attrs,
                    record_exception=False,
                    set_status_on_exception=False,
                ) as span:
                    recording = span.is_recording()
                    if recording:
                        # Stamp last, after SDK processors and diagnostic fields,
                        # so attribute-count eviction cannot change the route.
                        span.set_attribute(_PREFIX + "capture_id", self.id)
                        span.set_attribute(
                            "session.id", self.routing_id[1] if self.routing_id is not None else ""
                        )
            except (Exception, asyncio.CancelledError):
                with self.lock:
                    if not self.closed:
                        self.errors += 1
            else:
                with self.lock:
                    if not self.closed and recording:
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
        try:
            self.span.set_attributes(attrs)
        finally:
            self.span.set_attribute(_PREFIX + "capture_id", self.id)
            self.span.set_attribute(
                "session.id", self.routing_id[1] if self.routing_id is not None else ""
            )


@contextmanager
def context_diagnostics() -> Iterator[None]:
    """Trace successful compactions, public event reads and logical requests.

    Enable ordinary tracing first, then wrap the work with this scope. It adds
    bounded metadata spans, not model calls or prompt contents. Read limits from
    the current ``TruncationConfig`` at each operation. No-op without a recording
    tracer. Nested scopes are separate captures; a child task must be awaited
    within its scope to remain in that capture's observation window.
    Only work in the scope's starting trace session is observed; open a nested
    scope to capture work under another session. Backend replacements receive
    a new archive identity within the capture.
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
    token = _observer.set(None)
    release_scope = None
    entered_context = None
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
                entered_context = otel_context.get_current()
                recording = span.is_recording()
                if recording:
                    capture = _Capture(tracer, span)
                    _observer.set(capture)
        except (Exception, asyncio.CancelledError):
            pass  # A broken tracing provider must not prevent the work from running.
        yield
    finally:
        if token is not None:
            _observer.reset(token)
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
            exit_context = otel_context.get_current()
            try:
                scope.close()
            finally:
                # Undo our lexical binding while preserving application changes
                # to persistent parents, attributes, sessions and cleared keys.
                if entered_context is not None:
                    changed = {
                        key: value
                        for key, value in exit_context.items()
                        if key not in entered_context or entered_context[key] is not value
                    }
                    removed = entered_context.keys() - exit_context.keys()
                    if changed or removed:
                        restored = dict(otel_context.get_current())
                        for key in removed:
                            restored.pop(key, None)
                        restored.update(changed)
                        otel_context.attach(otel_context.Context(restored))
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
