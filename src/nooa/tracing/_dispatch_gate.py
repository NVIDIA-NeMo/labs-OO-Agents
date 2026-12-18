# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinate SDK span dispatch with replacement of exporter processors."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Any

from opentelemetry.sdk.trace.export import BatchSpanProcessor


def _stopped_and_drained_batch(processor: Any) -> bool:
    """A terminal SDK batch cannot flush again; require its worker and queue to be empty."""
    inner = getattr(processor, "inner", processor)
    if not isinstance(inner, BatchSpanProcessor):
        return False
    batch = getattr(inner, "_batch_processor", None)
    worker = getattr(batch, "_worker_thread", None)
    queue = getattr(batch, "_queue", None)
    return (
        getattr(batch, "_shutdown", False) is True
        and worker is not None
        and not worker.is_alive()
        and queue is not None
        and not queue
    )


@dataclass
class _PendingFlush:
    done: threading.Event = field(default_factory=threading.Event)
    failure: BaseException | None = None


class DispatchGate:
    """Keep the SDK dispatcher instance retained by existing tracers and spans.

    Gating the whole on_end fan-out keeps a span on one processor generation.
    Exporter-level gates cannot do this: an SDK processor that has already
    accepted a span will not retry it when its exporter closes.
    """

    def __init__(self, multi: Any, lifecycle_lock: Any) -> None:
        self._multi = multi
        self._dispatch = multi.on_end
        self._flush = multi.force_flush
        self._lifecycle_lock = lifecycle_lock
        self._idle = threading.Condition()
        self._switching = False
        self._active = 0
        self.retired: list[Any] = []
        self._flush_lock = threading.Lock()
        self._pending_flushes: dict[Any, _PendingFlush] = {}
        # Replacing provider._active_span_processor would strand tracers and
        # live spans that already retained this SDK dispatcher instance.
        multi.on_end = self.on_end
        multi.force_flush = self.force_flush
        multi.shutdown = self.shutdown

    def on_end(self, span: Any) -> None:
        with self._idle:
            self._idle.wait_for(lambda: not self._switching)
            self._active += 1
        try:
            self._dispatch(span)
        finally:
            with self._idle:
                self._active -= 1
                self._idle.notify_all()

    @contextmanager
    def quiesce(self, timeout_seconds: float):
        """Wait for admitted fan-outs; later spans wait for commit or refusal."""
        try:
            with self._idle:
                self._switching = True
                if not self._idle.wait_for(lambda: self._active == 0, timeout_seconds):
                    raise TimeoutError(
                        "Timed out waiting for span dispatch; "
                        "tracing reconfiguration was not completed"
                    )
            yield
        finally:
            with self._idle:
                self._switching = False
                self._idle.notify_all()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        deadline = monotonic_ns() + timeout_millis * 1_000_000
        remaining = max(0, deadline - monotonic_ns())
        if not self._lifecycle_lock.acquire(timeout=remaining / 1_000_000_000):
            return False
        try:
            remaining_millis = (deadline - monotonic_ns()) // 1_000_000
            if remaining_millis <= 0:
                return False
            return self._flush(remaining_millis)
        finally:
            self._lifecycle_lock.release()

    def flush_before_handoff(self, processor: Any, timeout_millis: int) -> None:
        """Bound each wait and share one unfinished SDK flush per processor."""
        deadline = monotonic_ns() + timeout_millis * 1_000_000
        with self._flush_lock:
            pending = self._pending_flushes.get(processor)
            if pending is None:
                pending = _PendingFlush()
                self._pending_flushes[processor] = pending

                def flush() -> None:
                    try:
                        if not processor.force_flush(
                            timeout_millis
                        ) and not _stopped_and_drained_batch(processor):
                            raise TimeoutError(
                                "File span processor could not flush before reconfiguration"
                            )
                    except BaseException as exc:
                        pending.failure = exc
                    finally:
                        with self._flush_lock:
                            self._pending_flushes.pop(processor, None)
                            pending.done.set()

                # SDKs may ignore the timeout argument or wait on an export
                # lock indefinitely. A timed-out handoff leaves this single
                # operation owned here; retries wait on it with a fresh budget.
                worker = threading.Thread(target=flush, name="trace-file-handoff", daemon=True)
                try:
                    worker.start()
                except BaseException:
                    self._pending_flushes.pop(processor, None)
                    raise
        remaining = max(0, deadline - monotonic_ns()) / 1_000_000_000
        if not pending.done.wait(remaining):
            raise TimeoutError(
                "Timed out flushing file spans; tracing reconfiguration was not completed"
            )
        if pending.failure is not None:
            raise pending.failure

    def retire(self, processors: tuple[Any, ...] | list[Any]) -> None:
        """Attempt all shutdowns and retain failures for direct exporter retry.

        Call only after reopening dispatch on a committed replacement, or
        during provider shutdown. Previously failed cleanup never gates commit.
        """
        previous = tuple(self.retired)
        failures = []
        attempts = [(processor, False) for processor in processors if processor not in previous]
        attempts.extend((processor, True) for processor in previous)
        for processor, retry in attempts:
            if not retry:
                self.retired.append(processor)
            inner = getattr(processor, "inner", processor)
            exporter = getattr(inner, "span_exporter", None)
            try:
                # SDK BatchSpanProcessor.shutdown returns immediately after
                # its first attempt, even if the exporter shutdown raised.
                cleanup = (
                    exporter
                    if exporter is not None and (retry or _stopped_and_drained_batch(processor))
                    else processor
                )
                cleanup.shutdown()
                if exporter is not None and getattr(exporter, "is_shutdown", None) is False:
                    # Also handle an adopted processor that was already
                    # terminal before NOOA first observed its failed drain.
                    exporter.shutdown()
            except BaseException as exc:
                failures.append(exc)
            else:
                self.retired.remove(processor)
        if failures:
            raise failures[0]

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            self.retire(tuple(self._multi._span_processors))


def dispatch_gate(multi: Any, lifecycle_lock: Any) -> DispatchGate:
    """Install once, including when adopting an externally created provider."""
    gate = getattr(multi, "_nooa_dispatch_gate", None)
    if gate is None:
        gate = DispatchGate(multi, lifecycle_lock)
        multi._nooa_dispatch_gate = gate
    return gate
