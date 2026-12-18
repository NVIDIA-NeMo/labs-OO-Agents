# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinate SDK span dispatch with replacement of exporter processors."""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, field
from time import monotonic_ns
from typing import Any

from opentelemetry.sdk.trace import ConcurrentMultiSpanProcessor
from opentelemetry.sdk.trace.export import BatchSpanProcessor


def _terminal_batch(processor: Any) -> Any:
    """Return known terminal SDK batch state, whose shutdown cannot retry cleanup."""
    inner = getattr(processor, "inner", processor)
    if isinstance(inner, BatchSpanProcessor):
        batch = getattr(inner, "_batch_processor", None)
        if getattr(batch, "_shutdown", False) is True:
            return batch
    return None


def _stopped_and_drained_batch(processor: Any) -> bool:
    """A terminal SDK batch cannot flush again; require its worker and queue to be empty."""
    batch = _terminal_batch(processor)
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
    admission_epoch: int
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
        self._admission_epoch = 0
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
            if isinstance(self._multi, ConcurrentMultiSpanProcessor):
                # The SDK may raise from one future before awaiting its
                # siblings. Keep this admission until every submitted callback
                # completes, including callbacks still about to enqueue a span.
                futures = []
                failure = None
                try:
                    for processor in self._multi._span_processors:
                        futures.append(self._multi._executor.submit(processor.on_end, span))
                except BaseException as exc:
                    failure = exc
                for future in futures:
                    try:
                        future.result()
                    except BaseException as exc:
                        if failure is None:
                            failure = exc
                if failure is not None:
                    raise failure
            else:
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
                self._admission_epoch += 1
                self._switching = False
                self._idle.notify_all()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        deadline = monotonic_ns() + timeout_millis * 1_000_000
        remaining = max(0, deadline - monotonic_ns())
        if not self._lifecycle_lock.acquire(timeout=remaining / 1_000_000_000):
            return False
        try:
            remaining = deadline - monotonic_ns()
            if remaining <= 0:
                return False
            # SDK timeouts are whole milliseconds: a positive fractional
            # remainder permits a nonblocking attempt, never an extra millisecond.
            return self._flush(remaining // 1_000_000)
        finally:
            self._lifecycle_lock.release()

    def flush_before_handoff(self, processor: Any, timeout_millis: int) -> None:
        """Bound each wait and share one unfinished SDK flush per processor."""
        deadline = monotonic_ns() + timeout_millis * 1_000_000
        while True:
            remaining = deadline - monotonic_ns()
            if remaining <= 0:
                raise TimeoutError(
                    "Timed out flushing file spans; tracing reconfiguration was not completed"
                )
            with self._flush_lock:
                pending = self._pending_flushes.get(processor)
                if pending is None:
                    pending = _PendingFlush(self._admission_epoch)
                    self._pending_flushes[processor] = pending
                    budget = remaining // 1_000_000

                    def flush(pending: _PendingFlush = pending, budget: int = budget) -> None:
                        try:
                            if not processor.force_flush(budget) and not _stopped_and_drained_batch(
                                processor
                            ):
                                raise TimeoutError(
                                    "File span processor could not flush before reconfiguration"
                                )
                        except BaseException as exc:
                            pending.failure = exc
                        finally:
                            with self._flush_lock:
                                self._pending_flushes.pop(processor, None)
                                pending.done.set()

                    # Share unfinished SDK work, but not its acknowledgment
                    # across a window in which dispatch could admit more spans.
                    worker = threading.Thread(target=flush, name="trace-file-handoff", daemon=True)
                    try:
                        worker.start()
                    except BaseException:
                        self._pending_flushes.pop(processor, None)
                        raise
            remaining_seconds = max(0, deadline - monotonic_ns()) / 1_000_000_000
            if not pending.done.wait(remaining_seconds):
                raise TimeoutError(
                    "Timed out flushing file spans; tracing reconfiguration was not completed"
                )
            if pending.failure is not None:
                raise pending.failure
            if pending.admission_epoch == self._admission_epoch:
                return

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

        def cleanup(attempt: tuple[Any, bool]) -> BaseException | None:
            processor, retry = attempt
            inner = getattr(processor, "inner", processor)
            exporter = getattr(inner, "span_exporter", None)
            try:
                if _terminal_batch(processor) is not None and not _stopped_and_drained_batch(
                    processor
                ):
                    # An adopted SDK shutdown can be a no-op while its worker
                    # still owns queued spans. Retain cleanup instead of closing
                    # a foreign exporter too early or assuming it already closed.
                    raise TimeoutError(
                        "Terminal batch is still draining; tracing reconfiguration "
                        "was not completed. Exporter cleanup remains pending"
                    )
                # SDK BatchSpanProcessor.shutdown returns immediately after
                # its first attempt, even if the exporter shutdown raised.
                target = (
                    exporter
                    if exporter is not None
                    and _terminal_batch(processor) is not None
                    and (retry or _stopped_and_drained_batch(processor))
                    else processor
                )
                target.shutdown()
                if exporter is not None and getattr(exporter, "is_shutdown", None) is False:
                    # Also handle an adopted processor that was already
                    # terminal before NOOA first observed its failed drain.
                    exporter.shutdown()
            except BaseException as exc:
                return exc
            return None

        if attempts and isinstance(self._multi, ConcurrentMultiSpanProcessor):
            # Shutdown callbacks can end spans on the replacement. Keep the
            # dispatch executor available while preserving its configured width.
            with ThreadPoolExecutor(max_workers=self._multi._executor._max_workers) as pool:
                results = list(pool.map(cleanup, attempts))
        else:
            results = map(cleanup, attempts)
        for (processor, _), failure in zip(attempts, results, strict=True):
            if failure is None:
                self.retired.remove(processor)
            else:
                failures.append(failure)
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
