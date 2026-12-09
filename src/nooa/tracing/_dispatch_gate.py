# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coordinate SDK span dispatch with replacement of exporter processors."""

from __future__ import annotations

import threading
from contextlib import contextmanager
from typing import Any


class DispatchGate:
    """Keep the SDK dispatcher instance retained by existing tracers and spans.

    Gating the whole on_end fan-out keeps a span on one processor generation.
    Exporter-level gates cannot do this: an SDK processor that has already
    accepted a span will not retry it when its exporter closes.
    """

    def __init__(self, multi: Any, lifecycle_lock: Any) -> None:
        self._dispatch = multi.on_end
        self._flush = multi.force_flush
        self._shutdown = multi.shutdown
        self._lifecycle_lock = lifecycle_lock
        self._idle = threading.Condition()
        self._switching = False
        self._active = 0
        self.retired: list[Any] = []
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
        with self._lifecycle_lock:
            return self._flush(timeout_millis)

    def retry_retired(self) -> None:
        """Retry exporters whose SDK processors have already become terminal."""
        failures = []
        for processor in tuple(self.retired):
            inner = getattr(processor, "inner", processor)
            exporter = getattr(inner, "span_exporter", None)
            try:
                # SDK BatchSpanProcessor.shutdown returns immediately after
                # its first attempt, even if the exporter shutdown raised.
                (exporter if exporter is not None else processor).shutdown()
            except BaseException as exc:
                failures.append(exc)
            else:
                self.retired.remove(processor)
        if failures:
            raise failures[0]

    def shutdown(self) -> None:
        with self._lifecycle_lock:
            try:
                self._shutdown()
            finally:
                self.retry_retired()


def dispatch_gate(multi: Any, lifecycle_lock: Any) -> DispatchGate:
    """Install once, including when adopting an externally created provider."""
    gate = getattr(multi, "_nooa_dispatch_gate", None)
    if gate is None:
        gate = DispatchGate(multi, lifecycle_lock)
        multi._nooa_dispatch_gate = gate
    return gate
