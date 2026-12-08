# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stable processor ownership across exporter cutover and SDK shutdown."""

from __future__ import annotations

import threading
from time import monotonic

from opentelemetry.sdk.trace import SynchronousMultiSpanProcessor

from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter


class ExporterSpanProcessor(SynchronousMultiSpanProcessor):
    """Keep one SDK child whose shutdown snapshots the final selected exporters.

    The SDK may snapshot its own processor tuple before a concurrent cutover.
    Keeping this owner stable lets both paths serialize on the owner's lock,
    without holding that lock during span export or shutdown I/O.
    """

    def __init__(self) -> None:
        """Own active processors and detached JSONL writes until they drain."""
        super().__init__()
        self._closed = False
        self._pending_lock = threading.Lock()
        self._pending: dict[object, list[tuple[OtlpJsonFileExporter, int]]] = {}

    def ensure_open(self) -> None:
        """Called under the cutover lock before changing the processor tuple."""
        if self._closed:
            raise RuntimeError("Cannot reconfigure a tracing provider after shutdown")

    def close(self) -> None:
        """Stop new handoffs; the caller holds the cutover lock."""
        self._closed = True

    def register(self, drains: list[tuple[OtlpJsonFileExporter, int]]) -> object:
        """Register before publication so shutdown finds every accepted write."""
        token = object()
        with self._pending_lock:
            if drains:
                self._pending[token] = drains
        return token

    def complete(self, token: object) -> None:
        """Forget a completed retirement without changing a later activation."""
        with self._pending_lock:
            self._pending.pop(token, None)

    def _drain(self, timeout: float | None) -> bool:
        """Wait for detached generations outside the publication lock."""
        deadline = monotonic() + timeout if timeout is not None else None
        with self._pending_lock:
            pending = list(self._pending.items())
        for token, drains in pending:
            for exporter, generation in drains:
                remaining = max(0.0, deadline - monotonic()) if deadline is not None else None
                if not exporter._finish_shutdown(generation, timeout=remaining):
                    return False
            self.complete(token)
        return True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Share one timeout between retired writes and current processors."""
        deadline = monotonic() + timeout_millis / 1000
        if not self._drain(timeout_millis / 1000):
            return False
        return super().force_flush(max(0, int((deadline - monotonic()) * 1000)))

    def shutdown(self) -> None:
        """Close reconfiguration and capture the final tuple in one critical section."""
        with self._lock:
            self.close()
            processors = self._span_processors
        self._drain(None)
        for processor in processors:
            processor.shutdown()
