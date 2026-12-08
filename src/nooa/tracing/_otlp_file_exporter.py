# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""OTLP JSON file exporter.

Writes spans as standard OTLP JSON (``TracesData``) objects, one per line, to
JSONL files.  This follows the `OTLP File Exporter specification
<https://opentelemetry.io/docs/specs/otel/protocol/file-exporter/>`_.

Session-based file routing: spans are written to
``{trace_dir}/{session_id}.jsonl`` based on the ``session.id`` span attribute
(stamped by :class:`SessionSpanProcessor`).
"""

from __future__ import annotations

import json
import logging
import threading
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from time import monotonic
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, SpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from nooa.tracing._file_locks import file_locks
from nooa.tracing._otlp_serialize import build_resource_spans

log = logging.getLogger(__name__)


class OtlpJsonFileExporter(SpanExporter):
    """Export spans as OTLP JSONL files.

    Each line in the output file is a complete ``TracesData`` JSON object::

        {"resourceSpans":[{"resource":{...},"scopeSpans":[...]}]}

    File routing uses the ``session.id`` span attribute:

    - Spans with ``session.id`` are written to ``{trace_dir}/{session_id}.jsonl``.
    - Spans without one fall back to a timestamp-based default file.
    """

    def __init__(self, trace_dir: str | Path):
        """Keep routing metadata separate from each target's write lock."""
        self.trace_dir = Path(trace_dir)
        self.trace_dir.mkdir(parents=True, exist_ok=True)

        self._lock = threading.Lock()
        self._idle = threading.Condition(self._lock)
        self._active_exports: dict[int, int] = {}
        self._generation = 0
        self._shutdown = False
        self._file_locks = file_locks
        self._initialized_files: set[Path] = set()
        self._default_file: Path | None = None

    @property
    def default_file(self) -> Path | None:
        """Path to the timestamp-based file used for spans without session.id."""
        return self._default_file

    # ------------------------------------------------------------------
    # Export
    # ------------------------------------------------------------------

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Export spans, routing each to the file matching its ``session.id``."""
        with self._idle:
            if self._shutdown:
                return SpanExportResult.FAILURE
            generation = self._generation
            self._active_exports[generation] = self._active_exports.get(generation, 0) + 1
        error = None
        try:
            by_file: dict[Path, list[ReadableSpan]] = {}
            for span in spans:
                target = self._target_file(span)
                by_file.setdefault(target, []).append(span)

            for target_file, file_spans in by_file.items():
                resource_spans = build_resource_spans(file_spans)
                payload = {"resourceSpans": resource_spans}
                line = json.dumps(payload, separators=(",", ":"), default=str) + "\n"
                with self._file_locks.for_path(target_file):
                    self._ensure_file(target_file)
                    with open(target_file, "a", encoding="utf-8") as fh:
                        fh.write(line)
        except Exception as e:
            error = e
        finally:
            with self._idle:
                self._active_exports[generation] -= 1
                if not self._active_exports[generation]:
                    del self._active_exports[generation]
                self._idle.notify_all()
        if error is not None:
            log.warning("Error exporting spans: %s", error, exc_info=error)
            return SpanExportResult.FAILURE
        return SpanExportResult.SUCCESS

    def _target_file(self, span: ReadableSpan) -> Path:
        """Determine the output file based on the span's ``session.id``."""
        session_id = (span.attributes or {}).get("session.id")
        if session_id:
            return self.trace_dir / f"{session_id}.jsonl"
        # Lazy-create a fallback file for spans without session.id
        if self._default_file is None:
            with self._lock:
                if self._default_file is None:
                    from datetime import UTC

                    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
                    self._default_file = self.trace_dir / f"{timestamp}.jsonl"
        return self._default_file

    def _ensure_file(self, path: Path) -> None:
        """Initialize under the caller's target lock, without global I/O locking."""
        with self._lock:
            initialized = path in self._initialized_files
        if not initialized:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.touch()
            with self._lock:
                self._initialized_files.add(path)

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def describe(self, session_id: str | None = None) -> str:
        """Human-readable description of this exporter."""
        name = f"{session_id}.jsonl" if session_id else "*.jsonl"
        return f"otlp-file:{self.trace_dir / name}"

    def _activate(self) -> None:
        """Start a new generation when a retired exporter is selected again."""
        with self._idle:
            if self._shutdown:
                self._generation += 1
                self._shutdown = False

    def _begin_shutdown(self) -> int:
        """Stop admission and capture the generation that must drain."""
        with self._idle:
            self._shutdown = True
            return self._generation

    def _finish_shutdown(self, generation: int, timeout: float | None = None) -> bool:
        """Drain prior generations without stopping a newer activation."""
        with self._idle:
            if not self._idle.wait_for(
                lambda: not any(g <= generation for g in self._active_exports), timeout=timeout
            ):
                return False
            if self._shutdown and self._generation == generation:
                self._initialized_files.clear()
            return True

    def shutdown(self) -> None:
        """Stop accepting exports, then wait for admitted appends to finish."""
        self._finish_shutdown(self._begin_shutdown())

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        # No-op: export() opens files in append mode and closes them immediately,
        # so all data is flushed to disk on each export() call.
        return True


class RetiredFileExports(SpanProcessor):
    """Keep detached JSONL writes reachable by provider flush and shutdown."""

    def __init__(self, cutover_lock: Any):
        self._cutover_lock = cutover_lock
        self._lock = threading.Lock()
        self._closed = False
        self._pending: dict[object, list[tuple[OtlpJsonFileExporter, int]]] = {}

    def ensure_open(self) -> None:
        """Called under the provider's cutover lock before reconfiguration."""
        if self._closed:
            raise RuntimeError("Cannot reconfigure a tracing provider after shutdown")

    def reopen(self) -> None:
        """Allow explicit initialization on a reused SDK provider; retain pending drains."""
        self._closed = False

    def register(self, drains: list[tuple[OtlpJsonFileExporter, int]]) -> object:
        """Register before publication so shutdown can find every accepted write."""
        token = object()
        with self._lock:
            if drains:
                self._pending[token] = drains
        return token

    def complete(self, token: object) -> None:
        with self._lock:
            self._pending.pop(token, None)

    def close(self) -> None:
        """Stop new handoffs; the caller holds the provider's cutover lock."""
        self._closed = True

    def _drain(self, timeout: float | None) -> bool:
        deadline = monotonic() + timeout if timeout is not None else None
        with self._lock:
            pending = list(self._pending.items())
        for token, drains in pending:
            for exporter, generation in drains:
                remaining = max(0.0, deadline - monotonic()) if deadline is not None else None
                if not exporter._finish_shutdown(generation, timeout=remaining):
                    return False
            self.complete(token)
        return True

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        return self._drain(timeout_millis / 1000)

    def shutdown(self) -> None:
        with self._cutover_lock:
            self.close()
        self._drain(None)
