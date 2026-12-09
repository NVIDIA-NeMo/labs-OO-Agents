# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Selection-scoped admission and recoverable exporter retirement."""

from __future__ import annotations

import threading
from collections.abc import Sequence
from time import monotonic
from typing import Any

from opentelemetry.sdk.trace import ReadableSpan, SynchronousMultiSpanProcessor
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from nooa.tracing._exporter_context import (
    exporter_callback,
    exporter_lease,
    in_exporter_callback,
)
from nooa.tracing._journal_exporter import JournalExporter
from nooa.tracing._journal_file_exporter import JournalFileExporter
from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter
from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor


class SelectedExporter(SpanExporter):
    """Bind exporter cleanup to a selection, not a later reused instance."""

    def __init__(self, exporter: SpanExporter) -> None:
        """Capture the activation generation before publishing this selection."""
        self.exporter = exporter
        self.generation = (
            exporter._generation
            if isinstance(exporter, (OtlpJsonFileExporter, JournalExporter, JournalFileExporter))
            else 0
        )
        self.selection: ExporterSelection | None = None
        self._shutdown_done = False
        self._callback_checkpoint: int | None = None

    def activate(self) -> None:
        """Activate built-in leases atomically with selection publication."""
        if isinstance(self.exporter, (OtlpJsonFileExporter, JournalExporter, JournalFileExporter)):
            self.exporter._activate()
            self.generation = self.exporter._generation

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Complete admitted sends, even when delayed until after cutover."""
        selection = self.selection
        thread = threading.get_ident()
        ticket = None
        if selection is not None:
            with selection._idle:
                if selection._exports_closed:
                    return SpanExportResult.FAILURE
                selection._export_sequence += 1
                ticket = selection._export_sequence
                selection._exporting[ticket] = thread
        try:
            with exporter_callback(), exporter_lease(self.exporter, self.generation):
                return self.exporter.export(spans)
        finally:
            if selection is not None and ticket is not None:
                with selection._idle:
                    del selection._exporting[ticket]
                    selection._refresh_done()
                    selection._idle.notify_all()

    def close(self) -> None:
        """Revoke new direct/callback admission without waiting for accepted I/O."""
        if isinstance(self.exporter, OtlpJsonFileExporter):
            self.exporter._begin_shutdown(self.generation)
        elif isinstance(self.exporter, JournalFileExporter):
            if self._callback_checkpoint is None:
                self._callback_checkpoint = self.exporter._deactivate(self.generation)
        elif isinstance(self.exporter, JournalExporter):
            if self._callback_checkpoint is None:
                self._callback_checkpoint = self.exporter._deactivate(self.generation)

    def shutdown(self) -> None:
        """Do not stop a newer activation while draining this selection."""
        if self._shutdown_done:
            return
        with (
            exporter_callback(),
            exporter_lease(self.exporter, self.generation, self._callback_checkpoint),
        ):
            self.exporter.shutdown()
        self._shutdown_done = True

    def checkpoint(self) -> int | None:
        """Include entered JSONL exports and admitted portable callback records."""
        if isinstance(self.exporter, OtlpJsonFileExporter):
            return self.exporter._flush_checkpoint()
        if isinstance(self.exporter, JournalFileExporter):
            if self._callback_checkpoint is not None:
                return self._callback_checkpoint
            return self.exporter._writer._callback_checkpoint()
        if isinstance(self.exporter, JournalExporter):
            from nooa.tracing._litellm_journal import pending_checkpoint

            return (
                self._callback_checkpoint
                if self._callback_checkpoint is not None
                else pending_checkpoint()
            )
        return None

    def drain_callbacks(self, timeout: float | None = None) -> bool:
        """Cutover does not wait for portable records; final shutdown must do so."""
        if isinstance(self.exporter, JournalFileExporter) and self._callback_checkpoint is not None:
            return self.exporter._writer._flush_callbacks_until(self._callback_checkpoint, timeout)
        if isinstance(self.exporter, JournalExporter) and self._callback_checkpoint is not None:
            from nooa.tracing._litellm_journal import flush_pending

            return flush_pending(
                timeout=30.0 if timeout is None else timeout,
                checkpoint=self._callback_checkpoint,
                base_url=self.exporter._base_url,
            )
        return True

    def flush_checkpoint(self, checkpoint: int | None, timeout_millis: int) -> bool:
        """Flush captured work without waiting for a newer file generation."""
        with exporter_callback(), exporter_lease(self.exporter, self.generation, checkpoint):
            # The SDK base implementation returns None for its inherited no-op.
            # An exporter implementing flushing can still explicitly refuse it.
            return self.exporter.force_flush(timeout_millis) is not False


class ExporterSelection(SecretScrubSpanProcessor):
    """A NOOA-owned admission gate independent of private SDK shutdown flags."""

    def __init__(
        self, inner: Any, exporter: SelectedExporter, lock: Any, *, synchronous: bool
    ) -> None:
        """Share the short control lock; never hold it during SDK I/O."""
        super().__init__(inner)
        self.exporter = exporter
        self._synchronous = synchronous
        exporter.selection = self
        self._idle = threading.Condition(lock)
        self._sequence = 0
        self._active: dict[int, int] = {}
        self._exporting: dict[int, int] = {}
        self._export_sequence = 0
        self._exports_closed = False
        self._sdk_stopped = False
        self._closed = False
        self._done = False
        self._finishing: int | None = None
        self._flushing: int | None = None
        self._finish_lock = threading.Lock()

    def on_end(self, span: ReadableSpan) -> None:
        """Admit at processor entry, not when a dispatcher snapshots its tuple."""
        with self._idle:
            if self._closed:
                return
            self._sequence += 1
            ticket = self._sequence
            self._active[ticket] = threading.get_ident()
        try:
            with exporter_callback():
                super().on_end(span)
        finally:
            with self._idle:
                del self._active[ticket]
                self._idle.notify_all()

    def close(self) -> None:
        """Called under the owner's lock before publishing a replacement."""
        self._closed = True
        # Idempotent revocation must be retryable if an interruption lands
        # between closing the span gate and revoking journal admission.
        self.exporter.close()

    def checkpoint(self) -> tuple[int, int, int | None]:
        """Called at the same control boundary that captures processor selection."""
        return self._sequence, self._export_sequence, self.exporter.checkpoint()

    def _refresh_done(self) -> bool:
        """Only sealed exports and completed callback I/O release ownership."""
        if (
            self._sdk_stopped
            and self._exports_closed
            and self.exporter._shutdown_done
            and not self._active
            and not self._exporting
            and self.exporter.drain_callbacks(timeout=0)
        ):
            self._done = True
        return self._done

    def _reentrant(self) -> bool:
        """A callback cannot synchronously join the work that invoked it."""
        thread = threading.get_ident()
        return (
            in_exporter_callback()
            or thread in self._active.values()
            or thread in self._exporting.values()
            or thread in (self._finishing, self._flushing)
        )

    def finish_retirement(self, *, drain_callbacks: bool = False) -> bool:
        """Claim cleanup or join its owner; interrupted attempts remain owned."""
        with self._idle:
            if self._done:
                return True
            if self._reentrant():
                return False
        self._finish_lock.acquire()
        try:
            with self._idle:
                if self._done:
                    return True
                self._finishing = threading.get_ident()
                self._idle.wait_for(lambda: not self._active)
            if not self._sdk_stopped:
                with exporter_callback():
                    self.inner.shutdown()
                with self._idle:
                    # An SDK shutdown may time out while export is still in
                    # progress. Seal future worker entries, but keep that
                    # admitted export owned until its finally block exits.
                    self._exports_closed = True
                    self._sdk_stopped = True
            # Some SDK processors mark themselves stopped before exporter
            # shutdown. If that attempt failed, a retry must still reach it.
            with exporter_callback():
                self.exporter.shutdown()
            if drain_callbacks:
                self.exporter.drain_callbacks()
            with self._idle:
                return self._refresh_done()
        finally:
            with self._idle:
                self._finishing = None
                self._idle.notify_all()
            self._finish_lock.release()

    def flush_checkpoint(
        self, checkpoint: tuple[int, int, int | None], timeout_millis: int
    ) -> bool:
        """Wait for boundary work even if its selection retires during the wait."""
        deadline = monotonic() + timeout_millis / 1000
        ticket, export_ticket, file_ticket = checkpoint
        with self._idle:
            if self._done:
                return True
            if self._reentrant() or not self._idle.wait_for(
                lambda: not any(item <= ticket for item in self._active),
                timeout=max(0.0, deadline - monotonic()),
            ):
                return False
        if self._synchronous and isinstance(
            self.exporter.exporter, (OtlpJsonFileExporter, JournalFileExporter)
        ):
            # These synchronous processors have no SDK queue to flush. Joining
            # retirement here could wait for unrelated post-checkpoint writes.
            remaining = max(0, int((deadline - monotonic()) * 1000))
            return self.exporter.flush_checkpoint(file_ticket, remaining)
        with self._idle:
            if not self._idle.wait_for(
                lambda: not any(item <= export_ticket for item in self._exporting),
                timeout=max(0.0, deadline - monotonic()),
            ):
                return False
        if not self._finish_lock.acquire(timeout=max(0.0, deadline - monotonic())):
            return False
        try:
            with self._idle:
                if self._done:
                    return True
                self._flushing = threading.get_ident()
            remaining = max(0, int((deadline - monotonic()) * 1000))
            if not self._sdk_stopped:
                with exporter_callback():
                    if not self.inner.force_flush(remaining):
                        return False
            remaining = max(0, int((deadline - monotonic()) * 1000))
            return self.exporter.flush_checkpoint(file_ticket, remaining)
        finally:
            with self._idle:
                self._flushing = None
            self._finish_lock.release()


class ExporterSpanProcessor(SynchronousMultiSpanProcessor):
    """Own current and retired selections until processor shutdown completes."""

    def __init__(self) -> None:
        """One control boundary covers publication, admission and flush capture."""
        super().__init__()
        self._lock = threading.RLock()
        self._closed = False
        self._configuring = False
        self._pending: dict[ExporterSelection, None] = {}

    def ensure_open(self) -> None:
        """Reject a new transaction after provider shutdown closes admission."""
        if self._closed:
            raise RuntimeError("Cannot reconfigure a tracing provider after shutdown")

    def register(self, retired: list[ExporterSelection]) -> None:
        """Register cleanup before dropping a selection from dispatch."""
        for selection in retired:
            self._pending[selection] = None

    def _prune(self) -> None:
        """Only completed teardown releases provider ownership."""
        remaining = {}
        for selection in self._pending:
            with selection._idle:
                if not selection._refresh_done():
                    remaining[selection] = None
        self._pending = remaining

    def close(self) -> None:
        """Revoke final span and callback admission before waiting for old work."""
        self._closed = True
        for selection in self._span_processors:
            assert isinstance(selection, ExporterSelection)
            selection.close()
            self._pending[selection] = None

    def _flush_boundary(self) -> list[tuple[ExporterSelection, tuple[int, int, int | None]]]:
        """Capture selection and admitted work atomically, then release control."""
        with self._lock:
            self._prune()
            selections = dict.fromkeys([*self._pending, *self._span_processors])
            checkpoints = []
            for selection in selections:
                assert isinstance(selection, ExporterSelection)
                checkpoints.append((selection, selection.checkpoint()))
            return checkpoints

    def force_flush(self, timeout_millis: int = 30000) -> bool:
        """Use one boundary and remaining timeout across captured selections."""
        deadline = monotonic() + timeout_millis / 1000
        for selection, checkpoint in self._flush_boundary():
            remaining = max(0, int((deadline - monotonic()) * 1000))
            if not selection.flush_checkpoint(checkpoint, remaining):
                return False
        with self._lock:
            self._prune()
        return True

    def shutdown(self) -> None:
        """Close atomically, then finish every owned selection outside the lock."""
        with self._lock:
            self.close()
            selections = list(self._pending)
        error = None
        for selection in selections:
            try:
                selection.finish_retirement(drain_callbacks=True)
            except Exception as exc:
                error = error or exc
        with self._lock:
            self._prune()
        if error is not None:
            raise error
