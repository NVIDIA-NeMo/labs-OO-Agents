# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""JournalExporter: spans (sans messages) + content-addressed message sideband.

Combines two responsibilities into a single exporter:

1. Exports spans to the local viewer with ``llm.input_messages.*`` /
   ``llm.output_messages.*`` attributes **stripped** — the viewer reconstructs
   full messages from the journal instead.
2. Installs a litellm ``CustomLogger`` callback that intercepts message lists
   *before* each LLM call and posts only new (delta) messages to the viewer's
   journal endpoints, reducing per-call storage from O(N) to O(delta).

Multiple ``JournalExporter`` instances share a single
``MessageJournalCallback`` -- each adds its base URL to the callback's
destination list rather than installing a separate ``litellm.callbacks``
entry.  litellm only delivers ``log_success_event`` to one callback per
class, so a per-exporter callback would silently drop the call record on
every destination after the first.

Usage::

    enable_tracing(exporters=[exporters.journal()])
"""

from __future__ import annotations

from collections.abc import Sequence
from time import monotonic
from typing import TYPE_CHECKING

from opentelemetry.sdk.trace import ReadableSpan
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult

from nooa.tracing._exporter_context import leased_checkpoint, leased_generation

if TYPE_CHECKING:
    from nooa.tracing._litellm_journal import MessageJournalCallback


class JournalExporter(SpanExporter):
    """SpanExporter: stripped OTLP spans + content-addressed message journal.

    Delegates span export to an internal :class:`OtlpJsonHttpExporter` with
    ``strip_llm_messages=True`` so message attributes are omitted from the
    wire payload.  The litellm callback handles message delivery separately.
    """

    def __init__(self, base_url: str) -> None:
        from nooa.tracing._otlp_http_exporter import (
            OtlpJsonHttpExporter,
        )

        self._base_url = base_url.rstrip("/")
        self._span_exporter = OtlpJsonHttpExporter(
            endpoint=f"{self._base_url}/v1/traces",
            strip_llm_messages=True,
        )
        self._generation = 0
        self._callback = self._install()
        self._callback_registered = True

    def _install(self) -> MessageJournalCallback:
        """Register this exporter's base URL on the shared journal callback.

        If a :class:`MessageJournalCallback` is already in
        ``litellm.callbacks`` we add our base URL to its destination list
        rather than installing a second instance.  Returns the callback
        so :meth:`shutdown` can deregister.

        Holds a process-wide lock across the scan-and-append so two
        threads constructing exporters for the same URL converge on a
        single shared callback (otherwise both would scan, see no
        existing callback, and append two separate instances -- the
        ``_Destination`` refcount only helps when the *same* callback
        is shared).
        """
        from nooa.tracing._litellm_journal import _INSTALL_LOCK

        with _INSTALL_LOCK:
            return self._register_callback()

    def _register_callback(self) -> MessageJournalCallback:
        """Register under the installation lock, without waiting for HTTP I/O."""
        import litellm

        from nooa.tracing._litellm_journal import MessageJournalCallback

        for cb in litellm.callbacks:
            # File callbacks reuse normalization but are a separate sink.
            if isinstance(cb, MessageJournalCallback) and type(cb) is MessageJournalCallback:
                cb.add_destination(self._base_url)
                return cb
        cb = MessageJournalCallback(self._base_url)
        litellm.callbacks.append(cb)
        return cb

    def _activate(self) -> None:
        """Give a reselected exporter a new callback-registration generation."""
        from nooa.tracing._litellm_journal import _INSTALL_LOCK

        with _INSTALL_LOCK:
            if not self._callback_registered:
                self._callback = self._register_callback()
                self._callback_registered = True
                self._generation += 1

    def export(self, spans: Sequence[ReadableSpan]) -> SpanExportResult:
        """Export spans with LLM message attributes stripped."""
        return self._span_exporter.export(spans)

    def shutdown(self) -> None:
        """Revoke new journal sends, then join already dispatched HTTP work."""
        generation = leased_generation(self)
        self._shutdown_generation(self._generation if generation is None else generation)

    def _deactivate(self, generation: int | None = None) -> int:
        """Drop this exporter's base URL from the shared callback.

        If we held the last destination, also drop the callback from
        ``litellm.callbacks`` entirely.  Other exporters' destinations on
        the same callback are left intact.

        Holds the same lock ``_install`` does so a concurrent
        ``enable_tracing`` for the same URL can't read ``litellm.callbacks``
        and our refcount in inconsistent states (e.g., see refcount
        about-to-hit-zero, decide to install a fresh callback, while we're
        still in the middle of the rewrite).
        """
        import litellm

        from nooa.tracing._litellm_journal import _INSTALL_LOCK, pending_checkpoint

        with _INSTALL_LOCK:
            if not self._callback_registered or (
                generation is not None and generation != self._generation
            ):
                return pending_checkpoint()
            self._callback_registered = False
            self._callback.remove_destination(self._base_url)
            if not self._callback.has_destinations():
                litellm.callbacks = [c for c in litellm.callbacks if c is not self._callback]
            return pending_checkpoint()

    def _shutdown_generation(self, generation: int) -> None:
        """A retired batch processor must not revoke a newer re-selection."""
        from nooa.tracing._litellm_journal import flush_pending

        checkpoint = self._deactivate(generation)
        captured = leased_checkpoint(self)
        if captured is not None:
            checkpoint = captured

        # Join the journal callback's daemon-thread POSTs before tearing
        # down. OTel's built-in atexit hook calls ``TracerProvider.shutdown``
        # → ``BatchSpanProcessor.shutdown`` → ``self.shutdown``; without this
        # join, short-lived processes exit with in-flight journal POSTs
        # killed mid-request, so the viewer receives spans with no message
        # content (issue #168).
        flush_pending(timeout=30.0, checkpoint=checkpoint, base_url=self._base_url)

        if generation == self._generation:
            self._span_exporter.shutdown()

    def force_flush(self, timeout_millis: int = 30_000) -> bool:
        """Share one deadline across admitted journal sends and span flushing."""
        from nooa.tracing._litellm_journal import flush_pending, pending_checkpoint

        deadline = monotonic() + timeout_millis / 1000
        checkpoint = leased_checkpoint(self)
        if checkpoint is None:
            checkpoint = pending_checkpoint()
        if not flush_pending(
            timeout=max(0.0, deadline - monotonic()),
            checkpoint=checkpoint,
            base_url=self._base_url,
        ):
            return False
        return self._span_exporter.force_flush(max(0, int((deadline - monotonic()) * 1000)))

    def describe(self) -> str:
        return f"journal:{self._base_url}"
