# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Transactional setup, atomic span admission, and lifecycle boundary regressions."""

from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SpanExporter, SpanExportResult
from otlp_test_helpers import read_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._exporter_processor import ExporterSpanProcessor
from nooa.tracing._session_processor import SessionSpanProcessor


@pytest.fixture
def setup(monkeypatch):
    """An actual SDK provider with no external network or global SDK replacement."""
    import litellm

    monkeypatch.setattr(litellm, "callbacks", [])
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    monkeypatch.setattr(tracing, "_provider", provider)
    monkeypatch.setattr(tracing, "_enabled", True)
    tracing.enable_tracing(exporters=[])
    owner = next(
        proc
        for proc in provider._active_span_processor._span_processors
        if isinstance(proc, ExporterSpanProcessor)
    )
    yield SimpleNamespace(provider=provider, owner=owner, tracer=provider.get_tracer("lifecycle"))
    provider.shutdown()


class BatchExporter(SpanExporter):
    """A real SDK batch worker, with deterministic non-network exports."""

    def __init__(self):
        """Track shutdown independently of any private SDK worker attributes."""
        self.stopped = 0
        self.spans = []

    def export(self, spans):
        """Save every delivered span for subsequent admission assertions."""
        self.spans.extend(span.name for span in spans)
        return SpanExportResult.SUCCESS

    def shutdown(self):
        """Record each cleanup so abandoned or repeated shutdown is visible."""
        self.stopped += 1


class BrokenExporter(SpanExporter):
    """Fail after an earlier batch worker has already been staged."""

    @property
    def synchronous(self):
        """Model a custom exporter configuration failure, not an export failure."""
        raise ValueError("synthetic setup failure")


def _selected(owner, exporter):
    """Find the actual selection without relying on its SDK processor type."""
    return next(
        proc for proc in owner._span_processors if tracing._processor_exporter(proc) is exporter
    )


@pytest.mark.parametrize("initial", [False, True])
def test_failed_setup_cleans_only_new_workers_and_preserves_selection(setup, tmp_path, initial):
    """Repeated failed staging must not leak workers or shut down retained exporters."""
    previous = BatchExporter()
    if not initial:
        tracing.enable_tracing(exporters=[previous])
    before = setup.owner._span_processors
    workers = {thread.ident for thread in threading.enumerate()}
    for _ in range(3):
        staged = BatchExporter()
        with pytest.raises(ValueError, match="synthetic setup failure"):
            tracing.enable_tracing(exporters=[staged, BrokenExporter()])
        assert staged.stopped == 1
        assert previous.stopped == 0
        assert setup.owner._span_processors == before
        assert {thread.ident for thread in threading.enumerate()} <= workers
    with setup.tracer.start_as_current_span("still-selected"):
        pass
    setup.provider.force_flush()
    if not initial:
        assert previous.spans == ["still-selected"]


@pytest.mark.parametrize("journal", [False, True])
def test_failed_setup_rolls_back_unadopted_journals_but_not_retained_one(setup, tmp_path, journal):
    """Rollback includes constructor registrations not yet reached by the builder."""
    create = (
        exporters.journal_file if journal else lambda _: exporters.journal("http://viewer.invalid")
    )
    retained = create(tmp_path / "retained")
    proposed = create(tmp_path / "proposed")
    tracing.enable_tracing(exporters=[retained])
    try:
        with pytest.raises(ValueError, match="synthetic setup failure"):
            tracing.enable_tracing(
                exporters=[retained, BatchExporter(), BrokenExporter(), proposed]
            )
        assert retained._callback_registered
        assert not proposed._callback_registered
    finally:
        retained.shutdown()
        proposed.shutdown()


@pytest.mark.parametrize("api", ["provider", "helper"])
def test_shutdown_waits_for_detached_batch_cleanup(setup, tmp_path, monkeypatch, api):
    """Retired SDK workers stay owned even after detached JSONL writes finish."""
    file = exporters.jsonl(tmp_path / "old")
    batch = BatchExporter()
    tracing.enable_tracing(exporters=[file, batch])
    selected = _selected(setup.owner, batch)
    inner = selected.inner
    stop = inner.shutdown
    finishing, release = threading.Event(), threading.Event()

    def slow_shutdown():
        """Pause actual batch teardown after replacement routing is visible."""
        finishing.set()
        assert release.wait(timeout=10)
        stop()

    monkeypatch.setattr(inner, "shutdown", slow_shutdown)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            with setup.tracer.start_as_current_span("accepted-batch"):
                pass
            changing = pool.submit(
                tracing.enable_tracing, exporters=[exporters.jsonl(tmp_path / "new")]
            )
            try:
                assert finishing.wait(timeout=5)
                stopping = pool.submit(
                    tracing.shutdown_traces if api == "helper" else setup.provider.shutdown
                )
                with pytest.raises(TimeoutError):
                    stopping.result(timeout=0.1)
            finally:
                release.set()
            changing.result(timeout=5)
            stopping.result(timeout=5)
        assert batch.stopped == 1
        assert batch.spans == ["accepted-batch"]
    finally:
        release.set()


@pytest.mark.parametrize("journal", [False, True])
@pytest.mark.parametrize("api", ["provider", "helper"])
def test_shutdown_revokes_selected_journal_before_waiting_for_old_file(
    setup, tmp_path, monkeypatch, journal, api
):
    """No new callback data is admitted while shutdown waits on an earlier cutover."""
    import nooa.tracing._litellm_journal as callbacks

    file = exporters.jsonl(tmp_path / "old")
    selected = (
        exporters.journal_file(tmp_path / "journal")
        if journal
        else exporters.journal("http://viewer.invalid")
    )
    posted = []
    monkeypatch.setattr(
        callbacks, "_post_json", lambda *a, **kw: SimpleNamespace(start=lambda: posted.append(a))
    )
    if not journal:
        monkeypatch.setattr(
            selected._span_exporter, "export", lambda spans: SpanExportResult.SUCCESS
        )
    tracing.enable_tracing(exporters=[file, selected])
    entered, release, published, closed = (threading.Event() for _ in range(4))
    file_selection = _selected(setup.owner, file)
    ensure, finish, close = file._ensure_file, file_selection.finish_retirement, setup.owner.close

    def slow(path):
        """Keep a genuine JSONL append admitted through the later shutdown."""
        entered.set()
        assert release.wait(timeout=10)
        ensure(path)

    def finishing(*args, **kwargs):
        """Signal the already-published selection without releasing the append."""
        published.set()
        return finish(*args, **kwargs)

    def closing():
        """Observe the actual lifecycle's admission-close boundary."""
        close()
        closed.set()

    def write():
        """Execute the SDK's real multi-processor dispatch."""
        with setup.tracer.start_as_current_span("old-file"):
            pass

    monkeypatch.setattr(file, "_ensure_file", slow)
    monkeypatch.setattr(file_selection, "finish_retirement", finishing)
    monkeypatch.setattr(setup.owner, "close", closing)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            inflight = pool.submit(write)
            try:
                assert entered.wait(timeout=5)
                changing = pool.submit(tracing.enable_tracing, exporters=[selected])
                assert published.wait(timeout=5)
                stopping = pool.submit(
                    tracing.shutdown_traces if api == "helper" else setup.provider.shutdown
                )
                assert closed.wait(timeout=5)
                selected._callback._send_new_blocks("rejected", {"hash": "content"})
                selected._callback._send_call("rejected", {"call_id": "rejected"})
                assert not selected._callback_registered
                assert not (tmp_path / "journal" / "rejected.nooa.jsonl").exists()
                assert not posted
            finally:
                release.set()
            inflight.result(timeout=5)
            changing.result(timeout=5)
            stopping.result(timeout=5)
    finally:
        release.set()


@pytest.mark.parametrize("kind", ["batch", "journal"])
def test_old_dispatch_cannot_admit_to_a_retired_later_processor(setup, tmp_path, monkeypatch, kind):
    """A stale tuple cannot bypass cutover, including SDKs without a shutdown flag."""
    file = exporters.jsonl(tmp_path / "old")
    sink = exporters.journal_file(tmp_path / "journal") if kind == "journal" else BatchExporter()
    tracing.enable_tracing(exporters=[file, sink])
    inner = _selected(setup.owner, sink).inner
    admitted = []
    real_on_end = inner.on_end

    def on_end(span):
        """Observe actual processor entry, not its SDK-specific shutdown flag."""
        admitted.append(span.name)
        if kind == "journal":
            sink.export((span,))  # SDK 1.37 SimpleSpanProcessor has no shutdown admission guard.
        else:
            real_on_end(span)

    entered, release, published, finish_release = (threading.Event() for _ in range(4))
    ensure, finish = file._ensure_file, file._finish_shutdown
    selection = _selected(setup.owner, file)
    finish_selection = selection.finish_retirement

    def slow(path):
        """Stop dispatch in the first processor, before it reaches the next."""
        entered.set()
        assert release.wait(timeout=10)
        ensure(path)

    def finishing(*args, **kwargs):
        """Prevent the reconfigurer from winning the subsequent SDK-shutdown race."""
        result = finish(*args, **kwargs)
        assert finish_release.wait(timeout=10)
        return result

    def start_retirement(*args, **kwargs):
        """Publication precedes waiting for the old file's accepted span."""
        published.set()
        return finish_selection(*args, **kwargs)

    def write():
        """End one span against a real old SDK processor tuple."""
        with setup.tracer.start_as_current_span("late-dispatch"):
            pass

    monkeypatch.setattr(inner, "on_end", on_end)
    monkeypatch.setattr(file, "_ensure_file", slow)
    monkeypatch.setattr(file, "_finish_shutdown", finishing)
    monkeypatch.setattr(selection, "finish_retirement", start_retirement)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            inflight = pool.submit(write)
            try:
                assert entered.wait(timeout=5)
                changing = pool.submit(tracing.enable_tracing, exporters=[])
                assert published.wait(timeout=5)
                release.set()
                inflight.result(timeout=5)
                assert admitted == []
            finally:
                release.set()
                finish_release.set()
            changing.result(timeout=5)
    finally:
        release.set()
        finish_release.set()


@pytest.mark.parametrize("expires", [False, True])
def test_flush_keeps_work_that_retires_after_its_boundary(setup, tmp_path, monkeypatch, expires):
    """A -> B -> C cutovers cannot hide B while a flush waits for A."""
    first, second, third = [exporters.jsonl(tmp_path / name) for name in ("a", "b", "c")]
    tracing.enable_tracing(exporters=[first])
    a_entered, a_release, a_published, b_entered, b_release, b_published, boundary = (
        threading.Event() for _ in range(7)
    )
    a_ensure, b_ensure = first._ensure_file, second._ensure_file

    def slow_a(path):
        """Keep the first retirement alive when the flush captures its work."""
        a_entered.set()
        assert a_release.wait(timeout=10)
        a_ensure(path)

    def slow_b(path):
        """The second append predates flush but retires during its first wait."""
        b_entered.set()
        assert b_release.wait(timeout=10)
        b_ensure(path)

    def publication(selection, signal):
        """Signal from outside the control lock, immediately after publication."""
        original = selection.finish_retirement

        def finish(*args, **kwargs):
            """Do not confuse revocation with publication."""
            signal.set()
            return original(*args, **kwargs)

        monkeypatch.setattr(selection, "finish_retirement", finish)

    original_boundary = setup.owner._flush_boundary

    def snapshot():
        """Pause no application work; mark the real captured flush boundary."""
        captured = original_boundary()
        boundary.set()
        return captured

    def write(name):
        """End a span using the currently selected exporter."""
        with setup.tracer.start_as_current_span(name):
            pass

    monkeypatch.setattr(first, "_ensure_file", slow_a)
    monkeypatch.setattr(second, "_ensure_file", slow_b)
    publication(_selected(setup.owner, first), a_published)
    monkeypatch.setattr(setup.owner, "_flush_boundary", snapshot)
    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            a = pool.submit(write, "a")
            try:
                assert a_entered.wait(timeout=5)
                to_b = pool.submit(tracing.enable_tracing, exporters=[second])
                assert a_published.wait(timeout=5)
                publication(_selected(setup.owner, second), b_published)
                b = pool.submit(write, "b")
                assert b_entered.wait(timeout=5)
                flush = pool.submit(setup.provider.force_flush, 50 if expires else 3000)
                assert boundary.wait(timeout=5)
                to_c = pool.submit(tracing.enable_tracing, exporters=[third])
                assert b_published.wait(timeout=5)
                a_release.set()
                a.result(timeout=5)
                to_b.result(timeout=5)
                if expires:
                    assert flush.result(timeout=2) is False
                else:
                    with pytest.raises(TimeoutError):
                        flush.result(timeout=0.1)
                assert not b.done()
            finally:
                a_release.set()
                b_release.set()
            b.result(timeout=5)
            to_c.result(timeout=5)
            if not expires:
                assert flush.result(timeout=5) is True
    finally:
        a_release.set()
        b_release.set()


def test_shutdown_recovers_a_retirement_after_reconfiguration_is_interrupted(
    setup, tmp_path, monkeypatch
):
    """Provider ownership cannot depend on the reconfiguration caller returning."""
    exporter = BatchExporter()
    tracing.enable_tracing(exporters=[exporter])
    selection = _selected(setup.owner, exporter)
    real_finish = selection.finish_retirement
    interrupted = []

    def finish(*args, **kwargs):
        """Interrupt after publication, before retired-worker cleanup begins."""
        if not interrupted:
            interrupted.append(True)
            raise KeyboardInterrupt("synthetic caller interruption")
        return real_finish(*args, **kwargs)

    monkeypatch.setattr(selection, "finish_retirement", finish)
    with pytest.raises(KeyboardInterrupt, match="synthetic caller interruption"):
        tracing.enable_tracing(exporters=[exporters.jsonl(tmp_path)])
    assert exporter.stopped == 0
    setup.provider.shutdown()
    assert exporter.stopped == 1
    assert not setup.owner._pending


def test_failed_exporter_shutdown_remains_recoverable(setup, tmp_path, monkeypatch):
    """An SDK's stopped flag must not skip a failed underlying cleanup on retry."""
    exporter = BatchExporter()
    tracing.enable_tracing(exporters=[exporter])
    attempts = []

    def shutdown():
        """Fail only the first attempt, after SDK worker teardown already began."""
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError("synthetic cleanup failure")
        exporter.stopped += 1

    monkeypatch.setattr(exporter, "shutdown", shutdown)
    tracing.enable_tracing(exporters=[exporters.jsonl(tmp_path)])
    assert len(setup.owner._pending) == 1
    setup.provider.shutdown()
    assert len(attempts) == 2 and exporter.stopped == 1
    assert not setup.owner._pending


@pytest.mark.parametrize("failure", [KeyboardInterrupt, asyncio.CancelledError])
def test_interrupted_staging_still_stops_new_workers(setup, failure):
    """BaseException cleanup cannot be limited to ordinary configuration errors."""

    class Interrupted(SpanExporter):
        @property
        def synchronous(self):
            """Interrupt after the preceding batch worker has been staged."""
            raise failure("synthetic staging interruption")

    batch = BatchExporter()
    with pytest.raises(failure):
        tracing.enable_tracing(exporters=[batch, Interrupted()])
    assert batch.stopped == 1
    assert not setup.owner._pending


def test_rollback_cleanup_releases_the_cutover_lock(setup, monkeypatch):
    """A staged exporter's blocking shutdown cannot hold up unrelated control work."""
    batch = BatchExporter()
    acquired = threading.Event()

    def acquire():
        """Represent another host thread trying to access tracing control."""
        with setup.owner._lock:
            acquired.set()

    def shutdown():
        """Cleanup must run outside the cutover lock even for custom exporters."""
        thread = threading.Thread(target=acquire, daemon=True)
        thread.start()
        assert acquired.wait(timeout=2)
        thread.join(timeout=2)
        batch.stopped += 1

    monkeypatch.setattr(batch, "shutdown", shutdown)
    with pytest.raises(ValueError, match="synthetic setup failure"):
        tracing.enable_tracing(exporters=[batch, BrokenExporter()])
    assert batch.stopped == 1


@pytest.mark.parametrize("journal", [False, True])
@pytest.mark.parametrize("reselect", [False, True])
def test_admitted_send_finishes_after_cutover_without_stopping_a_new_generation(
    setup, tmp_path, monkeypatch, journal, reselect
):
    """A leased send paused before exporter entry must not be cancelled by retirement."""
    file = (exporters.journal_file if journal else exporters.jsonl)(tmp_path / "original")
    tracing.enable_tracing(exporters=[file])
    selection = _selected(setup.owner, file)
    on_end = selection.inner.on_end
    finish = selection.finish_retirement
    admitted, release, published = (threading.Event() for _ in range(3))

    def delayed(span):
        """The gate admitted the send, but the exporter has not seen it yet."""
        admitted.set()
        assert release.wait(timeout=10)
        on_end(span)

    def finishing(*args, **kwargs):
        """The old gate is closed and the replacement selection is visible."""
        published.set()
        return finish(*args, **kwargs)

    def write(name):
        """Use stable file routing independent of the test thread's session."""
        with setup.tracer.start_as_current_span(name, attributes={"session.id": "admitted"}):
            pass

    monkeypatch.setattr(selection.inner, "on_end", delayed)
    monkeypatch.setattr(selection, "finish_retirement", finishing)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            inflight = pool.submit(write, "old-admitted")
            try:
                assert admitted.wait(timeout=5)
                changing = pool.submit(
                    tracing.enable_tracing, exporters=[exporters.jsonl(tmp_path / "replacement")]
                )
                assert published.wait(timeout=5)
                if reselect:
                    tracing.enable_tracing(exporters=[file])
                    write("new-before-drain")
            finally:
                release.set()
            inflight.result(timeout=5)
            changing.result(timeout=5)
        if reselect:
            write("new-after-drain")
        suffix = ".nooa.jsonl" if journal else ".jsonl"
        names = [
            span["name"]
            for span in read_otlp_jsonl_spans(tmp_path / "original" / ("admitted" + suffix))
        ]
        expected = (
            {"old-admitted", "new-before-drain", "new-after-drain"}
            if reselect
            else {"old-admitted"}
        )
        assert set(names) == expected and len(names) == len(expected)
    finally:
        release.set()


def test_delayed_batch_worker_shutdown_cannot_revoke_reselected_http_journal(
    setup, tmp_path, monkeypatch
):
    """Delay before exporter shutdown, not after its generation was already captured."""
    import nooa.tracing._litellm_journal as callbacks

    journal = exporters.journal("http://viewer.invalid")
    blocked, release, retiring = (threading.Event() for _ in range(3))

    def export(spans):
        """Hold an actual SDK background batch inside its HTTP exporter."""
        blocked.set()
        assert release.wait(timeout=10)
        return SpanExportResult.SUCCESS

    monkeypatch.setattr(journal._span_exporter, "export", export)
    tracing.enable_tracing(exporters=[journal])
    selection = _selected(setup.owner, journal)
    shutdown = selection.inner.shutdown
    posted = []
    monkeypatch.setattr(
        callbacks, "_post_json", lambda *a, **kw: SimpleNamespace(start=lambda: posted.append(a))
    )

    def stop():
        """SDK shutdown must wait for the old worker before invoking exporter shutdown."""
        retiring.set()
        shutdown()

    monkeypatch.setattr(selection.inner, "shutdown", stop)
    try:
        with setup.tracer.start_as_current_span("accepted-batch"):
            pass
        assert blocked.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as pool:
            changing = pool.submit(tracing.enable_tracing, exporters=[exporters.jsonl(tmp_path)])
            try:
                assert retiring.wait(timeout=5)
                tracing.enable_tracing(exporters=[journal])
            finally:
                release.set()
            changing.result(timeout=5)
        assert journal._callback_registered
        journal._callback._send_call("restored", {"call_id": "restored"})
        assert len(posted) == 1
    finally:
        release.set()


def test_shutdown_attempts_other_selections_and_keeps_failed_cleanup(setup, monkeypatch):
    """One shutdown failure must not skip other selections or prevent a retry."""
    first, second = BatchExporter(), BatchExporter()
    tracing.enable_tracing(exporters=[first, second])
    attempts = []

    def fail_once():
        """Fail after SDK shutdown begins, then allow the explicit cleanup retry."""
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError("synthetic provider cleanup failure")
        first.stopped += 1

    monkeypatch.setattr(first, "shutdown", fail_once)
    with pytest.raises(OSError, match="synthetic provider cleanup failure"):
        setup.provider.shutdown()
    assert second.stopped == 1 and first.stopped == 0
    assert len(setup.owner._pending) == 1
    setup.provider.shutdown()
    assert first.stopped == second.stopped == 1
    assert not setup.owner._pending


def test_flush_expires_while_another_thread_tears_down(setup, monkeypatch):
    """Waiting for the cleanup owner is part of flush's remaining timeout."""
    exporter = BatchExporter()
    tracing.enable_tracing(exporters=[exporter])
    selection = _selected(setup.owner, exporter)
    entered, release = threading.Event(), threading.Event()
    stop = selection.inner.shutdown

    def delayed_shutdown():
        """Hold actual SDK teardown after the cutover lock has been released."""
        entered.set()
        assert release.wait(timeout=10)
        stop()

    monkeypatch.setattr(selection.inner, "shutdown", delayed_shutdown)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            changing = pool.submit(tracing.enable_tracing, exporters=[])
            try:
                assert entered.wait(timeout=5)
                assert setup.provider.force_flush(10) is False
                stopping = pool.submit(setup.provider.shutdown)
                with pytest.raises(TimeoutError):
                    stopping.result(timeout=0.05)
            finally:
                release.set()
            changing.result(timeout=5)
            stopping.result(timeout=5)
        assert setup.provider.force_flush(100)
        assert exporter.stopped == 1
    finally:
        release.set()


def test_explicit_reinitialization_preserves_failed_retirement(setup, monkeypatch):
    """Replacing the stable SDK child must transfer any incomplete teardown."""
    first, second = BatchExporter(), BatchExporter()
    tracing.enable_tracing(exporters=[first])
    attempts = []

    def fail_once():
        """Leave cleanup owned when shutdown exits with an exporter failure."""
        attempts.append(True)
        if len(attempts) == 1:
            raise OSError("synthetic cleanup failure before reinitialization")
        first.stopped += 1

    monkeypatch.setattr(first, "shutdown", fail_once)
    with pytest.raises(OSError, match="synthetic cleanup failure before reinitialization"):
        setup.provider.shutdown()
    tracing._add_exporters(setup.provider, [second])
    new_owner = tracing._exporter_owner(setup.provider)
    assert new_owner is not setup.owner
    assert len(new_owner._pending) == 1
    setup.provider.shutdown()
    assert first.stopped == second.stopped == 1
    assert not new_owner._pending
