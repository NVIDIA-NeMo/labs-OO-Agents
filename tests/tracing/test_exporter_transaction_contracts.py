# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whole-transaction invariants for configuration, queue draining and journal I/O."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from otlp_test_helpers import read_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._journal_file_exporter import JournalFileExporter
from tests.tracing import test_exporter_lifecycle
from tests.tracing.test_exporter_lifecycle import BatchExporter, _selected

setup = test_exporter_lifecycle.setup


def test_staging_revalidates_shutdown_before_publication(setup, tmp_path):
    """A user configuration hook cannot publish a live selection after shutdown."""
    proposed = exporters.journal_file(tmp_path)
    proposed.shutdown()

    class ShutdownDuringSetup(BatchExporter):
        @property
        def synchronous(self):
            """Close the actual provider while the outer setup is staging."""
            setup.provider.shutdown()
            return False

    with pytest.raises(RuntimeError, match="shutdown"):
        tracing.enable_tracing(exporters=[proposed, ShutdownDuringSetup()])
    assert setup.owner._closed
    assert not proposed._callback_registered
    assert all(selection._closed for selection in setup.owner._span_processors)
    assert not setup.owner._pending


@pytest.mark.parametrize("reinitialize", [False, True])
def test_nested_staging_cannot_orphan_a_journal_selection(setup, tmp_path, reinitialize):
    """Reject nested setup and undo its unadopted constructor registration."""
    nested = []

    class NestedSetup(BatchExporter):
        @property
        def synchronous(self):
            """Try to change routing from inside a custom mode property."""
            journal = exporters.journal_file(tmp_path)
            nested.append(journal)
            if reinitialize:
                setup.provider.shutdown()
                # Initial setup uses this path before _enabled becomes True.
                tracing._add_exporters(setup.provider, [journal])
            else:
                tracing.enable_tracing(exporters=[journal])
            return False

    with pytest.raises(RuntimeError, match="configuration|shutdown"):
        tracing.enable_tracing(exporters=[NestedSetup()])
    assert len(nested) == 1
    assert not nested[0]._callback_registered
    assert setup.owner._span_processors == ()
    assert not setup.owner._pending


@pytest.mark.parametrize(
    "point", ["close-before", "close-after", "register-before", "register-after"]
)
@pytest.mark.parametrize("failure", [KeyboardInterrupt, asyncio.CancelledError])
def test_interrupted_commit_completes_publication_and_preserves_cleanup(
    setup, tmp_path, monkeypatch, point, failure
):
    """After revocation begins, cancellation must finish the commit, not roll it back."""
    old = exporters.journal_file(tmp_path / "old")
    worker = BatchExporter()
    tracing.enable_tracing(exporters=[old, worker])
    replacement = exporters.journal_file(tmp_path / "new")
    selection = _selected(setup.owner, old)
    target = selection if point.startswith("close") else setup.owner
    name = "close" if point.startswith("close") else "register"
    original = getattr(target, name)
    interrupted = False

    def interrupt_once(*args, **kwargs):
        """Inject one control-flow interruption on either side of a commit step."""
        nonlocal interrupted
        if interrupted:
            return original(*args, **kwargs)
        interrupted = True
        if point.endswith("after"):
            original(*args, **kwargs)
        raise failure("synthetic commit interruption")

    monkeypatch.setattr(target, name, interrupt_once)
    with pytest.raises(failure, match="synthetic commit interruption"):
        tracing.enable_tracing(exporters=[replacement])
    assert interrupted
    assert _selected(setup.owner, replacement)
    assert not old._callback_registered
    assert replacement._callback_registered
    with setup.tracer.start_as_current_span("after-interruption", attributes={"session.id": "s"}):
        pass
    assert len(read_otlp_jsonl_spans(tmp_path / "new" / "s.nooa.jsonl")) == 1
    setup.provider.shutdown()
    assert worker.stopped == 1
    assert not replacement._callback_registered
    assert not setup.owner._pending


def test_batched_portable_exporter_flushes_the_actual_sdk_queue(setup, tmp_path, monkeypatch):
    """A file exporter's type does not imply its selected processor is synchronous."""

    class BatchedJournal(JournalFileExporter):
        synchronous = False

    batch_processor = tracing.BatchSpanProcessor

    def sleeping_batch(exporter, **kwargs):
        """Choose a long delay before the real worker starts its first wait."""
        kwargs["schedule_delay_millis"] = 60_000
        return batch_processor(exporter, **kwargs)

    monkeypatch.setattr(tracing, "BatchSpanProcessor", sleeping_batch)
    exporter = BatchedJournal(tmp_path)
    tracing.enable_tracing(exporters=[exporter])
    with setup.tracer.start_as_current_span("queued-file", attributes={"session.id": "s"}):
        pass
    assert setup.provider.force_flush(1000) is True
    assert [s["name"] for s in read_otlp_jsonl_spans(tmp_path / "s.nooa.jsonl")] == ["queued-file"]


def test_interrupted_commit_keeps_callback_admission_atomic(setup, tmp_path, monkeypatch):
    """A waiting callback cannot see activated journals with stale closed routes."""
    old = exporters.journal_file(tmp_path / "old")
    tracing.enable_tracing(exporters=[old])
    replacement = exporters.journal_file(tmp_path / "new")
    selection = _selected(setup.owner, old)
    closing, release, attempted = (threading.Event() for _ in range(3))
    close = selection.close
    append = replacement._writer.append_call
    interrupted = False
    observations = []

    def interrupt_close():
        """Pause after revoking the old writer, while the admission lock is held."""
        nonlocal interrupted
        close()
        if not interrupted:
            interrupted = True
            closing.set()
            assert release.wait(timeout=10)
            raise KeyboardInterrupt("synthetic atomic commit interruption")

    def observe_append(*args, **kwargs):
        """Physical I/O may start only after the new routing tuple is committed."""
        observations.append(_selected(setup.owner, replacement))
        append(*args, **kwargs)

    def send():
        """Begin a real journal callback before the interrupted commit can exit."""
        attempted.set()
        replacement._callback._send_call("s", {"call_id": "after-commit"})

    monkeypatch.setattr(selection, "close", interrupt_close)
    monkeypatch.setattr(replacement._writer, "append_call", observe_append)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            changing = pool.submit(tracing.enable_tracing, exporters=[replacement])
            try:
                assert closing.wait(timeout=5)
                sending = pool.submit(send)
                assert attempted.wait(timeout=5)
                with pytest.raises(TimeoutError):
                    sending.result(timeout=0.05)
            finally:
                release.set()
            with pytest.raises(KeyboardInterrupt, match="synthetic atomic commit interruption"):
                changing.result(timeout=5)
            sending.result(timeout=5)
        assert len(observations) == 1
        assert not old._callback_registered and replacement._callback_registered
    finally:
        release.set()


def _blocked_http(monkeypatch):
    """Block actual journal worker I/O without using an external endpoint."""
    import nooa.tracing._litellm_journal as callbacks

    entered, release = threading.Event(), threading.Event()

    class Response:
        status = 200

        def __enter__(self):
            """Behave like the real urllib response context manager."""
            return self

        def __exit__(self, *args):
            """No external resource needs closing in this deterministic fake."""

    def send(*args, **kwargs):
        """Hold the real POST worker until the test releases its covered work."""
        entered.set()
        assert release.wait(timeout=10)
        return Response()

    monkeypatch.setattr(callbacks.urllib.request, "urlopen", send)
    return SimpleNamespace(callbacks=callbacks, entered=entered, release=release)


def test_http_flush_reports_timeout_and_passes_only_remaining_time(setup, monkeypatch):
    """Incomplete journal sends are not successful provider flushes."""
    http = _blocked_http(monkeypatch)
    exporter = exporters.journal("http://journal.invalid")
    timeouts = []
    monkeypatch.setattr(
        exporter._span_exporter, "force_flush", lambda ms: timeouts.append(ms) or True
    )
    try:
        exporter._callback._send_call("s", {"call_id": "blocked"})
        assert http.entered.wait(timeout=5)
        assert exporter.force_flush(20) is False
        assert timeouts == []
        http.release.set()
        assert exporter.force_flush(1000) is True
        assert len(timeouts) == 1 and 0 <= timeouts[0] <= 1000
    finally:
        http.release.set()
        exporter.shutdown()


def test_http_flush_debits_journal_wait_from_span_timeout(setup, monkeypatch):
    """A deterministic clock pins budget propagation, not elapsed wall time."""
    import nooa.tracing._journal_exporter as journal

    exporter = exporters.journal("http://budget.invalid")
    clock = iter([10.0, 10.0, 10.125])
    timeouts = []
    monkeypatch.setattr(journal, "monotonic", lambda: next(clock))
    monkeypatch.setattr(
        exporter._span_exporter, "force_flush", lambda ms: timeouts.append(ms) or True
    )
    try:
        assert exporter.force_flush(1000) is True
        assert timeouts == [875]
    finally:
        exporter.shutdown()


@pytest.mark.parametrize("blocks", [False, True])
def test_admitted_http_send_is_owned_before_worker_start(setup, tmp_path, monkeypatch, blocks):
    """Cutover can publish during a launch pause, but cannot acknowledge its pending I/O."""
    http = _blocked_http(monkeypatch)
    exporter = exporters.journal("http://journal.invalid")
    tracing.enable_tracing(exporters=[exporter])
    selection = _selected(setup.owner, exporter)
    admitted, published, launch = (threading.Event() for _ in range(3))
    start, finish = http.callbacks._JournalPost.start, selection.finish_retirement

    def pause_start(post):
        """The reservation must exist before admission releases its lock."""
        assert not http.callbacks._INSTALL_LOCK._is_owned()
        assert post in http.callbacks._PENDING_THREADS
        admitted.set()
        assert launch.wait(timeout=10)
        start(post)

    def begin_retirement(*args, **kwargs):
        """Publication is complete before the shutdown wait begins."""
        published.set()
        return finish(*args, **kwargs)

    send = (
        (lambda: exporter._callback._send_new_blocks("s", {"h": "content"}))
        if blocks
        else lambda: exporter._callback._send_call("s", {"call_id": "admitted"})
    )
    monkeypatch.setattr(http.callbacks._JournalPost, "start", pause_start)
    monkeypatch.setattr(selection, "finish_retirement", begin_retirement)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sending = pool.submit(send)
            try:
                assert admitted.wait(timeout=5)
                changing = pool.submit(
                    tracing.enable_tracing, exporters=[exporters.jsonl(tmp_path)]
                )
                assert published.wait(timeout=5)
                assert not exporter._callback_registered
                assert setup.provider.force_flush(20) is False
                assert not changing.done()
                launch.set()
                assert http.entered.wait(timeout=5)
                assert setup.provider.force_flush(20) is False
            finally:
                launch.set()
                http.release.set()
            sending.result(timeout=5)
            changing.result(timeout=5)
        assert setup.provider.force_flush(1000) is True
        assert not setup.owner._pending
    finally:
        launch.set()
        http.release.set()


def test_captured_http_flush_excludes_later_sends(setup, monkeypatch):
    """An old flush must not chase a later POST to the same destination."""
    import nooa.tracing._litellm_journal as callbacks

    http = _blocked_http(monkeypatch)
    exporter = exporters.journal("http://journal.invalid")
    tracing.enable_tracing(exporters=[exporter])
    flushing = threading.Event()
    flush = callbacks.flush_pending

    def observed_flush(*args, **kwargs):
        """Signal after JournalExporter captured its boundary, before waiting."""
        flushing.set()
        return flush(*args, **kwargs)

    monkeypatch.setattr(callbacks, "flush_pending", observed_flush)
    later = None
    try:
        exporter._callback._send_call("s", {"call_id": "covered"})
        assert http.entered.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as pool:
            waiting = pool.submit(exporter.force_flush, 1000)
            try:
                assert flushing.wait(timeout=5)
                # An unstarted later send cannot accidentally complete before
                # the assertion, and is excluded by the captured sequence.
                later = callbacks._post_json(
                    exporter._base_url + "/v1/journal/calls", {}, defer_start=True
                )
                http.release.set()
                assert waiting.result(timeout=5) is True
                assert later in callbacks._PENDING_THREADS
                assert not later.finished.is_set()
            finally:
                http.release.set()
    finally:
        http.release.set()
        if later is not None:
            later.start()
        exporter.shutdown()


def test_failed_http_worker_start_releases_its_reservation(setup, monkeypatch):
    """Failure to allocate a worker cannot create an immortal pending send."""
    import nooa.tracing._litellm_journal as callbacks

    def fail_start(thread):
        """Model the standard Thread.start failure before any worker exists."""
        raise RuntimeError("synthetic worker launch failure")

    post = callbacks._post_json("http://unused.invalid/v1/journal/calls", {}, defer_start=True)
    monkeypatch.setattr(threading.Thread, "start", fail_start)
    with pytest.raises(RuntimeError, match="synthetic worker launch failure"):
        post.start()
    assert post.finished.is_set()
    assert post not in callbacks._PENDING_THREADS
    assert callbacks.flush_pending(timeout=0, checkpoint=post.sequence) is True


def test_forked_child_does_not_own_parent_http_workers():
    """Copied completion events cannot make a child wait on nonexistent workers."""
    fixture = Path(__file__).parent / "fixtures" / "tracing_pending_process.py"
    result = subprocess.run(
        [sys.executable, str(fixture)], capture_output=True, text=True, timeout=20
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "process-local pending ownership preserved" in result.stdout


def test_retired_http_generation_does_not_wait_for_or_revoke_reselection(setup, monkeypatch):
    """Actual POST workers retain their old boundary across same-instance re-selection."""
    import nooa.tracing._litellm_journal as callbacks

    old_entered, new_entered, old_release, new_release, retiring = (
        threading.Event() for _ in range(5)
    )
    http = _blocked_http(monkeypatch)
    respond = callbacks.urllib.request.urlopen

    def send(request, **kwargs):
        """Hold old and new generations independently at the real HTTP boundary."""
        payload = json.loads(request.data)
        entered, release = (
            (old_entered, old_release)
            if payload["call_id"] == "old"
            else (new_entered, new_release)
        )
        entered.set()
        assert release.wait(timeout=10)
        return respond(request, **kwargs)

    monkeypatch.setattr(callbacks.urllib.request, "urlopen", send)
    exporter = exporters.journal("http://generation.invalid")
    tracing.enable_tracing(exporters=[exporter])
    selection = _selected(setup.owner, exporter)
    finish = selection.finish_retirement

    def begin_retirement(*args, **kwargs):
        """The same object may be reactivated once its old routes are retired."""
        retiring.set()
        return finish(*args, **kwargs)

    monkeypatch.setattr(selection, "finish_retirement", begin_retirement)
    try:
        exporter._callback._send_call("s", {"call_id": "old"})
        assert old_entered.wait(timeout=5)
        with ThreadPoolExecutor(max_workers=1) as pool:
            changing = pool.submit(tracing.enable_tracing, exporters=[])
            try:
                assert retiring.wait(timeout=5)
                tracing.enable_tracing(exporters=[exporter])
                exporter._callback._send_call("s", {"call_id": "new"})
                assert new_entered.wait(timeout=5)
                old_release.set()
                http.release.set()
                changing.result(timeout=5)
                assert exporter._callback_registered
                assert setup.provider.force_flush(20) is False
            finally:
                old_release.set()
                new_release.set()
                http.release.set()
        assert setup.provider.force_flush(1000) is True
    finally:
        old_release.set()
        new_release.set()
        http.release.set()


@pytest.mark.parametrize("blocks", [False, True])
def test_stale_http_snapshot_cannot_send_to_a_revoked_destination(setup, monkeypatch, blocks):
    """Revoke a copied destination before admission, including a same-URL replacement."""
    import nooa.tracing._litellm_journal as callbacks

    exporter = exporters.journal("http://revoked.invalid")
    callback = exporter._callback
    original_lock = callback._lock
    snapshot, release = threading.Event(), threading.Event()
    posted = []
    reader = None

    class PauseAfterSnapshot:
        """Pause the reader after its first membership snapshot releases the lock."""

        def __enter__(self):
            """Use the actual process-wide membership lock."""
            original_lock.acquire()

        def __exit__(self, *args):
            """The revoking thread must be able to complete during this pause."""
            original_lock.release()
            if threading.get_ident() == reader and not snapshot.is_set():
                snapshot.set()
                assert release.wait(timeout=10)

    def send():
        """Invoke either real HTTP journal path through its copied destinations."""
        nonlocal reader
        reader = threading.get_ident()
        if blocks:
            callback._send_new_blocks("s", {"h": "private"})
        else:
            callback._send_call("s", {"call_id": "private"})

    monkeypatch.setattr(callback, "_lock", PauseAfterSnapshot())
    monkeypatch.setattr(callbacks, "_post_json", lambda *a, **kw: posted.append(a))
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            sending = pool.submit(send)
            try:
                assert snapshot.wait(timeout=5)
                exporter.shutdown()
                callback.add_destination(exporter._base_url)
            finally:
                release.set()
            sending.result(timeout=5)
        assert posted == []
    finally:
        release.set()
        callback.remove_destination(exporter._base_url)
        exporter.shutdown()
