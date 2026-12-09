# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Regression contracts for shutdown callbacks, flush boundaries and staging."""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace.export import SpanExportResult
from otlp_test_helpers import read_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter
from tests.tracing import test_exporter_lifecycle
from tests.tracing.test_exporter_lifecycle import BatchExporter, _selected

setup = test_exporter_lifecycle.setup


@pytest.mark.parametrize("explicit_failure", [False, True])
def test_custom_exporter_flush_preserves_inherited_noop_and_explicit_failure(
    setup, monkeypatch, explicit_failure
):
    """An inherited SDK no-op is not a failed flush; an explicit False still is."""
    exporter = BatchExporter()
    if explicit_failure:
        monkeypatch.setattr(exporter, "force_flush", lambda timeout: False)
    tracing.enable_tracing(exporters=[exporter])
    with setup.tracer.start_as_current_span("queued"):
        pass
    assert setup.provider.force_flush(1000) is (not explicit_failure)
    assert exporter.spans == ["queued"]


def test_cross_retirement_shutdown_callbacks_do_not_deadlock():
    """Run a real two-cutover wait cycle in a killable child, not pytest threads."""
    fixture = Path(__file__).parent / "fixtures" / "tracing_cross_retirement.py"
    result = subprocess.run(
        [sys.executable, str(fixture)],
        capture_output=True,
        text=True,
        timeout=25,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert "retirements completed" in result.stdout


def test_batch_shutdown_return_does_not_hide_an_export_still_running(setup, monkeypatch):
    """Exercise the real worker while its SDK shutdown join expires early."""
    entered, release = threading.Event(), threading.Event()

    class Slow(BatchExporter):
        def export(self, spans):
            """Keep one real worker in user export after SDK shutdown returns."""
            entered.set()
            assert release.wait(timeout=10)
            return super().export(spans)

    exporter = Slow()
    tracing.enable_tracing(exporters=[exporter])
    selection = _selected(setup.owner, exporter)
    shutdown = selection.inner.shutdown
    batch = getattr(selection.inner, "_batch_processor", None)
    # Use the actual bounded SDK join when available. For older processors
    # without that helper, emulate only early return, retaining the real worker.
    monkeypatch.setattr(
        selection.inner,
        "shutdown",
        (lambda: batch.shutdown(timeout_millis=1))
        if batch is not None
        else selection.exporter.shutdown,
    )
    try:
        with setup.tracer.start_as_current_span("in-flight"):
            pass
        assert entered.wait(timeout=5)
        tracing.enable_tracing(exporters=[])
        assert not selection._done
        assert selection in setup.owner._pending
        assert selection.exporter.export(()) is SpanExportResult.FAILURE
        assert setup.provider.force_flush(10) is False
        release.set()
        assert setup.provider.force_flush(2000) is True
        assert not setup.owner._pending
    finally:
        release.set()
        shutdown()


def test_failed_activation_is_not_visible_to_concurrent_callback_admission(
    setup, tmp_path, monkeypatch
):
    """Rollback stays atomic even if a later built-in activation itself fails."""
    import nooa.tracing._litellm_journal as callbacks

    first = exporters.journal("http://uncommitted.invalid")
    second = exporters.journal_file(tmp_path)
    first.shutdown()
    second.shutdown()
    posted = []
    monkeypatch.setattr(
        callbacks, "_post_json", lambda *a, **kw: SimpleNamespace(start=lambda: posted.append(a))
    )
    entered, release = threading.Event(), threading.Event()
    activate = first._activate

    def pause_activation():
        """Expose the registered object to a concurrent reader before rollback."""
        activate()
        entered.set()
        assert release.wait(timeout=10)

    def fail_activation():
        """Fail after the first registration, not during processor construction."""
        raise ValueError("synthetic activation failure")

    monkeypatch.setattr(first, "_activate", pause_activation)
    monkeypatch.setattr(second, "_activate", fail_activation)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            changing = pool.submit(tracing.enable_tracing, exporters=[first, second])
            try:
                assert entered.wait(timeout=5)
                sending = pool.submit(first._callback._send_call, "record", {"call_id": "record"})
                with pytest.raises(TimeoutError):
                    sending.result(timeout=0.05)
            finally:
                release.set()
            with pytest.raises(ValueError, match="synthetic activation failure"):
                changing.result(timeout=5)
            sending.result(timeout=5)
        assert posted == []
        assert not first._callback_registered and not second._callback_registered
        assert setup.owner._span_processors == ()
    finally:
        release.set()


def test_jsonl_flush_does_not_join_post_checkpoint_retirement(setup, tmp_path, monkeypatch):
    """An idle checkpoint excludes a later blocked append and its retirement."""
    exporter = exporters.jsonl(tmp_path / "old")
    tracing.enable_tracing(exporters=[exporter])
    boundary = setup.owner._flush_boundary()
    selection = _selected(setup.owner, exporter)
    entered, release, retiring = (threading.Event() for _ in range(3))
    ensure, wait_for = exporter._ensure_file, selection._idle.wait_for

    def slow(path):
        """This append is deliberately after both captured checkpoints."""
        entered.set()
        assert release.wait(timeout=10)
        ensure(path)

    def retirement_wait(*args, **kwargs):
        """Signal only after the actual retirement owns its finish lock."""
        if selection._finishing == threading.get_ident():
            assert selection._finish_lock.locked()
            retiring.set()
        return wait_for(*args, **kwargs)

    def write():
        """Enter actual SDK dispatch after the idle checkpoint."""
        with setup.tracer.start_as_current_span("later"):
            pass

    monkeypatch.setattr(exporter, "_ensure_file", slow)
    monkeypatch.setattr(selection._idle, "wait_for", retirement_wait)
    monkeypatch.setattr(setup.owner, "_flush_boundary", lambda: boundary)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            sending = pool.submit(write)
            try:
                assert entered.wait(timeout=5)
                changing = pool.submit(tracing.enable_tracing, exporters=[])
                assert retiring.wait(timeout=5)
                assert setup.provider.force_flush(50) is True
                assert not sending.done()
            finally:
                release.set()
            sending.result(timeout=5)
            changing.result(timeout=5)
    finally:
        release.set()


def test_jsonl_subclass_export_override_is_not_bypassed(setup, tmp_path):
    """A filtering override must run before the generation-aware base write."""
    seen = []

    class Filtered(OtlpJsonFileExporter):
        def export(self, spans):
            """Drop a synthetic excluded span through the public extension point."""
            seen.extend(span.name for span in spans)
            return super().export([span for span in spans if span.name != "excluded"])

    exporter = Filtered(tmp_path)
    tracing.enable_tracing(exporters=[exporter])
    for name in ("kept", "excluded"):
        with setup.tracer.start_as_current_span(name, attributes={"session.id": "filter"}):
            pass
    assert seen == ["kept", "excluded"]
    assert [span["name"] for span in read_otlp_jsonl_spans(tmp_path / "filter.jsonl")] == ["kept"]


@pytest.mark.parametrize("portable", [False, True])
def test_failed_staging_cannot_reactivate_a_retired_journal(setup, tmp_path, monkeypatch, portable):
    """A later construction failure must not briefly expose a retired destination."""
    import nooa.tracing._litellm_journal as callbacks

    journal = (
        exporters.journal_file(tmp_path) if portable else exporters.journal("http://staged.invalid")
    )
    posted = []
    monkeypatch.setattr(
        callbacks, "_post_json", lambda *a, **kw: SimpleNamespace(start=lambda: posted.append(a))
    )
    tracing.enable_tracing(exporters=[journal])
    tracing.enable_tracing(exporters=[])
    assert not journal._callback_registered
    entered, release = threading.Event(), threading.Event()

    class LateFailure(BatchExporter):
        @property
        def synchronous(self):
            """Pause construction after the proposed retired exporter is staged."""
            entered.set()
            assert release.wait(timeout=10)
            raise ValueError("synthetic late construction failure")

    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            changing = pool.submit(tracing.enable_tracing, exporters=[journal, LateFailure()])
            try:
                assert entered.wait(timeout=5)
                journal._callback._send_new_blocks("staged", {"hash": "content"})
                journal._callback._send_call("staged", {"call_id": "staged"})
                assert posted == []
                assert not (tmp_path / "staged.nooa.jsonl").exists()
            finally:
                release.set()
            with pytest.raises(ValueError, match="synthetic late construction failure"):
                changing.result(timeout=5)
        assert not journal._callback_registered
        assert setup.owner._span_processors == ()
    finally:
        release.set()


def test_custom_exporter_cannot_be_reused_during_pending_cleanup(setup, monkeypatch):
    """An old shutdown must not close a transport already adopted by a successor."""
    exporter = BatchExporter()
    tracing.enable_tracing(exporters=[exporter])
    entered, release = threading.Event(), threading.Event()

    def shutdown():
        """Model transport teardown held after the routing cutover."""
        entered.set()
        assert release.wait(timeout=10)
        exporter.stopped += 1

    monkeypatch.setattr(exporter, "shutdown", shutdown)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            changing = pool.submit(tracing.enable_tracing, exporters=[])
            try:
                assert entered.wait(timeout=5)
                with pytest.raises(RuntimeError, match="retir"):
                    tracing.enable_tracing(exporters=[exporter])
                assert setup.owner._span_processors == ()
            finally:
                release.set()
            changing.result(timeout=5)
        assert exporter.stopped == 1
    finally:
        release.set()


@pytest.mark.parametrize("retired", [False, True])
@pytest.mark.parametrize("api", ["provider", "helper", "exporter"])
def test_final_shutdown_accounts_for_admitted_portable_blocks(
    setup, tmp_path, monkeypatch, retired, api
):
    """Cutover stays nonblocking, but final shutdown drains admitted callback I/O."""
    journal = exporters.journal_file(tmp_path / "journal")
    tracing.enable_tracing(exporters=[journal])
    entered, release = threading.Event(), threading.Event()
    append = journal._writer.append_blocks

    def delayed(*args, **kwargs):
        """Hold a real admitted block before the physical append begins."""
        entered.set()
        assert release.wait(timeout=10)
        append(*args, **kwargs)

    monkeypatch.setattr(journal._writer, "append_blocks", delayed)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            writing = pool.submit(
                journal._callback._send_new_blocks, "accepted", {"hash": "content"}
            )
            try:
                assert entered.wait(timeout=5)
                if retired:
                    tracing.enable_tracing(exporters=[exporters.jsonl(tmp_path / "new")])
                assert setup.provider.force_flush(10) is False
                stop = {
                    "provider": setup.provider.shutdown,
                    "helper": tracing.shutdown_traces,
                    "exporter": journal.shutdown,
                }[api]
                stopping = pool.submit(stop)
                with pytest.raises(TimeoutError):
                    stopping.result(timeout=0.1)
            finally:
                release.set()
            writing.result(timeout=5)
            stopping.result(timeout=5)
        assert '"content":"content"' in (tmp_path / "journal" / "accepted.nooa.jsonl").read_text()
    finally:
        release.set()


@pytest.mark.parametrize("portable", [False, True])
def test_public_file_lifecycle_overrides_are_preserved(setup, tmp_path, portable):
    """Generation leases must not bypass public export, flush or shutdown hooks."""
    from nooa.tracing._journal_file_exporter import JournalFileExporter

    base = JournalFileExporter if portable else OtlpJsonFileExporter
    called = []

    class Custom(base):
        def export(self, spans):
            """Observe the public send before delegating to the built-in writer."""
            called.append("export")
            return super().export(spans)

        def force_flush(self, timeout_millis=30000):
            """Observe the public flush without replacing its ticket semantics."""
            called.append("flush")
            return super().force_flush(timeout_millis)

        def shutdown(self):
            """Custom finalization must still run exactly once per selection."""
            called.append("shutdown")
            super().shutdown()

    exporter = Custom(tmp_path)
    tracing.enable_tracing(exporters=[exporter])
    with setup.tracer.start_as_current_span("public"):
        pass
    assert setup.provider.force_flush(1000) is True
    tracing.enable_tracing(exporters=[])
    assert called == ["export", "flush", "shutdown"]


def test_subclass_filter_keeps_generation_for_sends_delayed_past_cutover(
    setup, tmp_path, monkeypatch
):
    """Both admitted calls still traverse the override after file admission closes."""
    seen = []

    class Filtered(OtlpJsonFileExporter):
        def export(self, spans):
            """Filter before delegating through the captured admission generation."""
            seen.extend(span.name for span in spans)
            return super().export([span for span in spans if span.name != "excluded"])

    exporter = Filtered(tmp_path)
    tracing.enable_tracing(exporters=[exporter])
    selection = _selected(setup.owner, exporter)
    on_end, finish = selection.inner.on_end, selection.finish_retirement
    admitted = threading.Barrier(3)
    release, published = threading.Event(), threading.Event()

    def delayed(span):
        """The selection admits both sends before either reaches the exporter."""
        admitted.wait(timeout=5)
        assert release.wait(timeout=10)
        on_end(span)

    def retirement(*args, **kwargs):
        """Expose the actual post-publication retirement boundary."""
        published.set()
        return finish(*args, **kwargs)

    def write(name):
        """Use a fixed real session artifact for the two concurrent sends."""
        with setup.tracer.start_as_current_span(name, attributes={"session.id": "delayed"}):
            pass

    monkeypatch.setattr(selection.inner, "on_end", delayed)
    monkeypatch.setattr(selection, "finish_retirement", retirement)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            kept, excluded = (pool.submit(write, name) for name in ("kept", "excluded"))
            try:
                admitted.wait(timeout=5)
                changing = pool.submit(tracing.enable_tracing, exporters=[])
                assert published.wait(timeout=5)
            finally:
                release.set()
            kept.result(timeout=5)
            excluded.result(timeout=5)
            changing.result(timeout=5)
        assert sorted(seen) == ["excluded", "kept"]
        spans = read_otlp_jsonl_spans(tmp_path / "delayed.jsonl")
        assert [span["name"] for span in spans] == ["kept"]
    finally:
        release.set()


def test_portable_retired_flush_ignores_new_generation_callback_work(setup, tmp_path, monkeypatch):
    """A retired portable lease does not wait for a reselected writer's new record."""
    journal = exporters.journal_file(tmp_path)
    tracing.enable_tracing(exporters=[journal])
    old_selection = _selected(setup.owner, journal)
    old_entered, new_entered, old_release, new_release = (threading.Event() for _ in range(4))
    append = journal._writer.append_blocks

    def delayed(session, blocks):
        """Keep old and new callback admissions independently controllable."""
        entered, release = (
            (old_entered, old_release) if session == "old" else (new_entered, new_release)
        )
        entered.set()
        assert release.wait(timeout=10)
        append(session, blocks)

    monkeypatch.setattr(journal._writer, "append_blocks", delayed)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            old = pool.submit(journal._callback._send_new_blocks, "old", {"old": "content"})
            try:
                assert old_entered.wait(timeout=5)
                tracing.enable_tracing(exporters=[])
                boundary = old_selection.checkpoint()
                tracing.enable_tracing(exporters=[journal])
                new = pool.submit(journal._callback._send_new_blocks, "new", {"new": "content"})
                assert new_entered.wait(timeout=5)
                assert old_selection.flush_checkpoint(boundary, 10) is False
                old_release.set()
                old.result(timeout=5)
                assert old_selection.flush_checkpoint(boundary, 1000) is True
                assert not new.done()
            finally:
                old_release.set()
                new_release.set()
            new.result(timeout=5)
    finally:
        old_release.set()
        new_release.set()
