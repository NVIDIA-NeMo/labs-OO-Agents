# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real file exporters: diagnostic stalls, unrelated sessions and path aliases."""

from __future__ import annotations

import builtins
import importlib
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from otlp_test_helpers import read_otlp_jsonl_spans

from nooa import Agent
from nooa.events import Task
from nooa.runtime._context_observation import _observer
from nooa.tracing import context_diagnostics, exporters
from nooa.tracing._session import get_session, set_session
from nooa.tracing._session_processor import SessionSpanProcessor
from nooa.unifiedllm import FakeLLMClient


@pytest.fixture(params=["jsonl", "journal"])
def file_tracing(request, tmp_path, monkeypatch):
    """Install an isolated real provider/exporter, including session routing."""
    journal = request.param == "journal"
    exporter = (exporters.journal_file if journal else exporters.jsonl)(tmp_path)
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    tracer = provider.get_tracer("diagnostic-file-isolation")
    monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tracer)
    old_session = get_session()
    try:
        yield SimpleNamespace(
            exporter=exporter,
            tracer=tracer,
            module=importlib.import_module(
                "nooa.tracing._journal_file_exporter"
                if journal
                else "nooa.tracing._otlp_file_exporter"
            ),
            directory=tmp_path,
            suffix=".nooa.jsonl" if journal else ".jsonl",
            journal=journal,
        )
    finally:
        provider.shutdown()
        set_session(old_session)


@pytest.mark.parametrize("phase", ["resolve", "stat", "initialize", "write"])
def test_stalled_diagnostic_file_does_not_block_an_uninstrumented_session(
    file_tracing, monkeypatch, phase
):
    """Different sessions can export while a diagnostic file's actual I/O stalls."""
    f = file_tracing
    slow = f.directory / ("diagnostic" + f.suffix)
    ordinary = f.directory / ("ordinary" + f.suffix)
    blocked, release = threading.Event(), threading.Event()
    real_open, real_touch = builtins.open, Path.touch
    real_resolve = Path.resolve
    real_stat = Path.stat

    if phase == "write":
        old = get_session()
        set_session("diagnostic")
        try:
            with f.tracer.start_as_current_span("already-initialized"):
                pass
        finally:
            set_session(old)

    def stall():
        """Pause real diagnostic I/O without holding a test-owned shared lock."""
        blocked.set()
        assert release.wait(timeout=10)

    class File:
        def __init__(self, handle):
            """Wrap only the affected file's write method."""
            self.handle = handle

        def write(self, value):
            """Stall a manifest or context-operation write at the requested phase."""
            if phase == "initialize" or '"name":"context_operation"' in value:
                stall()
            return self.handle.write(value)

    @contextmanager
    def open_file(path, *args, **kwargs):
        """Keep real file opening, flushing and closing behavior."""
        with real_open(path, *args, **kwargs) as handle:
            yield File(handle) if Path(path).absolute() == slow else handle

    def touch(path, *args, **kwargs):
        """The JSONL exporter's initialization uses touch rather than a manifest."""
        if not f.journal and phase == "initialize" and path.absolute() == slow:
            stall()
        return real_touch(path, *args, **kwargs)

    def resolve(path, *args, **kwargs):
        """Canonicalization must not hold the shared lock registry's guard."""
        if phase == "resolve" and path.absolute() == slow:
            stall()
        return real_resolve(path, *args, **kwargs)

    def stat(path, *args, **kwargs):
        """Physical identity lookup must also happen outside the shared guard."""
        if phase == "stat" and path.absolute() == slow:
            stall()
        return real_stat(path, *args, **kwargs)

    def diagnostic():
        """Use the actual opt-in runtime observer and synchronous file exporter."""
        set_session("diagnostic")
        agent = Agent(llm=FakeLLMClient([]))
        agent.event_manager.add(Task(prompt="synthetic event"))
        with context_diagnostics():
            assert agent.events.get("1") is not None

    def normal():
        """The other session never enables context diagnostics."""
        assert _observer.get() is None
        set_session("ordinary")
        with f.tracer.start_as_current_span("ordinary-work"):
            pass

    monkeypatch.setattr(f.module, "open", open_file, raising=False)
    monkeypatch.setattr(Path, "touch", touch)
    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(Path, "stat", stat)
    with ThreadPoolExecutor(max_workers=2) as pool:
        pending = pool.submit(diagnostic)
        other = None
        try:
            assert blocked.wait(timeout=5)
            other = pool.submit(normal)
            other.result(timeout=2)
            assert ordinary.exists() and not pending.done()
        finally:
            release.set()
            pending.result(timeout=10)
            if other is not None:
                other.result(timeout=10)
    assert [s["name"] for s in read_otlp_jsonl_spans(ordinary)] == ["ordinary-work"]
    assert "context_operation" in {s["name"] for s in read_otlp_jsonl_spans(slow)}


@pytest.mark.parametrize("alias", ["same", "relative", "symlink", "hardlink"])
def test_same_target_file_keeps_complete_lines_and_one_manifest(file_tracing, monkeypatch, alias):
    """Per-file isolation must still serialize concurrent writes to path aliases."""
    f = file_tracing
    (f.directory / "sub").mkdir()
    if alias == "symlink":
        (f.directory / "alias").symlink_to(f.directory, target_is_directory=True)
    if alias == "hardlink":
        shared = f.directory / ("shared" + f.suffix)
        shared.touch()
        (f.directory / ("linked" + f.suffix)).hardlink_to(shared)
    sessions = {
        "same": ("shared", "shared"),
        "relative": ("shared", "sub/../shared"),
        "symlink": ("shared", "alias/shared"),
        "hardlink": ("shared", "linked"),
    }[alias]
    real_open = builtins.open

    class FragmentedFile:
        def __init__(self, handle):
            """Expose interleaving if the exporter fails to hold the target lock."""
            self.handle = handle

        def write(self, value):
            """Yield between deliberately split real file writes."""
            middle = len(value) // 2
            self.handle.write(value[:middle])
            self.handle.flush()
            time.sleep(0)
            self.handle.write(value[middle:])
            return len(value)

    @contextmanager
    def open_file(path, *args, **kwargs):
        """Keep ordinary file lifecycle while making each write non-atomic."""
        with real_open(path, *args, **kwargs) as handle:
            yield FragmentedFile(handle)

    def write(index):
        """Write one uniquely named span through an independently routed path."""
        set_session(sessions[index % 2])
        with f.tracer.start_as_current_span(f"work-{index}"):
            pass

    monkeypatch.setattr(f.module, "open", open_file, raising=False)
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(write, range(64)))
    path = f.directory / ("shared" + f.suffix)
    spans = read_otlp_jsonl_spans(path)
    assert {s["name"] for s in spans} == {f"work-{i}" for i in range(64)}
    assert len(spans) == 64
    if f.journal:
        import json

        bodies = [json.loads(line) for line in path.read_text().splitlines()]
        assert sum(b.get("nooaJournal", {}).get("type") == "manifest" for b in bodies) == 1


def test_file_lock_registry_does_not_retain_completed_session_locks(tmp_path):
    """Keep live same-file locks stable, then reclaim entries after use."""
    from nooa.tracing._file_locks import FileLocks

    locks = FileLocks()
    held = locks.for_path(tmp_path / "shared")
    with held:
        assert locks.for_path(tmp_path / "sub" / ".." / "shared") is held
        assert len(locks._locks) == 1
    del held
    assert not locks._locks
    for i in range(1000):
        with locks.for_path(tmp_path / str(i)):
            pass
    assert not locks._locks


def test_failed_file_write_releases_target_for_retry(file_tracing, monkeypatch):
    """An actual opening failure cannot leave a target permanently locked."""
    f = file_tracing
    real_open = builtins.open
    failed = []

    def open_file(path, *args, **kwargs):
        """Fail the first write attempt only; use real files for the retry."""
        if not failed:
            failed.append(path)
            raise OSError("synthetic file failure")
        return real_open(path, *args, **kwargs)

    def write(name):
        """Exercise the SDK failure path and retry on the same actual target."""
        set_session("retry")
        with f.tracer.start_as_current_span(name):
            pass

    monkeypatch.setattr(f.module, "open", open_file, raising=False)
    path = f.directory / ("retry" + f.suffix)
    from nooa.tracing._file_locks import file_locks

    held = file_locks.for_path(path)
    finished, release = threading.Event(), threading.Event()

    def failed_write():
        write("failed-write")
        finished.set()
        assert release.wait(timeout=5)

    def retry():
        assert finished.wait(timeout=5)
        assert held.acquire(timeout=2)
        held.release()
        write("successful-retry")

    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(failed_write)
        try:
            pool.submit(retry).result(timeout=5)
        finally:
            release.set()
        first.result(timeout=5)
    assert failed
    assert [s["name"] for s in read_otlp_jsonl_spans(path)] == ["successful-retry"]


def test_exporter_replacement_preserves_an_inflight_append(file_tracing, monkeypatch):
    """Retired/replacement instances serialize one file; JSONL shutdown waits too."""
    f = file_tracing
    replacement = (exporters.journal_file if f.journal else exporters.jsonl)(f.directory)
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(replacement))
    tracer = provider.get_tracer("replacement")
    blocked, release, started, finished = (threading.Event() for _ in range(4))
    shutdown_started, shutdown_finished = threading.Event(), threading.Event()
    real_open = builtins.open

    class File:
        def __init__(self, handle):
            """Pause the old instance in the middle of an actual span write."""
            self.handle = handle

        def write(self, value):
            """Make missing cross-instance serialization observable as corruption."""
            if '"name":"retiring"' in value:
                middle = len(value) // 2
                self.handle.write(value[:middle])
                self.handle.flush()
                blocked.set()
                assert release.wait(timeout=10)
                self.handle.write(value[middle:])
                return len(value)
            return self.handle.write(value)

    @contextmanager
    def open_file(path, *args, **kwargs):
        """Retain real file creation, append and close semantics."""
        with real_open(path, *args, **kwargs) as handle:
            yield File(handle)

    def retire():
        """Keep the current exporter busy on its real routed target."""
        set_session("handoff")
        with f.tracer.start_as_current_span("retiring"):
            pass

    def replace():
        """The replacement instance uses the very same session target."""
        started.set()
        with tracer.start_as_current_span("replacement", attributes={"session.id": "handoff"}):
            pass
        finished.set()

    def shutdown():
        """Model the retired JSONL exporter's live-reconfiguration shutdown."""
        shutdown_started.set()
        f.exporter.shutdown()
        shutdown_finished.set()

    monkeypatch.setattr(f.module, "open", open_file, raising=False)
    try:
        with ThreadPoolExecutor(max_workers=3) as pool:
            old = pool.submit(retire)
            try:
                assert blocked.wait(timeout=5)
                new = pool.submit(replace)
                assert started.wait(timeout=5)
                replacement_overtook = finished.wait(timeout=0.2)
                stopped = None
                if not f.journal:
                    stopped = pool.submit(shutdown)
                    assert shutdown_started.wait(timeout=5)
                    shutdown_overtook = shutdown_finished.wait(timeout=0.2)
            finally:
                release.set()
                old.result(timeout=10)
            new.result(timeout=10)
            if stopped is not None:
                stopped.result(timeout=10)
        assert not replacement_overtook
        if not f.journal:
            assert not shutdown_overtook
            from opentelemetry.sdk.trace.export import SpanExportResult

            assert f.exporter.export([]) is SpanExportResult.FAILURE
        spans = read_otlp_jsonl_spans(f.directory / ("handoff" + f.suffix))
        assert [span["name"] for span in spans] == ["retiring", "replacement"]
    finally:
        provider.shutdown()


def test_reconfiguration_reuses_exporter_and_publishes_before_drain(tmp_path, monkeypatch):
    """A reused exporter stays live, and unrelated spans survive a slow handoff."""
    import nooa.tracing as tracing
    from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter

    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    old = OtlpJsonFileExporter(tmp_path / "old")
    new = OtlpJsonFileExporter(tmp_path / "new")
    monkeypatch.setattr(tracing, "_provider", provider)
    monkeypatch.setattr(tracing, "_enabled", True)
    tracing.enable_tracing(exporters=[old])
    tracer = provider.get_tracer("handoff")
    tracing.enable_tracing(exporters=[old])
    with tracer.start_as_current_span("reused"):
        pass
    assert not old._shutdown
    blocked, release = threading.Event(), threading.Event()
    original = old._ensure_file

    def slow(path):
        if path.name == "slow.jsonl":
            blocked.set()
            assert release.wait(timeout=10)
        original(path)

    monkeypatch.setattr(old, "_ensure_file", slow)

    def write_slow():
        set_session("slow")
        with tracer.start_as_current_span("slow"):
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        inflight = pool.submit(write_slow)
        assert blocked.wait(timeout=5)
        replacing = pool.submit(tracing.enable_tracing, exporters=[new])
        try:
            for _ in range(500):
                if old._shutdown:
                    break
                time.sleep(0.01)
            assert old._shutdown
            set_session("other")
            with tracer.start_as_current_span("during-handoff"):
                pass
            assert [s["name"] for s in read_otlp_jsonl_spans(tmp_path / "new" / "other.jsonl")] == [
                "during-handoff"
            ]
        finally:
            release.set()
        inflight.result(timeout=5)
        replacing.result(timeout=5)
    provider.shutdown()


def test_failed_export_can_reconfigure_in_logging_handler(tmp_path, monkeypatch):
    """Failure logging may synchronously retire the exporter without deadlock."""
    import logging

    import nooa.tracing as tracing
    from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter

    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    old = OtlpJsonFileExporter(tmp_path / "old")
    new = OtlpJsonFileExporter(tmp_path / "new")
    monkeypatch.setattr(tracing, "_provider", provider)
    monkeypatch.setattr(tracing, "_enabled", True)
    tracing.enable_tracing(exporters=[old])
    module = importlib.import_module("nooa.tracing._otlp_file_exporter")
    monkeypatch.setattr(
        module, "open", lambda *a, **kw: (_ for _ in ()).throw(OSError("fail")), raising=False
    )
    changed = threading.Event()

    class Reconfigure(logging.Handler):
        def emit(self, record):
            tracing.enable_tracing(exporters=[new])
            changed.set()

    handler = Reconfigure()
    module.log.addHandler(handler)
    try:

        def write():
            with provider.get_tracer("failure").start_as_current_span("failure"):
                pass

        with ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(write).result(timeout=5)
        assert changed.is_set()
    finally:
        module.log.removeHandler(handler)
        provider.shutdown()


@pytest.mark.parametrize("journal", [False, True])
def test_reselect_and_duplicate_file_exporter(tmp_path, monkeypatch, journal):
    """Retired file exporters can be selected again, including duplicate inputs."""
    import litellm

    import nooa.tracing as tracing

    monkeypatch.setattr(litellm, "callbacks", [])
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    create = exporters.journal_file if journal else exporters.jsonl
    first = create(tmp_path / "first")
    second = create(tmp_path / "second")
    monkeypatch.setattr(tracing, "_provider", provider)
    monkeypatch.setattr(tracing, "_enabled", True)
    tracer = provider.get_tracer("reselect")
    set_session("reselect")
    tracing.enable_tracing(exporters=[first, first])
    tracing.enable_tracing(exporters=[first])
    with tracer.start_as_current_span("after-duplicate"):
        pass
    tracing.enable_tracing(exporters=[second])
    tracing.enable_tracing(exporters=[first])
    with tracer.start_as_current_span("after-reselect"):
        pass
    suffix = ".nooa.jsonl" if journal else ".jsonl"
    assert [
        s["name"] for s in read_otlp_jsonl_spans(tmp_path / "first" / ("reselect" + suffix))
    ] == [
        "after-duplicate",
        "after-reselect",
    ]
    if journal:
        first._callback._send_call("restored", {"call_id": "restored"})
        assert (tmp_path / "first" / "restored.nooa.jsonl").exists()
        assert not (tmp_path / "second" / "restored.nooa.jsonl").exists()
    provider.shutdown()


def test_reselect_while_retired_export_is_draining(tmp_path, monkeypatch):
    """An old drain cannot shut down a reselected exporter or wait for new work."""
    import nooa.tracing as tracing
    from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter

    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    first = OtlpJsonFileExporter(tmp_path / "first")
    second = OtlpJsonFileExporter(tmp_path / "second")
    monkeypatch.setattr(tracing, "_provider", provider)
    monkeypatch.setattr(tracing, "_enabled", True)
    tracing.enable_tracing(exporters=[first])
    tracer = provider.get_tracer("concurrent-reselect")
    blocked, release = threading.Event(), threading.Event()
    new_blocked, new_release = threading.Event(), threading.Event()
    original = first._ensure_file

    def slow(path):
        if path.name == "slow.jsonl":
            blocked.set()
            assert release.wait(timeout=10)
        if path.name == "new.jsonl":
            new_blocked.set()
            assert new_release.wait(timeout=10)
        original(path)

    monkeypatch.setattr(first, "_ensure_file", slow)

    def write_slow():
        set_session("slow")
        with tracer.start_as_current_span("old"):
            pass

    with ThreadPoolExecutor(max_workers=3) as pool:
        inflight = pool.submit(write_slow)
        assert blocked.wait(timeout=5)
        retired = pool.submit(tracing.enable_tracing, exporters=[second])
        try:
            for _ in range(500):
                if first._shutdown:
                    break
                time.sleep(0.01)
            assert first._shutdown
            tracing.enable_tracing(exporters=[first])

            def write_new():
                set_session("new")
                with tracer.start_as_current_span("new"):
                    pass

            fresh = pool.submit(write_new)
            assert new_blocked.wait(timeout=5)
            release.set()
            inflight.result(timeout=5)
            retired.result(timeout=5)
            assert not fresh.done(), "An old drain must not wait for the new generation"
        finally:
            release.set()
            new_release.set()
        fresh.result(timeout=5)
    set_session("new")
    with tracer.start_as_current_span("after-drain"):
        pass
    assert [s["name"] for s in read_otlp_jsonl_spans(tmp_path / "first" / "new.jsonl")] == [
        "new",
        "after-drain",
    ]
    provider.shutdown()


@pytest.mark.parametrize("shutdown_api", ["helper", "provider"])
def test_shutdown_joins_retired_file_export(tmp_path, monkeypatch, shutdown_api):
    """Shutdown must account for accepted writes removed from the active tuple."""
    import nooa.tracing as tracing

    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    old = exporters.jsonl(tmp_path / "old")
    new = exporters.jsonl(tmp_path / "new")
    monkeypatch.setattr(tracing, "_provider", provider)
    monkeypatch.setattr(tracing, "_enabled", True)
    tracing.enable_tracing(exporters=[old])
    tracer = provider.get_tracer("shutdown-retired")
    blocked, release, draining, shutting_down = (threading.Event() for _ in range(4))
    ensure_file = old._ensure_file
    finish_shutdown = old._finish_shutdown
    force_flush = provider.force_flush
    stop_provider = provider.shutdown

    def slow(path):
        blocked.set()
        assert release.wait(timeout=10)
        ensure_file(path)

    def finish(*args, **kwargs):
        draining.set()
        return finish_shutdown(*args, **kwargs)

    def flushing(*args, **kwargs):
        shutting_down.set()
        return force_flush(*args, **kwargs)

    def stopping(*args, **kwargs):
        shutting_down.set()
        return stop_provider(*args, **kwargs)

    monkeypatch.setattr(old, "_ensure_file", slow)
    monkeypatch.setattr(old, "_finish_shutdown", finish)
    monkeypatch.setattr(provider, "force_flush", flushing)
    monkeypatch.setattr(provider, "shutdown", stopping)

    def write():
        set_session("accepted")
        with tracer.start_as_current_span("accepted-before-cutover"):
            pass

    with ThreadPoolExecutor(max_workers=3) as pool:
        inflight = pool.submit(write)
        assert blocked.wait(timeout=5)
        replacing = pool.submit(tracing.enable_tracing, exporters=[new])
        assert draining.wait(timeout=5)
        assert provider.force_flush(timeout_millis=10) is False
        shutting_down.clear()
        stop = pool.submit(
            tracing.shutdown_traces if shutdown_api == "helper" else provider.shutdown
        )
        try:
            assert shutting_down.wait(timeout=5)
            with pytest.raises(TimeoutError):
                stop.result(timeout=0.1)
        finally:
            release.set()
        inflight.result(timeout=5)
        replacing.result(timeout=5)
        stop.result(timeout=5)
    assert provider.force_flush(timeout_millis=10) is True
    assert [s["name"] for s in read_otlp_jsonl_spans(tmp_path / "old" / "accepted.jsonl")] == [
        "accepted-before-cutover"
    ]


@pytest.mark.parametrize("order", ["jsonl-first", "journal-first"])
def test_mixed_cutover_revokes_removed_journal_before_jsonl_drain(tmp_path, monkeypatch, order):
    """A retired journal must not accept new call records during an unrelated drain."""
    import litellm

    import nooa.tracing as tracing
    from nooa.tracing._journal_file_exporter import JOURNAL_ENVELOPE_KEY

    monkeypatch.setattr(litellm, "callbacks", [])
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SessionSpanProcessor())
    old = exporters.jsonl(tmp_path / "jsonl")
    journal = exporters.journal_file(tmp_path / "retired")
    replacement = exporters.journal_file(tmp_path / "current")
    monkeypatch.setattr(tracing, "_provider", provider)
    monkeypatch.setattr(tracing, "_enabled", True)
    tracing.enable_tracing(exporters=[old, journal] if order == "jsonl-first" else [journal, old])
    callback = journal._callback
    callback._send_call("before", {"call_id": "before"})
    tracer = provider.get_tracer("mixed-cutover")
    blocked, release, draining = (threading.Event() for _ in range(3))
    ensure_file, finish_shutdown = old._ensure_file, old._finish_shutdown

    def slow(path):
        blocked.set()
        assert release.wait(timeout=10)
        ensure_file(path)

    def finish(*args, **kwargs):
        draining.set()
        return finish_shutdown(*args, **kwargs)

    monkeypatch.setattr(old, "_ensure_file", slow)
    monkeypatch.setattr(old, "_finish_shutdown", finish)

    def write():
        set_session("old-span")
        with tracer.start_as_current_span("old-span"):
            pass

    with ThreadPoolExecutor(max_workers=2) as pool:
        inflight = pool.submit(write)
        assert blocked.wait(timeout=5)
        replacing = pool.submit(tracing.enable_tracing, exporters=[replacement])
        try:
            assert draining.wait(timeout=5)
            assert not replacing.done()
            # Exercise the retained callback directly, as LiteLLM may already
            # have taken its callback snapshot before the routing cutover.
            callback._send_new_blocks("after", {"hash": "after-cutover"})
            callback._send_call("after", {"call_id": "after"})
            assert not (tmp_path / "retired" / "after.nooa.jsonl").exists()
            import json

            records = [
                json.loads(line)
                for line in (tmp_path / "current" / "after.nooa.jsonl").read_text().splitlines()
            ]
            assert any(
                r.get(JOURNAL_ENVELOPE_KEY, {}).get("call", {}).get("call_id") == "after"
                for r in records
            )
        finally:
            release.set()
        inflight.result(timeout=5)
        replacing.result(timeout=5)
    provider.shutdown()
