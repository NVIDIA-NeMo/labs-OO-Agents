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


@pytest.mark.parametrize("phase", ["resolve", "initialize", "write"])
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


@pytest.mark.parametrize("alias", ["same", "relative", "symlink"])
def test_same_target_file_keeps_complete_lines_and_one_manifest(file_tracing, monkeypatch, alias):
    """Per-file isolation must still serialize concurrent writes to path aliases."""
    f = file_tracing
    (f.directory / "sub").mkdir()
    if alias == "symlink":
        (f.directory / "alias").symlink_to(f.directory, target_is_directory=True)
    sessions = {
        "same": ("shared", "shared"),
        "relative": ("shared", "sub/../shared"),
        "symlink": ("shared", "alias/shared"),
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
    with ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(write, "failed-write").result(timeout=5)
        pool.submit(write, "successful-retry").result(timeout=5)
    path = f.directory / ("retry" + f.suffix)
    assert failed
    assert [s["name"] for s in read_otlp_jsonl_spans(path)] == ["successful-retry"]
