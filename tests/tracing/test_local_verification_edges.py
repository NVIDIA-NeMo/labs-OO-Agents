# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Additional local-only fault injection; intentionally uncommitted."""

import asyncio
import contextvars
import gc
import threading
import weakref
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._dispatch_gate import DispatchGate
from nooa.tracing._session_processor import SessionSpanProcessor


class MemoryExporter(InMemorySpanExporter):
    synchronous = True


def test_flush_worker_start_failure_leaves_no_poisoned_pending_operation(tmp_path, monkeypatch):
    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.jsonl(tmp_path / "old")
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    provider.add_span_processor(batch)
    candidate = exporters.jsonl(tmp_path / "refused")
    original_start = threading.Thread.start

    def fail_start(thread):
        if thread.name == "trace-file-handoff":
            raise RuntimeError("injected thread-start failure")
        return original_start(thread)

    try:
        monkeypatch.setattr(threading.Thread, "start", fail_start)
        with pytest.raises(RuntimeError, match="thread-start failure"):
            tracing._replace_exporters(provider, [candidate])
        gate = provider._active_span_processor._nooa_dispatch_gate
        assert gate._pending_flushes == {}
        assert not gate._switching
        assert candidate.is_shutdown
        monkeypatch.setattr(threading.Thread, "start", original_start)
        replacement = MemoryExporter()
        tracing._replace_exporters(provider, [replacement])
        with provider.get_tracer(__name__).start_as_current_span("after-worker-start-failure"):
            pass
        assert [span.name for span in replacement.get_finished_spans()] == [
            "after-worker-start-failure"
        ]
    finally:
        provider.shutdown()


@pytest.mark.parametrize("timeout", [0, -1, -100])
def test_nonpositive_public_flush_budget_does_not_call_sdk_or_leave_lock_owned(timeout):
    calls = []
    lock = threading.Lock()
    multi = SimpleNamespace(on_end=lambda span: None, force_flush=lambda ms: calls.append(ms))
    multi.shutdown = lambda: None
    gate = DispatchGate(multi, lock)
    assert gate.force_flush(timeout) is False
    assert calls == []
    assert lock.acquire(blocking=False)
    lock.release()


@pytest.mark.parametrize("error_type", [RuntimeError, TimeoutError, asyncio.CancelledError])
def test_custom_processor_without_an_exporter_can_be_retired_and_retried(error_type):
    class CustomProcessor(SpanProcessor):
        shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1
            if self.shutdown_calls == 1:
                raise error_type("custom processor cleanup failure")

    provider = TracerProvider(shutdown_on_exit=False)
    custom = CustomProcessor()
    provider.add_span_processor(custom)
    replacement = MemoryExporter()
    try:
        with pytest.raises(error_type):
            tracing._replace_exporters(provider, [replacement])
        with provider.get_tracer(__name__).start_as_current_span("after-custom-cleanup-error"):
            pass
        assert [span.name for span in replacement.get_finished_spans()] == [
            "after-custom-cleanup-error"
        ]
        tracing._replace_exporters(provider, [MemoryExporter()])
        assert custom.shutdown_calls == 2
        assert provider._active_span_processor._nooa_dispatch_gate.retired == []
    finally:
        provider.shutdown()


def test_dispatch_exception_refunds_admission_for_the_next_handoff():
    class BrokenProcessor(SpanProcessor):
        def on_end(self, span):
            raise ValueError("injected dispatch failure")

    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(BrokenProcessor())
    tracing._add_exporters(provider, [])
    tracer = provider.get_tracer(__name__)
    try:
        with pytest.raises(ValueError, match="dispatch failure"):
            tracer.start_span("failed-dispatch").end()
        gate = provider._active_span_processor._nooa_dispatch_gate
        assert gate._active == 0
        replacement = MemoryExporter()
        tracing._replace_exporters(provider, [replacement])
        with tracer.start_as_current_span("after-dispatch-failure"):
            pass
        assert [span.name for span in replacement.get_finished_spans()] == [
            "after-dispatch-failure"
        ]
    finally:
        provider.shutdown()


def test_empty_exporter_set_preserves_session_processor_and_allows_reenable():
    provider = TracerProvider(shutdown_on_exit=False)
    session = SessionSpanProcessor()
    provider.add_span_processor(session)
    tracing._add_exporters(provider, [MemoryExporter()])
    tracer = provider.get_tracer(__name__)
    try:
        tracing._replace_exporters(provider, [])
        assert provider._active_span_processor._span_processors == (session,)
        with tracer.start_as_current_span("while-no-exporters"):
            pass
        replacement = MemoryExporter()
        tracing._replace_exporters(provider, [replacement])
        with tracer.start_as_current_span("after-reenable"):
            pass
        assert [span.name for span in replacement.get_finished_spans()] == ["after-reenable"]
    finally:
        provider.shutdown()


def test_duplicate_candidate_is_cleaned_once_without_touching_active_destination():
    class CountingExporter(MemoryExporter):
        shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1
            super().shutdown()

    provider = TracerProvider(shutdown_on_exit=False)
    active, candidate = CountingExporter(), CountingExporter()
    tracing._add_exporters(provider, [active])
    try:
        with pytest.raises(ValueError, match="distinct fresh exporter"):
            tracing._replace_exporters(provider, [candidate, candidate])
        assert candidate.shutdown_calls == 1
        assert active.shutdown_calls == 0
        with provider.get_tracer(__name__).start_as_current_span("after-duplicate-refusal"):
            pass
        assert [span.name for span in active.get_finished_spans()] == ["after-duplicate-refusal"]
    finally:
        provider.shutdown()


def test_preflight_failure_releases_waiting_span_to_the_original_batch_processor():
    entered, release, ending = (threading.Event() for _ in range(3))

    class ControlledBatch(BatchSpanProcessor):
        fail = True

        def force_flush(self, timeout_millis=30_000):
            if self.fail:
                entered.set()
                assert release.wait(timeout=5)
                return False
            return super().force_flush(timeout_millis)

    old, candidate = MemoryExporter(), MemoryExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    batch = ControlledBatch(old, schedule_delay_millis=60_000)
    provider.add_span_processor(batch)
    tracing._add_exporters(provider, [])
    span = provider.get_tracer(__name__).start_span("waiting-during-refused-preflight")

    def end_span():
        ending.set()
        span.end()

    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            handoff = pool.submit(tracing._replace_exporters, provider, [candidate])
            try:
                assert entered.wait(timeout=5)
                waiting = pool.submit(end_span)
                assert ending.wait(timeout=5)
                assert not waiting.done()
            finally:
                release.set()
            with pytest.raises(TimeoutError, match="could not flush"):
                handoff.result(timeout=5)
            waiting.result(timeout=5)
        batch.fail = False
        assert provider.force_flush()
        assert [span.name for span in old.get_finished_spans()] == [
            "waiting-during-refused-preflight"
        ]
        assert candidate.get_finished_spans() == ()
    finally:
        release.set()
        batch.fail = False
        provider.shutdown()


def test_rejected_journal_writers_are_collectible_after_many_refusals(tmp_path):
    provider = TracerProvider(shutdown_on_exit=False)
    active = exporters.journal_file(tmp_path / "active")
    tracing._add_exporters(provider, [active])
    writers = []
    try:
        for index in range(64):
            candidate = exporters.journal_file(tmp_path / f"rejected-{index}")
            writers.append(weakref.ref(candidate._writer))
            with pytest.raises(ValueError, match="fresh exporter instance"):
                tracing._replace_exporters(provider, [active, candidate])
            assert len(active._callback._writers) == 1
            del candidate
        gc.collect()
        assert all(reference() is None for reference in writers)
        active._callback._send_call("session", {"call_id": "still-active"})
        assert (tmp_path / "active" / "session.nooa.jsonl").exists()
    finally:
        provider.shutdown()


def test_journal_default_file_is_stable_and_retired_export_rejects_new_spans(tmp_path):
    exporter = exporters.journal_file(tmp_path / "journal")
    source = TracerProvider(shutdown_on_exit=False)
    memory = MemoryExporter()
    source.add_span_processor(SimpleSpanProcessor(memory))
    try:
        exporter._writer.append_call("", {"call_id": "first"})
        exporter._writer.append_call("", {"call_id": "second"})
        paths = list(exporter.trace_dir.glob("*.nooa.jsonl"))
        assert len(paths) == 1
        original = paths[0].read_text()
        assert original.count('"type":"manifest"') == 1
        assert '"first"' in original and '"second"' in original
        with source.get_tracer(__name__).start_as_current_span("after-journal-retirement"):
            pass
        exporter.shutdown()
        assert exporter.export(memory.get_finished_spans()) is SpanExportResult.FAILURE
        assert paths[0].read_text() == original
    finally:
        exporter.shutdown()
        source.shutdown()


def test_inherited_closed_notification_context_starts_a_fresh_completion_window():
    from nooa.runtime._context_observation import (
        complete_context_export,
        defer_context_exports,
        reserve_context_scope,
    )

    finished = []
    with defer_context_exports():
        inherited = contextvars.copy_context()
        complete_context_export(lambda: finished.append("original"))
    assert finished == ["original"]

    def continue_after_original_closed():
        assert reserve_context_scope() == (True, None)
        with defer_context_exports():
            complete_context_export(lambda: finished.append("continued"))
            assert finished == ["original"]

    inherited.run(continue_after_original_closed)
    assert finished == ["original", "continued"]


@pytest.mark.parametrize("error_type", [RuntimeError, asyncio.CancelledError])
def test_observer_prepare_failure_preserves_real_compaction_and_archived_originals(error_type):
    from nooa import Agent
    from nooa.events import Task
    from nooa.runtime._context_observation import _observer
    from nooa.unifiedllm import FakeLLMClient

    class BrokenObserver:
        def prepare_references(self):
            raise error_type("private observer failure text")

        def __call__(self, **kwargs):
            return None

    agent = Agent(llm=FakeLLMClient([]))
    for index in range(2):
        agent.event_manager.add(Task(prompt=f"original-{index}"))
    token = _observer.set(BrokenObserver())
    try:
        assert agent.events.collapse("1", "2", "summary") == "1..2"
        assert agent.events["1"].prompt == "original-0"
        assert agent.events["2"].prompt == "original-1"
    finally:
        _observer.reset(token)
