# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Failure and deadline regressions for exporter retirement and SDK shutdown."""

import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from otlp_test_helpers import read_all_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._dispatch_gate import DispatchGate
from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter
from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor


class MemoryExporter(InMemorySpanExporter):
    synchronous = True


def test_concurrent_file_spans_survive_repeated_failing_retirement(tmp_path):
    class FailOnceExporter(OtlpJsonFileExporter):
        fail = True

        def shutdown(self):
            if self.fail:
                self.fail = False
                raise TimeoutError("injected retirement failure")
            super().shutdown()

    provider = TracerProvider(shutdown_on_exit=False)
    destinations = [FailOnceExporter(tmp_path / "initial")]
    tracing._add_exporters(provider, destinations)
    tracer = provider.get_tracer(__name__)
    barrier = threading.Barrier(5, timeout=5)
    rounds, per_writer = 5, 8

    def write(writer):
        for round_index in range(rounds):
            barrier.wait()
            for index in range(per_writer):
                with tracer.start_as_current_span(f"writer-{writer}-round-{round_index}-{index}"):
                    pass
            barrier.wait()

    def replace():
        for index in range(rounds):
            barrier.wait()
            candidate = FailOnceExporter(tmp_path / f"replacement-{index}")
            destinations.append(candidate)
            with pytest.raises(TimeoutError, match="injected retirement failure"):
                tracing._replace_exporters(provider, [candidate])
            barrier.wait()

    try:
        with ThreadPoolExecutor(max_workers=5) as pool:
            futures = [pool.submit(write, writer) for writer in range(4)]
            futures.append(pool.submit(replace))
            for future in futures:
                future.result(timeout=15)
        expected = Counter(
            f"writer-{writer}-round-{round_index}-{index}"
            for writer in range(4)
            for round_index in range(rounds)
            for index in range(per_writer)
        )
        actual = Counter(
            span["name"]
            for destination in destinations
            for span in read_all_otlp_jsonl_spans(destination.trace_dir)
        )
        assert actual == expected
    finally:
        barrier.abort()
        for destination in destinations:
            destination.fail = False
        provider.shutdown()


def test_persistent_retirement_failure_does_not_prevent_later_replacements():
    class FailingExporter(MemoryExporter):
        fail = True

        def shutdown(self):
            if self.fail:
                raise RuntimeError("persistent retirement failure")
            super().shutdown()

    provider = TracerProvider(shutdown_on_exit=False)
    old = FailingExporter()
    tracing._add_exporters(provider, [old])
    tracer = provider.get_tracer(__name__)
    try:
        for index in range(3):
            replacement = MemoryExporter()
            with pytest.raises(RuntimeError, match="persistent retirement failure") as error:
                tracing._replace_exporters(provider, [replacement])
            with tracer.start_as_current_span(f"replacement-{index}"):
                pass
            assert [span.name for span in replacement.get_finished_spans()] == [
                f"replacement-{index}"
            ]
            assert "replacement exporters are active" in error.value.__notes__[0]
            assert len(provider._active_span_processor._nooa_dispatch_gate.retired) == 1
        old.fail = False
        tracing._replace_exporters(provider, [MemoryExporter()])
        assert provider._active_span_processor._nooa_dispatch_gate.retired == []
    finally:
        old.fail = False
        provider.shutdown()


def test_retired_shutdown_can_end_a_sampled_span_on_the_same_provider():
    provider = TracerProvider(shutdown_on_exit=False)
    tracer = provider.get_tracer(__name__)

    class TracingShutdownExporter(MemoryExporter):
        def shutdown(self):
            with tracer.start_as_current_span("inside-exporter-shutdown"):
                pass
            super().shutdown()

    tracing._add_exporters(provider, [TracingShutdownExporter()])
    replacement = MemoryExporter()
    done, failures = threading.Event(), []

    def replace():
        try:
            tracing._replace_exporters(provider, [replacement])
        except BaseException as error:
            failures.append(error)
        finally:
            done.set()

    worker = threading.Thread(target=replace, daemon=True)
    worker.start()
    try:
        assert done.wait(timeout=5), "exporter shutdown deadlocked span dispatch"
        assert failures == []
        assert [span.name for span in replacement.get_finished_spans()] == [
            "inside-exporter-shutdown"
        ]
    finally:
        # Unwedge the old implementation on a regression failure so the test
        # can report the deadlock and release its lifecycle lock cleanly.
        gate = provider._active_span_processor._nooa_dispatch_gate
        with gate._idle:
            gate._switching = False
            gate._idle.notify_all()
        worker.join(timeout=5)
        provider.shutdown()


def test_slow_retirement_does_not_block_spans_on_the_replacement():
    entered, release = threading.Event(), threading.Event()

    class SlowExporter(MemoryExporter):
        def shutdown(self):
            entered.set()
            assert release.wait(timeout=10)
            super().shutdown()

    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [SlowExporter()])
    tracer = provider.get_tracer(__name__)
    span = tracer.start_span("while-retirement-is-blocked")
    replacement = MemoryExporter()
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            handoff = pool.submit(tracing._replace_exporters, provider, [replacement])
            try:
                assert entered.wait(timeout=5)
                ending = pool.submit(span.end)
                ending.result(timeout=2)
                assert not handoff.done()
                assert [span.name for span in replacement.get_finished_spans()] == [
                    "while-retirement-is-blocked"
                ]
            finally:
                release.set()
            handoff.result(timeout=5)
    finally:
        release.set()
        provider.shutdown()


def test_force_flush_lock_acquisition_obeys_the_callers_deadline():
    lock = threading.RLock()
    entered, release = threading.Event(), threading.Event()
    calls = []
    multi = SimpleNamespace(on_end=lambda span: None, force_flush=lambda ms: calls.append(ms))
    multi.shutdown = lambda: None
    DispatchGate(multi, lock)

    def hold_lifecycle():
        with lock:
            entered.set()
            assert release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=2) as pool:
        holding = pool.submit(hold_lifecycle)
        try:
            assert entered.wait(timeout=5)
            flushing = pool.submit(multi.force_flush, 10)
            assert flushing.result(timeout=2) is False
            assert calls == []
        finally:
            release.set()
        holding.result(timeout=5)


@pytest.mark.parametrize("spent_millis,expected_budget", [(0, 10), (6, 4), (12, None)])
def test_force_flush_passes_only_the_budget_remaining_after_lock_acquisition(
    monkeypatch, spent_millis, expected_budget
):
    import nooa.tracing._dispatch_gate as gate_module

    now, calls, released = [0], [], []

    class TimedLock:
        def acquire(self, *, timeout):
            assert timeout == pytest.approx(0.010)
            now[0] += spent_millis * 1_000_000
            return True

        def release(self):
            released.append(True)

    def flush(budget):
        calls.append(budget)
        return True

    multi = SimpleNamespace(on_end=lambda span: None, force_flush=flush, shutdown=lambda: None)
    monkeypatch.setattr(gate_module, "monotonic_ns", lambda: now[0])
    gate = DispatchGate(multi, TimedLock())
    assert gate.force_flush(10) is (expected_budget is not None)
    assert calls == ([] if expected_budget is None else [expected_budget])
    assert released == [True]


def test_force_flush_releases_the_lifecycle_lock_when_the_sdk_raises():
    lock = threading.Lock()

    def fail(timeout_millis):
        raise RuntimeError("SDK flush failed")

    multi = SimpleNamespace(on_end=lambda span: None, force_flush=fail, shutdown=lambda: None)
    gate = DispatchGate(multi, lock)
    with pytest.raises(RuntimeError, match="SDK flush failed"):
        gate.force_flush()
    assert lock.acquire(blocking=False)
    lock.release()


@pytest.mark.parametrize("scrubbed", [False, True])
def test_provider_shutdown_retries_the_exporter_after_terminal_batch_failure(
    tmp_path, monkeypatch, scrubbed
):
    import nooa.tracing._otlp_file_exporter as file_module

    old = exporters.jsonl(tmp_path / "old")
    other = MemoryExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    batch = BatchSpanProcessor(old, max_export_batch_size=1, schedule_delay_millis=60_000)
    provider.add_span_processor(SecretScrubSpanProcessor(batch) if scrubbed else batch)
    tracing._add_exporters(provider, [other])
    entered, release = threading.Event(), threading.Event()
    original_ensure = old._ensure_file
    original_shutdown = batch._batch_processor.shutdown

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    monkeypatch.setattr(old, "_ensure_file", block)
    monkeypatch.setattr(file_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.025)
    monkeypatch.setattr(
        batch._batch_processor, "shutdown", lambda: original_shutdown(timeout_millis=25)
    )
    try:
        with provider.get_tracer(__name__).start_as_current_span("admitted-before-shutdown"):
            pass
        assert entered.wait(timeout=5)
        with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
            provider.shutdown()
        # An earlier failure must not prevent the remaining live processors
        # from being shut down during the same provider call.
        assert other.export([]) is SpanExportResult.FAILURE
        assert batch.force_flush() is False
        assert old.export([]) is SpanExportResult.SUCCESS
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        assert not batch._batch_processor._worker_thread.is_alive()
        provider.shutdown()
        assert old.is_shutdown
        assert old.export([]) is SpanExportResult.FAILURE
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "admitted-before-shutdown"
        ]
    finally:
        release.set()
        provider.shutdown()
        old.shutdown()


def test_provider_can_adopt_a_batch_processor_already_terminal_before_attachment(
    tmp_path, monkeypatch
):
    old = exporters.jsonl(tmp_path / "old")
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    original_shutdown = old.shutdown

    def fail():
        raise TimeoutError("shutdown failed before adoption")

    monkeypatch.setattr(old, "shutdown", fail)
    with pytest.raises(TimeoutError, match="before adoption"):
        batch.shutdown()
    assert not old.is_shutdown
    monkeypatch.setattr(old, "shutdown", original_shutdown)
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(batch)
    tracing._add_exporters(provider, [])
    try:
        provider.shutdown()
        assert old.is_shutdown
        assert old.export([]) is SpanExportResult.FAILURE
    finally:
        original_shutdown()


@pytest.mark.parametrize("failure", ["false", "exception"])
def test_completed_preflight_failure_is_reported_and_does_not_poison_retry(failure):
    class Processor:
        calls = 0

        def force_flush(self, timeout_millis):
            self.calls += 1
            if self.calls == 1:
                if failure == "exception":
                    raise ValueError("SDK preflight error")
                return False
            return True

    multi = SimpleNamespace(
        on_end=lambda span: None, force_flush=lambda ms: True, shutdown=lambda: None
    )
    gate = DispatchGate(multi, threading.RLock())
    processor = Processor()
    with pytest.raises(ValueError if failure == "exception" else TimeoutError):
        gate.flush_before_handoff(processor, 5_000)
    assert gate._pending_flushes == {}
    gate.flush_before_handoff(processor, 5_000)
    assert processor.calls == 2
    assert gate._pending_flushes == {}


def test_preflight_retries_share_one_pending_sdk_flush(tmp_path, monkeypatch):
    old = exporters.jsonl(tmp_path / "old")
    provider = TracerProvider(shutdown_on_exit=False)
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    provider.add_span_processor(batch)
    tracing._add_exporters(provider, [])
    tracer = provider.get_tracer(__name__)
    entered, release = threading.Event(), threading.Event()
    original_ensure, original_start = old._ensure_file, threading.Thread.start
    flush_workers = []

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    def record_start(thread):
        if thread.name == "trace-file-handoff":
            flush_workers.append(thread)
        return original_start(thread)

    monkeypatch.setattr(old, "_ensure_file", block)
    monkeypatch.setattr(tracing, "_RECONFIGURE_TIMEOUT_MILLIS", 25)
    monkeypatch.setattr(threading.Thread, "start", record_start)
    try:
        with tracer.start_as_current_span("initial-blocked-batch"):
            pass
        with ThreadPoolExecutor(max_workers=1) as pool:
            initial_flush = pool.submit(batch.force_flush)
            try:
                assert entered.wait(timeout=5)
                for index in range(4):
                    candidate = exporters.jsonl(tmp_path / f"refused-{index}")
                    with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
                        tracing._replace_exporters(provider, [candidate])
                    assert candidate.is_shutdown
                assert len(flush_workers) == 1
                with tracer.start_as_current_span("queued-after-refusal"):
                    pass
            finally:
                release.set()
            assert initial_flush.result(timeout=5)
        for worker in flush_workers:
            worker.join(timeout=5)
            assert not worker.is_alive()
        # A completed operation is not cached: newly queued spans need a new
        # preflight even if they arrive before the next replacement starts.
        with tracer.start_as_current_span("queued-after-old-flush-completed"):
            pass
        monkeypatch.setattr(tracing, "_RECONFIGURE_TIMEOUT_MILLIS", 5_000)
        tracing._replace_exporters(provider, [exporters.jsonl(tmp_path / "success")])
        assert len(flush_workers) == 2
        assert {span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)} == {
            "initial-blocked-batch",
            "queued-after-refusal",
            "queued-after-old-flush-completed",
        }
    finally:
        release.set()
        provider.shutdown()


def test_rejected_candidate_reports_rejection_while_its_admitted_journal_write_finishes(
    tmp_path, monkeypatch
):
    import nooa.tracing._journal_file_exporter as journal_module

    old = exporters.jsonl(tmp_path / "old")
    candidate = exporters.journal_file(tmp_path / "candidate")
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [old])
    entered, release = threading.Event(), threading.Event()
    original_append = candidate._writer._append

    def block(session_id, record):
        entered.set()
        assert release.wait(timeout=5)
        original_append(session_id, record)

    monkeypatch.setattr(candidate._writer, "_append", block)
    monkeypatch.setattr(journal_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.025)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            writing = pool.submit(candidate._writer.append_call, "session", {"call_id": "admitted"})
            try:
                assert entered.wait(timeout=5)
                with pytest.raises(ValueError, match="fresh exporter instance"):
                    tracing._replace_exporters(provider, [old, candidate])
                assert candidate.is_shutdown
                assert candidate._writer not in candidate._callback._writers
                assert not list(candidate.trace_dir.glob("*.jsonl"))
            finally:
                release.set()
            writing.result(timeout=5)
        assert '"admitted"' in next(candidate.trace_dir.glob("*.jsonl")).read_text()
    finally:
        release.set()
        provider.shutdown()
        candidate.shutdown()
