# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deterministic regressions for reviewed handoff and lifecycle edge cases."""

import threading
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import (
    ConcurrentMultiSpanProcessor,
    SpanProcessor,
    SynchronousMultiSpanProcessor,
    TracerProvider,
)
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from otlp_test_helpers import read_all_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._dispatch_gate import DispatchGate
from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor


@pytest.mark.parametrize("retirement_fails", [False, True])
def test_shutdown_callback_can_write_to_another_retiring_file(
    tmp_path, monkeypatch, retirement_fails
):
    provider = TracerProvider(shutdown_on_exit=False)
    source = TracerProvider(shutdown_on_exit=False)
    memory = InMemorySpanExporter()
    source.add_span_processor(SimpleSpanProcessor(memory))
    with source.get_tracer(__name__).start_as_current_span("cross-retirement-write"):
        pass
    first, second = (exporters.jsonl(tmp_path / name) for name in ("first", "second"))
    replacement = exporters.jsonl(tmp_path / "replacement")
    tracing._add_exporters(provider, [first, second])
    original_shutdown = first.shutdown
    completed = threading.Event()
    writes = []
    writer = None

    def write():
        try:
            writes.append(second.export(memory.get_finished_spans()))
        finally:
            completed.set()

    def shutdown():
        nonlocal writer
        writer = threading.Thread(target=write, daemon=True)
        writer.start()
        assert completed.wait(timeout=2), "retiring exporter is still paused during callbacks"
        original_shutdown()
        if retirement_fails:
            raise RuntimeError("callback retirement failed")

    monkeypatch.setattr(first, "shutdown", shutdown)
    try:
        if retirement_fails:
            with pytest.raises(RuntimeError, match="callback retirement failed"):
                tracing._replace_exporters(provider, [replacement])
        else:
            tracing._replace_exporters(provider, [replacement])
        assert writes == [SpanExportResult.SUCCESS]
        assert [span["name"] for span in read_all_otlp_jsonl_spans(second.trace_dir)] == [
            "cross-retirement-write"
        ]
        with provider.get_tracer(__name__).start_as_current_span("after-callback"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(replacement.trace_dir)] == [
            "after-callback"
        ]
    finally:
        monkeypatch.setattr(first, "shutdown", original_shutdown)
        if writer is not None:
            writer.join(timeout=3)
        provider.shutdown()
        source.shutdown()


@pytest.mark.parametrize("remaining_ns", [1, 500_000, 999_999])
def test_positive_fractional_flush_budget_reaches_the_sdk(monkeypatch, remaining_ns):
    import nooa.tracing._dispatch_gate as gate_module

    now, calls = [0], []

    class Lock:
        def acquire(self, *, timeout):
            now[0] = 1_000_000 - remaining_ns
            return True

        def release(self):
            pass

    monkeypatch.setattr(gate_module, "monotonic_ns", lambda: now[0])
    multi = SimpleNamespace(
        on_end=lambda span: None,
        force_flush=lambda budget: calls.append(budget) or True,
        shutdown=lambda: None,
    )
    gate = DispatchGate(multi, Lock())
    assert gate.force_flush(1) is True
    assert calls == [0]  # Preserve the positive remainder as a nonblocking SDK attempt.


def test_empty_sdk_dispatcher_can_flush_with_one_millisecond(monkeypatch):
    import nooa.tracing._dispatch_gate as gate_module

    monkeypatch.setattr(gate_module, "monotonic_ns", lambda: 0)
    multi = SynchronousMultiSpanProcessor()
    DispatchGate(multi, threading.RLock())
    assert multi.force_flush(1) is True


@pytest.mark.parametrize("fresh_result", [True, False, "error"])
def test_reused_pending_flush_requires_a_fresh_ack_after_dispatch_reopens(
    monkeypatch, fresh_result
):
    import nooa.tracing._dispatch_gate as gate_module

    entered, release = threading.Event(), threading.Event()
    queue, calls = ["initial"], []
    original_pending, created = gate_module._PendingFlush, []

    class FirstWaitTimesOut:
        def __init__(self, done):
            self.done = done

        def wait(self, timeout):
            assert entered.wait(timeout=5), "worker never reached the controlled drain"
            return False

        def set(self):
            self.done.set()

    def pending_for_epoch(epoch):
        pending = original_pending(epoch)
        if not created:
            pending.done = FirstWaitTimesOut(pending.done)
        created.append(pending)
        return pending

    monkeypatch.setattr(gate_module, "_PendingFlush", pending_for_epoch)

    class Processor:
        def force_flush(self, timeout_millis):
            calls.append(list(queue))
            if len(calls) == 1:
                queue.clear()
                entered.set()
                assert release.wait(timeout=5)
                return True
            if fresh_result == "error":
                raise ValueError("fresh drain failed")
            if fresh_result:
                queue.clear()
            return fresh_result

    multi = SimpleNamespace(on_end=queue.append, force_flush=lambda ms: True, shutdown=lambda: None)
    gate = DispatchGate(multi, threading.RLock())
    processor = Processor()
    try:
        with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
            with gate.quiesce(1):
                gate.flush_before_handoff(processor, 5_000)
        assert entered.is_set()
        gate.on_end("after-refusal")
        pending = gate._pending_flushes[processor]
        done = pending.done.done

        class ReleaseWhenJoined:
            def wait(self, timeout):
                # The retry has found the outstanding worker before it can finish.
                release.set()
                return done.wait(timeout)

            def set(self):
                done.set()

        pending.done = ReleaseWhenJoined()
        with gate.quiesce(1):
            if fresh_result is True:
                gate.flush_before_handoff(processor, 2_000)
            else:
                error = ValueError if fresh_result == "error" else TimeoutError
                with pytest.raises(error, match="fresh drain failed|could not flush"):
                    gate.flush_before_handoff(processor, 2_000)
        assert calls == [["initial"], ["after-refusal"]]
        assert queue == ([] if fresh_result is True else ["after-refusal"])
        assert gate._pending_flushes == {}
    finally:
        release.set()


@pytest.mark.parametrize("scrubbed", [False, True])
@pytest.mark.parametrize("failures", [1, 2])
def test_generic_processor_cleanup_is_retried_before_its_record_is_removed(scrubbed, failures):
    class Processor(SpanProcessor):
        span_exporter = InMemorySpanExporter()
        calls = 0
        worker_stopped = False

        def shutdown(self):
            self.calls += 1
            if self.calls <= failures:
                raise RuntimeError("processor worker cleanup failed")
            self.worker_stopped = True
            self.span_exporter.shutdown()

    processor = Processor()
    wrapped = SecretScrubSpanProcessor(processor) if scrubbed else processor
    multi = SynchronousMultiSpanProcessor()
    multi.add_span_processor(wrapped)
    gate = DispatchGate(multi, threading.RLock())
    try:
        for _ in range(failures):
            with pytest.raises(RuntimeError, match="processor worker cleanup failed"):
                gate.shutdown()
            assert gate.retired == [wrapped]
            assert not processor.worker_stopped
        gate.shutdown()
        assert processor.worker_stopped
        assert processor.calls == failures + 1
        assert gate.retired == []
    finally:
        processor.calls = failures
        gate.shutdown()


@pytest.mark.parametrize("failures", [0, 1, 2])
def test_concurrent_dispatcher_shutdown_remains_parallel_and_tracks_each_failure(failures):
    entered = [threading.Event(), threading.Event()]

    class Processor(SpanProcessor):
        def __init__(self, index):
            self.index = index
            self.fail = index < failures

        def shutdown(self):
            entered[self.index].set()
            assert entered[1 - self.index].wait(timeout=2), "concurrent cleanup became serial"
            if self.fail:
                raise RuntimeError(f"processor {self.index} cleanup failed")

    processors = [Processor(0), Processor(1)]
    multi = ConcurrentMultiSpanProcessor(num_threads=2)
    for processor in processors:
        multi.add_span_processor(processor)
    gate = DispatchGate(multi, threading.RLock())
    try:
        if failures:
            with pytest.raises(RuntimeError, match="processor 0 cleanup failed"):
                gate.shutdown()
        else:
            gate.shutdown()
        assert gate.retired == processors[:failures]
        for processor in processors:
            processor.fail = False
        gate.retire([])
        assert gate.retired == []
    finally:
        for event in entered:
            event.set()
        for processor in processors:
            processor.fail = False
        gate.shutdown()
        multi._executor.shutdown()


@pytest.mark.parametrize("result", [False, True])
def test_public_flush_reports_the_provider_result(monkeypatch, result):
    calls = []
    monkeypatch.setattr(
        tracing, "_provider", SimpleNamespace(force_flush=lambda ms: calls.append(ms) or result)
    )
    assert tracing.flush_traces(17) is result
    assert calls == [17]


def test_public_flush_without_a_provider_has_no_pending_work(monkeypatch):
    monkeypatch.setattr(tracing, "_provider", None)
    assert tracing.flush_traces() is True


def test_parallel_retirement_callbacks_can_end_spans_on_the_replacement():
    multi = ConcurrentMultiSpanProcessor(num_threads=2)
    provider = TracerProvider(active_span_processor=multi, shutdown_on_exit=False)
    tracer = provider.get_tracer(__name__)
    memory = InMemorySpanExporter()
    # A real synchronous exporter ensures the existing concurrent dispatcher
    # must run span-end work while both retirement callbacks are active.
    memory.synchronous = True
    writers, failures = [], []

    class Processor(SpanProcessor):
        def __init__(self, index):
            self.index = index

        def shutdown(self):
            finished = threading.Event()

            def write():
                try:
                    with tracer.start_as_current_span(f"retirement-callback-{self.index}"):
                        pass
                except BaseException as exc:
                    failures.append(exc)
                finally:
                    finished.set()

            worker = threading.Thread(target=write, daemon=True)
            writers.append(worker)
            worker.start()
            assert finished.wait(timeout=2), "retirement exhausted the span dispatch executor"

    for index in range(2):
        multi.add_span_processor(Processor(index))
    tracing._add_exporters(provider, [])
    try:
        tracing._replace_exporters(provider, [memory])
        assert not failures
        assert {span.name for span in memory.get_finished_spans()} == {
            "retirement-callback-0",
            "retirement-callback-1",
        }
    finally:
        for writer in writers:
            writer.join(timeout=3)
        # Avoid generating more callbacks if the tested implementation failed.
        gate = multi._nooa_dispatch_gate
        gate.retired.clear()
        provider.shutdown()
        multi._executor.shutdown()
