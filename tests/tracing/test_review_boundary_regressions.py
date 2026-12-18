# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control publication, callback completion, and cleanup ownership explicitly."""

import contextvars
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from opentelemetry.sdk.trace import ConcurrentMultiSpanProcessor, SpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from otlp_test_helpers import read_all_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.runtime.hooks import get_hooks
from nooa.tracing import exporters
from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor


@pytest.mark.parametrize("retirement_fails", [False, True])
def test_commit_revokes_old_journal_admission_before_slow_retirement(tmp_path, retirement_fails):
    entered, release = threading.Event(), threading.Event()

    class SlowExporter(InMemorySpanExporter):
        synchronous = True

        def shutdown(self):
            entered.set()
            assert release.wait(timeout=5)
            if retirement_fails:
                raise RuntimeError("slow retirement failed")
            super().shutdown()

    provider = TracerProvider(shutdown_on_exit=False)
    slow = SlowExporter()
    old = exporters.journal_file(tmp_path / "old")
    tracing._add_exporters(provider, [slow, old])
    callback, captured_writer = old._callback, old._writer
    callback._send_call("session", {"call_id": "before-switch"})
    replacement = exporters.journal_file(tmp_path / "replacement")
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            changing = pool.submit(tracing._replace_exporters, provider, [replacement])
            try:
                assert entered.wait(timeout=5)
                with provider.get_tracer(__name__).start_as_current_span("after-commit"):
                    pass
                callback._send_call("session", {"call_id": "private-after-commit"})
                captured_writer.append_call("session", {"call_id": "captured-after-commit"})
                old_text = (old.trace_dir / "session.nooa.jsonl").read_text()
                new_text = (replacement.trace_dir / "session.nooa.jsonl").read_text()
                assert "before-switch" in old_text
                assert "private-after-commit" not in old_text
                assert "captured-after-commit" not in old_text
                assert "private-after-commit" in new_text
                assert old.is_shutdown
            finally:
                release.set()
            if retirement_fails:
                with pytest.raises(RuntimeError, match="slow retirement failed"):
                    changing.result(timeout=5)
            else:
                changing.result(timeout=5)
        assert [span["name"] for span in read_all_otlp_jsonl_spans(replacement.trace_dir)] == [
            "after-commit"
        ]
    finally:
        release.set()
        slow.shutdown = lambda: None
        provider.shutdown()


@pytest.mark.parametrize("refusal", ["identity", "flush"])
def test_precommit_refusal_preserves_the_old_journal_admission(tmp_path, monkeypatch, refusal):
    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.journal_file(tmp_path / "old")
    if refusal == "flush":
        batch = BatchSpanProcessor(InMemorySpanExporter(), schedule_delay_millis=60_000)
        provider.add_span_processor(batch)
        monkeypatch.setattr(batch, "force_flush", lambda timeout_millis: False)
    tracing._add_exporters(provider, [old])
    candidate = exporters.journal_file(tmp_path / "refused")
    try:
        if refusal == "identity":
            with pytest.raises(ValueError, match="fresh exporter"):
                tracing._replace_exporters(provider, [old, candidate])
        else:
            with pytest.raises(TimeoutError, match="could not flush"):
                tracing._replace_exporters(provider, [candidate])
        assert candidate.is_shutdown
        assert not old.is_shutdown
        old._callback._send_call("session", {"call_id": "after-refusal"})
        assert "after-refusal" in (old.trace_dir / "session.nooa.jsonl").read_text()
    finally:
        provider.shutdown()


@pytest.mark.parametrize("failure_phase", ["before-commit", "after-commit"])
def test_failed_enable_preserves_hooks_in_the_calling_context(tmp_path, failure_phase):
    class FailingExporter(InMemorySpanExporter):
        synchronous = True

        def shutdown(self):
            raise RuntimeError("retirement failed after commit")

    old = FailingExporter()
    tracing.enable_tracing(exporters=[old])
    provider = tracing._provider
    replacement = exporters.jsonl(tmp_path)

    def fresh():
        assert get_hooks() is None
        if failure_phase == "after-commit":
            with pytest.raises(RuntimeError, match="retirement failed after commit"):
                tracing.enable_tracing(exporters=[replacement])
            with provider.get_tracer(__name__).start_as_current_span("replacement-is-active"):
                pass
            assert [span["name"] for span in read_all_otlp_jsonl_spans(tmp_path)] == [
                "replacement-is-active"
            ]
        else:
            with pytest.raises(ValueError, match="fresh exporter"):
                tracing.enable_tracing(exporters=[old])
        assert get_hooks() is not None

    try:
        contextvars.Context().run(fresh)
    finally:
        old.shutdown = lambda: None
        replacement.shutdown()
        provider.shutdown()


@pytest.mark.parametrize("scrubbed", [False, True])
def test_concurrent_callback_failure_still_awaits_the_deferred_enqueue(tmp_path, scrubbed):
    """A controlled executor runs sibling work only when its completion is awaited."""
    failure = RuntimeError("first child failed")
    enqueued_while_active = []

    class RaisingProcessor(SpanProcessor):
        def on_end(self, span):
            raise failure

    class ObservedBatch(BatchSpanProcessor):
        def on_end(self, span):
            enqueued_while_active.append(gate._active)
            super().on_end(span)

    class DeferredFuture:
        def __init__(self, function, args, kwargs):
            self.function, self.args, self.kwargs = function, args, kwargs
            self.done = False
            self.failure = None

        def result(self):
            if not self.done:
                self.done = True
                try:
                    self.function(*self.args, **self.kwargs)
                except BaseException as exc:
                    self.failure = exc
            if self.failure is not None:
                raise self.failure

    class ControlledExecutor:
        def __init__(self):
            self.futures = []

        def submit(self, function, *args, **kwargs):
            future = DeferredFuture(function, args, kwargs)
            self.futures.append(future)
            return future

    multi = ConcurrentMultiSpanProcessor(num_threads=2)
    executor, controlled = multi._executor, ControlledExecutor()
    provider = TracerProvider(active_span_processor=multi, shutdown_on_exit=False)
    old = exporters.jsonl(tmp_path / "old")
    batch = ObservedBatch(old, schedule_delay_millis=60_000)
    multi.add_span_processor(RaisingProcessor())
    multi.add_span_processor(SecretScrubSpanProcessor(batch) if scrubbed else batch)
    tracing._add_exporters(provider, [])
    gate = multi._nooa_dispatch_gate
    span = provider.get_tracer(__name__).start_span("deferred-sibling-span")
    try:
        multi._executor = controlled
        with pytest.raises(RuntimeError) as error:
            span.end()
        assert error.value is failure
        multi._executor = executor
        tracing._replace_exporters(provider, [exporters.jsonl(tmp_path / "new")])
        # Finish any work an early exception left outstanding, just as a real
        # executor can complete a sibling after its caller has already returned.
        for future in controlled.futures:
            try:
                future.result()
            except RuntimeError as exc:
                assert exc is failure
        assert enqueued_while_active == [1]
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "deferred-sibling-span"
        ]
    finally:
        multi._executor = executor
        provider.shutdown()
        executor.shutdown()


@pytest.mark.parametrize("scrubbed", [False, True])
def test_first_observation_of_a_terminal_foreign_batch_keeps_unfinished_cleanup(scrubbed):
    entered, release = threading.Event(), threading.Event()

    class ForeignExporter(InMemorySpanExporter):
        shutdown_calls = 0

        def export(self, spans):
            entered.set()
            assert release.wait(timeout=5)
            return super().export(spans)

        def shutdown(self):
            self.shutdown_calls += 1
            if self.shutdown_calls == 1:
                raise RuntimeError("foreign shutdown failed before adoption")
            super().shutdown()

    old = ForeignExporter()
    assert not hasattr(old, "is_shutdown")
    batch = BatchSpanProcessor(old, max_export_batch_size=1, schedule_delay_millis=60_000)
    provider = TracerProvider(shutdown_on_exit=False)
    wrapped = SecretScrubSpanProcessor(batch) if scrubbed else batch
    provider.add_span_processor(wrapped)
    try:
        with provider.get_tracer(__name__).start_as_current_span("still-being-exported"):
            pass
        assert entered.wait(timeout=5)
        with pytest.raises(RuntimeError, match="foreign shutdown failed before adoption"):
            batch._batch_processor.shutdown(timeout_millis=1)
        assert batch._batch_processor._worker_thread.is_alive()
        tracing._add_exporters(provider, [])
        with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
            provider.shutdown()
        assert provider._active_span_processor._nooa_dispatch_gate.retired == [wrapped]
        assert old.shutdown_calls == 1
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        assert not batch._batch_processor._worker_thread.is_alive()
        provider.shutdown()
        assert old.shutdown_calls == 2
        assert provider._active_span_processor._nooa_dispatch_gate.retired == []
        assert [span.name for span in old.get_finished_spans()] == ["still-being-exported"]
    finally:
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        provider.shutdown()
