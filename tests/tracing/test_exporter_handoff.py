# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real exporter replacements: queued spans, rollback and candidate cleanup."""

import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from otlp_test_helpers import read_all_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor


def test_candidate_preparation_failure_keeps_the_working_destination(tmp_path, monkeypatch):
    old = exporters.jsonl(tmp_path / "old")
    candidate = exporters.jsonl(tmp_path / "candidate")
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [old])
    original = provider._active_span_processor._span_processors
    monkeypatch.setenv("OTEL_BSP_MAX_EXPORT_BATCH_SIZE", "8193")
    try:
        with pytest.raises(ValueError, match="max_export_batch_size"):
            tracing._replace_exporters(provider, [candidate, InMemorySpanExporter()])
        assert provider._active_span_processor._span_processors == original
        assert candidate.is_shutdown
        with provider.get_tracer(__name__).start_as_current_span("after-preparation-error"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "after-preparation-error"
        ]
        assert read_all_otlp_jsonl_spans(candidate.trace_dir) == []
    finally:
        provider.shutdown()


@pytest.mark.parametrize("operation", ["add", "replace"])
def test_preparation_failure_stops_staged_batch_workers(tmp_path, monkeypatch, operation):
    old = exporters.jsonl(tmp_path / "old")
    unprepared = exporters.jsonl(tmp_path / "unprepared")
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [old])
    first, failing = InMemorySpanExporter(), InMemorySpanExporter()
    started = []
    original_constructor = tracing.BatchSpanProcessor

    def construct(exporter, **kwargs):
        if exporter is failing:
            raise ValueError("synthetic second processor construction failure")
        processor = original_constructor(exporter, **kwargs)
        started.append(processor)
        return processor

    monkeypatch.setattr(tracing, "BatchSpanProcessor", construct)
    operation_fn = tracing._add_exporters if operation == "add" else tracing._replace_exporters
    try:
        with pytest.raises(ValueError, match="second processor construction"):
            operation_fn(provider, [first, failing, unprepared])
        assert len(started) == 1
        assert not started[0]._batch_processor._worker_thread.is_alive()
        assert unprepared.is_shutdown
        with provider.get_tracer(__name__).start_as_current_span("after-staging-error"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "after-staging-error"
        ]
    finally:
        provider.shutdown()


def test_concurrent_processor_registration_refuses_instead_of_losing_the_added_processor(
    tmp_path, monkeypatch
):
    old = exporters.jsonl(tmp_path / "old")
    candidate = exporters.jsonl(tmp_path / "candidate")
    foreign = InMemorySpanExporter()
    foreign_processor = SimpleSpanProcessor(foreign)
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [old])
    original_prepare = tracing._prepare_exporters

    def prepare_then_register(exporters, prepared):
        original_prepare(exporters, prepared)
        provider.add_span_processor(foreign_processor)

    monkeypatch.setattr(tracing, "_prepare_exporters", prepare_then_register)
    try:
        with pytest.raises(RuntimeError, match="Span processors changed"):
            tracing._replace_exporters(provider, [candidate])
        assert candidate.is_shutdown
        with provider.get_tracer(__name__).start_as_current_span("after-registration-race"):
            pass
        assert [span.name for span in foreign.get_finished_spans()] == ["after-registration-race"]
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "after-registration-race"
        ]
    finally:
        provider.shutdown()


@pytest.mark.parametrize("adopted", [False, True])
def test_waiting_sampled_spans_reach_the_complete_replacement(tmp_path, monkeypatch, adopted):
    old = exporters.jsonl(tmp_path / "old")
    new = [exporters.jsonl(tmp_path / f"new-{index}") for index in range(2)]
    provider = TracerProvider(shutdown_on_exit=False)
    if adopted:
        provider.add_span_processor(SimpleSpanProcessor(old))
    else:
        tracing._add_exporters(provider, [old])
    # Retain both the tracer and live spans from before replacement starts.
    tracer = provider.get_tracer(__name__)
    spans = [tracer.start_span(f"during-handoff-{index}") for index in range(12)]
    reserved, release, ending = (threading.Event() for _ in range(3))
    original_pause = old.pause

    @contextmanager
    def hold_handoff():
        with original_pause():
            reserved.set()
            assert release.wait(timeout=5)
            yield

    def end_spans():
        ending.set()
        for span in spans:
            span.end()

    monkeypatch.setattr(old, "pause", hold_handoff)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            handoff = pool.submit(tracing._replace_exporters, provider, new)
            try:
                assert reserved.wait(timeout=5)
                pending = pool.submit(end_spans)
                assert ending.wait(timeout=5)
                assert not pending.done()
            finally:
                release.set()
            handoff.result(timeout=5)
            pending.result(timeout=5)
        expected = [f"during-handoff-{index}" for index in range(12)]
        for exporter in new:
            assert [
                span["name"] for span in read_all_otlp_jsonl_spans(exporter.trace_dir)
            ] == expected
        assert read_all_otlp_jsonl_spans(old.trace_dir) == []
    finally:
        release.set()
        provider.shutdown()


def test_admitted_span_fanout_finishes_before_successful_replacement(tmp_path, monkeypatch):
    old = [exporters.jsonl(tmp_path / f"old-{index}") for index in range(2)]
    new = exporters.jsonl(tmp_path / "new")
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, old)
    tracer = provider.get_tracer(__name__)
    first = tracer.start_span("admitted-before-switch")
    entered, release, switching = (threading.Event() for _ in range(3))
    original_ensure = old[0]._ensure_file
    gate = provider._active_span_processor._nooa_dispatch_gate
    original_quiesce = gate.quiesce

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    @contextmanager
    def observe_switch(timeout_seconds):
        switching.set()
        with original_quiesce(timeout_seconds):
            yield

    monkeypatch.setattr(old[0], "_ensure_file", block)
    monkeypatch.setattr(gate, "quiesce", observe_switch)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            writing = pool.submit(first.end)
            try:
                assert entered.wait(timeout=5)
                handoff = pool.submit(tracing._replace_exporters, provider, [new])
                assert switching.wait(timeout=5)
                assert not handoff.done()
            finally:
                release.set()
            writing.result(timeout=5)
            handoff.result(timeout=5)
        with tracer.start_as_current_span("after-switch"):
            pass
        for exporter in old:
            assert [span["name"] for span in read_all_otlp_jsonl_spans(exporter.trace_dir)] == [
                "admitted-before-switch"
            ]
        assert [span["name"] for span in read_all_otlp_jsonl_spans(new.trace_dir)] == [
            "after-switch"
        ]
    finally:
        release.set()
        provider.shutdown()


def test_admitted_dispatch_timeout_refuses_without_closing_old_processors(tmp_path, monkeypatch):
    old = exporters.jsonl(tmp_path / "old")
    candidate = exporters.jsonl(tmp_path / "candidate")
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [old])
    tracer = provider.get_tracer(__name__)
    span = tracer.start_span("blocked-before-refusal")
    entered, release = threading.Event(), threading.Event()
    original_ensure = old._ensure_file

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    monkeypatch.setattr(old, "_ensure_file", block)
    monkeypatch.setattr(tracing, "_RECONFIGURE_TIMEOUT_MILLIS", 25)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            writing = pool.submit(span.end)
            try:
                assert entered.wait(timeout=5)
                with pytest.raises(TimeoutError, match="span dispatch"):
                    tracing._replace_exporters(provider, [candidate])
                assert not old.is_shutdown
                assert candidate.is_shutdown
            finally:
                release.set()
            writing.result(timeout=5)
        with tracer.start_as_current_span("after-refusal"):
            pass
        assert {span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)} == {
            "blocked-before-refusal",
            "after-refusal",
        }
    finally:
        release.set()
        provider.shutdown()


def test_batch_retirement_error_keeps_new_exporter_active_and_allows_retry(tmp_path, monkeypatch):
    from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter

    class FailOnceExporter(OtlpJsonFileExporter):
        shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1
            if self.shutdown_calls == 1:
                raise TimeoutError("synthetic batch retirement timeout")
            super().shutdown()

    old = FailOnceExporter(tmp_path / "old")
    fast = exporters.jsonl(tmp_path / "fast")
    new = exporters.jsonl(tmp_path / "new")
    retry = exporters.jsonl(tmp_path / "retry")
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(fast))
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    provider.add_span_processor(batch)
    tracer = provider.get_tracer(__name__)
    source = TracerProvider(shutdown_on_exit=False)
    memory = InMemorySpanExporter()
    source.add_span_processor(SimpleSpanProcessor(memory))
    with source.get_tracer(__name__).start_as_current_span("late-queued"):
        pass
    original_pause = fast.pause

    @contextmanager
    def queue_after_preflight():
        with original_pause():
            # Even work assigned directly to an adopted processor after the
            # preflight flush must get its final SDK shutdown drain.
            batch.on_end(memory.get_finished_spans()[0])
            yield

    monkeypatch.setattr(fast, "pause", queue_after_preflight)
    try:
        with pytest.raises(TimeoutError, match="synthetic batch retirement timeout") as error:
            tracing._replace_exporters(provider, [new])
        assert "replacement exporters are active" in error.value.__notes__[0]
        with pytest.raises(ValueError, match="fresh exporter instance"):
            tracing._replace_exporters(provider, [old])
        with tracer.start_as_current_span("after-retirement-error"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "late-queued"
        ]
        assert [span["name"] for span in read_all_otlp_jsonl_spans(new.trace_dir)] == [
            "after-retirement-error"
        ]
        tracing._replace_exporters(provider, [retry])
        assert old.shutdown_calls == 2
        with tracer.start_as_current_span("after-retry"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(retry.trace_dir)] == [
            "after-retry"
        ]
    finally:
        provider.shutdown()
        source.shutdown()


def test_actual_batch_shutdown_timeout_remains_writable_and_retryable(tmp_path, monkeypatch):
    import nooa.tracing._otlp_file_exporter as file_module

    fast = exporters.jsonl(tmp_path / "fast")
    old = exporters.jsonl(tmp_path / "old")
    new = exporters.jsonl(tmp_path / "new")
    retry = exporters.jsonl(tmp_path / "retry")
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(fast))
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000, max_export_batch_size=1)
    provider.add_span_processor(batch)
    tracer = provider.get_tracer(__name__)
    source = TracerProvider(shutdown_on_exit=False)
    memory = InMemorySpanExporter()
    source.add_span_processor(SimpleSpanProcessor(memory))
    with source.get_tracer(__name__).start_as_current_span("late-blocked-batch"):
        pass
    entered, release = threading.Event(), threading.Event()
    original_ensure, original_pause = old._ensure_file, fast.pause
    original_batch_shutdown = batch._batch_processor.shutdown

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    @contextmanager
    def start_late_write_after_preflight():
        with original_pause():
            batch.on_end(memory.get_finished_spans()[0])
            assert entered.wait(timeout=5)
            yield

    monkeypatch.setattr(old, "_ensure_file", block)
    monkeypatch.setattr(fast, "pause", start_late_write_after_preflight)
    monkeypatch.setattr(file_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.025)
    monkeypatch.setattr(
        batch._batch_processor, "shutdown", lambda: original_batch_shutdown(timeout_millis=25)
    )
    try:
        with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
            tracing._replace_exporters(provider, [new])
        # The old SDK batch processor is terminal, but span dispatch uses the
        # committed replacement even while the retired append is still stuck.
        assert batch.force_flush() is False
        with tracer.start_as_current_span("while-retired-writer-blocked"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(new.trace_dir)] == [
            "while-retired-writer-blocked"
        ]
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        assert not batch._batch_processor._worker_thread.is_alive()
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "late-blocked-batch"
        ]
        # Cleanup retries the exporter, not the dead processor's force_flush.
        tracing._replace_exporters(provider, [retry])
        with tracer.start_as_current_span("after-actual-timeout-retry"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(retry.trace_dir)] == [
            "after-actual-timeout-retry"
        ]
    finally:
        release.set()
        provider.shutdown()
        source.shutdown()


@pytest.mark.parametrize("scrubbed", [False, True])
def test_adopted_batch_processor_flushes_queued_spans_before_file_shutdown(tmp_path, scrubbed):
    old = exporters.jsonl(tmp_path / "old")
    new = exporters.jsonl(tmp_path / "new")
    provider = TracerProvider(shutdown_on_exit=False)
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    provider.add_span_processor(SecretScrubSpanProcessor(batch) if scrubbed else batch)
    tracer = provider.get_tracer(__name__)
    try:
        for index in range(3):
            with tracer.start_as_current_span(f"queued-{index}"):
                pass
        assert not list((tmp_path / "old").glob("*.jsonl"))

        tracing._replace_exporters(provider, [new])
        with tracer.start_as_current_span("replacement"):
            pass

        assert {span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)} == {
            "queued-0",
            "queued-1",
            "queued-2",
        }
        assert [span["name"] for span in read_all_otlp_jsonl_spans(new.trace_dir)] == [
            "replacement"
        ]
    finally:
        provider.shutdown()


def test_batch_spans_queued_between_preflight_and_retirement_are_also_flushed(
    tmp_path, monkeypatch
):
    fast = exporters.jsonl(tmp_path / "fast")
    batched = exporters.jsonl(tmp_path / "batched")
    new = exporters.jsonl(tmp_path / "new")
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(SimpleSpanProcessor(fast))
    provider.add_span_processor(BatchSpanProcessor(batched, schedule_delay_millis=60_000))
    source = TracerProvider(shutdown_on_exit=False)
    memory = InMemorySpanExporter()
    source.add_span_processor(SimpleSpanProcessor(memory))
    tracer = provider.get_tracer(__name__)
    original_pause = fast.pause
    reserved, release = threading.Event(), threading.Event()

    @contextmanager
    def hold_handoff():
        with original_pause():
            reserved.set()
            assert release.wait(timeout=5)
            yield

    monkeypatch.setattr(fast, "pause", hold_handoff)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            handoff = pool.submit(tracing._replace_exporters, provider, [new])
            try:
                assert reserved.wait(timeout=5)
                # Exercise the adopted processor directly: it can still own
                # queued work after the initial preflight flush has returned.
                with source.get_tracer("source").start_as_current_span("late-queued"):
                    pass
                provider._active_span_processor._span_processors[1].on_end(
                    memory.get_finished_spans()[0]
                )
            finally:
                release.set()
            handoff.result(timeout=5)
        assert [span["name"] for span in read_all_otlp_jsonl_spans(batched.trace_dir)] == [
            "late-queued"
        ]
        with tracer.start_as_current_span("after-handoff"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(new.trace_dir)] == [
            "after-handoff"
        ]
    finally:
        release.set()
        provider.shutdown()
        source.shutdown()


def test_failed_multi_exporter_handoff_resumes_all_old_destinations(tmp_path, monkeypatch):
    import nooa.tracing._otlp_file_exporter as file_module

    fast = exporters.jsonl(tmp_path / "fast")
    slow = exporters.jsonl(tmp_path / "slow")
    new = exporters.jsonl(tmp_path / "new")
    provider = TracerProvider(shutdown_on_exit=False)
    # Begin an in-flight write before NOOA adopts the dispatcher, exercising
    # the exporter reservation as well as dispatch gating after adoption.
    provider.add_span_processor(SimpleSpanProcessor(fast))
    provider.add_span_processor(SimpleSpanProcessor(slow))
    tracer = provider.get_tracer(__name__)
    old_processors = provider._active_span_processor._span_processors
    entered, release, reserved = (threading.Event() for _ in range(3))
    original_ensure = slow._ensure_file
    original_pause = fast.pause

    def block(path):
        if threading.current_thread().name.startswith("writer"):
            entered.set()
            assert release.wait(timeout=5)
        original_ensure(path)

    @contextmanager
    def pause_fast():
        with original_pause():
            reserved.set()
            yield

    def write(name):
        with tracer.start_as_current_span(name):
            pass

    monkeypatch.setattr(slow, "_ensure_file", block)
    monkeypatch.setattr(fast, "pause", pause_fast)
    monkeypatch.setattr(file_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.2)
    try:
        with ThreadPoolExecutor(max_workers=1, thread_name_prefix="writer") as writers:
            with ThreadPoolExecutor(max_workers=2) as workers:
                blocked = writers.submit(write, "before-failed-switch")
                try:
                    assert entered.wait(timeout=5)
                    handoff = workers.submit(tracing._replace_exporters, provider, [new])
                    assert reserved.wait(timeout=5)
                    pending = workers.submit(write, "during-failed-switch")
                    with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
                        handoff.result(timeout=5)
                    assert provider._active_span_processor._span_processors == old_processors
                finally:
                    release.set()
                blocked.result(timeout=5)
                pending.result(timeout=5)
        write("after-failed-switch")
        for exporter in (fast, slow):
            assert {span["name"] for span in read_all_otlp_jsonl_spans(exporter.trace_dir)} == {
                "before-failed-switch",
                "during-failed-switch",
                "after-failed-switch",
            }
        assert read_all_otlp_jsonl_spans(new.trace_dir) == []
    finally:
        release.set()
        provider.shutdown()


@pytest.mark.parametrize("failure", ["reuse", "batch-timeout"])
def test_refused_replacement_unregisters_only_the_new_journal_writer(
    tmp_path, monkeypatch, failure
):
    old = exporters.jsonl(tmp_path / "old")
    # Keep a separate installed writer on the same callback. Refusal must not
    # unregister another destination or leave the rejected destination active.
    installed = exporters.journal_file(tmp_path / "installed-journal")
    candidate = exporters.journal_file(tmp_path / "candidate")
    callback = candidate._callback
    provider = TracerProvider(shutdown_on_exit=False)
    entered, release = threading.Event(), threading.Event()
    original_ensure = old._ensure_file
    if failure == "batch-timeout":
        processor = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    else:
        processor = SimpleSpanProcessor(old)
    provider.add_span_processor(processor)
    tracer = provider.get_tracer(__name__)
    original_processors = provider._active_span_processor._span_processors

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    try:
        if failure == "reuse":
            with pytest.raises(ValueError, match="fresh exporter instance"):
                tracing._replace_exporters(provider, [old, candidate])
        else:
            monkeypatch.setattr(old, "_ensure_file", block)
            monkeypatch.setattr(tracing, "_RECONFIGURE_TIMEOUT_MILLIS", 25)
            with tracer.start_as_current_span("queued-before-timeout"):
                pass
            # Start and observe the blocked export before starting the short
            # handoff deadline; worker startup has its own generous deadline.
            with ThreadPoolExecutor(max_workers=1) as pool:
                flushing = pool.submit(processor.force_flush)
                try:
                    assert entered.wait(timeout=5)
                    with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
                        tracing._replace_exporters(provider, [candidate])
                finally:
                    release.set()
                assert flushing.result(timeout=5)

        assert provider._active_span_processor._span_processors == original_processors
        callback._send_new_blocks("refused", {"hash": "model-message-body"})
        callback._send_call("refused", {"call_id": "after-refusal"})
        assert not list(candidate.trace_dir.glob("*.jsonl"))
        assert list(installed.trace_dir.glob("*.jsonl"))
        release.set()
        with tracer.start_as_current_span("after-refusal"):
            pass
        assert provider.force_flush()
        names = {span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)}
        assert "after-refusal" in names
        if failure == "batch-timeout":
            assert "queued-before-timeout" in names
    finally:
        release.set()
        provider.shutdown()
        installed.shutdown()
        candidate.shutdown()


def test_refusal_revokes_a_journal_writer_already_selected_by_a_callback(tmp_path, monkeypatch):
    old = exporters.jsonl(tmp_path / "old")
    installed = exporters.journal_file(tmp_path / "installed")
    candidate = exporters.journal_file(tmp_path / "candidate")
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [old, installed])
    selected, release = threading.Event(), threading.Event()
    original_append = candidate._writer.append_call

    def selected_before_refusal(session_id, record):
        selected.set()
        assert release.wait(timeout=5)
        original_append(session_id, record)

    monkeypatch.setattr(candidate._writer, "append_call", selected_before_refusal)
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            callback = pool.submit(
                candidate._callback._send_call, "refused", {"call_id": "stale-selection"}
            )
            try:
                assert selected.wait(timeout=5)
                with pytest.raises(ValueError, match="fresh exporter instance"):
                    tracing._replace_exporters(provider, [old, candidate])
                assert candidate.is_shutdown
            finally:
                release.set()
            callback.result(timeout=5)
        assert not list(candidate.trace_dir.glob("*.jsonl"))
        assert list(installed.trace_dir.glob("*.jsonl"))
    finally:
        release.set()
        provider.shutdown()
        candidate.shutdown()


def test_journal_shutdown_waits_for_admitted_append_and_revokes_later_work(tmp_path, monkeypatch):
    candidate = exporters.journal_file(tmp_path / "candidate")
    entered, release = threading.Event(), threading.Event()
    original_append = candidate._writer._append

    def admitted_append(session_id, record):
        entered.set()
        assert release.wait(timeout=5)
        original_append(session_id, record)

    monkeypatch.setattr(candidate._writer, "_append", admitted_append)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            writing = pool.submit(candidate._writer.append_call, "session", {"call_id": "admitted"})
            try:
                assert entered.wait(timeout=5)
                closing = pool.submit(candidate.shutdown)
                assert not closing.done()
            finally:
                release.set()
            writing.result(timeout=5)
            closing.result(timeout=5)
        path = next(candidate.trace_dir.glob("*.jsonl"))
        previous = path.read_text()
        candidate._writer.append_call("session", {"call_id": "revoked"})
        assert path.read_text() == previous
        assert '"admitted"' in previous
        assert candidate.is_shutdown
    finally:
        release.set()
        candidate.shutdown()


def test_blocked_journal_callback_cannot_prevent_timeout_cleanup(tmp_path, monkeypatch):
    import nooa.tracing._journal_file_exporter as journal_module

    candidate = exporters.journal_file(tmp_path / "candidate")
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
            sending = pool.submit(candidate._callback._send_new_blocks, "session", {"hash": "body"})
            try:
                assert entered.wait(timeout=5)
                with pytest.raises(TimeoutError, match="retired journal writes"):
                    candidate.shutdown()
                assert candidate.is_shutdown
                assert candidate._writer not in candidate._callback._writers
                assert not candidate._writer.append("session", {"rejected": True})
            finally:
                release.set()
            sending.result(timeout=5)
        candidate.shutdown()
        assert candidate.is_shutdown
    finally:
        release.set()
        candidate.shutdown()
