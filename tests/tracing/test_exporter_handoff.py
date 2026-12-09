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
    tracing._add_exporters(provider, [fast, slow])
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
            with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
                tracing._replace_exporters(provider, [candidate])
            assert entered.is_set()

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
