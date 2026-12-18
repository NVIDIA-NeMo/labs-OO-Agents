# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reconfigure after SDK shutdown without accepting undrained terminal batches."""

import os
import subprocess
import sys
import textwrap
import threading

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from otlp_test_helpers import read_all_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor


class MemoryExporter(InMemorySpanExporter):
    synchronous = True


def test_public_reconfiguration_with_a_previously_stopped_global_batch(tmp_path):
    """An inherited, closed SDK processor cannot poison later public setup calls."""
    script = textwrap.dedent(
        """
        import sys
        from pathlib import Path
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
        from nooa.tracing import enable_tracing, exporters, flush_traces

        provider = TracerProvider(shutdown_on_exit=False)
        batch = BatchSpanProcessor(InMemorySpanExporter())
        provider.add_span_processor(batch)
        trace.set_tracer_provider(provider)
        provider.shutdown()
        assert batch.force_flush() is False
        try:
            for index in range(3):
                enable_tracing(exporters=[exporters.jsonl(Path(sys.argv[1]) / str(index))])
                with trace.get_tracer('stopped-global-batch').start_as_current_span(f'new-{index}'):
                    pass
                flush_traces()
        finally:
            provider.shutdown()
        """
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        capture_output=True,
        text=True,
        timeout=20,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
    )
    assert result.returncode == 0, result.stdout + result.stderr
    for index in range(3):
        assert [span["name"] for span in read_all_otlp_jsonl_spans(tmp_path / str(index))] == [
            f"new-{index}"
        ]


@pytest.mark.parametrize("scrubbed", [False, True])
@pytest.mark.parametrize("kind", ["jsonl", "memory"])
def test_stopped_and_drained_batch_can_be_replaced(tmp_path, scrubbed, kind):
    """Both file and foreign exporters can retire after their batch worker stopped."""
    old = exporters.jsonl(tmp_path / "old") if kind == "jsonl" else MemoryExporter()
    provider = TracerProvider(shutdown_on_exit=False)
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    provider.add_span_processor(SecretScrubSpanProcessor(batch) if scrubbed else batch)
    tracing._add_exporters(provider, [])
    tracer = provider.get_tracer(__name__)
    replacement = MemoryExporter()
    try:
        with tracer.start_as_current_span("before-stop"):
            pass
        batch.shutdown()
        assert not batch._batch_processor._worker_thread.is_alive()
        assert not batch._batch_processor._queue
        assert batch.force_flush() is False
        tracing._replace_exporters(provider, [replacement])
        with tracer.start_as_current_span("after-replacement"):
            pass
        assert [span.name for span in replacement.get_finished_spans()] == ["after-replacement"]
        if kind == "jsonl":
            assert old.is_shutdown
            assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
                "before-stop"
            ]
    finally:
        provider.shutdown()


@pytest.mark.parametrize("scrubbed", [False, True])
def test_terminal_batch_with_an_inflight_file_write_is_refused_until_it_finishes(
    tmp_path, monkeypatch, scrubbed
):
    """The SDK's terminal flag is insufficient while an admitted write still owns data."""
    import nooa.tracing._otlp_file_exporter as file_module

    old = exporters.jsonl(tmp_path / "old")
    provider = TracerProvider(shutdown_on_exit=False)
    batch = BatchSpanProcessor(old, max_export_batch_size=1, schedule_delay_millis=60_000)
    provider.add_span_processor(SecretScrubSpanProcessor(batch) if scrubbed else batch)
    tracing._add_exporters(provider, [])
    entered, release = threading.Event(), threading.Event()
    original_ensure = old._ensure_file

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    monkeypatch.setattr(old, "_ensure_file", block)
    monkeypatch.setattr(file_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.025)
    candidate = exporters.jsonl(tmp_path / "refused")
    original_processors = provider._active_span_processor._span_processors
    try:
        with provider.get_tracer(__name__).start_as_current_span("admitted-before-stop"):
            pass
        assert entered.wait(timeout=5)
        with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
            batch._batch_processor.shutdown(timeout_millis=25)
        assert batch._batch_processor._shutdown
        assert batch._batch_processor._worker_thread.is_alive()
        with pytest.raises(TimeoutError, match="could not flush"):
            tracing._replace_exporters(provider, [candidate])
        assert candidate.is_shutdown
        assert provider._active_span_processor._span_processors is original_processors
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        assert not batch._batch_processor._worker_thread.is_alive()
        replacement = MemoryExporter()
        tracing._replace_exporters(provider, [replacement])
        assert old.is_shutdown
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "admitted-before-stop"
        ]
        with provider.get_tracer(__name__).start_as_current_span("after-safe-retry"):
            pass
        assert [span.name for span in replacement.get_finished_spans()] == ["after-safe-retry"]
    finally:
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        provider.shutdown()


@pytest.mark.parametrize("scrubbed", [False, True])
def test_a_stopped_worker_with_queued_spans_does_not_allow_commit(tmp_path, scrubbed):
    """A terminal batch must not silently discard an outstanding queue."""
    provider = TracerProvider(shutdown_on_exit=False)
    batch = BatchSpanProcessor(MemoryExporter(), schedule_delay_millis=60_000)
    provider.add_span_processor(SecretScrubSpanProcessor(batch) if scrubbed else batch)
    tracing._add_exporters(provider, [])
    batch.shutdown()
    assert not batch._batch_processor._worker_thread.is_alive()
    pending = object()
    batch._batch_processor._queue.append(pending)
    original_processors = provider._active_span_processor._span_processors
    candidate = exporters.jsonl(tmp_path / "refused")
    try:
        with pytest.raises(TimeoutError, match="could not flush"):
            tracing._replace_exporters(provider, [candidate])
        assert candidate.is_shutdown
        assert provider._active_span_processor._span_processors is original_processors
        assert list(batch._batch_processor._queue) == [pending]
    finally:
        batch._batch_processor._queue.clear()
        provider.shutdown()


@pytest.mark.parametrize("failures", [1, 2])
def test_adopted_terminal_foreign_batch_retries_its_failed_exporter_cleanup(failures):
    """SDK shutdown's no-op cannot hide failed cleanup in an adopted foreign exporter."""

    class ForeignExporter(MemoryExporter):
        shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1
            if self.shutdown_calls <= failures:
                raise TimeoutError("foreign exporter cleanup failed")
            super().shutdown()

    old = ForeignExporter()
    assert not hasattr(old, "is_shutdown")
    batch = BatchSpanProcessor(old, schedule_delay_millis=60_000)
    with pytest.raises(TimeoutError, match="foreign exporter cleanup failed"):
        batch.shutdown()
    assert batch.force_flush() is False
    provider = TracerProvider(shutdown_on_exit=False)
    provider.add_span_processor(batch)
    tracing._add_exporters(provider, [])
    replacement = MemoryExporter()
    try:
        if failures == 2:
            with pytest.raises(TimeoutError, match="foreign exporter cleanup failed"):
                tracing._replace_exporters(provider, [replacement])
            assert provider._active_span_processor._nooa_dispatch_gate.retired == [batch]
        else:
            tracing._replace_exporters(provider, [replacement])
        assert old.shutdown_calls == 2
        with provider.get_tracer(__name__).start_as_current_span("committed-replacement"):
            pass
        assert [span.name for span in replacement.get_finished_spans()] == ["committed-replacement"]
        if failures == 2:
            tracing._replace_exporters(provider, [MemoryExporter()])
        assert old.shutdown_calls == failures + 1
        assert old.export([]) is SpanExportResult.FAILURE
        assert provider._active_span_processor._nooa_dispatch_gate.retired == []
    finally:
        provider.shutdown()


@pytest.mark.parametrize("scrubbed", [False, True])
def test_shutdown_tracks_an_adopted_terminal_batch_while_its_file_write_is_active(
    tmp_path, monkeypatch, scrubbed
):
    """An SDK shutdown no-op cannot hide a still-active file exporter during adoption."""
    import nooa.tracing._otlp_file_exporter as file_module

    old = exporters.jsonl(tmp_path / "old")
    provider = TracerProvider(shutdown_on_exit=False)
    batch = BatchSpanProcessor(old, max_export_batch_size=1, schedule_delay_millis=60_000)
    provider.add_span_processor(SecretScrubSpanProcessor(batch) if scrubbed else batch)
    entered, release = threading.Event(), threading.Event()
    original_ensure = old._ensure_file

    def block(path):
        entered.set()
        assert release.wait(timeout=5)
        original_ensure(path)

    monkeypatch.setattr(old, "_ensure_file", block)
    monkeypatch.setattr(file_module, "_SHUTDOWN_TIMEOUT_SECONDS", 0.025)
    try:
        with provider.get_tracer(__name__).start_as_current_span("write-before-adoption"):
            pass
        assert entered.wait(timeout=5)
        with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
            batch._batch_processor.shutdown(timeout_millis=25)
        tracing._add_exporters(provider, [])
        assert batch._batch_processor._worker_thread.is_alive()
        with pytest.raises(TimeoutError, match="reconfiguration was not completed"):
            provider.shutdown()
        assert provider._active_span_processor._nooa_dispatch_gate.retired
        assert not old.is_shutdown
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        assert not batch._batch_processor._worker_thread.is_alive()
        provider.shutdown()
        assert old.is_shutdown
        assert provider._active_span_processor._nooa_dispatch_gate.retired == []
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "write-before-adoption"
        ]
    finally:
        release.set()
        batch._batch_processor._worker_thread.join(timeout=5)
        provider.shutdown()
