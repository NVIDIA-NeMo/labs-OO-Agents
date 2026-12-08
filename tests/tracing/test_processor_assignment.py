# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for span processor assignment in _add_exporters().

Every exporter is wrapped in a ``SecretScrubSpanProcessor`` (to redact secrets
before export); ``_processors`` unwraps it to assert the underlying contract:
  - OtlpJsonHttpExporter  -> BatchSpanProcessor  (non-blocking, batched)
  - OtlpJsonFileExporter  -> SimpleSpanProcessor (in-process I/O, synchronous)
  - ConsoleSpanExporter   -> SimpleSpanProcessor (in-process I/O, synchronous)
"""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)

from nooa.tracing import _add_exporters, _replace_exporters
from nooa.tracing._exporter_processor import ExporterSpanProcessor
from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter
from nooa.tracing._otlp_http_exporter import OtlpJsonHttpExporter
from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor


def _processors(provider: TracerProvider):
    """Return the inner span processors, unwrapping the secret scrubber.

    Every attached processor must be a ``SecretScrubSpanProcessor``; this
    asserts that invariant and returns the wrapped (inner) processors so the
    exporter -> processor-type contract can be checked.
    """
    attached = list(provider._active_span_processor._span_processors)
    inner = []
    for p in attached:
        assert isinstance(p, ExporterSpanProcessor)
        for child in p._span_processors:
            assert isinstance(child, SecretScrubSpanProcessor), (
                f"every exporter must be wrapped in SecretScrubSpanProcessor, got {type(child).__name__}"
            )
            inner.append(child.inner)
    return inner


class TestProcessorAssignment:
    def test_http_exporter_gets_batch_processor(self):
        """OtlpJsonHttpExporter must use BatchSpanProcessor (non-blocking)."""
        provider = TracerProvider()
        exp = OtlpJsonHttpExporter()
        _add_exporters(provider, [exp])

        procs = _processors(provider)
        assert len(procs) == 1
        assert isinstance(procs[0], BatchSpanProcessor), (
            f"OtlpJsonHttpExporter must be wrapped in BatchSpanProcessor, got {type(procs[0]).__name__}"
        )

    def test_file_exporter_gets_simple_processor(self, tmp_path):
        """OtlpJsonFileExporter must use SimpleSpanProcessor (in-process I/O)."""
        provider = TracerProvider()
        exp = OtlpJsonFileExporter(tmp_path)
        _add_exporters(provider, [exp])

        procs = _processors(provider)
        assert len(procs) == 1
        assert isinstance(procs[0], SimpleSpanProcessor)
        assert procs[0].span_exporter.exporter is exp

    def test_console_exporter_gets_simple_processor(self):
        """ConsoleSpanExporter must use SimpleSpanProcessor."""
        provider = TracerProvider()
        exp = ConsoleSpanExporter()
        _add_exporters(provider, [exp])

        procs = _processors(provider)
        assert len(procs) == 1
        assert isinstance(procs[0], SimpleSpanProcessor)
        assert procs[0].span_exporter.exporter is exp

    def test_mixed_exporters_get_correct_processors(self, tmp_path):
        """A mix of exporter types each gets its appropriate processor."""
        provider = TracerProvider()
        http_exp = OtlpJsonHttpExporter()
        file_exp = OtlpJsonFileExporter(tmp_path)
        _add_exporters(provider, [http_exp, file_exp])

        procs = _processors(provider)
        assert len(procs) == 2

        batch_procs = [p for p in procs if isinstance(p, BatchSpanProcessor)]
        simple_procs = [p for p in procs if isinstance(p, SimpleSpanProcessor)]
        assert len(batch_procs) == 1
        assert len(simple_procs) == 1
        assert simple_procs[0].span_exporter.exporter is file_exp


def test_reconfiguration_keeps_a_stable_owner_and_existing_sdk_processors(tmp_path):
    """Old tracers and independently installed processors survive NOOA cutovers."""
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    provider = TracerProvider(shutdown_on_exit=False)
    foreign = InMemorySpanExporter()
    provider.add_span_processor(SimpleSpanProcessor(foreign))
    tracer = provider.get_tracer("preexisting-tracer")
    first = OtlpJsonFileExporter(tmp_path / "first")
    second = OtlpJsonFileExporter(tmp_path / "second")
    try:
        _add_exporters(provider, [first])
        before = provider._active_span_processor._span_processors
        with tracer.start_as_current_span("before"):
            pass
        _replace_exporters(provider, [second])
        assert provider._active_span_processor._span_processors == before
        with tracer.start_as_current_span("after"):
            pass
        assert [span.name for span in foreign.get_finished_spans()] == ["before", "after"]
        assert first._shutdown and not second._shutdown
    finally:
        provider.shutdown()


def test_explicit_initialization_can_reuse_a_shut_down_sdk_provider(tmp_path):
    """A new NOOA initialization must not reopen an old shutdown snapshot."""
    provider = TracerProvider(shutdown_on_exit=False)
    first = OtlpJsonFileExporter(tmp_path / "first")
    second = OtlpJsonFileExporter(tmp_path / "second")
    _add_exporters(provider, [first])
    [old_owner] = provider._active_span_processor._span_processors
    provider.shutdown()
    try:
        _add_exporters(provider, [second])
        [new_owner] = provider._active_span_processor._span_processors
        assert new_owner is not old_owner
        old_owner.shutdown()
        with provider.get_tracer("reinitialized").start_as_current_span("new"):
            pass
        assert not second._shutdown
    finally:
        provider.shutdown()
