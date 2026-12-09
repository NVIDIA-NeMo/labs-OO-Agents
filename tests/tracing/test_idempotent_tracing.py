# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for enable_tracing() idempotency.

Verifies that enable_tracing() is idempotent — multiple calls are no-ops
and don't accumulate span processors.
"""

import tempfile
from pathlib import Path

import pytest
from otlp_test_helpers import read_all_otlp_jsonl_spans as read_otlp_jsonl_spans_from_dir
from otlp_test_helpers import read_otlp_jsonl_spans


class TestEnableTracingIdempotency:
    """Tests for enable_tracing() idempotency behaviour."""

    def test_no_arg_calls_are_noop_after_first(self):
        """No-arg enable_tracing() is a no-op once tracing is enabled."""
        import nooa.tracing as module
        from nooa.tracing import enable_tracing, exporters

        with tempfile.TemporaryDirectory() as tmpdir:
            enable_tracing(exporters=[exporters.jsonl(tmpdir)])
            assert module._enabled is True

            provider_after_first = module._provider

            # No-arg call — should be ignored
            enable_tracing()

            assert module._provider is provider_after_first

    def test_explicit_exporters_replace_after_enabled(self):
        """Calling with explicit exporters after enabled replaces the old ones."""
        from nooa.tracing import enable_tracing, exporters

        with (
            tempfile.TemporaryDirectory() as dir1,
            tempfile.TemporaryDirectory() as dir2,
        ):
            enable_tracing(exporters=[exporters.jsonl(dir1)])

            # Second call with explicit exporters — should REPLACE, not add
            enable_tracing(exporters=[exporters.jsonl(dir2)])

            # Emit a span — it should appear ONLY in dir2
            from opentelemetry import trace as otel_trace

            tracer = otel_trace.get_tracer("test")
            with tracer.start_as_current_span("replace_test_span"):
                pass

            from nooa.tracing import flush_traces

            flush_traces()

            spans1 = read_otlp_jsonl_spans_from_dir(dir1)
            spans2 = read_otlp_jsonl_spans_from_dir(dir2)

            assert not any(s["name"] == "replace_test_span" for s in spans1), (
                f"Span should NOT be in first (replaced) exporter dir. Files: {list(Path(dir1).iterdir())}"
            )
            assert any(s["name"] == "replace_test_span" for s in spans2), (
                f"Span not found in second (replacement) exporter dir. Files: {list(Path(dir2).iterdir())}"
            )

    def test_reconfiguration_rejects_reusing_active_exporter(self):
        """Reject exporter reuse before shutting down the working destination."""
        from opentelemetry import trace

        import nooa.tracing as module
        from nooa.tracing import enable_tracing, exporters, flush_traces

        with tempfile.TemporaryDirectory() as directory:
            active = exporters.jsonl(directory)
            enable_tracing(exporters=[active])
            processors = module._provider._active_span_processor._span_processors

            with pytest.raises(ValueError, match="fresh exporter instance"):
                enable_tracing(exporters=[active])

            assert module._provider._active_span_processor._span_processors == processors
            with trace.get_tracer("active-exporter-reuse").start_as_current_span(
                "old-exporter-remains-active"
            ):
                pass
            flush_traces()
            spans = read_otlp_jsonl_spans_from_dir(directory)
            assert any(span["name"] == "old-exporter-remains-active" for span in spans)

    def test_reconfiguration_surfaces_exporter_drain_failure(self, tmp_path):
        """A retirement error keeps the committed replacement writable."""
        from opentelemetry.sdk.trace import TracerProvider

        import nooa.tracing as module
        from nooa.tracing import exporters
        from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter

        class FailOnceExporter(OtlpJsonFileExporter):
            def __init__(self, path):
                super().__init__(path)
                self.shutdown_calls = 0

            def shutdown(self):
                self.shutdown_calls += 1
                if self.shutdown_calls == 1:
                    raise TimeoutError("synthetic drain timeout")
                super().shutdown()

        provider = TracerProvider(shutdown_on_exit=False)
        old = FailOnceExporter(tmp_path / "old")
        replacement = exporters.jsonl(tmp_path / "new")
        module._add_exporters(provider, [old])
        original_processors = provider._active_span_processor._span_processors

        with pytest.raises(TimeoutError, match="synthetic drain timeout"):
            module._replace_exporters(provider, [replacement])

        assert provider._active_span_processor._span_processors != original_processors
        with provider.get_tracer(__name__).start_as_current_span("after-retirement-error"):
            pass
        assert [span["name"] for span in read_otlp_jsonl_spans_from_dir(tmp_path / "new")] == [
            "after-retirement-error"
        ]
        replacement = exporters.jsonl(tmp_path / "retry")
        module._replace_exporters(provider, [replacement])
        assert old.shutdown_calls == 2
        assert len(provider._active_span_processor._span_processors) == 1
        provider.shutdown()

    def test_span_written_once_per_span(self):
        """Each span should be written exactly once with isolated TracerProvider."""
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import SimpleSpanProcessor

        from nooa.tracing._otlp_file_exporter import OtlpJsonFileExporter
        from nooa.tracing._session import set_session
        from nooa.tracing._session_processor import SessionSpanProcessor

        with tempfile.TemporaryDirectory() as tmpdir:
            exporter = OtlpJsonFileExporter(tmpdir)
            tracer_provider = TracerProvider()
            tracer_provider.add_span_processor(SessionSpanProcessor())
            tracer_provider.add_span_processor(SimpleSpanProcessor(exporter))

            set_session("test-session")

            tracer = tracer_provider.get_tracer(__name__)
            with tracer.start_as_current_span("test_idempotent_span") as span:
                span.set_attribute("test.attribute", "test_value")

            tracer_provider.force_flush()

            trace_files = list(Path(tmpdir).glob("*.jsonl"))
            assert len(trace_files) >= 1

            session_file = Path(tmpdir) / "test-session.jsonl"
            assert session_file.exists()

            spans = read_otlp_jsonl_spans(session_file)
            test_spans = [s for s in spans if s["name"] == "test_idempotent_span"]
            assert len(test_spans) == 1, f"Expected 1 span, found {len(test_spans)}"


class TestFlushAndShutdown:
    """Tests for flush_traces() and shutdown_traces()."""

    def test_flush_traces_no_op_when_not_enabled(self):
        """flush_traces() should be safe to call when tracing is not enabled."""
        from nooa.tracing import flush_traces

        flush_traces()  # Should not raise

    def test_shutdown_traces_no_op_when_not_enabled(self):
        """shutdown_traces() should be safe to call when tracing is not enabled."""
        from nooa.tracing import shutdown_traces

        shutdown_traces()  # Should not raise

    def test_flush_traces_after_enable(self):
        """flush_traces() should work after enable_tracing()."""
        from nooa.tracing import enable_tracing, exporters, flush_traces

        with tempfile.TemporaryDirectory() as tmpdir:
            enable_tracing(exporters=[exporters.jsonl(tmpdir)])
            flush_traces()  # Should not raise


def test_instrumentor_composes_with_and_restores_existing_hooks() -> None:
    from unittest.mock import MagicMock

    from nooa.runtime.hooks import CompositeInstrumentationHooks, get_hooks, set_hooks
    from nooa.tracing import NOOAInstrumentor

    existing = MagicMock()
    provider = MagicMock()
    set_hooks(existing)
    try:
        instrumentor = NOOAInstrumentor()
        instrumentor.instrument(tracer_provider=provider)
        active = get_hooks()
        assert isinstance(active, CompositeInstrumentationHooks)
        assert active.hooks[0] is existing
        assert active.hooks[1] is instrumentor._hooks

        instrumentor.uninstrument()
        assert get_hooks() is existing
    finally:
        set_hooks(None)


def test_instrumentors_can_be_uninstrumented_out_of_order() -> None:
    from unittest.mock import MagicMock

    from nooa.runtime.hooks import CompositeInstrumentationHooks, get_hooks, set_hooks
    from nooa.tracing import NOOAInstrumentor

    provider = MagicMock()
    first = NOOAInstrumentor()
    second = NOOAInstrumentor()
    set_hooks(None)
    try:
        first.instrument(tracer_provider=provider)
        first_hook = first._hooks
        second.instrument(tracer_provider=provider)
        second_hook = second._hooks

        first.uninstrument()
        active = get_hooks()
        assert active is second_hook or (
            isinstance(active, CompositeInstrumentationHooks) and active.hooks == (second_hook,)
        )

        second.uninstrument()
        assert get_hooks() is None
        assert first_hook is not get_hooks()
    finally:
        set_hooks(None)
