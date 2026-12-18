# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A real main-branch failure: candidate preparation must preserve the old sink."""

import threading

import pytest
from opentelemetry.sdk.trace import ConcurrentMultiSpanProcessor, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor, SpanExporter
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from otlp_test_helpers import read_all_otlp_jsonl_spans

import nooa.tracing as tracing
from nooa.tracing import exporters


def test_failed_candidate_construction_preserves_the_old_destination(tmp_path):
    class InvalidCandidate(SpanExporter):
        shutdown_calls = 0

        @property
        def synchronous(self):
            raise RuntimeError("candidate cannot construct a processor")

        def shutdown(self):
            self.shutdown_calls += 1

    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.jsonl(tmp_path / "old")
    tracing._add_exporters(provider, [old])
    tracer = provider.get_tracer(__name__)
    candidate = InvalidCandidate()
    try:
        with tracer.start_as_current_span("before-failed-switch"):
            pass
        with pytest.raises(RuntimeError, match="candidate cannot construct"):
            tracing._replace_exporters(provider, [candidate])
        with tracer.start_as_current_span("after-failed-switch"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(old.trace_dir)] == [
            "before-failed-switch",
            "after-failed-switch",
        ]
        assert candidate.shutdown_calls == 1
    finally:
        provider.shutdown()


def test_duplicate_candidates_are_closed_once_and_leave_the_old_destination_active(tmp_path):
    class Candidate(InMemorySpanExporter):
        synchronous = True
        shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1
            super().shutdown()

    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.jsonl(tmp_path)
    tracing._add_exporters(provider, [old])
    candidate = Candidate()
    try:
        with pytest.raises(ValueError, match="distinct exporter"):
            tracing._replace_exporters(provider, [candidate, candidate])
        assert candidate.shutdown_calls == 1
        with provider.get_tracer(__name__).start_as_current_span("old-remains-active"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(tmp_path)] == [
            "old-remains-active"
        ]
    finally:
        provider.shutdown()


def test_reusing_an_active_journal_is_rejected_before_unregistering_it(tmp_path):
    import litellm

    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.journal_file(tmp_path)
    tracing._add_exporters(provider, [old])
    try:
        with pytest.raises(ValueError, match="fresh exporter"):
            tracing._replace_exporters(provider, [old])
        assert old._callback in litellm.callbacks
        with provider.get_tracer(__name__).start_as_current_span("active-journal-preserved"):
            pass
        assert [span["name"] for span in read_all_otlp_jsonl_spans(tmp_path)] == [
            "active-journal-preserved"
        ]
    finally:
        provider.shutdown()


def test_registration_during_preparation_is_preserved_on_refusal(tmp_path):
    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.jsonl(tmp_path)
    tracing._add_exporters(provider, [old])
    extra = InMemorySpanExporter()
    added = SimpleSpanProcessor(extra)

    class Candidate(InMemorySpanExporter):
        @property
        def synchronous(self):
            provider.add_span_processor(added)
            return True

    candidate = Candidate()
    try:
        with pytest.raises(RuntimeError, match="Span processors changed"):
            tracing._replace_exporters(provider, [candidate])
        assert added in provider._active_span_processor._span_processors
        with provider.get_tracer(__name__).start_as_current_span("external-registration-kept"):
            pass
        assert [span.name for span in extra.get_finished_spans()] == ["external-registration-kept"]
        assert [span["name"] for span in read_all_otlp_jsonl_spans(tmp_path)] == [
            "external-registration-kept"
        ]
    finally:
        provider.shutdown()


def test_addition_preserves_the_provider_registration_hook():
    class RecordingProvider(TracerProvider):
        def add_span_processor(self, processor):
            registrations.append(processor)
            super().add_span_processor(processor)

    class Memory(InMemorySpanExporter):
        synchronous = True

    registrations = []
    provider = RecordingProvider(shutdown_on_exit=False)
    first, second = Memory(), Memory()
    try:
        tracing._add_exporters(provider, [first, second])
        assert len(registrations) == 2
        with provider.get_tracer(__name__).start_as_current_span("public-registration"):
            pass
        assert [span.name for span in first.get_finished_spans()] == ["public-registration"]
        assert [span.name for span in second.get_finished_spans()] == ["public-registration"]
    finally:
        provider.shutdown()


def test_replacement_preserves_a_concurrent_dispatcher_filter():
    class Filtered(ConcurrentMultiSpanProcessor):
        def on_end(self, span):
            if span.name != "health":
                super().on_end(span)

    class Memory(InMemorySpanExporter):
        synchronous = True

    multi = Filtered(num_threads=2)
    provider = TracerProvider(active_span_processor=multi, shutdown_on_exit=False)
    old, replacement = Memory(), Memory()
    tracing._add_exporters(provider, [old])
    try:
        tracing._replace_exporters(provider, [replacement])
        assert multi.on_end.__func__ is Filtered.on_end
        for name in ("health", "application"):
            with provider.get_tracer(__name__).start_as_current_span(name):
                pass
        assert [span.name for span in replacement.get_finished_spans()] == ["application"]
    finally:
        provider.shutdown()
        multi._executor.shutdown()


def test_retirement_callback_emits_to_the_published_replacement():
    provider = TracerProvider(shutdown_on_exit=False)
    tracer = provider.get_tracer(__name__)

    class Memory(InMemorySpanExporter):
        synchronous = True

    class EmitsOnShutdown(Memory):
        def shutdown(self):
            with tracer.start_as_current_span("during-retirement"):
                pass
            super().shutdown()

    old, replacement = EmitsOnShutdown(), Memory()
    tracing._add_exporters(provider, [old])
    try:
        tracing._replace_exporters(provider, [replacement])
        assert [span.name for span in replacement.get_finished_spans()] == ["during-retirement"]
    finally:
        provider.shutdown()


@pytest.mark.parametrize("operation", ["add", "replace"])
def test_synchronous_getter_can_wait_for_shutdown_on_another_thread(tmp_path, operation):
    provider = TracerProvider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [exporters.jsonl(tmp_path)])
    completed, errors, workers = threading.Event(), [], []

    def shutdown():
        try:
            provider.shutdown()
        except BaseException as exc:
            errors.append(exc)
        finally:
            completed.set()

    class Candidate(InMemorySpanExporter):
        @property
        def synchronous(self):
            worker = threading.Thread(target=shutdown, daemon=True)
            workers.append(worker)
            worker.start()
            assert completed.wait(timeout=3), "candidate getter holds the lifecycle lock"
            return True

    candidate = Candidate()
    try:
        if operation == "add":
            tracing._add_exporters(provider, [candidate])
        else:
            tracing._replace_exporters(provider, [candidate])
        assert not errors
        with provider.get_tracer(__name__).start_as_current_span("after-reentrant-getter"):
            pass
        assert [span.name for span in candidate.get_finished_spans()] == ["after-reentrant-getter"]
    finally:
        for worker in workers:
            worker.join(timeout=5)
            assert not worker.is_alive()
        provider.shutdown()
