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


@pytest.mark.parametrize("replace", [False, True])
def test_configuration_preserves_the_provider_registration_hook(replace):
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
        if replace:
            tracing._add_exporters(provider, [Memory()])
            registrations.clear()
            tracing._replace_exporters(provider, [first, second])
        else:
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


def test_failed_provider_registration_rolls_back_new_processors():
    class Memory(InMemorySpanExporter):
        synchronous = True
        shutdown_calls = 0

        def shutdown(self):
            self.shutdown_calls += 1
            super().shutdown()

    class Provider(TracerProvider):
        registrations = 0
        fail = False

        def add_span_processor(self, processor):
            self.registrations += 1
            if self.fail and self.registrations == 3:
                raise RuntimeError("registration refused")
            super().add_span_processor(processor)

    provider = Provider(shutdown_on_exit=False)
    old, first, second = Memory(), Memory(), Memory()
    tracing._add_exporters(provider, [old])
    provider.fail = True
    try:
        with pytest.raises(RuntimeError, match="registration refused"):
            tracing._replace_exporters(provider, [first, second])
        with provider.get_tracer(__name__).start_as_current_span("old-survives-registration-error"):
            pass
        assert [s.name for s in old.get_finished_spans()] == ["old-survives-registration-error"]
        assert old.shutdown_calls == 0
        assert first.shutdown_calls == second.shutdown_calls == 1
        assert not first.get_finished_spans() and not second.get_finished_spans()
    finally:
        provider.shutdown()


def test_replacement_keeps_the_old_destination_during_registration_hooks():
    class Memory(InMemorySpanExporter):
        synchronous = True

    class Provider(TracerProvider):
        in_replacement = False

        def add_span_processor(self, processor):
            if self.in_replacement:
                with self.get_tracer(__name__).start_as_current_span("registration-hook"):
                    pass
            super().add_span_processor(processor)

    provider = Provider(shutdown_on_exit=False)
    old, first, second = Memory(), Memory(), Memory()
    tracing._add_exporters(provider, [old])
    provider.in_replacement = True
    try:
        tracing._replace_exporters(provider, [first, second])
        assert [s.name for s in old.get_finished_spans()] == [
            "registration-hook",
            "registration-hook",
        ]
        with provider.get_tracer(__name__).start_as_current_span("after-registration"):
            pass
        assert [s.name for s in first.get_finished_spans()] == [
            "registration-hook",
            "after-registration",
        ]
        assert [s.name for s in second.get_finished_spans()] == ["after-registration"]
    finally:
        provider.shutdown()


def test_processor_added_by_a_registration_hook_survives_replacement():
    class Memory(InMemorySpanExporter):
        synchronous = True

    extra = Memory()

    class Provider(TracerProvider):
        add_extra = False

        def add_span_processor(self, processor):
            if self.add_extra:
                self.add_extra = False
                super().add_span_processor(SimpleSpanProcessor(extra))
            super().add_span_processor(processor)

    provider = Provider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [Memory()])
    provider.add_extra = True
    replacement = Memory()
    try:
        tracing._replace_exporters(provider, [replacement])
        with provider.get_tracer(__name__).start_as_current_span("hook-registration-preserved"):
            pass
        assert [s.name for s in extra.get_finished_spans()] == ["hook-registration-preserved"]
        assert [s.name for s in replacement.get_finished_spans()] == ["hook-registration-preserved"]
    finally:
        provider.shutdown()


def test_nested_replacement_retires_each_detached_http_exporter_once(monkeypatch):
    from datetime import UTC, datetime

    import litellm

    import nooa.tracing._litellm_journal as journal
    from nooa.tracing._context_sideband import set_journal_payload
    from nooa.tracing._journal_exporter import JournalExporter

    monkeypatch.setattr(litellm, "callbacks", [])
    posted, inner, shutdowns = [], [], []
    url = "http://nested-retirement.invalid"

    def post(destination, payload, **kwargs):
        posted.append(destination)
        if kwargs.get("on_success"):
            kwargs["on_success"]()

    monkeypatch.setattr(journal, "_post_json", post)

    class Provider(TracerProvider):
        nested = False

        def add_span_processor(self, processor):
            if self.nested:
                self.nested = False
                destination = JournalExporter(url)
                destination.synchronous = True
                inner.append(destination)
                tracing._replace_exporters(self, [destination])
            super().add_span_processor(processor)

    provider = Provider(shutdown_on_exit=False)
    old, outer = JournalExporter(url), JournalExporter("http://outer-retirement.invalid")
    old.synchronous = outer.synchronous = True
    original_shutdown = old.shutdown

    def shutdown():
        shutdowns.append(True)
        original_shutdown()

    monkeypatch.setattr(old, "shutdown", shutdown)
    tracing._add_exporters(provider, [old])
    provider.nested = True
    try:
        tracing._replace_exporters(provider, [outer])
        callback = inner[0]._callback
        set_journal_payload(None)
        kwargs = {"litellm_call_id": "nested-retirement", "model": "local-test"}
        callback.log_pre_api_call("local-test", [], kwargs)
        now = datetime(2026, 1, 1, tzinfo=UTC)
        callback.log_failure_event(kwargs, RuntimeError("local failure"), now, now)
        assert any(destination.startswith(url + "/") for destination in posted)
        assert shutdowns == [True]
    finally:
        provider.shutdown()


def test_rollback_does_not_repeat_a_nested_replacements_candidate_cleanup(monkeypatch):
    from datetime import UTC, datetime

    import litellm

    import nooa.tracing._litellm_journal as journal
    from nooa.tracing._context_sideband import set_journal_payload
    from nooa.tracing._journal_exporter import JournalExporter

    monkeypatch.setattr(litellm, "callbacks", [])
    posted, nested = [], []
    url = "http://rollback-retirement.invalid"
    monkeypatch.setattr(
        journal, "_post_json", lambda destination, payload, **kwargs: posted.append(destination)
    )

    class Memory(InMemorySpanExporter):
        synchronous = True

    class Provider(TracerProvider):
        armed = False
        registrations = 0

        def add_span_processor(self, processor):
            if self.armed:
                self.registrations += 1
                if self.registrations == 2:
                    self.armed = False
                    successor = JournalExporter(url)
                    successor.synchronous = True
                    nested.append(successor)
                    tracing._replace_exporters(self, [successor])
                    raise RuntimeError("outer hook failed after nested replacement")
            super().add_span_processor(processor)

    provider = Provider(shutdown_on_exit=False)
    tracing._add_exporters(provider, [Memory()])
    candidate = JournalExporter(url)
    candidate.synchronous = True
    provider.armed = True
    try:
        with pytest.raises(RuntimeError, match="outer hook failed"):
            tracing._replace_exporters(provider, [candidate, Memory()])
        assert [
            tracing._processor_exporter(p) for p in provider._active_span_processor._span_processors
        ] == nested
        callback = nested[0]._callback
        set_journal_payload(None)
        kwargs = {"litellm_call_id": "rollback-retirement", "model": "local-test"}
        callback.log_pre_api_call("local-test", [], kwargs)
        now = datetime(2026, 1, 1, tzinfo=UTC)
        callback.log_failure_event(kwargs, RuntimeError("local failure"), now, now)
        assert any(destination.startswith(url + "/") for destination in posted)
    finally:
        provider.shutdown()


@pytest.mark.parametrize("raises", [False, True])
def test_processor_forwards_one_shutdown_attempt_even_after_failure(raises):
    from types import SimpleNamespace

    from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor

    calls = []

    def shutdown():
        calls.append(True)
        if raises:
            raise RuntimeError("cleanup may have partially completed")

    processor = SecretScrubSpanProcessor(SimpleNamespace(shutdown=shutdown))
    if raises:
        with pytest.raises(RuntimeError, match="partially completed"):
            processor.shutdown()
    else:
        processor.shutdown()
    processor.shutdown()
    assert calls == [True]


def test_concurrent_processor_shutdown_has_one_delegate_attempt():
    from concurrent.futures import ThreadPoolExecutor
    from types import SimpleNamespace

    from nooa.tracing._secret_scrubber import SecretScrubSpanProcessor

    entered, release = threading.Event(), threading.Event()
    calls = []

    def shutdown():
        calls.append(True)
        entered.set()
        assert release.wait(timeout=5)

    processor = SecretScrubSpanProcessor(SimpleNamespace(shutdown=shutdown))
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(processor.shutdown)
        try:
            assert entered.wait(timeout=5)
            second = pool.submit(processor.shutdown)
            second.result(timeout=2)
            assert calls == [True]
        finally:
            release.set()
        first.result(timeout=5)
