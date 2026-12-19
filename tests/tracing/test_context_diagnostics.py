# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Real runtime operations, bounded collection, and conservative trace joins."""

from __future__ import annotations

import asyncio
import copy
import gc
import json
import weakref
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import SpanLimits, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

from nooa import Agent, strategy
from nooa.agentdoc import doc
from nooa.config import TruncationConfig
from nooa.events import Task
from nooa.runtime._context_observation import _observer, metadata_digest
from nooa.runtime.hooks import set_hooks
from nooa.trace_explorer.context_diagnostics import (
    build_context_diagnostics,
    format_context_diagnostics,
)
from nooa.trace_explorer.explorer import _normalize_otlp_span
from nooa.tracing import context_diagnostics
from nooa.tracing._hooks_impl import OpenInferenceHooks
from nooa.tracing._otlp_serialize import build_resource_spans
from nooa.tracing.context_diagnostics import _Capture
from nooa.unifiedllm import FakeLLMClient

P = "nooa.context."
SECRET = "SOURCE-QUERY-SUMMARY-TEXT-MUST-NOT-BE-IN-DIAGNOSTICS"


def _normalized(exporter):
    """Exercise the production OTLP serializer and existing Explorer normalizer."""
    return [
        _normalize_otlp_span(span)
        for resource in build_resource_spans(exporter.get_finished_spans())
        for scope in resource["scopeSpans"]
        for span in scope["spans"]
    ]


@pytest.fixture
def traced(monkeypatch):
    """Use isolated OTel providers without replacing any runtime event API."""
    providers = []

    def create(*, limits=None, sampler=None, processors=()):
        """Install one isolated provider with optional SDK limits/sampling."""
        kwargs = {"span_limits": limits} if limits is not None else {}
        if sampler is not None:
            kwargs["sampler"] = sampler
        provider = TracerProvider(shutdown_on_exit=False, **kwargs)
        for processor in processors:
            provider.add_span_processor(processor)
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        tracer = provider.get_tracer("context-diagnostics-test")
        monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: tracer)
        set_hooks(OpenInferenceHooks(tracer=tracer))
        providers.append(provider)
        return exporter

    yield create
    set_hooks(None)
    for provider in providers:
        provider.shutdown()


def _seed(count=3, *, backend=None):
    """Create an ordinary agent with stable numeric tags and private content."""
    agent = Agent(llm=FakeLLMClient([]))
    if backend is not None:
        agent.event_manager.set_backend(backend)
    for _ in range(count):
        agent.event_manager.add(Task(prompt=SECRET))
    return agent


@pytest.fixture(params=["memory", "sqlite"])
def notification_seed(request, tmp_path):
    """Exercise notification ordering with memory and real file-backed storage."""
    from nooa.storage.sqlite import SQLiteStorageManager

    stores = []

    def create():
        """Give each archive independent storage, including propagated threads."""
        if request.param == "memory":
            return _seed()
        store = SQLiteStorageManager(
            tmp_path / f"archive-{len(stores)}.sqlite3", check_same_thread=False
        )
        stores.append(store)
        return _seed(backend=store.event_backend)

    yield create
    for store in stores:
        store.close()


@pytest.mark.parametrize("rewrite", [False, True])
def test_existing_summary_cannot_claim_a_reused_child_tag(traced, notification_seed, rewrite):
    from nooa.context_blocks import EventStatus

    exporter = traced()
    agent = notification_seed()
    manager = agent.event_manager
    manager.collapse("1", "2", "original")
    backend = manager._backend
    assert backend.remove("1")
    replacement = Task(prompt="replacement", tag="1", status=EventStatus.ARCHIVED)
    backend.store("1", replacement)
    backend.remove_active_tag("1")
    with context_diagnostics():
        manager.collapse("1", "2", "updated" if rewrite else None)
        assert agent.events.get("1").id == replacement.id
    capture = _capture(exporter)
    compaction, read = capture["operations"]
    assert compaction["refs"] == [] and compaction["omitted_refs"] == 2
    assert compaction["later_original_read_operations"] == 0
    assert read["observed_archived_originals"] == 1
    assert not capture["references_complete"]


@pytest.mark.parametrize("operation", ["get", "collapse"])
def test_same_session_trace_handoff_is_an_explicit_capture_omission(traced, operation):
    from opentelemetry import context as otel_context

    from nooa.tracing import attach_trace_context, capture_trace_context
    from nooa.tracing._session import session_scope

    exporter = traced()
    agent = _seed()
    other = trace.get_tracer(__name__).start_span("other-trace", context=otel_context.Context())
    try:
        with session_scope("handoff"):
            target = trace.set_span_in_context(other, capture_trace_context())
            with context_diagnostics():
                attach_trace_context(target)
                result = (
                    agent.events.get("1")
                    if operation == "get"
                    else agent.events.collapse("1", "2", "summary")
                )
                assert result
            assert trace.get_current_span() is other
        capture = _capture(exporter)
        assert capture["operations"] == []
        assert capture["expected_operations"] == capture["omitted_operations"] == 1
        assert capture["observer_errors"] == 0
    finally:
        other.end()


@pytest.mark.parametrize("name", ["code_execution", None])
def test_other_span_names_cannot_share_a_linked_call_identity(traced, name):
    spans = _with_request(traced)
    competitor = copy.deepcopy(next(span for span in spans if span["name"] == "llm_call"))
    competitor["name"] = name
    spans.append(competitor)
    report = build_context_diagnostics(spans)
    assert report["calls"] == []
    assert all(row["next_call_span_id"] is None for row in report["captures"][0]["operations"])


@pytest.mark.parametrize("stage", ["execute", "commit"])
@pytest.mark.parametrize("kind", ["busy", "io", "integrity"])
def test_sqlite_receipts_preserve_ordinary_error_and_reconnect_ownership(
    traced, tmp_path, monkeypatch, stage, kind
):
    import sqlite3

    from nooa.storage.sqlite import SQLiteStorageManager

    if sqlite3.sqlite_version_info < (3, 35, 0):
        pytest.skip("Native SQLite has no RETURNING support")
    exporter = traced()
    store = SQLiteStorageManager(tmp_path / "ordinary-errors.sqlite3")
    backend = store.event_backend
    agent = _seed(backend=backend)
    original = backend._conn
    attempts = []
    error = (
        sqlite3.IntegrityError("constraint failed")
        if kind == "integrity"
        else sqlite3.OperationalError("disk I/O error" if kind == "io" else "database is locked")
    )

    class Connection:
        failing = True
        writing = False

        def execute(self, sql, *args):
            self.writing = sql.startswith("UPDATE events SET data = ?, status = ?")
            if self.writing:
                attempts.append("returning" if " RETURNING " in sql else "plain")
                if self.failing and stage == "execute":
                    self.failing = False
                    raise error
            return original.execute(sql, *args)

        def __enter__(self):
            original.__enter__()
            return self

        def __exit__(self, etype, value, tb):
            if self.writing and self.failing and stage == "commit" and etype is None:
                self.failing = False
                original.rollback()
                raise error
            return original.__exit__(etype, value, tb)

    def reconnect():
        attempts.append("reconnect")

    try:
        monkeypatch.setattr(backend, "_conn", Connection())
        monkeypatch.setattr(backend, "_on_io_error", reconnect)
        with context_diagnostics():
            if kind == "io":
                assert agent.events.collapse("1", "2", "summary") == "1..2"
            else:
                with pytest.raises(type(error), match=str(error)):
                    agent.events.collapse("1", "2", "summary")
        if kind == "io":
            assert attempts == ["returning", "reconnect", "returning", "returning"]
        else:
            assert attempts == ["returning"]
            assert backend.get("1").status.value == "active"
            assert _capture(exporter)["operations"] == []
    finally:
        monkeypatch.setattr(backend, "_conn", original)
        store.close()


def _capture(exporter):
    """Return a single complete report capture for assertions."""
    [capture] = build_context_diagnostics(_normalized(exporter))["captures"]
    return capture


def test_compaction_and_all_public_reads_preserve_actual_return_semantics(traced):
    """Only public returns count, including misses and all-or-nothing failures."""
    exporter = traced()
    agent = _seed()
    before_doc = doc(agent.events)
    with context_diagnostics():
        assert agent.events.collapse("1", "2", SECRET) == "1..2"
        agent.events.collapse("1", "2", SECRET + " rewrite")
        agent.events.collapse("1", "2", SECRET + " rewrite")
        assert agent.events.get("2").prompt == SECRET
        assert len(agent.events.get(["1", "2", "999"])) == 2
        assert agent.events.get("999") is None
        assert agent.events["2"].prompt == SECRET
        assert len(agent.events[["1", "2"]]) == 2
        assert agent.events.query(query=SECRET)
        with pytest.raises(KeyError):
            agent.events[["1", "999"]]
        with pytest.raises(KeyError):
            agent.events["999"]
        assert "1" in agent.events
        agent.events.keys()
        agent.event_manager.get("1")
        with pytest.raises(ValueError):
            agent.events.collapse("999", "1000")
    capture = _capture(exporter)
    rows = capture["operations"]
    assert [r["operation"] for r in rows] == ["collapse"] * 3 + [
        "get",
        "get",
        "get",
        "getitem",
        "getitem",
        "query",
        "getitem",
        "getitem",
    ]
    assert [r["action"] for r in rows[:3]] == ["create", "rewrite", "noop"]
    assert [r["returned_or_child_count"] for r in rows[3:8]] == [1, 2, 0, 1, 2]
    assert all(r["refs"] == [] and r["status"] == "error" for r in rows[-2:])
    assert rows[-2]["requested_count"] == 2
    assert capture["metadata_complete"] and not capture["references_complete"]
    assert capture["repeated_original_returns"] > 0
    assert SECRET not in json.dumps(build_context_diagnostics(_normalized(exporter)))
    assert SECRET not in json.dumps(_normalized(exporter))
    assert doc(agent.events) == before_doc


def test_compaction_is_observed_before_summary_subscriber_reads(traced):
    """Synchronous event subscribers must see the causal compaction first."""
    exporter = traced()
    agent = _seed()
    agent.event_manager.on("Summary", lambda event: agent.events.get("1"))
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
    rows = _capture(exporter)["operations"]
    assert [r["operation"] for r in rows] == ["collapse", "get"]
    assert rows[0]["later_original_read_operations"] == 1


def test_diagnostic_compactions_preserve_nested_call_provenance(traced, notification_seed):
    """Keep the redesigned runtime's provenance through observed summary operations."""
    exporter = traced()
    agent = notification_seed()
    for tag, call_id in zip(("1", "2", "3"), ("B", "A", "C"), strict=True):
        assert agent.event_manager.update(tag, call_id=call_id)
    with context_diagnostics():
        first = agent.events.collapse("1", "2", "first summary")
        assert agent.events.get(first).source_call_ids == ["A", "B"]
        assert agent.events.collapse("1", "2", "rewritten summary") == first
        final = agent.events.collapse(first, "3", "nested summary")
        summary = agent.events.get(final)
        related = agent.events.query(related_call_ids={"A"})
    assert summary.source_call_ids == ["A", "B", "C"]
    assert {event.tag for event in related} == {"2", first, final}
    capture = _capture(exporter)
    assert capture["metadata_complete"] and not capture["references_complete"]
    compactions = [row for row in capture["operations"] if row["operation"] == "collapse"]
    assert [row["action"] for row in compactions] == ["create", "rewrite", "create"]
    assert compactions[-1]["summary_id"] == summary.id


def test_nested_summary_graph_and_repeated_returns_are_archive_local(traced):
    """Overlapping numeric tags on two agents never conflate their archives."""
    exporter = traced()
    first, second = _seed(), _seed()
    with context_diagnostics():
        first.events.collapse("1", "2", SECRET)
        first.events.collapse("1..2", "3", SECRET)
        second.events.collapse("1", "2", SECRET)
        first.events.get(["1", "1"])
        first.events.get("1")
        first.events.get("1..3")  # A Summary is not an original-event return.
    capture = _capture(exporter)
    rows = capture["operations"]
    assert [r["later_original_read_operations"] for r in rows[:3]] == [2, 2, 0]
    assert rows[-1]["observed_archived_originals"] == 0
    assert capture["repeated_original_returns"] == 1
    assert capture["references_complete"]


async def test_scopes_are_task_local_nested_and_finite(traced):
    """Nested windows restore parents; detached tasks cannot extend sealed scopes."""
    exporter = traced()
    agent = _seed()
    release = asyncio.Event()

    async def late_read():
        """Read only after the original observation window closes."""
        await release.wait()
        agent.events.get("1")

    with context_diagnostics():
        agent.events.get("1")
        with context_diagnostics():
            agent.events.get("2")
        child = asyncio.create_task(late_read())
        agent.events.get("3")
    release.set()
    await child
    captures = build_context_diagnostics(_normalized(exporter))["captures"]
    assert sorted(len(c["operations"]) for c in captures) == [1, 2]
    assert all(c["metadata_complete"] for c in captures)
    assert _observer.get() is None

    async def independent():
        """Create a separate capture in each concurrent task."""
        with context_diagnostics():
            await asyncio.sleep(0)
            agent.events.get("1")

    exporter.clear()
    await asyncio.gather(independent(), independent())
    captures = build_context_diagnostics(_normalized(exporter))["captures"]
    assert len(captures) == 2 and all(len(c["operations"]) == 1 for c in captures)


@pytest.mark.parametrize("failure", [RuntimeError(SECRET), asyncio.CancelledError(SECRET)])
def test_observer_and_close_failures_cannot_change_results_or_leak_text(
    traced, monkeypatch, failure
):
    """Observation is fail-open, even for a cancellation raised by instrumentation."""
    exporter = traced()
    agent = _seed()

    def fail(*args, **kwargs):
        """Inject a collector failure independently of application outcomes."""
        raise failure

    monkeypatch.setattr(_Capture, "_record", fail)
    with context_diagnostics():
        assert agent.events.get("1").prompt == SECRET
    capture = _capture(exporter)
    assert capture["observer_errors"] == 1 and not capture["metadata_complete"]
    assert SECRET not in json.dumps(_normalized(exporter))
    monkeypatch.setattr(_Capture, "close", fail)
    with context_diagnostics():
        assert agent.events.get("1") is not None
    assert _observer.get() is None


def test_app_exception_is_not_copied_to_diagnostic_scope(traced):
    """New diagnostic spans do not duplicate arbitrary exception content."""
    exporter = traced()
    with pytest.raises(RuntimeError, match=SECRET), context_diagnostics():
        raise RuntimeError(SECRET)
    assert SECRET not in json.dumps(_normalized(exporter))


def test_disabled_and_unsampled_scopes_emit_no_diagnostics(traced):
    """Default behavior and nonrecording providers install no observer."""
    exporter = traced(sampler=ALWAYS_OFF)
    agent = _seed()
    agent.events.get("1")
    with context_diagnostics():
        assert _observer.get() is None
        agent.events.get("1")
    assert exporter.get_finished_spans() == ()


def test_capture_does_not_retain_agents(traced):
    """Long-lived captures retain only weak archive identities."""
    traced()
    with context_diagnostics():
        agent = _seed()
        ref = weakref.ref(agent.event_manager)
        agent.events.get("1")
        del agent
        gc.collect()
        assert ref() is None


def test_collection_limits_and_reporting_limits_are_explicit(traced, monkeypatch):
    """Dropped operations and references cannot support complete-coverage claims."""
    import importlib

    collector = importlib.import_module("nooa.tracing.context_diagnostics")
    reporter = importlib.import_module("nooa.trace_explorer.context_diagnostics")
    exporter = traced()
    config = TruncationConfig(trace_context_max_operations=2, trace_context_max_refs=1)
    monkeypatch.setattr(collector, "effective", lambda *_: config)
    agent = _seed()
    with context_diagnostics():
        agent.events.collapse("1", "3", SECRET)
        agent.events.get(["1", "2", "3"])
        for _ in range(20):
            agent.events.get("1")
    capture = _capture(exporter)
    assert capture["expected_operations"] == 22
    assert capture["omitted_operations"] == 20
    assert not capture["metadata_complete"] and not capture["references_complete"]
    assert all(r["omitted_refs"] == 2 for r in capture["operations"])
    monkeypatch.setattr(
        reporter, "effective", lambda _: TruncationConfig(trace_context_max_operations=1)
    )
    report = build_context_diagnostics(_normalized(exporter))
    assert report["output_limited"] and len(report["captures"][0]["operations"]) == 1
    assert "partial" in format_context_diagnostics(report)


@pytest.mark.parametrize(
    "limits", [SpanLimits(max_attribute_length=8), SpanLimits(max_attributes=5)]
)
def test_sdk_attribute_loss_is_detected_not_silently_joined(traced, limits):
    """SDK cuts cannot silently turn distinct event identities into matching ones."""
    exporter = traced(limits=limits)
    agent = _seed()
    with context_diagnostics():
        agent.events.get("1")
    with pytest.raises(ValueError, match="identity|metadata|counter|version"):
        build_context_diagnostics(_normalized(exporter))


def _with_request(traced):
    """Construct a real observed request plus one matching existing call span."""
    from nooa.runtime._context_observation import observe_context

    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
        agent.events.get("2")
        observe_context(agent.event_manager, "request", generation_id="gen-one", turn_number=2)
        with trace.get_tracer(__name__).start_as_current_span(
            "llm_call",
            attributes={
                "generation.id": "gen-one",
                "nooa.llm.turn_index": 2,
                "nooa.llm.success": True,
                "gen_ai.usage.input_tokens": 0,
                "nooa.llm.latency_ms": 12.5,
            },
        ):
            pass
    return _normalized(exporter)


def test_request_links_use_exact_identity_not_timestamps_and_keep_unknowns(traced):
    """Only the same trace, generation and logical turn can supply call metrics."""
    spans = _with_request(traced)
    report = build_context_diagnostics(spans)
    [call] = report["calls"]
    assert call["recorded_input_tokens"] == 0
    assert call["recorded_output_tokens"] is None
    assert call["recorded_cache_read_tokens"] is None
    assert call["logical_call_latency_ms"] == 12.5
    assert all(
        r["next_call_span_id"] == call["span_id"] for r in report["captures"][0]["operations"]
    )
    llm = next(s for s in spans if s["name"] == "llm_call")
    for field in ("trace_id", "generation.id", "nooa.llm.turn_index"):
        other = copy.deepcopy(spans)
        candidate = next(s for s in other if s["name"] == "llm_call")
        target = candidate if field == "trace_id" else candidate["attributes"]
        target[field] = 99 if field.endswith("turn_index") else "other"
        assert build_context_diagnostics(other)["calls"] == []
    duplicate = copy.deepcopy(llm)
    duplicate["span_id"] = "f" * 16
    assert build_context_diagnostics([*spans, duplicate])["calls"] == []
    assert build_context_diagnostics([*reversed(spans), *spans]) == report


def test_missing_scope_or_operation_cannot_claim_complete_metadata(traced):
    """Root counts detect dropped records; missing roots make coverage unknown."""
    spans = _with_request(traced)
    for name in ("context_diagnostics", "context_operation"):
        other = copy.deepcopy(spans)
        other.remove(next(s for s in other if s["name"] == name))
        capture = build_context_diagnostics(other)["captures"][0]
        assert not capture["metadata_complete"]
    assert "Absence of metadata" in format_context_diagnostics(build_context_diagnostics([]))


@pytest.mark.parametrize(
    "mutation", ["digest", "counts", "sequence", "arrays", "version", "conflict"]
)
def test_corrupt_metadata_fails_explicitly(traced, mutation):
    """Do not report authoritative relationships from malformed records."""
    spans = _with_request(traced)
    op = next(s for s in spans if s["name"] == "context_operation")
    attrs = op["attributes"]
    if mutation == "digest":
        attrs[P + "digest"] = "bad"
    elif mutation == "conflict":
        other = copy.deepcopy(op)
        other["attributes"][P + "status"] = "error"
        spans.append(other)
    else:
        key, value = {
            "counts": ("ref_count", 999),
            "sequence": ("sequence", 0),
            "arrays": ("ref_tags", []),
            "version": ("version", True),
        }[mutation]
        attrs[P + key] = value
        metadata = {k: v for k, v in attrs.items() if k.startswith(P) and k != P + "digest"}
        attrs[P + "digest"] = metadata_digest(metadata)
    with pytest.raises(ValueError):
        build_context_diagnostics(spans)


@pytest.mark.parametrize("enabled", [False, True])
async def test_real_generation_method_config_is_applied_at_observation(traced, enabled):
    """Real method overrides control capture limits without replacing APIs."""
    exporter = traced()

    class Limited(Agent):
        @strategy(truncation=TruncationConfig(trace_context_max_operations=1))
        async def run(self) -> int:
            """Return the scripted result."""
            ...

    client = FakeLLMClient.with_tool_call(
        "execute_python", {"code": 'self.events.get("1"); return_result(7)'}, strict_exhaustion=True
    )
    agent = Limited(llm=client)
    try:
        with context_diagnostics() if enabled else nullcontext():
            assert await agent.run() == 7
        assert client.call_count == 1
        report = build_context_diagnostics(_normalized(exporter))
        if enabled:
            [capture] = report["captures"]
            assert capture["expected_operations"] == 2
            assert capture["omitted_operations"] == 1
            assert not capture["metadata_complete"] and len(capture["operations"]) == 1
            assert len(report["calls"]) == 1
        else:
            assert report["captures"] == []
    finally:
        await agent.aclose()


def test_many_operations_do_not_hit_sdk_per_span_event_limit(traced):
    """Operations use spans, so 128 SDK events is not a hidden capture limit."""
    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        for _ in range(500):
            agent.events.get("1")
    capture = _capture(exporter)
    assert len(capture["operations"]) == 500 and capture["metadata_complete"]


def test_summary_observation_does_not_recursively_load_the_archive(traced, monkeypatch):
    """One compaction inspects only the bounded immediate-child identities."""
    import importlib

    collector = importlib.import_module("nooa.tracing.context_diagnostics")
    monkeypatch.setattr(
        collector, "effective", lambda *_: TruncationConfig(trace_context_max_refs=2)
    )
    traced()
    agent = _seed(100)
    seen = []
    original_get = agent.event_manager.get

    def counted_get(tag):
        """Measure archive reads introduced by diagnostic collection."""
        seen.append(tag)
        return original_get(tag)

    monkeypatch.setattr(agent.event_manager, "get", counted_get)
    with context_diagnostics():
        agent.events.collapse("1", "100", SECRET)
    assert seen == ["1", "2"]


def test_collector_handles_invalid_identities_with_explicit_omissions(traced):
    """Long identities are omitted, never shortened into false matches."""
    from nooa.runtime._context_observation import observe_context

    exporter = traced()
    agent = _seed()
    bad = Task(id="x" * 129, tag="1", prompt=SECRET)
    good = Task(id="x" * 128, tag="1", prompt=SECRET)
    with context_diagnostics():
        observe_context(agent.event_manager, "get", events=(bad, good))
    capture = _capture(exporter)
    assert not capture["references_complete"]
    assert capture["operations"][0]["omitted_refs"] == 1
    assert [ref["id"] for ref in capture["operations"][0]["refs"]] == [good.id]


def test_dropped_call_records_stay_unknown_without_borrowing_usage(traced):
    """A nearby unrelated call must not fill a missing logical-call record."""
    spans = _with_request(traced)
    call = next(s for s in spans if s["name"] == "llm_call")
    call["attributes"]["nooa.llm.turn_index"] = 3
    report = build_context_diagnostics(spans)
    assert report["calls"] == []
    assert all(r["next_call_span_id"] is None for r in report["captures"][0]["operations"])


@pytest.mark.parametrize("value", [-1, True, 1.5, float("nan"), float("inf"), "unknown"])
def test_invalid_usage_is_unknown_not_a_recorded_count(traced, value):
    """Malformed numeric measurements cannot become credible usage totals."""
    spans = _with_request(traced)
    call = next(s for s in spans if s["name"] == "llm_call")
    call["attributes"]["gen_ai.usage.input_tokens"] = value
    assert build_context_diagnostics(spans)["calls"][0]["recorded_input_tokens"] is None


def test_exporter_failure_does_not_change_runtime_results(traced, monkeypatch):
    """SDK exporter exceptions are isolated from agent execution."""
    exporter = traced()

    def fail(spans):
        """Simulate a failing installed exporter."""
        raise RuntimeError("simulated exporter failure")

    monkeypatch.setattr(exporter, "export", fail)
    agent = _seed()
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
        assert agent.events.get("2").prompt == SECRET
    assert _observer.get() is None


def test_graph_cycles_and_missing_summary_children_mark_references_unverified(traced):
    """Incomplete or cyclic ancestry must terminate and cannot certify absence."""
    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
        agent.events.collapse("1..2", "3", SECRET)
        agent.events.get("1")
    spans = _normalized(exporter)
    inner = next(s for s in spans if s["attributes"].get(P + "summary_tag") == "1..2")
    outer = next(s for s in spans if s["attributes"].get(P + "summary_tag") == "1..3")
    without_inner = [s for s in spans if s is not inner]
    assert not build_context_diagnostics(without_inner)["captures"][0]["references_complete"]
    attrs = inner["attributes"]
    attrs[P + "ref_ids"][0] = outer["attributes"][P + "summary_id"]
    attrs[P + "ref_summaries"][0] = True
    attrs[P + "digest"] = metadata_digest(
        {k: v for k, v in attrs.items() if k.startswith(P) and k != P + "digest"}
    )
    assert not build_context_diagnostics(spans)["captures"][0]["references_complete"]


def test_report_scan_budget_is_explicit(traced, monkeypatch):
    """A limited input scan cannot masquerade as a complete-file report."""
    import importlib

    reporter = importlib.import_module("nooa.trace_explorer.context_diagnostics")
    spans = _with_request(traced)
    monkeypatch.setattr(reporter, "_MAX_INPUT_SPANS", 1)
    report = build_context_diagnostics(spans)
    assert report["input_scan_limited"]
    assert "partial view" in format_context_diagnostics(report)


@pytest.mark.parametrize("field", ["trace_context_max_operations", "trace_context_max_refs"])
@pytest.mark.parametrize("value", [0, -1])
def test_invalid_collection_budgets_are_rejected(field, value):
    """Collection bounds must be positive at configuration time."""
    with pytest.raises(ValueError):
        TruncationConfig(**{field: value})


def test_only_typed_journal_envelopes_are_skipped_by_existing_reader(tmp_path):
    """Mixed portable journals retain OTLP spans without inventing message spans."""
    from nooa.trace_explorer.explorer import _load_spans

    path = tmp_path / "portable.nooa.jsonl"
    journal = {"nooaJournal": {"format": "nooa.message_journal", "version": 1, "type": "manifest"}}
    span = {"spanId": "a" * 16, "traceId": "b" * 32, "name": "existing"}
    path.write_text(
        "\n".join(
            json.dumps(record)
            for record in [
                journal,
                {"resourceSpans": [{"scopeSpans": [{"spans": [span]}]}]},
                journal,
            ]
        )
    )
    [loaded] = _load_spans(path)
    assert loaded["name"] == "existing"


async def test_explicit_thread_context_propagation_has_consistent_counters(traced):
    """to_thread copies context; its observations share one synchronized window."""
    exporter = traced()
    agent = _seed()

    def read_many():
        """Issue public reads from a propagated worker-thread context."""
        for _ in range(40):
            assert agent.events.get("1") is not None

    with context_diagnostics():
        await asyncio.gather(*(asyncio.to_thread(read_many) for _ in range(8)))
    capture = _capture(exporter)
    assert capture["expected_operations"] == 320
    assert capture["metadata_complete"] and len(capture["operations"]) == 320


def test_runtime_observer_exception_is_isolated_and_logs_only_type(traced, caplog):
    """A custom observer cannot leak its exception message into logs or results."""
    traced()
    agent = _seed()

    def fail(**kwargs):
        """Throw a private exception message from an optional observer."""
        raise asyncio.CancelledError(SECRET)

    token = _observer.set(fail)
    try:
        assert agent.events.get("1").prompt == SECRET
    finally:
        _observer.reset(token)
    assert "CancelledError" in caplog.text and SECRET not in caplog.text


@pytest.mark.parametrize("stage", ["lookup", "enter", "exit"])
def test_broken_tracing_scope_cannot_replace_application_outcomes(traced, monkeypatch, stage):
    """Provider failures at scope boundaries must not mask real results/errors."""
    traced()
    reached = []

    @contextmanager
    def broken_span(*args, **kwargs):
        """Fail at one chosen provider span-lifecycle boundary."""
        reached.append("enter")
        if stage == "enter":
            raise RuntimeError(SECRET)
        try:
            yield SimpleNamespace(is_recording=lambda: False)
        finally:
            reached.append("exit")
            if stage == "exit":
                raise RuntimeError(SECRET)

    def broken_tracer(*args, **kwargs):
        """Record the provider path so a test cannot pass on an unrelated error."""
        reached.append("lookup")
        if stage == "lookup":
            raise RuntimeError(SECRET)
        return SimpleNamespace(start_as_current_span=broken_span)

    monkeypatch.setattr(trace, "get_tracer", broken_tracer)
    with context_diagnostics():
        assert _observer.get() is None
    with pytest.raises(LookupError, match="application failure"), context_diagnostics():
        raise LookupError("application failure")
    assert (
        reached
        == {
            "lookup": ["lookup"] * 2,
            "enter": ["lookup", "enter"] * 2,
            "exit": ["lookup", "enter", "exit"] * 2,
        }[stage]
    )


async def test_predict_joins_explicit_zero_usage_and_failed_logical_calls(traced):
    """Prediction uses the same request boundary, including failure metadata."""
    from nooa.llm_types import LLMResponse, LLMUsage
    from nooa.strategies.predict import PredictStrategy

    exporter = traced()

    class Prediction(Agent):
        @strategy(PredictStrategy())
        async def predict(self) -> int:
            """Return a number."""
            ...

    response = LLMResponse(
        content="7", usage=LLMUsage(input_tokens=0, output_tokens=0, cached_input_tokens=0)
    )
    agent = Prediction(llm=FakeLLMClient([response], strict_exhaustion=True))
    try:
        with context_diagnostics():
            assert await agent.predict() == 7
        [call] = build_context_diagnostics(_normalized(exporter))["calls"]
        assert call["usage_reported"] is True and call["recorded_input_tokens"] == 0
        assert call["recorded_cache_read_tokens"] == 0
    finally:
        await agent.aclose()

    exporter.clear()
    agent = Prediction(llm=FakeLLMClient([], strict_exhaustion=True))
    try:
        with context_diagnostics(), pytest.raises(Exception, match="scripted response|failed"):
            await agent.predict()
        report = build_context_diagnostics(_normalized(exporter))
        assert report["calls"] and all(call["success"] is False for call in report["calls"])
        assert report["captures"][0]["metadata_complete"]
    finally:
        await agent.aclose()


def test_reference_configuration_cannot_exceed_reader_work_cap():
    """Every validated collector limit must be readable by the report parser."""
    from nooa.trace_explorer.context_diagnostics import _MAX_REFERENCE_ITEMS

    assert (
        TruncationConfig(trace_context_max_refs=_MAX_REFERENCE_ITEMS).trace_context_max_refs
        == _MAX_REFERENCE_ITEMS
    )
    with pytest.raises(ValueError, match="trace_context_max_refs"):
        TruncationConfig(trace_context_max_refs=_MAX_REFERENCE_ITEMS + 1)


async def test_non_traceable_generation_keeps_unknown_turn_without_poisoning_report(traced):
    """Retain unnumbered requests alongside normal calls, without guessed joins."""
    from nooa.llm_types import LLMResponse
    from nooa.strategies.predict import PredictStrategy

    exporter = traced()

    class UnnumberedPredict(PredictStrategy):
        traceable = False

    class Prediction(Agent):
        @strategy(UnnumberedPredict())
        async def unnumbered(self) -> int:
            """Return a number without a metrics session."""
            ...

        @strategy(PredictStrategy())
        async def numbered(self) -> int:
            """Return a number with ordinary logical-turn metrics."""
            ...

    agent = Prediction(
        llm=FakeLLMClient(
            [LLMResponse(content="7"), LLMResponse(content="8")], strict_exhaustion=True
        )
    )
    try:
        with context_diagnostics():
            assert await agent.unnumbered() == 7
            assert await agent.numbered() == 8
        spans = _normalized(exporter)
        report = build_context_diagnostics(spans)
        [capture] = report["captures"]
        assert capture["metadata_complete"]
        unknown, known = capture["operations"]
        assert unknown["turn_number"] is None and unknown["logical_call_span_id"] is None
        assert known["turn_number"] == 1 and known["logical_call_span_id"]
        assert len(report["calls"]) == 1
        request_attrs = [
            s["attributes"] for s in spans if s["attributes"].get(P + "operation") == "request"
        ]
        assert "nooa.llm.turn_index" not in request_attrs[0]
        assert "turn unknown" in format_context_diagnostics(report)
    finally:
        await agent.aclose()


@pytest.mark.parametrize("middleware", [False, True])
async def test_context_window_recovery_has_one_pre_middleware_logical_request(traced, middleware):
    """A real recovery retry must not add another logical request boundary."""
    from litellm.exceptions import ContextWindowExceededError

    from nooa.config import PredictConfig
    from nooa.llm_types import LLMResponse
    from nooa.strategies.predict import PredictStrategy

    exporter = traced()

    class Flaky(FakeLLMClient):
        attempts = 0

        async def acall(self, messages, **kwargs):
            """Reject the first request, then let real runtime recovery retry."""
            self.attempts += 1
            if self.attempts == 1:
                raise ContextWindowExceededError(
                    "This model's maximum context length is 128000 tokens. "
                    "However, you requested 64000 output tokens and your prompt "
                    "contains at least 70000 input tokens.",
                    "fake",
                    "fake",
                )
            return await super().acall(messages, **kwargs)

    class Prediction(Agent):
        @strategy(PredictStrategy(config=PredictConfig(max_tokens=64000)))
        async def predict(self) -> int:
            """Return a number after any context-window recovery."""
            ...

    client = Flaky([LLMResponse(content="7")], strict_exhaustion=True)
    agent = Prediction(llm=client)
    for _ in range(8):
        agent.event_manager.add(Task(prompt="synthetic recoverable history"))
    if middleware:

        async def passthrough(ctx, nxt):
            """Exercise the real middleware recovery path without other changes."""
            return await nxt(ctx)

        agent.event_manager.intercept("llm_call", passthrough)
    try:
        with context_diagnostics():
            assert await agent.predict() == 7
        assert client.attempts == 2
        report = build_context_diagnostics(_normalized(exporter))
        rows = report["captures"][0]["operations"]
        assert [r["operation"] for r in rows] == ["request", "collapse"]
        assert rows[0]["turn_number"] == 1 and rows[0]["logical_call_span_id"]
        assert rows[1]["next_request_sequence"] is None
        assert len(report["calls"]) == 1
    finally:
        await agent.aclose()


def test_incomplete_scan_cannot_resolve_a_possibly_ambiguous_call(traced, monkeypatch):
    """A competing match outside the scan must not leave resolved usage inside it."""
    import importlib

    reporter = importlib.import_module("nooa.trace_explorer.context_diagnostics")
    spans = _with_request(traced)
    competing = copy.deepcopy(next(s for s in spans if s["name"] == "llm_call"))
    competing["span_id"] = "f" * 16
    monkeypatch.setattr(reporter, "_MAX_INPUT_SPANS", len(spans))
    report = build_context_diagnostics([*spans, competing])
    assert report["input_scan_limited"]
    assert report["calls"] == []
    assert all(row["next_call_span_id"] is None for row in report["captures"][0]["operations"])


def test_summary_subscribers_are_not_delayed_by_compaction_span_export(traced, monkeypatch):
    """Complete the runtime notification before optional synchronous export runs."""
    import threading

    exporter = traced()
    agent = _seed()
    notified = threading.Event()
    at_export = []
    original_export = exporter.export

    def export(spans):
        """Inspect notification state at the exact synchronous export boundary."""
        for span in spans:
            if span.attributes.get(P + "operation") == "collapse":
                at_export.append(notified.is_set())
        return original_export(spans)

    monkeypatch.setattr(exporter, "export", export)
    agent.event_manager.on("Summary", lambda event: notified.set())
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
    assert at_export == [True]


async def test_blocked_compaction_export_has_already_delivered_summary_notification(
    traced, monkeypatch
):
    """A stalled exporter may delay return, but cannot hold back the notification."""
    import threading

    exporter = traced()
    agent = _seed()
    notified, exporting, release = threading.Event(), threading.Event(), threading.Event()
    original_export = exporter.export
    released = []

    def export(spans):
        """Block only the diagnostic compaction export until the test releases it."""
        if any(s.attributes.get(P + "operation") == "collapse" for s in spans):
            exporting.set()
            released.append(release.wait(timeout=10))
        return original_export(spans)

    monkeypatch.setattr(exporter, "export", export)
    agent.event_manager.on("Summary", lambda event: notified.set())
    with context_diagnostics():
        pending = asyncio.create_task(asyncio.to_thread(agent.events.collapse, "1", "2", SECRET))
        try:
            assert await asyncio.to_thread(exporting.wait, 5)
            assert notified.is_set()
            assert not pending.done()
        finally:
            release.set()
            assert await pending == "1..2"
    assert released == [True]
    assert _capture(exporter)["metadata_complete"]


@pytest.mark.parametrize(
    "failure", [RuntimeError("subscriber failure"), asyncio.CancelledError("subscriber failure")]
)
def test_notification_failure_still_finishes_compaction_metadata_without_masking_error(
    traced, monkeypatch, failure
):
    """Deferred metadata preserves the original notification outcome and ordering."""
    exporter = traced()
    agent = _seed()

    def fail(summary):
        """Read an original in the notification path before injecting a failure."""
        assert agent.events.get("1") is not None
        raise failure

    monkeypatch.setattr(agent.event_manager, "_emit", fail)
    with context_diagnostics(), pytest.raises(type(failure), match="subscriber failure"):
        agent.events.collapse("1", "2", SECRET)
    capture = _capture(exporter)
    assert capture["metadata_complete"]
    assert [r["operation"] for r in capture["operations"]] == ["collapse", "get"]
    assert capture["operations"][0]["later_original_read_operations"] == 1


def test_custom_deferred_observer_failure_is_fail_open(traced, caplog):
    """A custom observer's completion cannot replace a successful notification."""
    traced()
    agent = _seed()
    notified = []
    agent.event_manager.on("Summary", lambda event: notified.append(event.tag))

    def observe(**kwargs):
        """Return a deliberately broken completion callback."""

        def fail():
            """Keep private observer error text out of the application and logs."""
            raise RuntimeError(SECRET)

        return fail

    token = _observer.set(observe)
    try:
        assert agent.events.collapse("1", "2", SECRET) == "1..2"
    finally:
        _observer.reset(token)
    assert notified == ["1..2"]
    assert "RuntimeError" in caplog.text and SECRET not in caplog.text


@pytest.mark.parametrize("short_circuit", [False, True])
async def test_logical_request_precedes_middleware_even_without_provider_dispatch(
    traced, short_circuit
):
    """The boundary is logical-call start, not reaching the core client function."""
    from nooa.llm_types import LLMResponse
    from nooa.strategies.predict import PredictStrategy

    exporter = traced()

    class Prediction(Agent):
        @strategy(PredictStrategy())
        async def predict(self) -> int:
            """Return a number after application middleware."""
            ...

    client = FakeLLMClient([LLMResponse(content="7")], strict_exhaustion=True)
    agent = Prediction(llm=client)
    for _ in range(3):
        agent.event_manager.add(Task(prompt=SECRET))

    async def middleware(ctx, nxt):
        """Compact before dispatch, optionally satisfying the call from the app."""
        agent.event_manager.collapse("1", "2", SECRET)
        if short_circuit:
            ctx.response = LLMResponse(content="7")
            return ctx
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", middleware)
    try:
        with context_diagnostics():
            assert await agent.predict() == 7
        assert client.call_count == (0 if short_circuit else 1)
        report = build_context_diagnostics(_normalized(exporter))
        assert [r["operation"] for r in report["captures"][0]["operations"]] == [
            "request",
            "collapse",
        ]
        assert len(report["calls"]) == 1
    finally:
        await agent.aclose()


@pytest.mark.parametrize("turn", [None, 0, -1, True, 1.5])
def test_missing_or_unusable_turn_identity_never_guesses_a_call(traced, turn):
    """Legacy zero turns and unavailable identities retain rows without usage links."""
    spans = _with_request(traced)
    request = next(s for s in spans if s["attributes"].get(P + "operation") == "request")
    attrs = request["attributes"]
    if turn is None:
        del attrs["nooa.llm.turn_index"]
    else:
        attrs["nooa.llm.turn_index"] = turn
    metadata = {
        k: v
        for k, v in attrs.items()
        if (k.startswith(P) and k != P + "digest") or k in ("generation.id", "nooa.llm.turn_index")
    }
    attrs[P + "digest"] = metadata_digest(metadata)
    report = build_context_diagnostics(spans)
    assert report["captures"][0]["metadata_complete"]
    assert report["captures"][0]["operations"][-1]["turn_number"] is None
    assert report["calls"] == []


@pytest.mark.parametrize("stage", ["observation", "completion"])
@pytest.mark.parametrize("notification", ["ok", "error", "cancelled"])
@pytest.mark.parametrize("logging_failure", [RuntimeError, asyncio.CancelledError])
def test_logging_handler_failure_cannot_change_compaction_outcome(
    monkeypatch, stage, notification, logging_failure
):
    """Even broken logging must preserve committed state and subscriber outcomes."""
    import logging

    from nooa.runtime._context_observation import _log

    agent = _seed()
    warnings, notified = [], []
    subscriber_failure = {
        "ok": None,
        "error": LookupError("subscriber failure"),
        "cancelled": asyncio.CancelledError("subscriber failure"),
    }[notification]

    class BrokenHandler(logging.Handler):
        def emit(self, record):
            """Raise from a real logging handler, not from the observer itself."""
            warnings.append(record.getMessage())
            raise logging_failure("logging failure")

    def fail():
        """Simulate an optional observer failure containing private text."""
        raise RuntimeError(SECRET)

    def observe(**kwargs):
        """Fail either before notification or in the deferred completion."""
        if stage == "observation":
            fail()
        return fail

    def notify(summary):
        """Observe the committed summary before optionally failing notification."""
        notified.append(summary.tag)
        if subscriber_failure is not None:
            raise subscriber_failure

    monkeypatch.setattr(_log, "handlers", [BrokenHandler()])
    monkeypatch.setattr(_log, "level", logging.WARNING)
    monkeypatch.setattr(_log, "propagate", False)
    monkeypatch.setattr(agent.event_manager, "_emit", notify)
    token = _observer.set(observe)
    try:
        if subscriber_failure is None:
            assert agent.events.collapse("1", "2", SECRET) == "1..2"
        else:
            with pytest.raises(type(subscriber_failure)) as raised:
                agent.events.collapse("1", "2", SECRET)
            assert raised.value is subscriber_failure
    finally:
        _observer.reset(token)
    assert agent.event_manager.get("1..2") is not None
    assert notified == ["1..2"]
    assert warnings == ["Context observer failed (RuntimeError)"]


@pytest.mark.parametrize("limited", [False, True])
@pytest.mark.parametrize("gap", [False, True])
def test_next_request_links_require_contiguous_observed_sequences(
    traced, monkeypatch, limited, gap
):
    """Reordered or missing exports cannot turn a later request into the next one."""
    import importlib

    from nooa.runtime._context_observation import observe_context

    reporter = importlib.import_module("nooa.trace_explorer.context_diagnostics")
    exporter = traced()
    agent, other = _seed(), _seed()
    with context_diagnostics():
        agent.events.get("1")
        # Even an unobserved operation on another archive could hide a request.
        other.events.get("1")
        observe_context(agent.event_manager, "request", generation_id="gen-one", turn_number=1)
        agent.events.get("2")
        observe_context(agent.event_manager, "request", generation_id="gen-one", turn_number=2)
    spans = _normalized(exporter)
    operations = {
        s["attributes"][P + "sequence"]: s for s in spans if s["name"] == "context_operation"
    }
    reordered = [operations[1], operations[3]]
    if limited:
        # Retention follows export order, so operation 2 falls outside this budget.
        budget = 4 if gap else 5
        reordered += [operations[4], operations[5], operations[2]]
        monkeypatch.setattr(
            reporter, "effective", lambda _: TruncationConfig(trace_context_max_operations=budget)
        )
    else:
        reordered += ([] if gap else [operations[2]]) + [operations[4], operations[5]]
    report = build_context_diagnostics(reordered)
    rows = {r["sequence"]: r for r in report["captures"][0]["operations"]}
    assert rows[1]["next_request_sequence"] == (None if gap else 3)
    assert rows[1]["next_logical_turn"] == (None if gap else 1)
    assert rows[4]["next_request_sequence"] == 5
    assert rows[4]["next_logical_turn"] == 2
    assert report["output_limited"] is (limited and gap)


def test_budget_cannot_link_a_read_past_a_missing_earlier_request(traced, monkeypatch):
    """Retaining read 1/request 3 before request 2 must not claim a next-call link."""
    import importlib

    from nooa.runtime._context_observation import observe_context

    reporter = importlib.import_module("nooa.trace_explorer.context_diagnostics")
    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        agent.events.get("1")
        for turn in (1, 2):
            observe_context(
                agent.event_manager, "request", generation_id="gen-one", turn_number=turn
            )
            with trace.get_tracer(__name__).start_as_current_span(
                "llm_call",
                attributes={
                    "generation.id": "gen-one",
                    "nooa.llm.turn_index": turn,
                    "nooa.llm.success": True,
                },
            ):
                pass
    spans = _normalized(exporter)
    operations = [s for s in spans if s["name"] == "context_operation"]
    reordered = [operations[0], operations[2], operations[1]] + [
        s for s in spans if s["name"] != "context_operation"
    ]
    monkeypatch.setattr(
        reporter, "effective", lambda _: TruncationConfig(trace_context_max_operations=2)
    )
    report = build_context_diagnostics(reordered)
    read, retained_request = report["captures"][0]["operations"]
    assert report["output_limited"]
    assert retained_request["logical_call_span_id"]
    assert read["next_request_sequence"] is None
    assert read["next_logical_turn"] is None and read["next_call_span_id"] is None
    monkeypatch.setattr(
        reporter, "effective", lambda _: TruncationConfig(trace_context_max_operations=3)
    )
    read = build_context_diagnostics(reordered)["captures"][0]["operations"][0]
    assert read["next_request_sequence"] == 2 and read["next_logical_turn"] == 1
    assert read["next_call_span_id"]


@pytest.mark.parametrize("export_failure", [False, True])
async def test_stalled_export_does_not_block_other_notifications_or_capture_close(
    traced, monkeypatch, export_failure
):
    """Seal in-flight exports as omitted, without holding up another archive."""
    import threading

    exporter = traced()
    first, second = _seed(), _seed()
    exporting, release, notified = threading.Event(), threading.Event(), threading.Event()
    original_export = exporter.export
    released = []

    def export(spans):
        """Hold just the first operation's synchronous I/O in its worker thread."""
        if any(s.attributes.get(P + "sequence") == 1 for s in spans):
            exporting.set()
            released.append(release.wait(timeout=10))
        return original_export(spans)

    monkeypatch.setattr(exporter, "export", export)
    if export_failure:
        original_start = trace.get_tracer(__name__).start_as_current_span

        @contextmanager
        def start_span(*args, **kwargs):
            """Raise after synchronous export so the late error path is exercised."""
            with original_start(*args, **kwargs) as span:
                yield span
            if kwargs.get("attributes", {}).get(P + "sequence") == 1:
                raise RuntimeError(SECRET)

        monkeypatch.setattr(trace.get_tracer(__name__), "start_as_current_span", start_span)

    second.event_manager.on("Summary", lambda event: notified.set())
    pending = None
    try:
        with context_diagnostics():
            capture = _observer.get()
            pending = asyncio.create_task(asyncio.to_thread(first.events.get, "1"))
            assert await asyncio.to_thread(exporting.wait, 5)
            # The second archive prepares deferred metadata before notifying.
            # A held capture lock would block here until the export's timeout.
            assert (
                await asyncio.wait_for(
                    asyncio.to_thread(second.events.collapse, "1", "2", SECRET), timeout=2
                )
                == "1..2"
            )
            assert notified.is_set() and not release.is_set()
        assert capture.closed
        assert (capture.total, capture.recorded, capture.errors) == (2, 1, 0)
        sealed = _capture(exporter)
        assert sealed["expected_operations"] == 2
        assert sealed["recorded_operations"] == sealed["omitted_operations"] == 1
        assert not sealed["metadata_complete"]
    finally:
        release.set()
        if pending is not None:
            assert (await pending).prompt == SECRET
    assert released == [True]
    assert (capture.total, capture.recorded, capture.errors) == (2, 1, 0)
    # A late span may be present, but it cannot revise the sealed scope counters.
    assert len(_capture(exporter)["operations"]) == 2
    assert not _capture(exporter)["metadata_complete"]


def test_deferred_completion_is_one_shot_and_closed_scopes_ignore_it(traced):
    """Repeated or delayed completion cannot export or count the same operation twice."""
    from nooa.runtime._context_observation import observe_context

    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        finish = observe_context(agent.event_manager, "get", defer_export=True)
        assert finish is not None
        finish()
        finish()
        late = observe_context(agent.event_manager, "get", defer_export=True)
        assert late is not None
    before = _normalized(exporter)
    late()
    assert _normalized(exporter) == before
    capture = _capture(exporter)
    assert len(capture["operations"]) == 1
    assert capture["recorded_operations"] == capture["omitted_operations"] == 1


async def test_slow_diagnostic_child_reads_precede_commit_and_do_not_lock_other_archives(
    traced, monkeypatch, notification_seed
):
    """A slow metadata lookup must precede mutation and release the capture lock."""
    import threading

    exporter = traced()
    first, second = notification_seed(), notification_seed()
    reading, release, notified = threading.Event(), threading.Event(), threading.Event()
    original_get = first.event_manager.get
    states = []

    def slow_get(tag):
        """Hold a diagnostic-only read, inspecting the archive at that boundary."""
        if tag == "1":
            states.append(
                (
                    first.event_manager._backend.get("1..2") is None,
                    original_get("1").status,
                )
            )
            reading.set()
            assert release.wait(timeout=10)
        return original_get(tag)

    monkeypatch.setattr(first.event_manager, "get", slow_get)
    second.event_manager.on("Summary", lambda event: notified.set())
    pending = None
    try:
        with context_diagnostics():
            pending = asyncio.create_task(
                asyncio.to_thread(first.events.collapse, "1", "2", SECRET)
            )
            assert await asyncio.to_thread(reading.wait, 5)
            assert (
                await asyncio.wait_for(
                    asyncio.to_thread(second.events.collapse, "1", "2", SECRET), timeout=2
                )
                == "1..2"
            )
            assert notified.is_set()
            release.set()
            assert await pending == "1..2"
    finally:
        release.set()
        if pending is not None:
            await pending
    from nooa.context_blocks import EventStatus

    assert states == [(True, EventStatus.ACTIVE)]
    capture = _capture(exporter)
    assert capture["metadata_complete"] and capture["references_complete"]
    assert all(ref["archived"] for row in capture["operations"] for ref in row["refs"])


@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
async def test_subscriber_read_export_waits_until_all_summary_and_wildcard_handlers_finish(
    traced, monkeypatch, failure, notification_seed
):
    """A subscriber's diagnostic export must not hold back later subscribers."""
    import threading

    exporter = traced()
    agent = notification_seed()
    exporting, release = threading.Event(), threading.Event()
    original_export = exporter.export
    notified = []

    def export(spans):
        """Block the subscriber read's span, not the compaction's own span."""
        if any(s.attributes.get(P + "operation") == "get" for s in spans):
            exporting.set()
            assert release.wait(timeout=10)
        return original_export(spans)

    def read(summary):
        """Return an original before optionally failing like an ordinary handler."""
        assert agent.events.get("1").prompt == SECRET
        notified.append("reader")
        if failure is not None:
            raise failure("subscriber failure")

    monkeypatch.setattr(exporter, "export", export)
    agent.event_manager.on("Summary", read)
    agent.event_manager.on("Summary", lambda event: notified.append("later"))
    agent.event_manager.on("*", lambda event: notified.append("wildcard"))
    pending = None
    try:
        with context_diagnostics():
            pending = asyncio.create_task(
                asyncio.to_thread(agent.events.collapse, "1", "2", SECRET)
            )
            assert await asyncio.to_thread(exporting.wait, 5)
            assert notified == ["reader", "later", "wildcard"]
            assert not pending.done()
            release.set()
            assert await pending == "1..2"
    finally:
        release.set()
        if pending is not None:
            await pending
    capture = _capture(exporter)
    assert capture["metadata_complete"] and capture["references_complete"]
    assert [row["operation"] for row in capture["operations"]] == ["collapse", "get"]


def test_nested_summary_notification_defers_all_diagnostic_exports(
    traced, monkeypatch, notification_seed
):
    """Inner collapse/read exports wait for outer type and wildcard callbacks too."""
    exporter = traced()
    first, second = notification_seed(), notification_seed()
    notified, at_export, child_reads = [], [], []
    original_export = exporter.export
    original_get = second.event_manager.get

    def get(tag):
        """Count required public reads separately from any diagnostic-only reads."""
        child_reads.append(tag)
        return original_get(tag)

    def export(spans):
        """Inspect the complete notification chain at every operation export."""
        if any(s.name == "context_operation" for s in spans):
            at_export.append(list(notified))
        return original_export(spans)

    def outer(summary):
        """Trigger a second archive's compaction while notifying the first."""
        second.events.collapse("1", "2", SECRET)
        first.events.get("1")

    monkeypatch.setattr(exporter, "export", export)
    monkeypatch.setattr(second.event_manager, "get", get)
    first.event_manager.on("Summary", outer)
    first.event_manager.on("Summary", lambda event: notified.append("outer"))
    first.event_manager.on("*", lambda event: notified.append("outer wildcard"))
    second.event_manager.on("Summary", lambda event: second.events.get("1"))
    second.event_manager.on("Summary", lambda event: notified.append("inner"))
    second.event_manager.on("*", lambda event: notified.append("inner wildcard"))
    with context_diagnostics():
        first.events.collapse("1", "2", SECRET)
    expected = ["inner", "inner wildcard", "outer", "outer wildcard"]
    assert notified == expected and at_export == [expected] * 4
    assert child_reads == ["1"]  # The inner subscriber's public read only.
    capture = _capture(exporter)
    assert capture["metadata_complete"] and not capture["references_complete"]
    assert capture["operations"][1]["omitted_refs"] == 2


async def test_counter_sealing_can_precede_serialized_scope_export(traced, monkeypatch):
    """Scope exit can wait on synchronous export after counters are already sealed."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    exporter = traced()
    agent = _seed()
    exporting, scope_exporting, release = threading.Event(), threading.Event(), threading.Event()
    serial = threading.Lock()
    original_export = exporter.export
    captures = []

    def export(spans):
        """Simulate an exporter that serializes the operation and scope writes."""
        if any(s.name == "context_diagnostics" for s in spans):
            scope_exporting.set()
        with serial:
            if any(s.name == "context_operation" for s in spans):
                exporting.set()
                assert release.wait(timeout=10)
            return original_export(spans)

    def run():
        """Exit the scope on a worker so synchronous I/O cannot block the test loop."""
        with ThreadPoolExecutor(max_workers=1) as pool:
            with context_diagnostics():
                captures.append(_observer.get())
                read = pool.submit(copy_context().run, agent.events.get, "1")
                assert exporting.wait(timeout=5)
            assert read.result().prompt == SECRET

    monkeypatch.setattr(exporter, "export", export)
    pending = asyncio.create_task(asyncio.to_thread(run))
    try:
        assert await asyncio.to_thread(scope_exporting.wait, 5)
        [capture] = captures
        assert capture.closed and not pending.done()
        assert (capture.total, capture.recorded, capture.errors) == (1, 0, 0)
    finally:
        release.set()
        await pending
    assert not _capture(exporter)["metadata_complete"]


def test_failed_storage_commit_does_not_export_a_successful_compaction(traced, monkeypatch):
    """Prepared metadata for an aborted mutation is omitted, never a success span."""
    exporter = traced()
    agent = _seed()
    original_set_status = agent.event_manager._backend.set_status
    mutations = []

    def fail(tag, status):
        """Commit the first child update, then fail the next archive mutation."""
        mutations.append(tag)
        if len(mutations) == 1:
            return original_set_status(tag, status)
        raise RuntimeError("storage failure")

    monkeypatch.setattr(agent.event_manager._backend, "set_status", fail)
    with context_diagnostics(), pytest.raises(RuntimeError, match="storage failure"):
        agent.events.collapse("1", "2", SECRET)
    assert not any(s["name"] == "context_operation" for s in _normalized(exporter))
    from nooa.context_blocks import EventStatus

    assert mutations == ["1", "2"]
    assert agent.event_manager.get("1").status == EventStatus.ARCHIVED
    assert agent.event_manager.get("2").status == EventStatus.ACTIVE
    capture = _capture(exporter)
    assert capture["expected_operations"] == 1
    assert capture["recorded_operations"] == 0 and capture["omitted_operations"] == 1
    assert not capture["metadata_complete"]


def test_compaction_child_identities_survive_subscriber_archive_replacement(
    traced, notification_seed
):
    """Capture original child identities before handlers can remove or reuse tags."""
    exporter = traced()
    agent = notification_seed()
    original_ids = [agent.event_manager.get(tag).id for tag in ("1", "2")]

    def replace(summary):
        """Reuse numeric tags for unrelated events during Summary notification."""
        agent.event_manager.clear()
        for _ in range(2):
            agent.event_manager.add(Task(prompt=SECRET))
        agent.events.get("1")

    agent.event_manager.on("Summary", replace)
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
    capture = _capture(exporter)
    compaction, read = capture["operations"]
    assert [ref["id"] for ref in compaction["refs"]] == original_ids
    assert read["refs"][0]["id"] not in original_ids
    assert read["observed_archived_originals"] == 0
    assert capture["metadata_complete"] and capture["references_complete"]


async def test_child_inheriting_finished_notification_exports_normally(traced):
    """A child task must not append a later read into an already drained queue."""
    exporter = traced()
    agent = _seed()
    pending = []

    async def later():
        """Run only after the synchronous notification and its export drain return."""
        from nooa.runtime._context_observation import context_exports_deferred

        await asyncio.sleep(0)
        assert not context_exports_deferred()
        agent.events.get("1")

    agent.event_manager.on("Summary", lambda event: pending.append(asyncio.create_task(later())))
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
        await asyncio.gather(*pending)
    capture = _capture(exporter)
    assert len(capture["operations"]) == 2 and capture["metadata_complete"]


@pytest.mark.parametrize("failure", [RuntimeError, asyncio.CancelledError])
def test_notification_drain_failure_preserves_body_error_and_restores_window(failure, caplog):
    """A bad completion cannot replace the body error or leave a deferral active."""
    from nooa.runtime._context_observation import _deferred_exports, defer_context_exports

    def fail():
        """Simulate a completion that fails outside the observer's own guard."""
        raise failure(SECRET)

    error = LookupError("application failure")
    with pytest.raises(LookupError) as raised, defer_context_exports(fail):
        raise error
    assert raised.value is error
    assert failure.__name__ in caplog.text and SECRET not in caplog.text
    assert _deferred_exports.get() is None
    with defer_context_exports():
        assert _deferred_exports.get() is not None
    assert _deferred_exports.get() is None


def test_notification_operation_budget_bounds_pending_exports(traced, monkeypatch):
    """The deferral window retains only completions within the capture budget."""
    import importlib

    from nooa.runtime._context_observation import _deferred_exports

    collector = importlib.import_module("nooa.tracing.context_diagnostics")
    monkeypatch.setattr(
        collector, "effective", lambda *_: TruncationConfig(trace_context_max_operations=2)
    )
    exporter = traced()
    agent = _seed()
    pending_counts = []

    def read(summary):
        """Produce many valid public returns but retain only two completions."""
        for _ in range(100):
            agent.events.get("1")
            pending_counts.append(len(_deferred_exports.get().pending))

    agent.event_manager.on("Summary", read)
    with context_diagnostics():
        agent.events.collapse("1", "2", SECRET)
    capture = _capture(exporter)
    assert max(pending_counts) == 2
    assert capture["expected_operations"] == 101
    assert capture["recorded_operations"] == 2 and capture["omitted_operations"] == 99
    assert not capture["metadata_complete"]


@pytest.mark.parametrize("parent_waits", [False, True])
@pytest.mark.parametrize("failure", [None, RuntimeError, asyncio.CancelledError])
async def test_overlapping_notification_lifetimes_keep_worker_reads_deferred(
    traced, monkeypatch, notification_seed, parent_waits, failure
):
    """Every participating notification keeps deferral alive until it finishes."""
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    exporter = traced()
    first, second = notification_seed(), notification_seed()
    started, proceed, exporting, release = (threading.Event() for _ in range(4))
    notified, workers = [], []
    original_export = exporter.export

    def export(spans):
        """Stall the worker's read only after its complete notification chain."""
        if any(s.attributes.get(P + "operation") == "get" for s in spans):
            exporting.set()
            assert release.wait(timeout=10)
        return original_export(spans)

    def read(summary):
        """Stay inside the worker notification after the parent may have returned."""
        started.set()
        assert proceed.wait(timeout=10)
        second.events.get("1")
        notified.append("reader")
        if failure is not None:
            raise failure("subscriber failure")

    monkeypatch.setattr(exporter, "export", export)
    second.event_manager.on("Summary", read)
    second.event_manager.on("Summary", lambda event: notified.append("child"))
    second.event_manager.on("*", lambda event: notified.append("child wildcard"))
    parent = None
    with ThreadPoolExecutor(max_workers=1) as pool:

        def launch(summary):
            """Propagate the active capture and notification into another thread."""
            worker = pool.submit(copy_context().run, second.events.collapse, "1", "2", SECRET)
            workers.append(worker)
            assert started.wait(timeout=5)
            if parent_waits:
                assert worker.result(timeout=5) == "1..2"

        first.event_manager.on("Summary", launch)
        first.event_manager.on("Summary", lambda event: notified.append("parent"))
        first.event_manager.on("*", lambda event: notified.append("parent wildcard"))
        try:
            with context_diagnostics():
                parent = asyncio.create_task(
                    asyncio.to_thread(first.events.collapse, "1", "2", SECRET)
                )
                assert await asyncio.to_thread(started.wait, 5)
                if not parent_waits:
                    assert await asyncio.wait_for(asyncio.shield(parent), 5) == "1..2"
                proceed.set()
                assert await asyncio.to_thread(exporting.wait, 5)
                assert set(notified) == {
                    "reader",
                    "child",
                    "child wildcard",
                    "parent",
                    "parent wildcard",
                }
                release.set()
                assert await parent == "1..2"
                assert await asyncio.to_thread(workers[0].result, 5) == "1..2"
        finally:
            proceed.set()
            release.set()
            if parent is not None:
                await parent
            for worker in workers:
                worker.result(timeout=10)
    assert _capture(exporter)["metadata_complete"]


@pytest.mark.parametrize("outer_capture", [False, True])
def test_handler_owned_capture_counts_deferred_read_as_omitted(traced, outer_capture):
    """Closing a handler-owned capture before the notification drains stays partial."""
    exporter = traced()
    agent = _seed()
    identities = {}
    returned = []
    with context_diagnostics():
        identities["outside"] = _observer.get().id
        assert agent.events.get("1").prompt == SECRET

    def inside(summary):
        """Make the same successful public read inside a shorter observation scope."""
        before = trace.get_current_span()
        with context_diagnostics():
            identities["inside"] = _observer.get().id
            returned.append(agent.events.get("1"))
        assert trace.get_current_span() is before

    agent.event_manager.on("Summary", inside)
    with context_diagnostics() if outer_capture else nullcontext():
        agent.events.collapse("1", "2", SECRET)
    from nooa.context_blocks import EventStatus

    assert len(returned) == 1 and returned[0] is not None
    assert returned[0].prompt == SECRET and returned[0].status == EventStatus.ARCHIVED
    captures = {
        c["capture_id"]: c for c in build_context_diagnostics(_normalized(exporter))["captures"]
    }
    outside, inside = (captures[identities[k]] for k in ("outside", "inside"))
    assert outside["metadata_complete"] and len(outside["operations"]) == 1
    assert inside["expected_operations"] == inside["omitted_operations"] == 1
    assert inside["recorded_operations"] == 0 and inside["operations"] == []
    assert not inside["metadata_complete"]


@pytest.mark.parametrize("outer_capture", [False, True])
async def test_handler_owned_scope_export_does_not_block_later_subscribers(
    traced, monkeypatch, outer_capture
):
    """Detach the inner span immediately, but export it after all notifications."""
    import threading
    from time import time_ns

    exporter = traced()
    agent = _seed()
    exporting, release = threading.Event(), threading.Event()
    notified, inner_ids, scope_returned = [], [], []
    original_export = exporter.export

    def export(spans):
        """Block precisely the scope span opened by the first subscriber."""
        if any(s.attributes.get(P + "capture_id") in inner_ids for s in spans):
            exporting.set()
            assert release.wait(timeout=10)
        return original_export(spans)

    def read(summary):
        """End a nested diagnostic scope without leaving its trace context attached."""
        before = trace.get_current_span()
        with context_diagnostics():
            inner_ids.append(_observer.get().id)
            assert agent.events.get("1").prompt == SECRET
        scope_returned.append(time_ns())
        assert trace.get_current_span() is before
        notified.append("reader")

    monkeypatch.setattr(exporter, "export", export)
    agent.event_manager.on("Summary", read)
    agent.event_manager.on("Summary", lambda event: notified.append("later"))
    agent.event_manager.on("*", lambda event: notified.append("wildcard"))
    pending = None
    try:
        with context_diagnostics() if outer_capture else nullcontext():
            pending = asyncio.create_task(
                asyncio.to_thread(agent.events.collapse, "1", "2", SECRET)
            )
            assert await asyncio.to_thread(exporting.wait, 5)
            assert notified == ["reader", "later", "wildcard"]
            release.set()
            assert await pending == "1..2"
    finally:
        release.set()
        if pending is not None:
            await pending
    [inner] = [
        span
        for span in exporter.get_finished_spans()
        if span.name == "context_diagnostics" and span.attributes.get(P + "capture_id") in inner_ids
    ]
    assert inner.end_time <= scope_returned[0]


def test_creation_rewrite_and_noop_have_distinct_storage_ordering(traced, monkeypatch):
    """Only creation reserves child identities before archive mutation."""
    from nooa.context_blocks import EventStatus

    exporter = traced()
    agent = _seed()
    original = _Capture._record
    observations = []

    def record(capture, **kwargs):
        """Inspect the already stored summary and child at the observation boundary."""
        stored = agent.event_manager.get("1..2")
        observations.append(
            (
                kwargs["action"],
                stored.summary_text if stored else None,
                agent.event_manager.get("1").status,
            )
        )
        return original(capture, **kwargs)

    monkeypatch.setattr(_Capture, "_record", record)
    with context_diagnostics():
        agent.events.collapse("1", "2", "first")
        agent.events.collapse("1", "2", "replacement")
        agent.events.collapse("1", "2", "replacement")
    assert observations == [
        ("create", None, EventStatus.ACTIVE),
        ("rewrite", "replacement", EventStatus.ARCHIVED),
        ("noop", "replacement", EventStatus.ARCHIVED),
    ]
    assert _capture(exporter)["metadata_complete"]


@pytest.mark.parametrize("removed", [False, True])
def test_unsuccessful_summary_update_does_not_report_a_rewrite(
    traced, notification_seed, monkeypatch, removed
):
    """A backend refusing an update preserves the API result, not a false success."""
    exporter = traced()
    agent = notification_seed()
    assert agent.events.collapse("1", "2", "original") == "1..2"
    backend = agent.event_manager._backend
    update, results = backend.update, []

    def refuse(tag, **fields):
        """Exercise a real disappearing row as well as a backend refusal."""
        if removed:
            assert backend.remove(tag)
            results.append(update(tag, **fields))
        else:
            results.append(False)
        return results[-1]

    monkeypatch.setattr(backend, "update", refuse)
    with context_diagnostics():
        assert agent.events.collapse("1", "2", "not stored") == "1..2"
    assert results == [False]
    if removed:
        assert agent.events.get("1..2") is None
    else:
        assert agent.events["1..2"].summary_text == "original"
    assert not any(row["action"] == "rewrite" for row in _capture(exporter)["operations"])


def test_events_owner_need_not_support_weak_references(traced):
    """Slotted event adapters still work with diagnostics both off and on."""
    from nooa.runtime.events import EventsApi

    class Owner:
        __slots__ = ("event_manager",)

        def __init__(self, manager):
            """Implement the event-owner protocol without a weakref slot."""
            self.event_manager = manager

    exporter = traced()
    agent = _seed()
    for enabled in (False, True):
        events = EventsApi(Owner(agent.event_manager))
        with context_diagnostics() if enabled else nullcontext():
            assert events.get("1").tag == "1"
    assert len(_capture(exporter)["operations"]) == 1


@pytest.mark.parametrize("missing", [False, True])
def test_batch_iterator_not_backing_list_defines_lookup(traced, missing):
    """One-shot custom iterators must not be re-read or assigned a false count."""

    class Iterated(list):
        def __init__(self):
            """Keep no backing items, despite exposing two lookup keys."""
            super().__init__()
            self.iterations = 0

        def __iter__(self):
            """Fail if optional observation consumes the input a second time."""
            self.iterations += 1
            assert self.iterations == 1
            return iter(["1", "missing" if missing else "2"])

    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        assert len(agent.events.get(Iterated())) == (1 if missing else 2)
        if missing:
            with pytest.raises(KeyError):
                agent.events[Iterated()]
        else:
            assert [event.tag for event in agent.events[Iterated()]] == ["1", "2"]
    rows = _capture(exporter)["operations"]
    assert len(rows) == 2
    assert all("requested_count" not in row for row in rows)
    assert rows[-1]["status"] == ("error" if missing else "ok")


@pytest.mark.parametrize("middleware", [False, True])
async def test_request_observation_is_outside_llm_call_timer(traced, monkeypatch, middleware):
    """A stalled synchronous observer cannot inflate the model-call timer."""
    import nooa.runtime.actor as actor
    from nooa.llm_types import LLMResponse
    from nooa.runtime.harness_metrics import HarnessMetrics
    from nooa.strategies.predict import PredictStrategy

    exporter = traced()
    real_timer = HarnessMetrics.timer
    real_observe = actor.observe_context
    timing, observed = [], []

    @contextmanager
    def timer(metrics, name):
        """Mark the actual timing interval without a wall-clock threshold."""
        with real_timer(metrics, name):
            if name == "time_llm_call":
                timing.append(name)
            try:
                yield
            finally:
                if name == "time_llm_call":
                    timing.remove(name)

    def observe(*args, **kwargs):
        """Synchronous export belongs before both possible dispatch paths."""
        observed.append(list(timing))
        return real_observe(*args, **kwargs)

    class Prediction(Agent):
        @strategy(PredictStrategy())
        async def predict(self) -> int:
            """Produce a deterministic result through the real runtime."""
            ...

    monkeypatch.setattr(HarnessMetrics, "timer", timer)
    monkeypatch.setattr(actor, "observe_context", observe)
    agent = Prediction(llm=FakeLLMClient([LLMResponse(content="7")], strict_exhaustion=True))
    if middleware:

        async def passthrough(ctx, nxt):
            """Keep middleware active without changing the response."""
            return await nxt(ctx)

        agent.event_manager.intercept("llm_call", passthrough)
    try:
        with context_diagnostics():
            assert await agent.predict() == 7
        assert observed == [[]]
        assert len(_capture(exporter)["operations"]) == 1
    finally:
        await agent.aclose()


def test_unsampled_handler_scopes_do_not_accumulate_export_completions(traced, monkeypatch):
    """A nonrecording tracer stays a no-op even inside a notification window."""
    from nooa.runtime._context_observation import _deferred_exports

    exporter = traced(sampler=ALWAYS_OFF)
    import nooa.runtime._context_observation as observation

    monkeypatch.setattr(observation, "_MAX_DEFERRED_SCOPES", 2)
    original_tracer = trace.get_tracer
    attempted = []

    def get_tracer(*args, **kwargs):
        """Nonrecording scopes must refund admission rather than exhaust the cap."""
        attempted.append(1)
        return original_tracer(*args, **kwargs)

    monkeypatch.setattr(trace, "get_tracer", get_tracer)
    agent = _seed()
    pending_counts = []

    def read(summary):
        """Repeatedly enter nonrecording scopes without retaining no-op endings."""
        for _ in range(100):
            with context_diagnostics():
                assert _observer.get() is None
                assert agent.events.get("1") is not None
            pending_counts.append(len(_deferred_exports.get().pending))

    agent.event_manager.on("Summary", read)
    agent.events.collapse("1", "2", SECRET)
    assert pending_counts == [0] * 100
    assert len(attempted) == 100
    assert _normalized(exporter) == []


@pytest.mark.parametrize("read", [False, True])
@pytest.mark.parametrize("outer_capture", [False, True])
def test_handler_scope_admission_bounds_empty_and_nonempty_scopes(
    traced, monkeypatch, read, outer_capture
):
    """Refused scopes still run their bodies, without synchronous export or spillover."""
    import nooa.runtime._context_observation as observation

    monkeypatch.setattr(observation, "_MAX_DEFERRED_SCOPES", 2, raising=False)
    exporter = traced()
    agent = _seed()
    body_captures, results, notified, at_export = [], [], [], []
    original_export = exporter.export

    def export(spans):
        """Any scope export must wait for every subscriber, including wildcard."""
        at_export.append(list(notified))
        return original_export(spans)

    def scopes(summary):
        """Open many independent scopes, including ones with no observations."""
        for _ in range(100):
            with context_diagnostics():
                capture = _observer.get()
                body_captures.append(capture.id if capture else None)
                if read:
                    results.append(agent.events.get("1"))
        notified.append("scopes")

    monkeypatch.setattr(exporter, "export", export)
    agent.event_manager.on("Summary", scopes)
    agent.event_manager.on("Summary", lambda event: notified.append("later"))
    agent.event_manager.on("*", lambda event: notified.append("wildcard"))
    with context_diagnostics() if outer_capture else nullcontext():
        agent.events.collapse("1", "2", SECRET)
    assert len(body_captures) == 100
    assert len({value for value in body_captures if value is not None}) == 2
    assert body_captures[2:] == [None] * 98
    assert len(results) == (100 if read else 0)
    assert all(result is not None and result.prompt == SECRET for result in results)
    assert at_export and all(row == ["scopes", "later", "wildcard"] for row in at_export)
    assert _observer.get() is None


def test_batch_reads_do_not_call_list_subclass_len(traced):
    """Diagnostic metadata must not change batch returns or missing-key errors."""

    class BadLen(list):
        def __len__(self):
            raise RuntimeError("length unavailable")

    agent = _seed()
    for active in (False, True):
        from contextlib import nullcontext

        with context_diagnostics() if active else nullcontext():
            assert [event.tag for event in agent.events.get(BadLen(["1", "2"]))] == ["1", "2"]
            assert [event.tag for event in agent.events[BadLen(["1", "2"])]] == ["1", "2"]
            with pytest.raises(KeyError):
                agent.events[BadLen(["1", "missing"])]


def test_agent_limits_apply_to_reads_outside_agent_methods(traced):
    """An archive read resolves the observed owner's config, not ambient defaults."""
    exporter = traced()
    agent = Agent(llm=FakeLLMClient([]), truncation=TruncationConfig(trace_context_max_refs=1))
    for _ in range(2):
        agent.event_manager.add(Task(prompt=SECRET))
    with context_diagnostics():
        agent.events.get(["1", "2"])
    [operation] = _capture(exporter)["operations"]
    assert operation["omitted_refs"] == 1


def test_nonrecording_nested_scope_does_not_capture_in_parent(traced, monkeypatch):
    """A dropped nested span still isolates its body from the outer capture."""
    from opentelemetry.sdk.trace.sampling import ALWAYS_OFF

    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        original = trace.get_tracer
        dropped = TracerProvider(sampler=ALWAYS_OFF, shutdown_on_exit=False)
        monkeypatch.setattr(trace, "get_tracer", lambda *a, **kw: dropped.get_tracer("dropped"))
        with context_diagnostics():
            agent.events.get("1")
        monkeypatch.setattr(trace, "get_tracer", original)
        agent.events.get("2")
    assert _capture(exporter)["expected_operations"] == 1
    dropped.shutdown()


@pytest.mark.parametrize("weak_owner", [False, True])
def test_an_adapter_cannot_replace_the_agents_diagnostic_owner(traced, weak_owner):
    from nooa.runtime.events import EventsApi

    class Slotted:
        __slots__ = ("event_manager",)

    class WeakOwner:
        pass

    exporter = traced()
    agent = Agent(llm=FakeLLMClient([]), truncation=TruncationConfig(trace_context_max_refs=1))
    for _ in range(2):
        agent.event_manager.add(Task(prompt=SECRET))
    owner = WeakOwner() if weak_owner else Slotted()
    owner.event_manager = agent.event_manager
    wrapper = EventsApi(owner)
    assert wrapper._manager is agent.event_manager
    with context_diagnostics():
        agent.events.get(["1", "2"])
    assert _capture(exporter)["operations"][0]["omitted_refs"] == 1
    assert agent.event_manager._diagnostic_owner() is agent


def test_disappearing_exact_range_summary_does_not_poison_the_report(traced, monkeypatch):
    exporter = traced()
    agent = _seed()
    agent.event_manager.collapse("1", "2", SECRET)
    backend = agent.event_manager._backend
    original_get, reads = backend.get, []

    def get(tag):
        if tag == "1..2":
            reads.append(tag)
            if len(reads) == 2:
                backend.remove(tag)
        return original_get(tag)

    monkeypatch.setattr(backend, "get", get)
    with context_diagnostics():
        assert agent.event_manager.collapse("1", "2") == "1..2"
    assert len(reads) == 2
    assert _capture(exporter)["operations"] == []


@pytest.mark.parametrize("refused_tag", ["1", "2"])
def test_false_child_status_write_keeps_compaction_metadata_partial(
    traced, monkeypatch, refused_tag
):
    exporter = traced()
    agent = _seed()
    backend = agent.event_manager._backend
    original = backend.set_status

    def set_status(tag, status):
        return False if tag == refused_tag else original(tag, status)

    monkeypatch.setattr(backend, "set_status", set_status)
    with context_diagnostics():
        assert agent.event_manager.collapse("1", "2", SECRET) == "1..2"
    capture = _capture(exporter)
    assert capture["operations"] == []
    assert capture["expected_operations"] == 1
    assert capture["omitted_operations"] == 1 and not capture["metadata_complete"]


@pytest.mark.parametrize("success", [None, 0, "true"])
def test_damaged_matching_calls_still_make_the_link_ambiguous(traced, success):
    spans = _with_request(traced)
    damaged = copy.deepcopy(next(s for s in spans if s["name"] == "llm_call"))
    damaged["span_id"] = "f" * 16
    if success is None:
        damaged["attributes"].pop("nooa.llm.success")
    else:
        damaged["attributes"]["nooa.llm.success"] = success
    report = build_context_diagnostics([*spans, damaged])
    assert report["calls"] == []
    assert all(row["next_call_span_id"] is None for row in report["captures"][0]["operations"])
    only_damaged = [s for s in spans if s["name"] != "llm_call"] + [damaged]
    assert build_context_diagnostics(only_damaged)["calls"] == []


def test_text_report_displays_capture_and_compaction_omissions(traced):
    exporter = traced()
    agent = Agent(
        llm=FakeLLMClient([]),
        truncation=TruncationConfig(trace_context_max_refs=1, trace_context_max_operations=1),
    )
    for _ in range(3):
        agent.event_manager.add(Task(prompt=SECRET))
    with context_diagnostics():
        agent.events.collapse("1", "3", SECRET)
        agent.events.get("1")
        agent.events.get("2")
    report = build_context_diagnostics(_normalized(exporter))
    text = format_context_diagnostics(report)
    assert "omitted operations 2" in text
    assert "observer errors 0" in text
    assert "2 omitted refs" in text


@pytest.mark.parametrize("replace", [False, True])
def test_backend_replacement_starts_a_new_archive_identity(traced, replace):
    from nooa.runtime._context_observation import observe_context
    from nooa.storage import InMemoryStorageManager

    exporter = traced()
    agent = _seed()
    with context_diagnostics():
        agent.events.get("1")
        replacement = InMemoryStorageManager()
        agent.event_manager.set_backend(
            replacement.event_backend if replace else agent.event_manager._backend
        )
        if replace:
            agent.event_manager.add(Task(prompt="a different archive"))
        observe_context(agent.event_manager, "request", generation_id="generation", turn_number=1)
    read, request = _capture(exporter)["operations"]
    assert (read["manager_id"] != request["manager_id"]) is replace
    assert read["next_request_sequence"] == (None if replace else 2)


def test_capture_accounting_is_local_to_its_starting_session(traced):
    from nooa.tracing._session import session_scope

    exporter = traced()
    agent = _seed()
    with session_scope("capture-A"):
        with context_diagnostics():
            agent.events.get("1")
            with session_scope("capture-B"):
                agent.events.get("2")
            agent.events.get("3")
        capture = _capture(exporter)
        assert capture["expected_operations"] == 2
        assert [r["refs"][0]["tag"] for r in capture["operations"]] == ["1", "3"]


@pytest.mark.parametrize("middleware", [False, True])
async def test_recovery_diagnostic_cost_is_excluded_but_archive_work_is_timed(
    traced, monkeypatch, middleware
):
    import time

    from nooa.runtime.actor import ActorRuntime
    from nooa.runtime.harness_metrics import HarnessMetrics

    clock, durations, collections, exports = [0.0], [], [], []
    real_record, real_timer = _Capture._record, HarnessMetrics.timer
    real_archive = ActorRuntime._archive_on_context_error

    def record(self, **kwargs):
        clock[0] += 11.0
        collections.append(kwargs["operation"])
        return real_record(self, **kwargs)

    def archive(self, *args, **kwargs):
        clock[0] += 5.0
        return real_archive(self, *args, **kwargs)

    @contextmanager
    def timer(metrics, name):
        previous = metrics.time_llm_call.total_s
        with real_timer(metrics, name):
            yield
        if name == "time_llm_call":
            durations.append(metrics.time_llm_call.total_s - previous)

    def timed_traced(**kwargs):
        exporter = traced(**kwargs)
        original = exporter.export

        def export(spans):
            if any(s.name == "context_operation" for s in spans):
                clock[0] += 23.0
                exports.append(True)
            return original(spans)

        monkeypatch.setattr(exporter, "export", export)
        return exporter

    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(_Capture, "_record", record)
    monkeypatch.setattr(ActorRuntime, "_archive_on_context_error", archive)
    monkeypatch.setattr(HarnessMetrics, "timer", timer)
    await test_context_window_recovery_has_one_pre_middleware_logical_request(
        timed_traced, middleware
    )
    assert collections == ["request", "collapse"] and len(exports) == 2
    assert durations == pytest.approx([5.0], abs=1e-10)


@pytest.mark.parametrize("span_id", [None, "", "short", [], 123, "g" * 16, "0" * 16])
@pytest.mark.parametrize("valid_sibling", [False, True])
def test_invalid_call_identity_keeps_the_report_and_join_unknown(traced, span_id, valid_sibling):
    spans = _with_request(traced)
    damaged = copy.deepcopy(next(s for s in spans if s["name"] == "llm_call"))
    damaged["span_id"] = span_id
    if not valid_sibling:
        spans = [s for s in spans if s["name"] != "llm_call"]
    report = build_context_diagnostics([*spans, damaged])
    assert report["calls"] == []
    assert all(r["next_call_span_id"] is None for r in report["captures"][0]["operations"])


@pytest.mark.parametrize("initial, assigned", [("A", "B"), ("A", None), (None, "B")])
@pytest.mark.parametrize("recording", [False, True])
@pytest.mark.parametrize("body_error", [False, True])
def test_persistent_session_assignment_survives_scope_exit(
    traced, initial, assigned, recording, body_error
):
    from nooa.tracing import get_session, set_session
    from nooa.tracing._session import session_scope

    traced(sampler=None if recording else ALWAYS_OFF)
    with session_scope(initial):
        with (
            pytest.raises(RuntimeError, match="application failure")
            if body_error
            else nullcontext()
        ):
            with context_diagnostics():
                set_session(assigned)
                if body_error:
                    raise RuntimeError("application failure")
        assert get_session() == assigned


@pytest.mark.parametrize("operation", ["get", "get-list", "index", "index-list", "query"])
def test_read_overlapping_backend_replacement_is_omitted(traced, monkeypatch, operation):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from nooa.runtime._context_observation import observe_context
    from nooa.storage import InMemoryStorageManager

    exporter = traced()
    agent = _seed()
    backend = agent.event_manager._backend
    started, release = threading.Event(), threading.Event()
    method = "all_events" if operation == "query" else "get"
    original = getattr(backend, method)

    def blocked(*args, **kwargs):
        result = original(*args, **kwargs)
        if method == "all_events":
            result = list(result)
        started.set()
        assert release.wait(timeout=5)
        return result

    monkeypatch.setattr(backend, method, blocked)

    def read():
        if operation == "get":
            return agent.events.get("1")
        if operation == "get-list":
            return agent.events.get(["1"])
        if operation == "index":
            return agent.events["1"]
        if operation == "index-list":
            return agent.events[["1"]]
        return agent.events.query(limit=1)

    with context_diagnostics(), ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(copy_context().run, read)
        try:
            assert started.wait(timeout=5)
            replacement = InMemoryStorageManager()
            agent.event_manager.set_backend(replacement.event_backend)
            agent.event_manager.add(Task(prompt="new archive"))
        finally:
            release.set()
        returned = future.result(timeout=5)
        event = returned[0] if isinstance(returned, list) else returned
        assert event.prompt == SECRET
        observe_context(agent.event_manager, "request", generation_id="new-backend", turn_number=1)
    capture = _capture(exporter)
    assert [r["operation"] for r in capture["operations"]] == ["request"]
    assert capture["expected_operations"] == 2 and capture["omitted_operations"] == 1
    assert not capture["metadata_complete"]


@pytest.mark.parametrize("dispatch", ["inline", "thread", "task"])
async def test_awaited_worker_observation_is_excluded_from_call_timer(
    traced, monkeypatch, dispatch
):
    import time

    from nooa.llm_types import LLMResponse
    from nooa.runtime.harness_metrics import HarnessMetrics
    from nooa.strategies.predict import PredictStrategy

    clock, durations = [0.0], []
    real_record, real_timer = _Capture._record, HarnessMetrics.timer
    exporter = traced()
    real_export = exporter.export

    def record(self, **kwargs):
        clock[0] += 11.0
        return real_record(self, **kwargs)

    def export(spans):
        if any(s.name == "context_operation" for s in spans):
            clock[0] += 23.0
        return real_export(spans)

    @contextmanager
    def timer(metrics, name):
        before = metrics.time_llm_call.total_s
        with real_timer(metrics, name):
            yield
        if name == "time_llm_call":
            durations.append(metrics.time_llm_call.total_s - before)

    class Prediction(Agent):
        @strategy(PredictStrategy())
        async def predict(self) -> int: ...

    agent = Prediction(llm=FakeLLMClient([LLMResponse(content="7")], strict_exhaustion=True))
    agent.event_manager.add(Task(prompt=SECRET))

    async def middleware(ctx, nxt):
        if dispatch == "thread":
            await asyncio.to_thread(agent.events.get, "1")
        elif dispatch == "task":

            async def read():
                agent.events.get("1")

            await asyncio.create_task(read())
        else:
            agent.events.get("1")
        clock[0] += 5.0
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", middleware)
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(_Capture, "_record", record)
    monkeypatch.setattr(exporter, "export", export)
    monkeypatch.setattr(HarnessMetrics, "timer", timer)
    try:
        with context_diagnostics():
            assert await agent.predict() == 7
        assert durations == pytest.approx([5.0], abs=1e-10)
    finally:
        await agent.aclose()


def test_overlapping_worker_diagnostics_are_excluded_once(traced, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from nooa.runtime._context_observation import _measure_context_observation
    from nooa.runtime.harness_metrics import HarnessMetrics

    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    metrics = HarnessMetrics()
    ready = [threading.Event(), threading.Event()]
    release = [threading.Event(), threading.Event()]
    done = [threading.Event(), threading.Event()]

    def worker(index):
        try:
            with _measure_context_observation():
                ready[index].set()
                assert release[index].wait(timeout=5)
        finally:
            done[index].set()

    with ThreadPoolExecutor(max_workers=2) as pool:
        with metrics.timer("time_llm_call"):
            first = pool.submit(copy_context().run, worker, 0)
            second = None
            try:
                assert ready[0].wait(timeout=5)
                clock[0] = 1.0
                second = pool.submit(copy_context().run, worker, 1)
                assert ready[1].wait(timeout=5)
                clock[0] = 3.0
                release[0].set()
                assert done[0].wait(timeout=5)
                clock[0] = 5.0
                release[1].set()
                assert done[1].wait(timeout=5)
                clock[0] = 8.0
            finally:
                for event in release:
                    event.set()
                first.result(timeout=5)
                if second is not None:
                    second.result(timeout=5)
    assert metrics.time_llm_call.samples == [3.0]


def test_nested_call_timers_exclude_the_same_observation_once_each(monkeypatch):
    import time

    from nooa.runtime._context_observation import _measure_context_observation
    from nooa.runtime.harness_metrics import HarnessMetrics

    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    outer, inner = HarnessMetrics(), HarnessMetrics()
    with outer.timer("time_llm_call"):
        clock[0] += 1.0
        with inner.timer("time_llm_call"):
            with _measure_context_observation():
                with _measure_context_observation():
                    clock[0] += 2.0
            clock[0] += 5.0
        clock[0] += 7.0
    assert inner.time_llm_call.samples == [5.0]
    assert outer.time_llm_call.samples == [13.0]


def test_worker_finishing_after_call_close_cannot_change_its_timing(monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor
    from contextvars import copy_context

    from nooa.runtime._context_observation import _measure_context_observation
    from nooa.runtime.harness_metrics import HarnessMetrics

    clock = [0.0]
    monkeypatch.setattr(time, "perf_counter", lambda: clock[0])
    metrics = HarnessMetrics()
    ready, release = threading.Event(), threading.Event()

    def worker():
        with _measure_context_observation():
            ready.set()
            assert release.wait(timeout=5)

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            with metrics.timer("time_llm_call"):
                future = pool.submit(copy_context().run, worker)
                assert ready.wait(timeout=5)
                clock[0] = 3.0
            assert metrics.time_llm_call.samples == [0.0]
            clock[0] = 8.0
        finally:
            release.set()
        future.result(timeout=5)
    with metrics.timer("time_llm_call"):
        clock[0] += 4.0
    assert metrics.time_llm_call.samples == [0.0, 4.0]


@pytest.mark.parametrize("rewrite", [False, True])
def test_existing_summary_omits_unverified_historical_children(traced, rewrite):
    from nooa.context_blocks import EventStatus

    exporter = traced()
    agent = _seed()
    agent.event_manager.collapse("1", "2", "initial")
    assert agent.event_manager._backend.set_status("1", EventStatus.ACTIVE)
    with context_diagnostics():
        agent.event_manager.collapse("1", "2", "updated" if rewrite else None)
    [row] = _capture(exporter)["operations"]
    assert row["action"] == ("rewrite" if rewrite else "noop")
    assert row["refs"] == [] and row["omitted_refs"] == 2


def test_archive_identity_uses_the_checked_read_epoch(traced, monkeypatch):
    from nooa.runtime._context_observation import observe_context
    from nooa.runtime.event_manager import EventManager
    from nooa.storage import InMemoryStorageManager

    exporter = traced()
    agent = _seed()
    manager = agent.event_manager
    replacement = InMemoryStorageManager()
    original = EventManager.__getattribute__
    state = {"armed": False, "reads": 0}

    def getattribute(self, name):
        value = original(self, name)
        if self is manager and name == "_diagnostic_archive" and state["armed"]:
            state["reads"] += 1
            if state["reads"] == 2:
                state["armed"] = False
                self.set_backend(replacement.event_backend)
        return value

    monkeypatch.setattr(EventManager, "__getattribute__", getattribute)
    with context_diagnostics():
        agent.events.get("1")
        state["armed"] = True
        agent.events.get("1")
        assert state["reads"] == 2
        observe_context(manager, "request", generation_id="after-epoch-check", turn_number=1)
    capture = _capture(exporter)
    first, request = capture["operations"]
    assert first["manager_id"] != request["manager_id"]
    assert first["next_request_sequence"] is None
    assert capture["expected_operations"] == 3 and capture["omitted_operations"] == 1


@pytest.mark.parametrize("second_request", [False, True])
@pytest.mark.parametrize("field", ["generation.id", "nooa.llm.turn_index"])
def test_one_call_span_identity_cannot_belong_to_two_logical_keys(traced, second_request, field):
    spans = _with_request(traced)
    call = copy.deepcopy(next(s for s in spans if s["name"] == "llm_call"))
    call["attributes"][field] = (
        "other-generation" if field == "generation.id" else call["attributes"][field] + 1
    )
    spans.append(call)
    if second_request:
        request = copy.deepcopy(
            next(s for s in spans if s["attributes"].get(P + "operation") == "request")
        )
        request["span_id"] = "e" * 16
        attrs = request["attributes"]
        attrs[field] = call["attributes"][field]
        attrs[P + "sequence"] = 1 + max(s["attributes"].get(P + "sequence", 0) for s in spans)
        attrs[P + "digest"] = metadata_digest(
            {
                k: v
                for k, v in attrs.items()
                if (k.startswith(P) and k != P + "digest")
                or k in ("generation.id", "nooa.llm.turn_index")
            }
        )
        spans.append(request)
        scope = next(s for s in spans if s["name"] == "context_diagnostics")
        scope["attributes"][P + "expected_operations"] += 1
        scope["attributes"][P + "recorded_operations"] += 1
    report = build_context_diagnostics(spans)
    assert report["calls"] == []
    assert all(row["next_call_span_id"] is None for row in report["captures"][0]["operations"])


@pytest.mark.parametrize("rewrite", [False, True])
def test_existing_summary_collection_cannot_cross_an_archive_swap(
    traced, notification_seed, monkeypatch, rewrite
):
    from nooa.storage import InMemoryStorageManager

    exporter = traced()
    agent = notification_seed()
    manager = agent.event_manager
    manager.collapse("1", "2", "initial")
    other = InMemoryStorageManager()
    from nooa.runtime.event_manager import EventManager

    other_manager = EventManager(other.event_backend)
    for _ in range(2):
        other_manager.add(Task(prompt="other archive"))
    original = _Capture._record
    swapped = []

    def record(capture, **kwargs):
        if not swapped:
            swapped.append(True)
            manager.set_backend(other.event_backend)
        return original(capture, **kwargs)

    monkeypatch.setattr(_Capture, "_record", record)
    with context_diagnostics():
        assert manager.collapse("1", "2", "updated" if rewrite else None) == "1..2"
    capture = _capture(exporter)
    assert swapped and capture["operations"] == []
    assert capture["expected_operations"] == capture["omitted_operations"] == 1


def test_compaction_references_require_the_identity_that_was_actually_archived(
    traced, notification_seed, monkeypatch
):
    from nooa.context_blocks import EventStatus
    from nooa.events import Summary

    exporter = traced()
    agent = notification_seed()
    manager = agent.event_manager
    manager.collapse("1", "2", "initial")
    old = manager.get("1..2")
    third_id = manager.get("3").id
    backend = manager._backend
    original = backend.set_status
    replacement = []

    def set_status(tag, status):
        if tag == "1..2" and not replacement:
            assert backend.remove(tag)
            new = Summary(
                source_call_ids=[],
                summary_tag=tag,
                replaced_range=(1, 2),
                children_tags=[],
                summary_text="replacement",
            )
            manager.add(new)
            replacement.append(new)
        return original(tag, status)

    monkeypatch.setattr(backend, "set_status", set_status)
    with context_diagnostics():
        assert manager.collapse("1", "3", "outer") == "1..3"
    [row] = _capture(exporter)["operations"]
    assert {ref["id"] for ref in row["refs"]} == {third_id}
    assert old.id not in {ref["id"] for ref in row["refs"]}
    assert row["omitted_refs"] == 1
    assert backend.get("1..2").status == EventStatus.ARCHIVED


@pytest.mark.parametrize("shape", ["parent", "attributes", "clear"])
@pytest.mark.parametrize("body_error", [False, True])
def test_persistent_trace_attachment_survives_diagnostic_scope(traced, shape, body_error):
    from opentelemetry import context as otel_context

    from nooa.tracing import attach_trace_context, capture_trace_context, get_session
    from nooa.tracing._session import get_span_attributes, session_scope

    traced()
    tracer = trace.get_tracer("attachment-test")
    parent = tracer.start_span("persistent-parent")
    with session_scope("B"):
        captured = trace.set_span_in_context(parent, otel_context.get_current())
    try:
        with session_scope("A"):
            previous = trace.get_current_span()
            with (
                pytest.raises(RuntimeError, match="application failure")
                if body_error
                else nullcontext()
            ):
                with context_diagnostics():
                    target = (
                        capture_trace_context()
                        if shape == "attributes"
                        else captured
                        if shape == "parent"
                        else otel_context.Context()
                    )
                    attach_trace_context(target, attributes={"application": "retained"})
                    if body_error:
                        raise RuntimeError("application failure")
            assert get_span_attributes()["application"] == "retained"
            if shape == "parent":
                assert trace.get_current_span() is parent and get_session() == "B"
            elif shape == "attributes":
                assert trace.get_current_span() is previous and get_session() == "A"
            else:
                assert not trace.get_current_span().get_span_context().is_valid
                assert get_session() is None
    finally:
        parent.end()


def test_custom_backend_without_write_receipts_keeps_compaction_and_omits_refs(traced):
    from nooa.runtime.event_backend import InMemoryBackend

    class CustomBackend(InMemoryBackend):
        def set_status(self, tag, status):
            event = self.get(tag)
            if event is None:
                return False
            event.status = status
            return True

    exporter = traced()
    agent = _seed(backend=CustomBackend())
    with context_diagnostics():
        assert agent.event_manager.collapse("1", "2", "summary") == "1..2"
    [row] = _capture(exporter)["operations"]
    assert row["refs"] == [] and row["omitted_refs"] == 2
    assert agent.event_manager.get("1").status.value == "archived"
    assert agent.event_manager.get("1..2").summary_text == "summary"


@pytest.mark.parametrize("failure", ["old-sqlite", "execute"])
def test_sqlite_receipt_unavailable_preserves_the_original_write(
    traced, tmp_path, monkeypatch, failure
):
    import sqlite3

    from nooa.storage.sqlite import SQLiteStorageManager

    if failure != "old-sqlite" and sqlite3.sqlite_version_info < (3, 35, 0):
        pytest.skip("Native SQLite has no RETURNING support")
    exporter = traced()
    store = SQLiteStorageManager(tmp_path / "receipt.sqlite3")
    backend = store.event_backend
    agent = _seed(backend=backend)
    original = backend._conn
    refused = []

    class Connection:
        recording = False

        def execute(self, sql, *args):
            self.recording = " RETURNING " in sql
            if self.recording and failure == "execute":
                refused.append(sql)
                error = sqlite3.OperationalError('near "RETURNING": syntax error')
                error.sqlite_errorcode = sqlite3.SQLITE_ERROR
                raise error
            return original.execute(sql, *args)

        def __enter__(self):
            original.__enter__()
            return self

        def __exit__(self, kind, value, traceback):
            return original.__exit__(kind, value, traceback)

    try:
        if failure == "old-sqlite":
            monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 34, 0))
        else:
            monkeypatch.setattr(backend, "_conn", Connection())
        with context_diagnostics():
            assert agent.event_manager.collapse("1", "2", "summary") == "1..2"
        [row] = _capture(exporter)["operations"]
        assert row["refs"] == [] and row["omitted_refs"] == 2
        assert backend.get("1").status.value == backend.get("2").status.value == "archived"
        assert backend.get("1..2").summary_text == "summary"
        assert bool(refused) == (failure != "old-sqlite")
    finally:
        monkeypatch.setattr(backend, "_conn", original)
        store.close()


def test_rewrite_requires_the_identity_confirmed_by_its_write(
    traced, notification_seed, monkeypatch
):
    from nooa.events import Summary

    exporter = traced()
    agent = notification_seed()
    manager = agent.event_manager
    manager.collapse("1", "2", "initial")
    backend = manager._backend
    original = backend.update
    replacement = []

    def update(tag, **fields):
        if tag == "1..2" and not replacement:
            assert backend.remove(tag)
            event = Summary(
                source_call_ids=[],
                summary_tag=tag,
                replaced_range=(1, 2),
                children_tags=[],
                summary_text="successor",
            )
            event.tag = tag
            backend.store(tag, event)
            replacement.append(event)
        return original(tag, **fields)

    monkeypatch.setattr(backend, "update", update)
    with context_diagnostics():
        assert manager.collapse("1", "2", "updated") == "1..2"
    assert backend.get("1..2").summary_text == "updated"
    capture = _capture(exporter)
    assert capture["operations"] == []
    assert capture["expected_operations"] == capture["omitted_operations"] == 1


def test_nested_scope_after_handoff_uses_ambient_parent_over_cached_cell(traced):
    from opentelemetry import context as otel_context

    from nooa.tracing import attach_trace_context
    from nooa.tracing._hooks_impl import _current_code_execution

    exporter = traced()
    agent = _seed()
    other = trace.get_tracer(__name__).start_span("other-root", context=otel_context.Context())
    restore_token = otel_context.attach(otel_context.get_current())
    try:
        with context_diagnostics():
            token = _current_code_execution.set((trace.get_current_span(), None))
            try:
                attach_trace_context(trace.set_span_in_context(other, otel_context.get_current()))
                assert agent.events.get("1")
                with context_diagnostics():
                    assert agent.events.get("1")
            finally:
                _current_code_execution.reset(token)
        captures = build_context_diagnostics(_normalized(exporter))["captures"]
        assert len(captures) == 2
        outer = next(
            c
            for c in captures
            if c["trace_id"] != format(other.get_span_context().trace_id, "032x")
        )
        inner = next(c for c in captures if c is not outer)
        assert outer["expected_operations"] == outer["omitted_operations"] == 1
        assert len(inner["operations"]) == 1 and inner["metadata_complete"]
    finally:
        other.end()
        otel_context.detach(restore_token)


@pytest.mark.parametrize("conflict", [False, True])
@pytest.mark.parametrize("field", ["trace_id", "span_id", "both"])
def test_call_physical_identity_is_case_insensitive(traced, conflict, field):
    spans = _with_request(traced)
    for span in spans:
        span["trace_id"] = "a" * 32
    call = next(s for s in spans if s["name"] == "llm_call")
    call["span_id"] = "abcdef0123456789"
    target = copy.deepcopy(call) if conflict else call
    if field in ("trace_id", "both"):
        target["trace_id"] = target["trace_id"].upper()
    if field in ("span_id", "both"):
        target["span_id"] = target["span_id"].upper()
    if conflict:
        target["name"] = "code_execution"
        spans.append(target)
    report = build_context_diagnostics(spans)
    assert bool(report["calls"]) is not conflict


@pytest.mark.parametrize("mode", ["off", "old-sqlite", "syntax"])
def test_plain_sqlite_status_write_closes_count_changes_cursor(tmp_path, monkeypatch, mode):
    import sqlite3

    from nooa.context_blocks import EventStatus
    from nooa.runtime._context_observation import _watch_event_write
    from nooa.storage.sqlite import SQLiteStorageManager

    store = SQLiteStorageManager(tmp_path / "count-changes.sqlite3")
    try:
        backend = store.event_backend
        agent = _seed(backend=backend)
        original = backend._conn
        backend._conn.execute("PRAGMA count_changes=ON").close()
        if mode == "old-sqlite":
            monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 34, 0))
        if mode == "syntax":
            if sqlite3.sqlite_version_info < (3, 35, 0):
                pytest.skip("Native SQLite has no RETURNING support")

            class Connection:
                def execute(self, sql, *args):
                    if " RETURNING " in sql:
                        error = sqlite3.OperationalError('near "RETURNING": syntax error')
                        error.sqlite_errorcode = sqlite3.SQLITE_ERROR
                        raise error
                    return original.execute(sql, *args)

                def __enter__(self):
                    original.__enter__()
                    return self

                def __exit__(self, kind, value, tb):
                    return original.__exit__(kind, value, tb)

            monkeypatch.setattr(backend, "_conn", Connection())
        if mode == "off":
            assert backend.set_status("1", EventStatus.ARCHIVED)
        else:
            with _watch_event_write(backend, "1", agent.event_manager.get("1").id) as receipt:
                assert backend.set_status("1", EventStatus.ARCHIVED)
            assert receipt is not None and not receipt.confirmed
        assert agent.event_manager.get("1").status == EventStatus.ARCHIVED
    finally:
        if "original" in locals():
            monkeypatch.setattr(backend, "_conn", original)
        store.close()


@pytest.mark.parametrize("backend_kind", ["custom", "old-sqlite"])
def test_unconfirmed_rewrite_keeps_core_update_and_counts_omission(
    traced, tmp_path, monkeypatch, backend_kind
):
    import sqlite3

    from nooa.storage.sqlite import SQLiteStorageManager

    exporter = traced()
    store = (
        SQLiteStorageManager(tmp_path / "old-update.sqlite3")
        if backend_kind == "old-sqlite"
        else None
    )
    try:
        agent = _seed(backend=store.event_backend if store is not None else None)
        manager = agent.event_manager
        manager.collapse("1", "2", "initial")
        if store is not None:
            monkeypatch.setattr(sqlite3, "sqlite_version_info", (3, 34, 0))
        else:

            def update(tag, **fields):
                event = manager._backend.get(tag)
                for name, value in fields.items():
                    setattr(event, name, value)
                return True

            monkeypatch.setattr(manager._backend, "update", update)
        with context_diagnostics():
            assert manager.collapse("1", "2", "updated") == "1..2"
        assert manager.get("1..2").summary_text == "updated"
        capture = _capture(exporter)
        assert capture["operations"] == []
        assert capture["expected_operations"] == capture["omitted_operations"] == 1
    finally:
        if store is not None:
            store.close()


@pytest.mark.parametrize("kind", ["jsonl", "journal_file"])
@pytest.mark.parametrize("preset_override", [False, True])
@pytest.mark.parametrize("mode", ["unchanged", "switched", "nested"])
def test_capture_uses_the_effective_file_routing_session(
    traced, tmp_path, kind, preset_override, mode
):
    from nooa.tracing import attach_trace_context, capture_trace_context, exporters
    from nooa.tracing._session import session_scope
    from nooa.tracing._session_processor import SessionSpanProcessor

    destination = getattr(exporters, kind)(tmp_path)
    traced(processors=[SessionSpanProcessor(), SimpleSpanProcessor(destination)])
    agent = _seed()
    initial = "preset" if preset_override else "logical"
    with session_scope("logical"):
        if preset_override:
            attach_trace_context(capture_trace_context(), attributes={"session.id": initial})
        with context_diagnostics():
            if mode != "unchanged":
                attach_trace_context(capture_trace_context(), attributes={"session.id": "other"})
            assert agent.events.get("1")
            if mode == "nested":
                with context_diagnostics():
                    assert agent.events.get("1")

    suffix = ".nooa.jsonl" if kind == "journal_file" else ".jsonl"

    def from_file(path):
        return build_context_diagnostics(
            [
                _normalize_otlp_span(span)
                for line in path.read_text().splitlines()
                for resource in json.loads(line).get("resourceSpans", [])
                for scope in resource["scopeSpans"]
                for span in scope["spans"]
            ]
        )

    [capture] = from_file(tmp_path / (initial + suffix))["captures"]
    assert capture["expected_operations"] == 1
    if mode == "unchanged":
        assert len(capture["operations"]) == 1 and capture["metadata_complete"]
    else:
        assert capture["operations"] == []
        assert capture["omitted_operations"] == 1
    other_path = tmp_path / ("other" + suffix)
    if mode == "nested":
        [nested] = from_file(other_path)["captures"]
        assert nested["capture_id"] != capture["capture_id"]
        assert len(nested["operations"]) == 1 and nested["metadata_complete"]
        assert capture["capture_id"] not in other_path.read_text()
    else:
        assert not other_path.exists()


@pytest.mark.parametrize("kind", ["jsonl", "journal_file"])
@pytest.mark.parametrize("preset_override", [False, True])
@pytest.mark.parametrize("max_attributes", [0, 1, 6, 7, 16])
def test_sdk_attribute_limits_keep_diagnostic_artifact_routing(
    traced, tmp_path, kind, preset_override, max_attributes
):
    from nooa.tracing import attach_trace_context, capture_trace_context, exporters
    from nooa.tracing._session import session_scope
    from nooa.tracing._session_processor import SessionSpanProcessor

    destination = getattr(exporters, kind)(tmp_path)
    exporter = traced(
        limits=SpanLimits(max_attributes=max_attributes),
        processors=[SessionSpanProcessor(), SimpleSpanProcessor(destination)],
    )
    agent = _seed()
    expected = "override" if preset_override else "logical"
    with session_scope("logical"):
        if preset_override:
            attach_trace_context(capture_trace_context(), attributes={"session.id": expected})
        with context_diagnostics():
            assert agent.events.get("1")
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.name in ("context_diagnostics", "context_operation")
    ]
    assert len(spans) == 2
    files = list(tmp_path.glob("*.jsonl"))
    if max_attributes == 0:
        assert all(not any(key.startswith(P) for key in (span.attributes or {})) for span in spans)
    else:
        assert all(span.attributes.get("session.id") == expected for span in spans)
        suffix = ".nooa.jsonl" if kind == "journal_file" else ".jsonl"
        assert {path.name for path in files} == {expected + suffix}


@pytest.mark.parametrize("kind", ["jsonl", "journal_file"])
@pytest.mark.parametrize(
    "value,expected", [(True, "True"), (1, "1"), (1.25, "1.25"), ("lengthy", "len")]
)
def test_sdk_routing_stamp_preserves_types_under_value_limits(
    traced, tmp_path, kind, value, expected
):
    from nooa.tracing import attach_trace_context, capture_trace_context, exporters
    from nooa.tracing._session import session_scope
    from nooa.tracing._session_processor import SessionSpanProcessor

    destination = getattr(exporters, kind)(tmp_path)
    exporter = traced(
        limits=SpanLimits(max_attributes=6, max_attribute_length=3),
        processors=[SessionSpanProcessor(), SimpleSpanProcessor(destination)],
    )
    agent = _seed()
    with session_scope("logical"):
        attach_trace_context(capture_trace_context(), attributes={"session.id": value})
        with context_diagnostics():
            assert agent.events.get("1")
    spans = [
        span
        for span in exporter.get_finished_spans()
        if span.name in ("context_diagnostics", "context_operation")
    ]
    assert len(spans) == 2
    assert all(str(span.attributes["session.id"]) == expected for span in spans)
    suffix = ".nooa.jsonl" if kind == "journal_file" else ".jsonl"
    assert {path.name for path in tmp_path.glob("*.jsonl")} == {expected + suffix}
