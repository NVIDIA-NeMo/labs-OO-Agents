# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Portable journal-file export and import coverage."""

from __future__ import annotations

import json
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path

import pytest


def _spans(body: dict):
    for resource_spans in body.get("resourceSpans", []):
        for scope_spans in resource_spans.get("scopeSpans", []):
            yield from scope_spans.get("spans", [])


@pytest.mark.asyncio
async def test_journal_file_is_stripped_and_import_reconstructs_messages(tmp_path: Path):
    pytest.importorskip("openinference.instrumentation.litellm")
    import litellm
    from opentelemetry import trace as otel_trace

    from nooa.tracing import enable_tracing, exporters, flush_traces, set_session
    from nooa.tracing._context_sideband import JournalPayload, set_journal_payload

    enable_tracing(exporters=[exporters.journal_file(tmp_path)])
    session_id = "portable-journal"
    set_session(session_id)
    input_text = "PORTABLE_INPUT " + ("repeated " * 100)
    import hashlib

    input_hash = "sha256:" + hashlib.sha256(input_text.encode()).hexdigest()
    payload = JournalPayload(
        skeleton=[{"role": "user", "parts": [{"block_hash": input_hash}]}],
        blocks={input_hash: input_text},
    )
    callback = next(
        callback
        for callback in litellm.callbacks
        if type(callback).__name__ == "FileMessageJournalCallback"
    )
    kwargs = {"litellm_call_id": "portable-call", "model": "gpt-3.5-turbo"}
    messages = [{"role": "user", "content": input_text}]
    tracer = otel_trace.get_tracer(__name__)
    with tracer.start_as_current_span("acompletion") as span:
        span.set_attribute("openinference.span.kind", "LLM")
        set_journal_payload(payload)
        callback.log_pre_api_call("gpt-3.5-turbo", messages, kwargs)
        response = await litellm.acompletion(
            model="gpt-3.5-turbo",
            messages=messages,
            mock_response="PORTABLE_OUTPUT",
        )
        now = datetime.now(UTC)
        callback.log_success_event(kwargs, response, now, now)
    flush_traces()

    artifact = tmp_path / f"{session_id}.nooa.jsonl"
    assert artifact.exists()
    bodies = [json.loads(line) for line in artifact.read_text().splitlines()]
    records = [body["nooaJournal"] for body in bodies if "nooaJournal" in body]
    assert {record["type"] for record in records} == {"manifest", "blocks", "call"}
    assert sum(input_text in line for line in artifact.read_text().splitlines()) == 1

    otlp_bodies = [body for body in bodies if "resourceSpans" in body]
    llm_spans = [
        span
        for body in otlp_bodies
        for span in _spans(body)
        if any(
            attr.get("key") == "openinference.span.kind"
            and attr.get("value", {}).get("stringValue") == "LLM"
            for attr in span.get("attributes", [])
        )
    ]
    assert llm_spans
    keys = {attr["key"] for attr in llm_spans[0].get("attributes", [])}
    assert not any(key.startswith("llm.input_messages.") for key in keys)
    assert "input.value" not in keys

    from eval_pipeline.headless_backend import HeadlessOtlpBackend

    backend = HeadlessOtlpBackend()
    endpoint = backend.start()
    try:
        from click.testing import CliRunner
        from nooa_cli.commands.import_traces import command

        result = CliRunner().invoke(command, [str(artifact), "--endpoint", endpoint])
        assert result.exit_code == 0, result.output
        urllib.request.urlopen(
            urllib.request.Request(f"{endpoint}/v1/sync", method="POST"), timeout=10
        )
        with urllib.request.urlopen(
            f"{endpoint}/api/trace/export?session_id={session_id}", timeout=10
        ) as response:
            reconstructed = response.read().decode()
        assert input_text in reconstructed
        assert "PORTABLE_OUTPUT" in reconstructed
    finally:
        backend.stop()


def test_journal_file_records_failed_call_input(tmp_path: Path):
    import hashlib

    import litellm
    from opentelemetry import trace as otel_trace

    from nooa.tracing import enable_tracing, exporters, flush_traces, set_session
    from nooa.tracing._context_sideband import JournalPayload, set_journal_payload

    enable_tracing(exporters=[exporters.journal_file(tmp_path)])
    session_id = "failed-portable-journal"
    set_session(session_id)
    input_text = "PROMPT THAT CAUSED THE FAILURE"
    input_hash = "sha256:" + hashlib.sha256(input_text.encode()).hexdigest()
    payload = JournalPayload(
        skeleton=[{"role": "user", "parts": [{"block_hash": input_hash}]}],
        blocks={input_hash: input_text},
    )
    callback = next(
        callback
        for callback in litellm.callbacks
        if type(callback).__name__ == "FileMessageJournalCallback"
    )
    kwargs = {"litellm_call_id": "failed-portable-call", "model": "gpt-3.5-turbo"}
    messages = [{"role": "user", "content": input_text}]
    tracer = otel_trace.get_tracer(__name__)
    now = datetime.now(UTC)

    with tracer.start_as_current_span("acompletion") as span:
        span.set_attribute("openinference.span.kind", "LLM")
        set_journal_payload(payload)
        callback.log_pre_api_call("gpt-3.5-turbo", messages, kwargs)
        span_id = format(span.get_span_context().span_id, "016x")
        callback.log_failure_event(kwargs, RuntimeError("provider failed"), now, now)
    flush_traces()

    artifact = tmp_path / f"{session_id}.nooa.jsonl"
    bodies = [json.loads(line) for line in artifact.read_text().splitlines()]
    calls = [
        body["nooaJournal"]["call"]
        for body in bodies
        if body.get("nooaJournal", {}).get("type") == "call"
    ]
    assert calls == [
        {
            "call_id": "failed-portable-call",
            "session_id": session_id,
            "model": "gpt-3.5-turbo",
            "ts_start": now.timestamp(),
            "ts_end": now.timestamp(),
            "input_skeleton": payload.skeleton,
            "output_messages": [],
            "tokens": None,
            "span_id": span_id,
        }
    ]


def test_harbor_import_posts_journal_with_trial_session(monkeypatch, tmp_path: Path):
    from nooa_cli.commands import import_harbor

    artifact = tmp_path / "trace.nooa.jsonl"
    artifact.write_text(
        "\n".join(
            [
                json.dumps(
                    {
                        "nooaJournal": {
                            "format": "nooa.message_journal",
                            "version": 1,
                            "type": "call",
                            "session_id": "original",
                            "call": {
                                "call_id": "c1",
                                "session_id": "original",
                                "input_skeleton": [],
                                "output_messages": [],
                            },
                        }
                    }
                ),
                json.dumps({"resourceSpans": []}),
            ]
        )
        + "\n"
    )
    posted: list[tuple[str, str]] = []
    monkeypatch.setattr(
        import_harbor,
        "post_journal_record",
        lambda _endpoint, record, session_id: posted.append((record["type"], session_id)) or True,
    )
    monkeypatch.setattr(import_harbor, "post_traces_batch", lambda _endpoint, _bodies: True)

    imported, errors = import_harbor._import_trace_file(
        "http://viewer",
        artifact,
        {"session.id": "harbor-trial"},
        batch_lines=100,
        batch_bytes=1_000_000,
    )
    assert imported
    assert not errors
    assert posted == [("call", "harbor-trial")]


@pytest.mark.parametrize("file_first", [False, True])
def test_http_and_file_journal_callbacks_coexist_in_either_order(tmp_path: Path, file_first: bool):
    import litellm

    from nooa.tracing import exporters
    from nooa.tracing._litellm_journal import (
        FileMessageJournalCallback,
        MessageJournalCallback,
    )

    factories = [
        lambda: exporters.journal("http://example.invalid/v1/traces"),
        lambda: exporters.journal_file(tmp_path),
    ]
    if file_first:
        factories.reverse()
    created = [factory() for factory in factories]
    try:
        assert sum(type(cb) is MessageJournalCallback for cb in litellm.callbacks) == 1
        assert sum(type(cb) is FileMessageJournalCallback for cb in litellm.callbacks) == 1
    finally:
        for exporter in reversed(created):
            exporter.shutdown()


def test_concurrent_file_blocks_deduplicate_and_retry_a_failed_append(tmp_path, monkeypatch):
    """Moving I/O outside callback membership locking retains dedup and retries."""
    from nooa.tracing._journal_file_exporter import JournalFileExporter

    exporter = JournalFileExporter(tmp_path)
    callback = exporter._callback
    append = exporter._writer.append_blocks
    attempts = []

    def fail_once(*args, **kwargs):
        """A failed append must not mark its content-addressed blocks as sent."""
        attempts.append(1)
        if len(attempts) == 1:
            raise OSError("synthetic disk failure")
        return append(*args, **kwargs)

    monkeypatch.setattr(exporter._writer, "append_blocks", fail_once)
    blocks = {f"hash-{i}": f"content-{i}" for i in range(8)}
    try:
        with pytest.raises(OSError, match="synthetic disk failure"):
            callback._send_new_blocks("concurrent", blocks)
        with ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda _: callback._send_new_blocks("concurrent", blocks), range(64)))
        records = [
            json.loads(line)["nooaJournal"]
            for line in (tmp_path / "concurrent.nooa.jsonl").read_text().splitlines()
        ]
        stored = [
            block for record in records if record["type"] == "blocks" for block in record["blocks"]
        ]
        assert len(attempts) == 2
        assert len(stored) == 8
        assert {block["hash"] for block in stored} == set(blocks)
        assert not callback._writer_locks[exporter._writer]
    finally:
        exporter.shutdown()


def test_stalled_journal_blocks_do_not_lock_another_session(tmp_path, monkeypatch):
    """Callback dedup serialization is per writer/session, not exporter-wide."""
    from nooa.tracing._journal_file_exporter import JournalFileExporter

    exporter = JournalFileExporter(tmp_path)
    callback = exporter._callback
    append = exporter._writer.append_blocks
    blocked, release = threading.Event(), threading.Event()

    def slow(session, blocks):
        """Hold one admitted append without a test-owned shared writer lock."""
        if session == "slow":
            blocked.set()
            assert release.wait(timeout=10)
        return append(session, blocks)

    monkeypatch.setattr(exporter._writer, "append_blocks", slow)
    try:
        with ThreadPoolExecutor(max_workers=2) as pool:
            pending = pool.submit(callback._send_new_blocks, "slow", {"hash": "content"})
            try:
                assert blocked.wait(timeout=5)
                other = pool.submit(callback._send_new_blocks, "ordinary", {"hash": "content"})
                other.result(timeout=2)
                assert not pending.done()
                assert (tmp_path / "ordinary.nooa.jsonl").exists()
            finally:
                release.set()
            pending.result(timeout=5)
    finally:
        release.set()
        exporter.shutdown()


def test_queued_block_send_cannot_revive_a_revoked_writer(tmp_path):
    """A stale dedup waiter cannot send or mutate a reselected writer's state."""
    from nooa.tracing._journal_file_exporter import JournalFileWriter
    from nooa.tracing._litellm_journal import FileMessageJournalCallback

    blocked, release, queued = (threading.Event() for _ in range(3))
    written = []

    class Writer(JournalFileWriter):
        def append_blocks(self, session, blocks):
            """Keep one old generation admitted while a fresh one can progress."""
            written.append([block["hash"] for block in blocks])
            if len(written) == 1:
                blocked.set()
                assert release.wait(timeout=10)

    writer = Writer(tmp_path)
    callback = FileMessageJournalCallback(writer)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(callback._send_new_blocks, "session", {"old": "old content"})
        try:
            assert blocked.wait(timeout=5)
            lock = callback._writer_locks[writer]["session"]

            class Waiting:
                def __enter__(self):
                    """Prove the waiter captured its old admission state."""
                    queued.set()
                    lock.acquire()

                def __exit__(self, *args):
                    """Release the same lock held by the admitted old append."""
                    lock.release()

            waiting = Waiting()
            callback._writer_locks[writer]["session"] = waiting
            stale = pool.submit(callback._send_new_blocks, "session", {"stale": "stale content"})
            assert queued.wait(timeout=5)
            callback.remove_writer(writer)
            callback.add_writer(writer)
            callback._send_new_blocks("session", {"new": "new content"})
        finally:
            release.set()
        first.result(timeout=5)
        stale.result(timeout=5)
    callback._send_new_blocks("session", {"new": "new content"})
    assert written == [["old"], ["new"]]
