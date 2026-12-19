# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A replacement journal must contain the blocks its completion record references."""

import hashlib
import json
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from opentelemetry.sdk.trace import TracerProvider

import nooa.tracing as tracing
from nooa.tracing import exporters
from nooa.tracing._context_sideband import JournalPayload, set_journal_payload


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize("fails", [False, True])
def test_completion_replays_input_blocks_to_each_current_journal(tmp_path, replace, fails):
    provider = TracerProvider(shutdown_on_exit=False)
    old = exporters.journal_file(tmp_path / "old")
    tracing._add_exporters(provider, [old])
    tracing.set_session("input-replay")
    text = "input content created before replacement"
    digest = "sha256:" + hashlib.sha256(text.encode()).hexdigest()
    payload = JournalPayload(
        skeleton=[{"role": "user", "parts": [{"block_hash": digest}]}],
        blocks={digest: text},
    )
    callback = old._callback
    kwargs = {"litellm_call_id": "replay-call", "model": "local-test"}
    set_journal_payload(payload)
    callback.log_pre_api_call("local-test", [{"role": "user", "content": text}], kwargs)
    target = old
    try:
        if replace:
            target = exporters.journal_file(tmp_path / "replacement")
            tracing._replace_exporters(provider, [target])
        now = datetime(2026, 1, 1, tzinfo=UTC)
        if fails:
            callback.log_failure_event(kwargs, RuntimeError("failed local response"), now, now)
        else:
            response = SimpleNamespace(
                choices=[SimpleNamespace(message={"role": "assistant", "content": "answer"})],
                usage=None,
            )
            callback.log_success_event(kwargs, response, now, now)
        path = target.trace_dir / "input-replay.nooa.jsonl"
        records = [json.loads(line)["nooaJournal"] for line in path.read_text().splitlines()]
        blocks = [
            block for record in records if record["type"] == "blocks" for block in record["blocks"]
        ]
        matching = [block for block in blocks if block["hash"] == digest]
        assert matching == [{"hash": digest, "content": text}]
        calls = [record["call"] for record in records if record["type"] == "call"]
        assert len(calls) == 1 and calls[0]["input_skeleton"] == payload.skeleton
        assert "replay-call" not in callback._call_inputs
        assert "replay-call" not in callback._call_input_blocks
    finally:
        provider.shutdown()


def _journal_records(writer, session):
    path = writer.path_for_session(session)
    return (
        [json.loads(line)["nooaJournal"] for line in path.read_text().splitlines()]
        if path.exists()
        else []
    )


@pytest.mark.parametrize("fails", [False, True])
@pytest.mark.parametrize("stage", ["blocks", "call"])
@pytest.mark.parametrize("broken_first", [False, True])
def test_one_failed_writer_does_not_lose_a_healthy_completion(
    tmp_path, monkeypatch, fails, stage, broken_first
):
    from nooa.tracing._journal_file_exporter import JournalFileWriter
    from nooa.tracing._litellm_journal import FileMessageJournalCallback

    healthy = JournalFileWriter(tmp_path / "healthy")
    broken = JournalFileWriter(tmp_path / "broken")
    callback = FileMessageJournalCallback(healthy)
    session = "isolated-completion"
    monkeypatch.setattr(callback, "_session", lambda: session)
    content = "the retained input"
    digest = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    set_journal_payload(
        JournalPayload(
            skeleton=[{"role": "user", "parts": [{"block_hash": digest}]}], blocks={digest: content}
        )
    )
    kwargs = {"litellm_call_id": "isolated", "model": "local-test"}
    callback.log_pre_api_call("local-test", [], kwargs)
    if broken_first:
        callback.remove_writer(healthy)
        callback.add_writer(broken)
        callback.add_writer(healthy)
    else:
        callback.add_writer(broken)

    def unavailable(*args):
        raise OSError("unavailable destination")

    monkeypatch.setattr(broken, "append_" + stage, unavailable)
    now = datetime(2026, 1, 1, tzinfo=UTC)
    if fails:
        callback.log_failure_event(kwargs, RuntimeError("local failure"), now, now)
    else:
        response = SimpleNamespace(
            choices=[SimpleNamespace(message={"role": "assistant", "content": "output block"})],
            usage=None,
        )
        callback.log_success_event(kwargs, response, now, now)
    records = _journal_records(healthy, session)
    calls = [r["call"] for r in records if r["type"] == "call"]
    assert len(calls) == 1
    blocks = {
        b["hash"]: b["content"] for r in records if r["type"] == "blocks" for b in r["blocks"]
    }
    assert blocks[digest] == content
    if not fails:
        output_hash = calls[0]["output_messages"][0]["parts"][0]["block_hash"]
        assert blocks[output_hash] == "output block"
    assert not callback._call_inputs and not callback._call_input_blocks


@pytest.mark.parametrize("fails", [False, True])
def test_a_writer_joining_after_replay_does_not_receive_an_unresolvable_call(
    tmp_path, monkeypatch, fails
):
    from nooa.tracing._journal_file_exporter import JournalFileWriter
    from nooa.tracing._litellm_journal import FileMessageJournalCallback

    first, late = JournalFileWriter(tmp_path / "first"), JournalFileWriter(tmp_path / "late")
    callback = FileMessageJournalCallback(first)
    session = "join-between-replay-and-call"
    monkeypatch.setattr(callback, "_session", lambda: session)
    content = "input before the writer joined"
    digest = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    kwargs = {"litellm_call_id": "join-between", "model": "local-test"}
    set_journal_payload(
        JournalPayload(
            skeleton=[{"role": "user", "parts": [{"block_hash": digest}]}], blocks={digest: content}
        )
    )
    callback.log_pre_api_call("local-test", [], kwargs)
    state = {"append_seen": False, "joined": False}
    original_append, original_lock = first.append_blocks, callback._lock

    def append_blocks(*args):
        original_append(*args)
        state["append_seen"] = True

    class JoinAfterReplay:
        def __enter__(self):
            return original_lock.__enter__()

        def __exit__(self, *args):
            result = original_lock.__exit__(*args)
            if state["append_seen"] and not state["joined"]:
                state["joined"] = True
                callback.add_writer(late)
            return result

    monkeypatch.setattr(first, "append_blocks", append_blocks)
    monkeypatch.setattr(callback, "_lock", JoinAfterReplay())
    now = datetime(2026, 1, 1, tzinfo=UTC)
    if fails:
        callback.log_failure_event(kwargs, RuntimeError("local failure"), now, now)
    else:
        callback.log_success_event(kwargs, SimpleNamespace(choices=[], usage=None), now, now)
    assert state["joined"], "the intended writer-registration interleaving did not happen"
    assert len([r for r in _journal_records(first, session) if r["type"] == "call"]) == 1
    records = _journal_records(late, session)
    calls = [r for r in records if r["type"] == "call"]
    blocks = {
        b["hash"]: b["content"] for r in records if r["type"] == "blocks" for b in r["blocks"]
    }
    assert not calls or blocks.get(digest) == content


@pytest.mark.parametrize("stage", ["blocks", "call"])
def test_explicit_journal_api_isolates_failed_writers(tmp_path, monkeypatch, stage):
    import litellm

    from nooa.tracing import journal_llm_call
    from nooa.tracing._journal_file_exporter import JournalFileWriter
    from nooa.tracing._litellm_journal import FileMessageJournalCallback

    broken, healthy = (
        JournalFileWriter(tmp_path / "broken"),
        JournalFileWriter(tmp_path / "healthy"),
    )
    callback = FileMessageJournalCallback(broken)
    callback.add_writer(healthy)
    monkeypatch.setattr(litellm, "callbacks", [callback])

    def unavailable(*args):
        raise OSError("unavailable destination")

    monkeypatch.setattr(broken, "append_" + stage, unavailable)
    journal_llm_call(
        model="local-test",
        messages=[{"role": "user", "content": "input"}],
        session_id="explicit-api",
    )
    healthy_records = _journal_records(healthy, "explicit-api")
    assert len([r for r in healthy_records if r["type"] == "call"]) == 1
    assert not [r for r in _journal_records(broken, "explicit-api") if r["type"] == "call"]


@pytest.mark.parametrize("fails", [False, True])
def test_http_viewer_joining_midcall_does_not_receive_earlier_input_bodies(monkeypatch, fails):
    import nooa.tracing._litellm_journal as journal

    posted = []

    def post(url, payload, **kwargs):
        posted.append((url, payload))
        if kwargs.get("on_success") is not None:
            kwargs["on_success"]()

    monkeypatch.setattr(journal, "_post_json", post)
    callback = journal.MessageJournalCallback("http://original.invalid")
    monkeypatch.setattr(callback, "_session", lambda: "http-eligibility")
    content = "private input from before the second viewer joined"
    digest = "sha256:" + hashlib.sha256(content.encode()).hexdigest()
    set_journal_payload(
        JournalPayload(
            skeleton=[{"role": "user", "parts": [{"block_hash": digest}]}], blocks={digest: content}
        )
    )
    kwargs = {"litellm_call_id": "http-eligibility", "model": "local-test"}
    callback.log_pre_api_call("local-test", [], kwargs)
    callback.add_destination("http://late.invalid")
    now = datetime(2026, 1, 1, tzinfo=UTC)
    if fails:
        callback.log_failure_event(kwargs, RuntimeError("local failure"), now, now)
    else:
        callback.log_success_event(
            kwargs,
            SimpleNamespace(
                choices=[SimpleNamespace(message={"role": "assistant", "content": "output"})],
                usage=None,
            ),
            now,
            now,
        )
    late = [(url, body) for url, body in posted if url.startswith("http://late.invalid/")]
    assert any(url.endswith("/calls") for url, _ in late), (
        "the late viewer was not actually eligible for completion"
    )
    assert not any(
        entry["hash"] == digest for url, body in late if url.endswith("/blocks") for entry in body
    )
    assert any(
        entry["hash"] == digest
        for url, body in posted
        if url.startswith("http://original.invalid/") and url.endswith("/blocks")
        for entry in body
    )
    assert not callback._call_inputs and not callback._call_input_blocks
