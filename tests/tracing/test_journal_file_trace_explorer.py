# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""trace-explorer reads ``*.nooa.jsonl`` journal files with their LLM messages restored."""

from __future__ import annotations

from pathlib import Path

import pytest

from nooa.trace_explorer import TraceExplorer
from nooa.trace_explorer.explorer import _load_spans

from .test_journal_llm_call_viewer import _run_policy_calls


@pytest.mark.asyncio
async def test_journal_file_loads_with_messages_restored(tmp_path: Path):
    from nooa.tracing import enable_tracing, exporters

    enable_tracing(exporters=[exporters.jsonl(tmp_path), exporters.journal_file(tmp_path)])
    await _run_policy_calls("journal-session", calls=2)
    journal_path = tmp_path / "journal-session.nooa.jsonl"

    spans = _load_spans(journal_path)
    plain_spans = _load_spans(tmp_path / "journal-session.jsonl")
    assert sorted(s["span_id"] for s in spans) == sorted(s["span_id"] for s in plain_spans)

    llm_spans = sorted((s for s in spans if s["name"] == "llm_call"), key=lambda s: s["start_time"])
    assert len(llm_spans) == 2
    first, second = (s["attributes"] for s in llm_spans)
    assert first["llm.input_messages.0.message.content"] == "GYM SYSTEM"
    assert first["llm.input_messages.1.message.content"] == "GYM TASK"
    assert first["llm.output_messages.0.message.content"] == "POLICY REPLY 2"
    assert second["llm.input_messages.2.message.content"] == "POLICY REPLY 2"
    assert second["llm.input_messages.3.message.content"] == "GYM FOLLOW-UP"
    assert second["llm.output_messages.0.message.content"] == "POLICY REPLY 4"

    trace = await TraceExplorer.from_file(journal_path)
    assert trace.sessions


def test_journal_records_without_spans_do_not_become_spans(tmp_path: Path):
    path = tmp_path / "empty.nooa.jsonl"
    path.write_text(
        '{"nooaJournal":{"format":"nooa.message_journal","version":1,"type":"manifest",'
        '"session_id":"s"}}\n'
        '{"nooaJournal":{"type":"blocks","session_id":"s","blocks":[{"hash":"h","content":"x"}]}}\n'
    )
    assert _load_spans(path) == []
