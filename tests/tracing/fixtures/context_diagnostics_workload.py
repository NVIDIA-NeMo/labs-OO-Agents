# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline end-to-end workload: real CodeAct, storage, exporters and Explorer.

All inference is strict and scripted. Answers demonstrate controlled access
patterns, not a benchmark of model reasoning, retrieval quality or savings.
Run in a fresh process so the public tracing setup owns its OTel provider.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import sys
from contextlib import nullcontext
from pathlib import Path

from nooa import Agent, spec, strategy
from nooa.config import CodeActConfig
from nooa.events import Message
from nooa.llm_types import LLMResponse, ToolCall
from nooa.storage.sqlite import SQLiteStorageManager
from nooa.strategies.codeact import CodeActStrategy
from nooa.trace_explorer import TraceExplorer
from nooa.tracing import (
    context_diagnostics,
    enable_tracing,
    exporters,
    flush_traces,
    set_session,
    shutdown_traces,
)
from nooa.unifiedllm import FakeLLMClient

SECRET = "SYNTHETIC-SOURCE-CONTENT-NOT-FOR-DIAGNOSTIC-METADATA"
CASES = ("recovered", "no_read", "repeated", "nested", "query", "miss", "external", "not_printed")


class Investigation(Agent):
    """Use the ordinary EventsApi; do not replace its type or documentation."""

    def __init__(self, **kwargs):
        """Expose the supported EventsApi to the scripted agent."""
        super().__init__(**kwargs)
        spec(self, "events", hidden=False)

    @strategy(CodeActStrategy(config=CodeActConfig(max_retries=1)))
    async def investigate(self) -> int:
        """Return the amount in the newest approved source."""
        ...


def script(case):
    """Choose explicit public read/compaction patterns, without a live model."""
    collapse = 'self.events.collapse("1", "2", "Approved amount 69; inspect originals.")'
    read = 'import json\nsource = self.events.get("2")\nprint(source.content)'
    finish = 'return_result(json.loads(source.content)["amount"])'
    if case == "no_read":
        return [collapse, "return_result(69)"]
    if case == "nested":
        return [
            collapse,
            'self.events.collapse("1..2", "3", "Sources reviewed.")',
            'import json\nouter = self.events["1..3"]\nchildren = self.events[outer.children_tags]\n'
            'inner = next(e for e in children if hasattr(e, "children_tags"))\n'
            "originals = self.events[inner.children_tags]\nsource = originals[1]\nprint(source.content)",
            finish,
        ]
    if case == "query":
        read = "import json\nsource = self.events.query(query='\"amount\": 73')[0]\nprint(source.content)"
    if case == "miss":
        read = 'print(self.events.get("999"))\n' + read
    if case == "repeated":
        return [collapse, read, 'source = self.events["2"]\nprint(source.content)', finish]
    if case == "not_printed":
        read = 'import json\nsource = self.events.get("2")'
    if case == "external":
        collapse = 'print("Continue with the source check.")'
    return [collapse, read, finish]


async def run_case(destination, kind, case, backend, enabled):
    """Compare results/call counts and inspect artifacts through public Explorer."""
    session = f"{case}-{backend}-{'on' if enabled else 'off'}"
    set_session(session)
    codes = script(case)
    client = FakeLLMClient(
        [
            LLMResponse(
                content="",
                finish_reason="tool_calls",
                usage=None,
                tool_calls=[
                    ToolCall(
                        id=f"cell-{index}",
                        name="execute_python",
                        arguments=json.dumps({"code": code}),
                    )
                ],
            )
            for index, code in enumerate(codes)
        ],
        strict_exhaustion=True,
    )
    agent = Investigation(llm=client)
    storage = (
        SQLiteStorageManager(destination / f"{session}.sqlite3") if backend == "sqlite" else None
    )
    if storage:
        agent.event_manager.set_backend(storage.event_backend)
    for amount in (69, 73, None):
        agent.event_manager.add(
            Message(content=json.dumps({"amount": amount, "notes": SECRET * 10}))
        )
    if case == "external":
        first = True

        async def application_compaction(ctx, nxt):
            """Compact through an application-owned middleware path."""
            nonlocal first
            result = await nxt(ctx)
            if first:
                first = False
                agent.event_manager.collapse("1", "2", "Approved amount 69.")
            return result

        agent.event_manager.intercept("llm_call", application_compaction)
    try:
        with context_diagnostics() if enabled else nullcontext():
            answer = await agent.investigate()
        assert answer == (69 if case == "no_read" else 73)
        assert client.call_count == len(codes) and client.remaining_responses == 0
        tags = list(agent.event_manager.keys())
        messages_digest = hashlib.sha256(
            json.dumps(
                [call.messages for call in client.calls], default=dict, sort_keys=True
            ).encode()
        ).hexdigest()
    finally:
        await agent.aclose()
        if storage:
            storage.close()
        flush_traces()
    path = destination / f"{session}{'.nooa' if kind == 'journal' else ''}.jsonl"
    explorer = await TraceExplorer.from_file(path)
    report = await explorer.get_context_diagnostics_data()
    rendered = await explorer.get_context_diagnostics()
    assert SECRET not in json.dumps(report) and SECRET not in rendered
    if enabled:
        [capture] = report["captures"]
        assert capture["metadata_complete"] and capture["references_complete"], report
        assert len(report["calls"]) == len(codes), report
        assert all(call["recorded_input_tokens"] is None for call in report["calls"])
        rows = capture["operations"]
        compactions = [r for r in rows if r["operation"] == "collapse"]
        assert len(compactions) == (2 if case == "nested" else 1)
        reads = [r for r in rows if r["operation"] in ("get", "getitem", "query")]
        assert any(r["observed_archived_originals"] for r in reads) == (case != "no_read")
        assert all(r["next_call_span_id"] for r in rows)
        assert capture["repeated_original_returns"] == (1 if case == "repeated" else 0)
        if case == "miss":
            assert any(r["returned_or_child_count"] == 0 for r in reads)
        if case == "recovered":
            assert "archived originals [2]" in rendered and "step 5; turn 3;" in rendered
        if case == "nested":
            # Expanding the outer summary also returns original event 3, then
            # expanding the inner summary returns originals 1 and 2.
            assert [r["later_original_read_operations"] for r in compactions] == [1, 2]
        if case == "not_printed":
            # Observation cannot tell whether a returned event was exposed to the model.
            assert "does not prove model delivery" in rendered
    else:
        assert report["captures"] == []
    return {
        "case": case,
        "backend": backend,
        "enabled": enabled,
        "answer": answer,
        "call_count": client.call_count,
        "tags": tags,
        "messages_digest": messages_digest,
        "path": str(path),
    }


async def main(destination, kind):
    """Run all cases through one supported exporter configuration."""
    destination.mkdir(parents=True, exist_ok=True)
    exporter = (
        exporters.journal_file(destination) if kind == "journal" else exporters.jsonl(destination)
    )
    enable_tracing(exporters=[exporter])
    results = []
    try:
        for case in CASES:
            for backend in ("memory", "sqlite"):
                pair = [
                    await run_case(destination, kind, case, backend, enabled)
                    for enabled in (False, True)
                ]
                for field in ("answer", "call_count", "tags", "messages_digest"):
                    assert pair[0][field] == pair[1][field], (case, backend, field)
                results.extend(pair)
    finally:
        shutdown_traces()
    print(json.dumps(results))


if __name__ == "__main__":
    asyncio.run(main(Path(sys.argv[1]), sys.argv[2]))
