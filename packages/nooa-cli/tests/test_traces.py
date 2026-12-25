# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``nooa traces``."""

import pytest
from click.testing import CliRunner
from nooa_cli.commands import traces
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from nooa.tracing import exporters


@pytest.mark.parametrize("exporter", [exporters.jsonl, exporters.journal_file])
def test_delete_keeps_traces_of_a_session(tmp_path, exporter):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter(tmp_path)))
    tracer = provider.get_tracer(__name__)
    # In the jsonl file, the long attribute puts session.id behind the first 4 KB.
    tracer.start_span("s", attributes={"input": "x" * 5000, "session.id": "tracked"}).end()
    tracer.start_span("s").end()
    provider.shutdown()
    [tracked] = tmp_path.glob("tracked*.jsonl")
    assert len(list(tmp_path.iterdir())) == 2

    stats = CliRunner().invoke(traces.command, ["stats", str(tmp_path)])
    assert "With session.id: 1" in stats.output

    result = CliRunner().invoke(traces.command, ["delete", str(tmp_path), "-y"])
    assert result.exit_code == 0, result.output
    assert list(tmp_path.iterdir()) == [tracked]


def test_session_id_of_an_event_does_not_keep_a_trace(tmp_path):
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporters.jsonl(tmp_path)))
    span = provider.get_tracer(__name__).start_span("s")
    span.add_event("session.closed", {"session.id": "other"})
    span.end()
    provider.shutdown()
    [trace] = tmp_path.iterdir()
    assert '"session.id"' in trace.read_text(encoding="utf-8")

    stats = CliRunner().invoke(traces.command, ["stats", str(tmp_path)])
    assert "With session.id: 0" in stats.output

    result = CliRunner().invoke(traces.command, ["delete", str(tmp_path), "-y"])
    assert result.exit_code == 0, result.output
    assert not trace.exists()
