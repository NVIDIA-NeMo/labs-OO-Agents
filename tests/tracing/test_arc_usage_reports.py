# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ARC-AGI-3 cost report and dashboard count the calls a ``nooa.llm`` run records."""

import importlib.util
import json
import sys
from pathlib import Path

import pytest
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor

from nooa import Agent, strategy
from nooa.llm import LLMUsage
from nooa.llm.testing import fake_llm, tool_reply
from nooa.strategies import CodeActStrategy, PredictStrategy
from nooa.tracing import enable_tracing, exporters, flush_traces

ARC = Path(__file__).resolve().parents[2] / "examples" / "arc_agi_3"

# One call: 2,000,000 prompt tokens, 800,000 of them cached, and 100,000 output tokens.
USAGE = LLMUsage(
    input_tokens=2_000_000,
    cached_input_tokens=800_000,
    output_tokens=100_000,
    reasoning_tokens=40_000,
)
ONE_CALL = {
    "calls": 1,
    "prompt": 2_000_000,
    "cache_read": 800_000,
    "completion": 100_000,
    "reasoning": 40_000,
}


def _load(monkeypatch, name: str):
    """Import one of the example's scripts under a name no other module has."""
    spec = importlib.util.spec_from_file_location(f"_arc_{name}", ARC / f"{name}.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    return module


class Solver(Agent):
    @strategy(CodeActStrategy())
    async def handle(self, state: str) -> str:
        """Play one turn."""
        ...

    @strategy(PredictStrategy())
    async def summarize(self, notes: str) -> str:
        """Summarize the notes."""
        ...


def _span(name: str, start: int, tokens: dict[str, int]) -> dict:
    attributes = [
        {"key": f"llm.token_count.{key}", "value": {"intValue": str(value)}}
        for key, value in tokens.items()
    ]
    return {"name": name, "startTimeUnixNano": str(start), "attributes": attributes}


def _write_trace(run: Path, *spans: dict) -> None:
    (run / "traces").mkdir()
    doc = {"resourceSpans": [{"scopeSpans": [{"spans": list(spans)}]}]}
    (run / "traces" / "run.jsonl").write_text(json.dumps(doc) + "\n")


TOKENS = {
    "prompt": 2_000_000,
    "completion": 100_000,
    "prompt_details.cache_read": 800_000,
    "completion_details.reasoning": 40_000,
}


async def test_a_run_is_priced_from_its_own_trace(tmp_path, monkeypatch, capsys):
    cost_report = _load(monkeypatch, "cost_report")
    enable_tracing(exporters=[exporters.jsonl(trace_dir=str(tmp_path / "traces"))])
    code = tool_reply("execute_python", {"code": "return_result('done')"})
    assert await Solver(llm=fake_llm(code, usage=USAGE)).handle("grid") == "done"
    flush_traces()

    assert cost_report.run_tokens(tmp_path) == ONE_CALL

    prices = ["--price-in", "1.25", "--price-cached", "0.125", "--price-out", "10"]
    monkeypatch.setattr(sys, "argv", ["cost_report.py", str(tmp_path), *prices])
    cost_report.main()
    # 1.2M uncached x $1.25 + 0.8M cached x $0.125 + 0.1M output x $10 = 1.50 + 0.10 + 1.00
    assert capsys.readouterr().out.splitlines()[-1].split() == ["TOTAL", "2.60"]


def test_a_call_that_litellm_also_recorded_counts_once(tmp_path, monkeypatch):
    _write_trace(tmp_path, _span("aresponses", 2, TOKENS), _span("llm_call", 1, TOKENS))
    assert _load(monkeypatch, "cost_report").run_tokens(tmp_path) == ONE_CALL


@pytest.mark.parametrize("name", ["aresponses", "responses", "acompletion", "completion"])
def test_a_run_with_only_litellm_spans_still_counts(tmp_path, monkeypatch, name):
    _write_trace(tmp_path, _span(name, 1, TOKENS), _span("generation", 1, TOKENS))
    assert _load(monkeypatch, "cost_report").run_tokens(tmp_path) == ONE_CALL


def test_a_failed_call_without_usage_is_not_counted(tmp_path, monkeypatch):
    _write_trace(tmp_path, _span("llm_call", 1, {}), _span("llm_call", 2, TOKENS))
    assert _load(monkeypatch, "cost_report").run_tokens(tmp_path) == ONE_CALL


def test_litellm_spans_without_usage_do_not_replace_llm_call(tmp_path, monkeypatch):
    _write_trace(tmp_path, _span("acompletion", 2, {}), _span("llm_call", 1, TOKENS))
    assert _load(monkeypatch, "cost_report").run_tokens(tmp_path) == ONE_CALL


async def test_the_dashboard_shows_calls_tokens_rounds_and_cost(tmp_path, monkeypatch):
    pytest.importorskip("rich")
    exporter = _load(monkeypatch, "viewer_event_exporter").ViewerEventExporter(tmp_path)
    viewer = _load(monkeypatch, "viewer")
    enable_tracing(exporters=[exporter])
    llm = fake_llm(
        tool_reply("execute_python", {"code": "short = await self.summarize('notes')"}),
        json.dumps({"value": "short"}),
        tool_reply("execute_python", {"code": "return_result(short)"}),
        usage=USAGE,
        model="openai/gpt-5.5",
    )
    assert await Solver(llm=llm).handle("grid") == "short"
    flush_traces()

    tracker = viewer.GameTracker("ls20", tmp_path, "team_leader")
    tracker.poll()
    stats = tracker.stats
    assert stats.total_llm_calls == 3
    assert (stats.input_tokens, stats.total_cache_read) == (6_000_000, 2_400_000)
    assert (stats.output_tokens, stats.total_reasoning) == (300_000, 120_000)
    assert (stats.num_tool_calls, stats.num_python_blocks) == (2, 2)
    assert stats.total_rounds == 2  # the summary call has no tools, so it is no round
    # Per call at the viewer's gpt-5.5 prices: 1.2M x $5 + 0.8M x $0.50 + 0.1M x $30 = $9.40
    assert stats.cost() == pytest.approx(3 * 9.40)


def _dashboard_calls(
    run: Path, monkeypatch, *calls: tuple[str, str, int, int], hide_inputs: bool = False
) -> int:
    """Record ``(name, generation, start, end)`` spans; return the calls the dashboard gets."""
    exporter = _load(monkeypatch, "viewer_event_exporter").ViewerEventExporter(run)
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))  # each span is its own batch
    tracer = provider.get_tracer("test")
    turn = trace.set_span_in_context(tracer.start_span("method.handle", start_time=1))
    parents = {
        generation: trace.set_span_in_context(tracer.start_span("generation", turn, start_time=1))
        for generation in sorted({call[1] for call in calls})
    }
    for name, generation, start, end in calls:
        span = tracer.start_span(name, parents[generation], start_time=start)
        span.set_attributes({f"llm.token_count.{key}": value for key, value in TOKENS.items()})
        if name != "llm_call" and not hide_inputs:
            span.set_attribute("llm.input_messages.0.message.role", "system")
        span.end(end_time=end)
    lines = exporter.events_path.read_text().splitlines()
    events = [event for event in map(json.loads, lines) if event["event"] == "llm_call"]
    assert [event["depth_round"] for event in events] == list(range(len(events)))
    assert all(event["input_tokens"] == TOKENS["prompt"] for event in events)
    return len(events)


@pytest.mark.parametrize("name", ["aresponses", "responses", "acompletion", "completion"])
def test_the_dashboard_counts_a_call_that_litellm_also_recorded_once(tmp_path, monkeypatch, name):
    turn_1 = (name, "a", 20, 30), ("llm_call", "a", 10, 40)
    turn_2 = (name, "a", 60, 70), ("llm_call", "a", 50, 80)
    assert _dashboard_calls(tmp_path, monkeypatch, *turn_1, *turn_2) == 2


def test_the_dashboard_counts_a_call_whose_litellm_span_hides_its_inputs(tmp_path, monkeypatch):
    # OPENINFERENCE_HIDE_INPUTS: LiteLLM's span has no messages, so it is not counted
    call = ("acompletion", "a", 20, 30), ("llm_call", "a", 10, 40)
    assert _dashboard_calls(tmp_path, monkeypatch, *call, hide_inputs=True) == 1


def test_the_dashboard_counts_two_overlapping_calls_of_a_generation(tmp_path, monkeypatch):
    calls = [
        ("acompletion", "a", 11, 30),
        ("acompletion", "a", 2, 40),
        ("llm_call", "a", 10, 70),
        ("llm_call", "a", 1, 80),
    ]
    assert _dashboard_calls(tmp_path, monkeypatch, *calls) == 2


@pytest.mark.parametrize(
    "calls",
    [
        [("acompletion", "a", 20, 30), ("acompletion", "a", 60, 70)],
        [("llm_call", "a", 10, 40), ("llm_call", "a", 50, 80)],
        [("acompletion", "a", 20, 30), ("llm_call", "a", 50, 80)],
        [("acompletion", "a", 20, 30), ("llm_call", "b", 10, 40)],
        [("acompletion", "a", 20, 30), ("acompletion", "a", 10, 40)],
        [("llm_call", "a", 20, 30), ("llm_call", "a", 10, 40)],
    ],
    ids=[
        "only-litellm",
        "only-llm-call",
        "one-after-the-other",
        "two-generations-at-once",
        "only-litellm-at-once",
        "only-llm-call-at-once",
    ],
)
def test_the_dashboard_counts_separate_calls_separately(tmp_path, monkeypatch, calls):
    assert _dashboard_calls(tmp_path, monkeypatch, *calls) == 2
