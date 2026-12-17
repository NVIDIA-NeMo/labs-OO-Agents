# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-dispatch context-window guard in ``ActorRuntime.generate``.

A request whose estimated input plus reply reserve does not fit the model's
context window is never sent as is: the runtime archives the oldest events
first (no model call), records the fallback (a ``Summary`` with
``reason="context_guard"``, a ``nooa.compaction.applied`` span event and a Gym
``CompactionRecord``) and sends the smaller request.
"""

from __future__ import annotations

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nooa import Agent
from nooa.errors import GenerationError
from nooa.events import Message, Summary
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.runtime.hooks import set_hooks
from nooa.unifiedllm import FakeLLMClient, LLMResponse, LLMUsage

WINDOW = 10_000
MAX_TOKENS = 2_000
EVENT_CHARS = 1_000  # 250 tokens each at the cold-start 4 chars/token


class RecordingLLM(FakeLLMClient):
    """Fake client with a fixed window that records the size of every request it receives."""

    def __init__(self, window: int | None) -> None:
        super().__init__()
        self._context_window = window
        self.sent_chars: list[int] = []

    async def acall(self, messages, **kwargs):  # type: ignore[override]
        chars = sum(len(str(m)) for m in messages)
        self.sent_chars.append(chars)
        # Report usage at ~4 chars/token, so the runtime's calibrated ratio stays near it.
        usage = LLMUsage(input_tokens=max(1, chars // 4), output_tokens=5)
        return LLMResponse(content="ok", usage=usage)


class A(Agent, llm=FakeLLMClient()):
    async def respond(self, prompt: str) -> str:
        """Respond to {prompt}."""
        ...


def make_agent(window: int | None, events: int) -> tuple[A, RecordingLLM]:
    llm = RecordingLLM(window)
    agent = A(llm=llm)
    for i in range(events):
        agent.event_manager.add(Message(content=f"{i:04d}" + "x" * EVENT_CHARS))
    return agent, llm


async def generate(agent: A, llm: RecordingLLM, tools: list | None = None, **kwargs) -> None:
    llm_token = _current_llm_var.set(llm)
    method_token = _current_method_var.set(type(agent).respond)
    try:
        await agent.runtime.generate(tools=tools or [], **kwargs)
    finally:
        _current_llm_var.reset(llm_token)
        _current_method_var.reset(method_token)


def guard_summaries(agent: A) -> list[Summary]:
    return [
        agent.event_manager[tag]
        for tag in agent.event_manager.keys()
        if isinstance(agent.event_manager[tag], Summary)
        and agent.event_manager[tag].reason == "context_guard"
    ]


def add_middleware(agent: A) -> list[int]:
    """Register a pass-through llm_call middleware; return the message counts it saw."""
    seen: list[int] = []

    async def record(ctx, nxt):
        seen.append(len(ctx.messages))
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", record)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("middleware", [False, True], ids=["fast_path", "middleware"])
async def test_guard_archives_before_the_first_send(middleware, caplog):
    # 40 events of ~1,000 chars: ~10,000 estimated input tokens + 2,000 reply > 10,000 window.
    agent, llm = make_agent(WINDOW, 40)
    seen = add_middleware(agent) if middleware else None
    before = len(agent.event_manager.keys())
    with caplog.at_level("WARNING", logger="nooa.runtime.actor"):
        await generate(agent, llm, max_tokens=MAX_TOKENS)

    assert len(llm.sent_chars) == 1  # one send, no provider error, no retry
    # The request that went out fits: estimate (4 chars/token) + reply reserve <= window.
    assert llm.sent_chars[0] / 4 + MAX_TOKENS < WINDOW
    assert len(agent.event_manager.keys()) < before
    [summary] = guard_summaries(agent)
    assert "context-window guard before sending" in summary.summary_text
    assert f"window {WINDOW:,}" in summary.summary_text
    assert f"reply reserve {MAX_TOKENS:,}" in summary.summary_text
    assert any("context-window guard" in rec.getMessage() for rec in caplog.records)
    if middleware:
        assert seen  # the middleware path sent the guarded request


@pytest.mark.asyncio
@pytest.mark.parametrize("middleware", [False, True], ids=["fast_path", "middleware"])
async def test_no_archive_when_the_request_fits(middleware):
    agent, llm = make_agent(WINDOW, 5)
    if middleware:
        add_middleware(agent)
    before = agent.event_manager.keys()
    await generate(agent, llm, max_tokens=MAX_TOKENS)
    assert len(llm.sent_chars) == 1
    assert agent.event_manager.keys()[: len(before)] == before  # only the reply was added
    assert not guard_summaries(agent)


@pytest.mark.asyncio
async def test_no_op_when_the_window_is_unknown():
    agent, llm = make_agent(None, 40)
    before = agent.event_manager.keys()
    await generate(agent, llm, max_tokens=MAX_TOKENS)
    assert len(llm.sent_chars) == 1
    assert agent.event_manager.keys()[: len(before)] == before
    assert not guard_summaries(agent)


@pytest.mark.asyncio
async def test_reply_reserve_counts_toward_the_window():
    # ~6,000 estimated input tokens fit 10,000 alone, but not with a 5,000-token reply cap.
    agent, llm = make_agent(WINDOW, 24)
    await generate(agent, llm, max_tokens=1_000)
    assert not guard_summaries(agent)
    await generate(agent, llm, max_tokens=5_000)
    assert guard_summaries(agent)


@pytest.mark.asyncio
async def test_guard_archive_is_a_span_event(monkeypatch):
    from nooa.tracing._hooks_impl import OpenInferenceHooks

    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_hooks(OpenInferenceHooks(tracer=provider.get_tracer("test")))
    try:
        agent, llm = make_agent(WINDOW, 40)
        try:
            await agent.respond("hi")  # a traced agent call: the guard runs inside its spans
        except GenerationError:
            pass  # the fake only answers text; the first request is what matters here
    finally:
        set_hooks(None)
    events = [
        event
        for span in exporter.get_finished_spans()
        for event in span.events
        if event.name == "nooa.compaction.applied"
    ]
    event = events[0]
    assert event.attributes["nooa.compaction.reason"] == "context_guard"
    assert "context-window guard before sending" in event.attributes["nooa.compaction.message"]
    assert event.attributes["nooa.compaction.collapsed_count"] > 0


@pytest.mark.asyncio
async def test_guard_archive_is_a_gym_compaction_record():
    nooa_bench_gym = pytest.importorskip("nooa_bench.gym")

    agent, llm = make_agent(WINDOW, 40)
    hooks = nooa_bench_gym._ToolHooks([])
    hooks._watch(agent)
    try:
        await generate(agent, llm, max_tokens=MAX_TOKENS)
    finally:
        hooks.close()
    [record] = hooks.compactions
    assert (record.outcome, record.trigger, record.reason) == (
        "applied",
        "automatic",
        "context_guard",
    )
    assert record.collapsed_tags
    assert "context-window guard before sending" in record.summary


def test_error_driven_archive_is_marked_context_error():
    from nooa.context_blocks.models import ContextWindowStats

    agent, _ = make_agent(WINDOW, 40)
    agent.runtime._last_context_stats = ContextWindowStats(
        context_blocks_count=1,
        events_count=40,
        prompt_tokens=12_000,
        context_blocks_chars=1_000,
        events_chars=40 * EVENT_CHARS,
        model_context_window=WINDOW,
    )
    agent.runtime._archive_on_context_error(WINDOW)
    summaries = [
        agent.event_manager[tag]
        for tag in agent.event_manager.keys()
        if isinstance(agent.event_manager[tag], Summary)
    ]
    [summary] = summaries
    assert summary.reason == "context_error"
    assert summary.summary_text.startswith("context-window API error")


# --- size basis: tool-call content counts ------------------------------------------------------

TOOL_WINDOW = 64_000
TOOL_REPLY = 4_000


def add_tool_calls(agent: A, count: int, result_chars: int = 4_000) -> None:
    from nooa.context_blocks.events import ToolCallEvent, ToolResult

    for i in range(count):
        agent.event_manager.add(
            ToolCallEvent(
                tool_call_id=f"c{i}",
                name="execute_python",
                arguments={"code": f"x = {i}"},
                result=ToolResult(tool_call_id=f"c{i}", content="y" * result_chars),
            )
        )


def tool_heavy_agent() -> tuple[A, RecordingLLM]:
    """30 tool calls with ~4,000-char results, a short message; one calibrated round trip."""
    llm = RecordingLLM(TOOL_WINDOW)
    agent = A(llm=llm)
    add_tool_calls(agent, 30)
    agent.event_manager.add(Message(content="hello"))
    return agent, llm


def non_summary_events(agent: A) -> list[str]:
    return [
        t for t in agent.event_manager.keys() if not isinstance(agent.event_manager[t], Summary)
    ]


@pytest.mark.asyncio
async def test_tool_heavy_history_that_fits_is_not_archived():
    # Reviewer repro: tool-call content is invisible to the rendered-block char counts, so a
    # ratio calibrated on them is inflated (~4.7 tokens/char) and one 20,000-char message made
    # the guard estimate ~128k for a real ~38k request and archive the whole history.
    agent, llm = tool_heavy_agent()
    await generate(agent, llm, max_tokens=TOOL_REPLY)
    assert not guard_summaries(agent)
    agent.event_manager.add(Message(content="z" * 20_000))
    await generate(agent, llm, max_tokens=TOOL_REPLY)
    assert not guard_summaries(agent)
    assert len(llm.sent_chars) == 2
    # The guard's ratio is on the request's own basis: close to the fake's ~4 chars per token.
    assert 0.2 < agent.runtime._request_tokens_per_char < 0.35


@pytest.mark.asyncio
async def test_tool_heavy_history_that_does_not_fit_archives_only_part():
    agent, llm = tool_heavy_agent()
    await generate(agent, llm, max_tokens=TOOL_REPLY)
    agent.event_manager.add(Message(content="z" * 120_000))  # ~30k more tokens: ~64k > window
    before = len(non_summary_events(agent))
    await generate(agent, llm, max_tokens=TOOL_REPLY)
    [summary] = guard_summaries(agent)
    archived = len(summary.children_tags)
    assert 0 < archived < before - 1  # part of the history, not all of it
    margin = max(int(TOOL_WINDOW * 0.02), 256)
    assert llm.sent_chars[-1] / 4 + TOOL_REPLY + margin <= TOOL_WINDOW  # the request sent fits


# --- fixed (non-event) part ---------------------------------------------------------------------


def big_tool(description_chars: int) -> dict:
    """A tool schema whose description is ``description_chars`` long (fixed, non-event input)."""
    return {
        "type": "function",
        "function": {"name": "big", "description": "d" * description_chars, "parameters": {}},
    }


@pytest.mark.asyncio
async def test_fixed_part_alone_too_large_sends_without_archiving(caplog):
    agent, llm = make_agent(WINDOW, 10)
    before = agent.event_manager.keys()
    with caplog.at_level("WARNING", logger="nooa.runtime.actor"):
        # ~10,000 tokens of tool schema alone: no archive can make the request fit.
        await generate(agent, llm, tools=[big_tool(40_000)], max_tokens=MAX_TOKENS)
    assert len(llm.sent_chars) == 1
    assert not guard_summaries(agent)
    assert agent.event_manager.keys()[: len(before)] == before
    assert any("archiving cannot help" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
async def test_fixed_part_above_target_archives_only_to_fit():
    # Archive target: 60% of 70% of (10,000 - 2,000) = 3,360 tokens. The ~4,000-token tool
    # schema alone is above it, so reaching the target would archive every event; the guard
    # archives only enough to fit the window instead.
    agent, llm = make_agent(WINDOW, 40)
    tools = [big_tool(16_000)]
    await generate(agent, llm, tools=tools, max_tokens=MAX_TOKENS)
    [summary] = guard_summaries(agent)
    assert "fixed part exceeds the target" in summary.summary_text
    assert 0 < len(summary.children_tags) < 40
    assert len(non_summary_events(agent)) >= 5  # events kept beyond the new reply
    margin = max(int(WINDOW * 0.02), 256)
    schema_chars = len(str(tools))
    assert (llm.sent_chars[-1] + schema_chars) / 4 + MAX_TOKENS + margin <= WINDOW


# --- passes, no-op archive, reserve -------------------------------------------------------------


@pytest.mark.asyncio
async def test_guard_stops_after_the_pass_cap(monkeypatch, caplog):
    from nooa.runtime.actor import _CONTEXT_GUARD_MAX_PASSES

    agent, llm = make_agent(WINDOW, 40)
    calls: list[int] = []

    def archive_nothing_but_claim_one(*args, **kwargs) -> int:
        calls.append(1)
        return 1  # never shrinks the request

    monkeypatch.setattr(agent.runtime, "_archive_oldest_to_target", archive_nothing_but_claim_one)
    with caplog.at_level("WARNING", logger="nooa.runtime.actor"):
        await generate(agent, llm, max_tokens=MAX_TOKENS)
    assert len(calls) == _CONTEXT_GUARD_MAX_PASSES
    assert len(llm.sent_chars) == 1  # still sent once, as is
    archived_logs = [r for r in caplog.records if "oldest events before sending" in r.getMessage()]
    assert len(archived_logs) == _CONTEXT_GUARD_MAX_PASSES


@pytest.mark.asyncio
async def test_guard_warns_and_sends_when_no_events_could_be_archived(monkeypatch, caplog):
    agent, llm = make_agent(WINDOW, 40)
    monkeypatch.setattr(agent.runtime, "_archive_oldest_to_target", lambda *a, **k: 0)
    with caplog.at_level("WARNING", logger="nooa.runtime.actor"):
        await generate(agent, llm, max_tokens=MAX_TOKENS)
    assert len(llm.sent_chars) == 1
    assert any("no events could be archived" in r.getMessage() for r in caplog.records)


def test_archive_of_a_single_summary_history_is_a_no_op():
    # The whole history is one large summary: collapsing its own range would archive nothing
    # and overwrite its text, so the shared archive reports 0 and leaves the text alone.
    agent, _ = make_agent(WINDOW, 40)
    tags = agent.event_manager.keys()
    tag = agent.event_manager.collapse(tags[0], tags[-1], summary_text="S" * 48_000)
    assert agent.event_manager.keys() == [tag]
    archived = agent.runtime._archive_oldest_to_target(
        WINDOW,
        14_000,
        events_tok=12_000,
        reserved_output_tokens=MAX_TOKENS,
        fit_tok=WINDOW - MAX_TOKENS - 256,
        reason="context_guard",
        summary_prefix="test",
        log_prefix="test",
    )
    assert archived == 0
    assert agent.event_manager.keys() == [tag]
    assert agent.event_manager[tag].summary_text == "S" * 48_000


def test_guard_archive_keeps_the_newest_event():
    # Even when the shed would take every event, the guard keeps the newest one: the
    # input this call is meant to process is never replaced by a sizing marker.
    agent, _ = make_agent(WINDOW, 4)
    tags = agent.event_manager.keys()
    archived = agent.runtime._archive_oldest_to_target(
        WINDOW,
        50_000,
        events_tok=48_000,
        reserved_output_tokens=MAX_TOKENS,
        fit_tok=WINDOW - MAX_TOKENS - 256,
        keep_newest=1,
        reason="context_guard",
        summary_prefix="test",
        log_prefix="test",
    )
    assert archived == len(tags) - 1
    assert agent.event_manager.keys()[-1] == tags[-1]


def test_collapse_oldest_skips_a_single_summary():
    from nooa.runtime.actor import _collapse_oldest

    agent, _ = make_agent(WINDOW, 4)
    tags = agent.event_manager.keys()
    tag = agent.event_manager.collapse(tags[0], tags[-1], summary_text="kept")
    assert tag == "1..4"
    assert _collapse_oldest(agent.event_manager, [tag], 1, "replaced") == 0
    assert agent.event_manager[tag].summary_text == "kept"
    # A single plain event is still archived (into a one-event summary).
    agent.event_manager.add(Message(content="later"))
    later = agent.event_manager.keys()[-1]
    assert _collapse_oldest(agent.event_manager, [later], 1, "one") == 1


@pytest.mark.asyncio
async def test_max_tokens_unset_leaves_the_fallback_reserve_out():
    # Without max_tokens the reserve is a planning fallback: neither the trigger nor the
    # archive target counts it. ~7,500 tokens fit 10,000 without it (not with a 4,096 reserve).
    agent, llm = make_agent(WINDOW, 30)
    await generate(agent, llm)
    assert agent.runtime._last_context_stats.output_reserve_is_fallback
    assert not guard_summaries(agent)
    # Too large even without a reserve: the target uses the whole window (cap = 70% of it).
    for _ in range(20):
        agent.event_manager.add(Message(content="w" * EVENT_CHARS))
    await generate(agent, llm)
    [summary] = guard_summaries(agent)
    assert "reply reserve 0" in summary.summary_text
    assert f"cap={int(WINDOW * 0.70):,}" in summary.summary_text
