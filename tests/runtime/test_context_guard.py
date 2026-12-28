# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pre-dispatch context-window guard in ``ActorRuntime.generate``.

A request whose estimated input plus reply reserve does not fit the model's
context window is never sent as is: the runtime archives the oldest events
first (no model call), records the fallback (a ``Summary`` with
``reason="context_guard"``, a ``nooa.compaction.applied`` span event and a Gym
``CompactionRecord``) and sends the smaller request.

The estimate is the LLM's ``estimate_tokens`` (``nooa.llm``): the fakes here
report no usage unless a test says so, so it stays at the default four
characters per token and ``default_estimate`` gives the size of what was sent.
"""

from __future__ import annotations

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic import BaseModel

from nooa import Agent
from nooa.events import Message, Summary
from nooa.llm import LLMRequest, LLMResponse, LLMUsage, Output, Text, Tool
from nooa.llm.estimate import default_estimate
from nooa.llm.testing import FAKE_CAPABILITIES, FakeLLM, fake_llm
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.runtime.hooks import set_hooks

WINDOW = 10_000
MAX_TOKENS = 2_000
EVENT_CHARS = 1_000  # 250 tokens each at the default 4 chars/token


def make_llm(window: int | None, max_tokens: int | None = MAX_TOKENS) -> FakeLLM:
    """A fake with a fixed window and reply ceiling that answers every call with empty text."""
    capabilities = FAKE_CAPABILITIES.model_copy(update={"context_window": window})
    return fake_llm(capabilities=capabilities, max_output_tokens=max_tokens, strict=False)


def sent_tokens(llm: FakeLLM, index: int = -1) -> int:
    """The default estimate of a request the fake was sent (turns, tools and output type)."""
    return default_estimate(llm.requests[index])


class A(Agent, llm=fake_llm()):
    async def respond(self, prompt: str) -> str:
        """Respond to {prompt}."""
        ...


def make_agent(
    window: int | None, events: int, max_tokens: int | None = MAX_TOKENS
) -> tuple[A, FakeLLM]:
    llm = make_llm(window, max_tokens)
    agent = A(llm=llm)
    for i in range(events):
        agent.event_manager.add(Message(content=f"{i:04d}" + "x" * EVENT_CHARS))
    return agent, llm


async def generate(agent: A, llm: FakeLLM, tools: tuple | list | None = None) -> None:
    llm_token = _current_llm_var.set(llm)
    method_token = _current_method_var.set(type(agent).respond)
    try:
        await agent.runtime.generate(tools=tools or ())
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
    """Register a pass-through llm_call middleware; return the turn counts it saw."""
    seen: list[int] = []

    async def record(ctx, nxt):
        seen.append(len(ctx.request.turns))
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
        await generate(agent, llm)

    assert len(llm.requests) == 1  # one send, no provider error, no retry
    # The request that went out fits: estimate + reply reserve <= window.
    assert sent_tokens(llm) + MAX_TOKENS < WINDOW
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
    await generate(agent, llm)
    assert len(llm.requests) == 1
    assert agent.event_manager.keys()[: len(before)] == before  # only the reply was added
    assert not guard_summaries(agent)


@pytest.mark.asyncio
async def test_no_op_when_the_window_is_unknown():
    agent, llm = make_agent(None, 40)
    before = agent.event_manager.keys()
    await generate(agent, llm)
    assert len(llm.requests) == 1
    assert agent.event_manager.keys()[: len(before)] == before
    assert not guard_summaries(agent)


@pytest.mark.asyncio
async def test_reply_reserve_counts_toward_the_window():
    # ~6,000 estimated input tokens fit 10,000 alone, but not with a 5,000-token reply ceiling.
    agent, small = make_agent(WINDOW, 24, max_tokens=1_000)
    await generate(agent, small)
    assert not guard_summaries(agent)
    await generate(agent, make_llm(WINDOW, max_tokens=5_000))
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
        agent, _ = make_agent(WINDOW, 40)
        try:
            await agent.respond("hi")  # a traced agent call: the guard runs inside its spans
        except Exception:  # noqa: BLE001 - the fake answers empty text; the first request matters
            pass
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
        await generate(agent, llm)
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


@pytest.mark.asyncio
async def test_context_exceeded_recovery_is_marked_context_error():
    # The guard estimate fits, the provider still rejects: main's ContextExceeded recovery
    # archives (marked context_error, not context_guard) and retries once.
    from nooa.llm import ContextExceeded

    capabilities = FAKE_CAPABILITIES.model_copy(update={"context_window": WINDOW})
    llm = fake_llm(ContextExceeded("too long"), "answer", capabilities=capabilities)
    agent = A(llm=llm)
    for i in range(10):
        agent.event_manager.add(Message(content=f"{i:04d}" + "x" * EVENT_CHARS))
    await generate(agent, llm)
    assert len(llm.requests) == 2
    assert not guard_summaries(agent)
    [summary] = [e for e in agent.event_manager.values() if isinstance(e, Summary)]
    assert summary.reason == "context_error"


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


def calibrating_llm(window: int, max_tokens: int) -> FakeLLM:
    """A fake that reports usage at the default 4 chars/token, so the adapter calibrates."""

    def reply(request: LLMRequest) -> LLMResponse:
        usage = LLMUsage(input_tokens=max(1, default_estimate(request)), output_tokens=5)
        return LLMResponse(
            output=Output(parts=(Text(text="ok"),)), usage=usage, model_name="fake-model"
        )

    capabilities = FAKE_CAPABILITIES.model_copy(update={"context_window": window})
    return fake_llm(
        *([reply] * 10), capabilities=capabilities, max_output_tokens=max_tokens, strict=False
    )


def tool_heavy_agent() -> tuple[A, FakeLLM]:
    """30 tool calls with ~4,000-char results, a short message; calibrated round trips."""
    llm = calibrating_llm(TOOL_WINDOW, TOOL_REPLY)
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
    # Reviewer repro (#818): tool-call content must count in the size basis, or a calibrated
    # ratio inflates and one 20,000-char message makes a ~38k request look like ~128k.
    agent, llm = tool_heavy_agent()
    await generate(agent, llm)
    assert not guard_summaries(agent)
    agent.event_manager.add(Message(content="z" * 20_000))
    await generate(agent, llm)
    assert not guard_summaries(agent)
    assert len(llm.requests) == 2
    # The estimate the guard used is the request's real size (within rounding).
    estimated = agent.runtime.estimated_prompt_tokens
    assert estimated is not None
    assert abs(estimated - sent_tokens(llm)) <= 0.05 * sent_tokens(llm)


@pytest.mark.asyncio
async def test_tool_heavy_history_that_does_not_fit_archives_only_part():
    agent, llm = tool_heavy_agent()
    await generate(agent, llm)
    agent.event_manager.add(Message(content="z" * 120_000))  # ~30k more tokens: ~64k > window
    before = len(non_summary_events(agent))
    await generate(agent, llm)
    [summary] = guard_summaries(agent)
    archived = len(summary.children_tags)
    assert 0 < archived < before - 1  # part of the history, not all of it
    margin = max(int(TOOL_WINDOW * 0.02), 256)
    assert sent_tokens(llm) + TOOL_REPLY + margin <= TOOL_WINDOW  # the request sent fits


# --- fixed (non-event) part ---------------------------------------------------------------------


class _Args(BaseModel):
    query: str


def big_tool(description_chars: int) -> Tool:
    """A tool whose description is ``description_chars`` long (fixed, non-event input)."""
    return Tool(name="big", description="d" * description_chars, parameters_model=_Args)


@pytest.mark.asyncio
async def test_fixed_part_alone_too_large_sends_without_archiving(caplog):
    agent, llm = make_agent(WINDOW, 10)
    before = agent.event_manager.keys()
    with caplog.at_level("WARNING", logger="nooa.runtime.actor"):
        # ~10,000 tokens of tool schema alone: no archive can make the request fit.
        await generate(agent, llm, tools=[big_tool(40_000)])
    assert len(llm.requests) == 1
    assert not guard_summaries(agent)
    assert agent.event_manager.keys()[: len(before)] == before
    assert any("archiving cannot help" in rec.getMessage() for rec in caplog.records)


@pytest.mark.asyncio
async def test_fixed_part_above_target_archives_only_to_fit():
    # Archive target: 60% of 70% of (10,000 - 2,000) = 3,360 tokens. The ~4,000-token tool
    # schema alone is above it, so reaching the target would archive every event; the guard
    # archives only enough to fit the window instead.
    agent, llm = make_agent(WINDOW, 40)
    await generate(agent, llm, tools=[big_tool(16_000)])
    [summary] = guard_summaries(agent)
    assert "fixed part exceeds the target" in summary.summary_text
    assert 0 < len(summary.children_tags) < 40
    assert len(non_summary_events(agent)) >= 5  # events kept beyond the new reply
    margin = max(int(WINDOW * 0.02), 256)
    assert sent_tokens(llm) + MAX_TOKENS + margin <= WINDOW  # tools included in the estimate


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
        await generate(agent, llm)
    assert len(calls) == _CONTEXT_GUARD_MAX_PASSES
    assert len(llm.requests) == 1  # still sent once, as is
    archived_logs = [r for r in caplog.records if "oldest events before sending" in r.getMessage()]
    assert len(archived_logs) == _CONTEXT_GUARD_MAX_PASSES


@pytest.mark.asyncio
async def test_guard_warns_and_sends_when_no_events_could_be_archived(monkeypatch, caplog):
    agent, llm = make_agent(WINDOW, 40)
    monkeypatch.setattr(agent.runtime, "_archive_oldest_to_target", lambda *a, **k: 0)
    with caplog.at_level("WARNING", logger="nooa.runtime.actor"):
        await generate(agent, llm)
    assert len(llm.requests) == 1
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
async def test_no_reply_ceiling_leaves_the_reserve_out():
    # Without a loaded reply ceiling the reserve is a planning fallback: neither the trigger
    # nor the archive target counts it. ~8,300 tokens fit 10,000 without it (not with 4,096).
    agent, llm = make_agent(WINDOW, 24, max_tokens=None)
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
