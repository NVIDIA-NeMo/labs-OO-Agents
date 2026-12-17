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


async def generate(agent: A, llm: RecordingLLM, **kwargs) -> None:
    llm_token = _current_llm_var.set(llm)
    method_token = _current_method_var.set(type(agent).respond)
    try:
        await agent.runtime.generate(tools=[], **kwargs)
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
