# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stored-state summaries are independent of prompt projection."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest

from nooa import Agent, Block, strategy
from nooa.agents import TokenBudgetSummarizer
from nooa.agents.summarization import summary_fork_active
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.context_blocks import ScopedContext
from nooa.context_blocks.events import ToolCallEvent, ToolResult
from nooa.default_context_view import PredictView
from nooa.errors import SummarizationError
from nooa.events import Message, SummaryFailed
from nooa.runtime.harness_metrics import HarnessMetrics, harness_metrics_session
from nooa.runtime.middleware import LLMCallContext
from nooa.strategies import CodeActStrategy, PredictStrategy
from nooa.strategies.pure_python import PurePythonStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, LLMUsage, ToolCall


def setup(preserve=1):
    agent = Agent(llm=FakeLLMClient())
    for i in range(4):
        agent.event_manager.add(Message(content=f"STORED FACT {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=preserve)
    )
    ctx = LLMCallContext(
        agent=agent,
        runtime=agent.runtime,
        client=agent.llm,
        messages=[{"role": "user", "content": "PARENT PROJECTION ONLY"}],
        params={"tools": [object()], "prompt_cache_key": "parent-shard"},
    )
    return agent, summarizer, ctx


def carrying_source(agent, ctx, reply="summary"):
    """A parent request that contains every stored event, so the summary can reuse it."""
    return ctx.model_copy(
        update={
            "event_ids": frozenset(event.id for event in agent.event_manager.values()),
            "params": {},
            "client": FakeLLMClient([LLMResponse(content=reply)]),
        }
    )


async def dispatch(ctx, tokens=1000):
    ctx.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=tokens))
    return ctx


async def trigger(agent, ctx):
    return await agent.event_manager.run_middleware("llm_call", ctx, dispatch)


def history(agent):
    """Tags of the stored history, without SummaryFailed records (metadata, never shown)."""
    return [
        tag for tag, event in agent.event_manager.items() if not isinstance(event, SummaryFailed)
    ]


def failures(agent):
    """The SummaryFailed records in the agent's history, oldest first."""
    return [event for event in agent.event_manager.values() if isinstance(event, SummaryFailed)]


async def test_under_budget_does_not_prepare_summary_source(monkeypatch):
    agent, summarizer, ctx = setup()

    def unexpected(*args, **kwargs):
        pytest.fail("Summary preparation ran below the token threshold")

    monkeypatch.setattr(summarizer, "_select_source", unexpected)
    monkeypatch.setattr(summarizer, "_render_range_to_markdown", unexpected)
    monkeypatch.setattr(Message, "model_dump_json", unexpected)
    monkeypatch.setattr(ctx.client, "count_tokens", unexpected)
    result = await agent.event_manager.run_middleware(
        "llm_call", ctx, lambda request: dispatch(request, tokens=1)
    )
    assert result.response.content == "parent"
    assert summarizer._pending_task is None
    await agent.aclose()


async def test_cached_summary_does_not_prepare_standalone_prompt(monkeypatch):
    agent, summarizer, ctx = setup()
    ctx = carrying_source(agent, ctx)

    def unexpected(*args, **kwargs):
        pytest.fail("Standalone prompt preparation ran for a cached summary")

    monkeypatch.setattr(summarizer, "_render_range_to_markdown", unexpected)
    monkeypatch.setattr(ctx.client, "count_tokens", unexpected)
    await trigger(agent, ctx)
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


class HidesMessages(PredictView):
    """Leaves stored messages out of the request."""

    async def assemble(self, owner, call):
        async for item in super().assemble(owner, call):
            if not isinstance(item, Message):
                yield item


class AddsBlock(PredictView):
    """A customized default view that still carries the full history."""

    async def assemble(self, owner, call):
        async for item in super().assemble(owner, call):
            yield item
        yield Block(key="extra", content="EXTRA BLOCK")


@pytest.mark.parametrize(
    ("view", "reuses"),
    [(PredictView, True), (AddsBlock, True), (HidesMessages, False)],
    ids=["default", "subclass", "hides-source"],
)
async def test_real_parent_reuses_request_only_when_it_carries_the_source(view, reuses):
    class RecordingClient(FakeLLMClient):
        def __init__(self):
            super().__init__(
                [
                    LLMResponse(content='{"value":"parent"}', usage=LLMUsage(input_tokens=1000)),
                    LLMResponse(content='{"value":"summary"}'),
                ]
            )
            self.requests = []

        async def acall(self, messages, **kwargs):
            self.requests.append(json.dumps(messages, default=lambda value: value.model_dump()))
            return await super().acall(messages, **kwargs)

    class Parent(Agent):
        @strategy(PredictStrategy(), context={"parent_only": "PARENT_DECORATOR_MARKER"})
        async def run(self) -> str:
            """Return parent."""
            ...

    client = RecordingClient()
    agent = Parent(llm=client)
    agent.event_manager.add(Message(content="STORED_SOURCE_FACT"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    try:
        with ScopedContext(context={"system_prompt": "PARENT_SCOPED_MARKER"}):
            assert await agent.run(context_view=view()) == "parent"
            await summarizer._pending_task
        assert summarizer._pending_summary == ('{"value":"summary"}' if reuses else "summary")
        assert len(client.requests) == 2
        parent, summary = client.requests
        for marker in ("PARENT_DECORATOR_MARKER", "PARENT_SCOPED_MARKER"):
            assert marker in parent
            assert (marker in summary) is reuses
        if reuses:
            assert json.loads(summary)[:-1] == json.loads(parent)
        assert "STORED_SOURCE_FACT" in summary
    finally:
        await agent.aclose()


@pytest.mark.parametrize("outcome", ["success", "failure", "cancel"])
async def test_summary_activity_is_task_local_and_resets(outcome):
    agent, summarizer, ctx = setup()
    entered, release = asyncio.Event(), asyncio.Event()
    after = []

    async def summarize(text, target, *_):
        assert summary_fork_active()
        entered.set()
        await release.wait()
        if outcome == "failure":
            raise RuntimeError("summary transport failed")
        return "summary"

    async def run():
        try:
            await summarizer._run_state_summary("facts", ctx.client)
        finally:
            after.append(summary_fork_active())

    summarizer.summarize = AsyncMock(side_effect=summarize)
    task = asyncio.create_task(run())
    try:
        await asyncio.wait_for(entered.wait(), 2)
        assert not summary_fork_active(), "Concurrent parent work is not summarization"
        if outcome == "cancel":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        else:
            release.set()
            await task
        assert after == [False]
    finally:
        release.set()
        await agent.aclose()


async def test_source_is_independent_of_view_and_frozen_before_dispatch():
    agent, summarizer, ctx = setup()
    entered, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def summarize(text, target, *_):
        seen.append(text)
        entered.set()
        await release.wait()
        return "summary"

    summarizer.summarize = AsyncMock(side_effect=summarize)

    async def parent(request):
        agent.event_manager.add(Message(content="NEW WORK"))
        return await dispatch(request)

    try:
        parent_call = asyncio.create_task(
            agent.event_manager.run_middleware("llm_call", ctx, parent)
        )
        await asyncio.wait_for(entered.wait(), 2)
        assert not parent_call.done()
        assert all(f"STORED FACT {i}" in seen[0] for i in range(3))
        assert "STORED FACT 3" not in seen[0]
        assert "PARENT PROJECTION ONLY" not in seen[0] and "NEW WORK" not in seen[0]
        assert agent.event_manager.keys() == ["1", "2", "3", "4", "5"]
        release.set()
        await parent_call
        assert agent.event_manager.keys() == ["1", "2", "3", "4", "5"]
        summarizer._apply_pending_summary()
        assert agent.event_manager.keys() == ["1..3", "4", "5"]
        assert agent.events["1"].content == "STORED FACT 0"
    finally:
        release.set()
        await agent.aclose()


async def test_collapsed_source_never_replaces_history():
    agent, summarizer, ctx = setup()
    summarizer.summarize = AsyncMock(return_value="summary")
    await trigger(agent, ctx)
    await summarizer._pending_task
    agent.event_manager.collapse("2", "3", "other")
    before = agent.event_manager.keys()
    summarizer._apply_pending_summary()
    assert history(agent) == before
    [failure] = failures(agent)
    assert (failure.reason, failure.path, failure.consecutive_failures) == ("stale", "state", 0)
    await agent.aclose()


@pytest.mark.parametrize("reuse_prefix", [False, True])
@pytest.mark.parametrize(
    "make_value",
    [lambda: {"a": 1}.keys(), lambda: (i for i in range(3)), object],
    ids=["not-deep-copyable", "generator", "address-repr"],
)
async def test_python_values_never_block_or_invalidate_compaction(reuse_prefix, make_value):
    from nooa.context_blocks.events import ResultStatus
    from nooa.events import PythonOutput

    agent, summarizer, ctx = setup(preserve=0)
    agent.event_manager.add(
        PythonOutput(
            tool_call_id="python",
            execution_status=ResultStatus.COMPLETE,
            execution_count=1,
            value=make_value(),
        )
    )
    if reuse_prefix:
        ctx = carrying_source(agent, ctx)
    summarizer.summarize = AsyncMock(return_value="summary")
    await trigger(agent, ctx)
    await summarizer._pending_task
    assert summarizer._pending_summary == "summary"
    summarizer._apply_pending_summary()
    assert agent.event_manager.keys() == ["1..5"]
    await agent.aclose()


async def test_close_during_parent_dispatch_cannot_schedule_background_work():
    agent, summarizer, ctx = setup()
    summarizer.summarize = AsyncMock(return_value="summary")

    async def parent(request):
        await agent.aclose()
        return await dispatch(request)

    await agent.event_manager.run_middleware("llm_call", ctx, parent)
    assert summarizer._pending_task is None
    summarizer.summarize.assert_not_awaited()


async def test_summary_overflow_cannot_retry_without_its_source_task(caplog):
    agent, summarizer, ctx = setup()
    ctx.client.acall = AsyncMock(
        side_effect=[
            RuntimeError(
                "This model's maximum context length is 10000 tokens. "
                "However, your request has 8000 input tokens."
            ),
            LLMResponse(content='{"value":"ungrounded summary"}'),
        ]
    )
    # Force the runtime's generic recovery to archive the summary's Task.
    summarizer.runtime._archive_on_context_error = lambda *args, **kwargs: (
        summarizer.event_manager.clear()
    )
    await trigger(agent, ctx)
    await summarizer._pending_task
    summarizer._apply_pending_summary()
    assert ctx.client.acall.await_count == 1
    assert history(agent) == ["1", "2", "3", "4"]
    assert summarizer._pending_summary is None
    assert "Summary source task is no longer active" in caplog.text
    await agent.aclose()


def add_batch(agent, *, complete=True):
    response = LLMResponse(
        tool_calls=[
            ToolCall(id="a", name="execute_python", arguments="{}"),
            ToolCall(id="b", name="execute_python", arguments="{}"),
        ],
        finish_reason="tool_calls",
    )
    agent.event_manager.add(response)
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="a",
            llm_response_id=response.id,
            name="execute_python",
            arguments={},
            result=ToolResult(tool_call_id="a", content="a") if complete else None,
        )
    )
    agent.event_manager.add(
        ToolCallEvent(
            tool_call_id="b",
            llm_response_id=response.id,
            name="execute_python",
            arguments={},
            result=ToolResult(tool_call_id="b", content="b") if complete else None,
        )
    )
    return response


@pytest.mark.parametrize("bad", ["", "   ", None, RuntimeError("failed")])
async def test_bad_summary_preserves_history(bad):
    agent, summarizer, ctx = setup()
    summarizer.summarize = AsyncMock(
        side_effect=bad if isinstance(bad, Exception) else None,
        return_value=bad if not isinstance(bad, Exception) else None,
    )
    await trigger(agent, ctx)
    await summarizer._pending_task
    summarizer._apply_pending_summary()
    assert history(agent) == ["1", "2", "3", "4"]
    [failure] = failures(agent)
    assert failure.reason == ("exception" if isinstance(bad, Exception) else "empty")
    await agent.aclose()


async def test_interleaved_hidden_records_collapse_into_one_summary():
    from nooa.events import DebugTrace

    agent = Agent(llm=FakeLLMClient())
    for turn in range(4):
        agent.event_manager.add(DebugTrace(content=f"session record {turn}"))
        agent.event_manager.add(Message(content=f"turn {turn}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    summarizer.summarize = AsyncMock(return_value="summary")
    await trigger(agent, LLMCallContext(client=agent.llm, runtime=agent.runtime, messages=[]))
    await summarizer._pending_task
    summarizer._apply_pending_summary()
    assert agent.event_manager.keys() == ["1..7", "8"]
    await agent.aclose()


async def test_adjacent_summaries_merge():
    agent, summarizer, ctx = setup(preserve=1)
    agent.event_manager.collapse("1", "2", "first summary")
    agent.event_manager.collapse("3", "3", "second summary")
    summarizer.summarize = AsyncMock(return_value="merged")
    await trigger(agent, ctx)
    await summarizer._pending_task
    text = summarizer.summarize.call_args.args[0]
    assert "first summary" in text and "second summary" in text
    summarizer._apply_pending_summary()
    assert agent.event_manager.keys() == ["1..3", "4"]
    await agent.aclose()


async def test_hidden_records_are_archived_with_their_range_but_not_summarized():
    from nooa.events import DebugTrace

    agent = Agent(llm=FakeLLMClient())
    agent.event_manager.add(DebugTrace(content="PRIVATE DIAGNOSTICS"))
    agent.event_manager.add(Message(content="visible one"))
    agent.event_manager.add(Message(content="visible two"))
    agent.event_manager.add(DebugTrace(content="PRIVATE BARRIER"))
    agent.event_manager.add(Message(content="recent"))
    summarizer = TokenBudgetSummarizer.install(
        agent,
        config=TokenBudgetConfig(
            max_tokens=1,
            preserve_recent=1,
        ),
    )
    summarizer.summarize = AsyncMock(return_value="summary")
    ctx = LLMCallContext(client=agent.llm, runtime=agent.runtime, messages=[])
    await trigger(agent, ctx)
    await summarizer._pending_task
    text = summarizer.summarize.call_args.args[0]
    assert "visible one" in text and "visible two" in text
    assert "PRIVATE" not in text
    summarizer._apply_pending_summary()
    assert agent.event_manager.keys() == ["1..4", "5"]
    await agent.aclose()


@pytest.mark.parametrize("finish", ["length", "error"])
async def test_truncated_valid_json_summary_preserves_history(finish):
    agent, summarizer, ctx = setup()
    agent.llm.acall = AsyncMock(
        return_value=LLMResponse(
            content='{"value":"apparently valid summary"}',
            finish_reason=finish,
        )
    )
    await trigger(agent, ctx)
    await summarizer._pending_task
    assert summarizer._pending_summary is None
    assert agent.llm.acall.await_count == 1
    summarizer._apply_pending_summary()
    assert history(agent) == ["1", "2", "3", "4"]
    [failure] = failures(agent)
    assert (failure.reason, failure.path, failure.finish_reason) == (finish, "state", finish)
    await agent.aclose()


async def test_dedicated_request_uses_effective_client_and_not_parent_tools():
    agent, summarizer, ctx = setup()
    effective = FakeLLMClient(scripted_responses=[LLMResponse(content='{"value":"summary"}')])
    ctx = ctx.model_copy(update={"client": effective})
    await trigger(agent, ctx)
    await summarizer._pending_task
    assert summarizer._pending_summary == "summary"
    assert agent.llm.call_count == 0
    call = effective.calls[0]
    text = str(call.messages)
    assert "STORED FACT 0" in text and "STORED FACT 2" in text
    assert "PARENT PROJECTION ONLY" not in text and "STORED FACT 3" not in text
    assert not call.tools
    assert call.output_model is not None
    assert call.kwargs.get("prompt_cache_key") != "parent-shard"
    await agent.aclose()


async def test_custom_view_cannot_hide_compactor_source():
    from nooa import strategy
    from nooa.strategies import PredictStrategy

    class View:
        async def assemble(self, owner, call):
            yield Block(key="projection", content="PARENT PROJECTION ONLY")

    client = FakeLLMClient(
        scripted_responses=[
            LLMResponse(content='{"value":"parent"}', usage=LLMUsage(input_tokens=1000)),
            LLMResponse(content='{"value":"summary"}'),
        ]
    )

    class Parent(Agent, llm=client):
        @strategy(PredictStrategy(), context_view=View())
        async def run(self) -> str: ...

    agent = Parent()
    for i in range(3):
        agent.event_manager.add(Message(content=f"STORED FACT {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent,
        config=TokenBudgetConfig(
            max_tokens=100,
            preserve_recent=1,
        ),
    )
    assert await agent.run() == "parent"
    await summarizer._pending_task
    parent, summary = client.calls
    assert "STORED FACT" not in str(parent.messages)
    assert "STORED FACT 0" in str(summary.messages)
    assert "PARENT PROJECTION ONLY" not in str(summary.messages)
    await agent.aclose()


async def test_call_filtering_view_keeps_the_summary_of_its_history():
    """A view filtering on related_call_ids still shows a summary covering its call."""
    from nooa import CacheBoundary, is_model_visible, replayable
    from nooa.events import Summary

    class CallView:  # the quickstart 17 filter
        async def assemble(self, owner, call):
            yield Block(key="api", content="Use execute_python.")
            for event in replayable(
                e
                for e in owner.event_manager.values()
                if call.id in e.related_call_ids and is_model_visible(e)
            ):
                yield event
            yield CacheBoundary()

    def python(code, call_id, tokens=10):
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))
            ],
            finish_reason="tool_calls",
            usage=LLMUsage(input_tokens=tokens),
        )

    client = FakeLLMClient(
        [
            python("print('A OUTPUT'); return_result('a')", "a1"),
            python("print('B STEP ONE')", "b1"),
            python("print('B STEP TWO')", "b2", tokens=1000),  # over budget
            LLMResponse(content=json.dumps({"value": "SUMMARY OF A AND B STEP ONE"})),
            python("return_result('b')", "b3"),
        ],
        strict_exhaustion=True,
    )

    class Solver(Agent, llm=client):
        @strategy(context_view=CallView())
        async def solve(self, problem: str) -> str:
            """Solve."""
            ...

    agent = Solver()
    TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1)
    )
    try:
        assert await agent.solve("PROBLEM A") == "a"
        assert await agent.solve("PROBLEM B") == "b"
        (summary,) = [e for e in agent.event_manager.values() if isinstance(e, Summary)]
        call_b = client.calls[-1]
        b_ids = {
            e.call_id
            for e in agent.event_manager.values()
            if e.call_id is not None and "B STEP" in str(e)
        }
        assert b_ids and len(summary.source_call_ids) == 2
        assert b_ids <= set(summary.source_call_ids)
        # B's view does not carry A's events, so the summary used stored history.
        assert "PROBLEM A" in str(client.calls[3].messages)
        assert "SUMMARY OF A AND B STEP ONE" in str(call_b.messages)
    finally:
        await agent.aclose()


@pytest.mark.parametrize("outcomes", [["", ""], ["", "summary", ""]])
async def test_consecutive_failures_pause_compaction_and_success_resets(outcomes, caplog):
    agent, summarizer, ctx = setup()
    summarizer.summarize = AsyncMock(side_effect=outcomes)
    for _ in outcomes:
        agent.event_manager.add(Message(content="new work"))
        await trigger(agent, ctx)
        await summarizer._pending_task
        summarizer._apply_pending_summary()
    paused = outcomes == ["", ""]
    assert summarizer._unsub_llm is not None  # never uninstalled
    assert summarizer._fork_pause == (2 if paused else 0)
    assert ("paused for 2 eligible calls" in caplog.text) is paused
    await agent.aclose()


async def test_failed_summaries_pause_then_resume_with_growing_pause(caplog):
    agent, summarizer, ctx = setup()
    summarizer.summarize = AsyncMock(side_effect=["", "", "", "ok"])
    summarized = []
    for _ in range(10):
        before = summarizer.summarize.await_count
        agent.event_manager.add(Message(content="new work"))
        await trigger(agent, ctx)
        summarized.append(summarizer.summarize.await_count > before)
        if summarizer._pending_summary == "ok":
            break
        if summarizer._pending_task is not None:
            summarizer._apply_pending_summary()
    # Fail, fail, pause 2, fail, pause 4, then a successful summary.
    assert summarized == [True, True, False, False, True, False, False, False, False, True]
    assert summarizer._failed_summaries == 0
    assert summarizer._unsub_llm is not None
    assert "paused for 4 eligible calls" in caplog.text
    await agent.aclose()


@pytest.mark.parametrize(
    "tokens,preserve,expected",
    [
        (1000, 1, True),
        (100, 1, False),
        (0, 1, False),
        (1000, 4, False),
        (1000, 0, True),
    ],
)
async def test_trigger_uses_actual_usage(tokens, preserve, expected):
    agent, summarizer, ctx = setup(preserve)
    summarizer.summarize = AsyncMock(return_value="summary")

    async def parent(request):
        return await dispatch(request, tokens)

    await agent.event_manager.run_middleware("llm_call", ctx, parent)
    assert (summarizer._pending_task is not None) is expected
    if expected:
        await summarizer._pending_task
    await agent.aclose()


async def test_aclose_cancels_and_awaits_background_work():
    agent, summarizer, ctx = setup()
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def wait(*args):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    summarizer.summarize = AsyncMock(side_effect=wait)
    parent_call = asyncio.create_task(trigger(agent, ctx))
    await asyncio.wait_for(entered.wait(), 2)
    await agent.aclose()
    with pytest.raises(asyncio.CancelledError):
        await parent_call
    assert cancelled.is_set()
    assert summarizer._pending_task is None
    assert not agent.event_manager._middleware["llm_call"]


async def test_snapshot_failure_leaves_parent_and_history_intact():
    agent, summarizer, ctx = setup()
    summarizer._render_range_to_markdown = lambda *args, **kwargs: (_ for _ in ()).throw(
        ValueError("bad source")
    )
    result = await trigger(agent, ctx)
    assert result.response.content == "parent"
    assert summarizer._pending_task is None
    assert agent.event_manager.keys() == ["1", "2", "3", "4"]
    await agent.aclose()


async def test_close_callbacks_are_awaited_once_in_reverse_order(caplog):
    agent = Agent(llm=FakeLLMClient())
    calls = []

    async def first():
        await asyncio.sleep(0)
        calls.append("first")

    async def broken():
        calls.append("broken")
        raise ValueError("cleanup failed")

    removed = AsyncMock()
    agent.event_manager.on_close(first)
    unsubscribe = agent.event_manager.on_close(removed)
    agent.event_manager.on_close(broken)
    unsubscribe()
    await agent.aclose()
    await agent.aclose()
    assert calls == ["broken", "first"]
    removed.assert_not_awaited()
    assert "cleanup failed" in caplog.text


async def fail_summaries(agent, summarizer, ctx, errors, on_failure="warn"):
    """Run one over-budget request per error, each summary failing with it; return the metrics."""
    summarizer.config = summarizer.config.model_copy(update={"on_failure": on_failure})
    summarizer.summarize = AsyncMock(side_effect=errors)
    with harness_metrics_session() as metrics:
        for _ in errors:
            agent.event_manager.add(Message(content="new work"))
            if on_failure == "raise":
                with pytest.raises(SummarizationError):
                    await trigger(agent, ctx)
            else:
                await trigger(agent, ctx)
            summarizer._apply_pending_summary()
    return metrics


async def test_one_summary_failure_is_counted_and_keeps_compaction(caplog):
    agent, summarizer, ctx = setup()
    keys = agent.event_manager.keys()
    metrics = await fail_summaries(agent, summarizer, ctx, [RuntimeError("transport failed")])
    assert agent.event_manager.keys()[: len(keys)] == keys
    assert metrics.summary_failures == 1
    assert metrics.summary_failure_errors == ["RuntimeError: transport failed"]
    assert metrics.summary_pauses == 0
    assert summarizer._unsub_llm is not None
    assert summarizer._fork_pause == 0
    assert "paused" not in caplog.text
    await agent.aclose()


@pytest.mark.parametrize("on_failure", ["warn", "raise"])
async def test_a_pause_names_its_last_cause_and_is_a_metric(caplog, on_failure):
    agent, summarizer, ctx = setup()
    errors = [RuntimeError("first failure"), TimeoutError("second failure")]
    metrics = await fail_summaries(agent, summarizer, ctx, errors, on_failure)
    assert summarizer._unsub_llm is not None
    assert summarizer._fork_pause == 2
    attributes = metrics.to_span_attributes()
    assert attributes["harness.summarization.failures"] == 2
    assert attributes["harness.summarization.failure_details"] == [
        "RuntimeError: first failure",
        "TimeoutError: second failure",
    ]
    assert attributes["harness.summarization.pauses"] == 1
    (record,) = [record for record in caplog.records if "paused" in record.getMessage()]
    assert record.levelname == "WARNING"
    assert "paused for 2 eligible calls after 2 consecutive failures" in record.getMessage()
    assert "Last failure: TimeoutError: second failure" in record.getMessage()
    await agent.aclose()


@pytest.mark.parametrize("on_failure", ["warn", "raise"])
async def test_an_unprintable_failure_is_still_counted_and_reported(on_failure):
    class Unprintable(Exception):
        def __str__(self):
            raise ValueError("broken __str__")

    agent, summarizer, ctx = setup()
    metrics = await fail_summaries(
        agent, summarizer, ctx, [Unprintable(), Unprintable()], on_failure
    )
    assert metrics.summary_failures == 2
    assert metrics.summary_failure_errors[0] == "Unprintable (message could not be formatted)"
    assert metrics.summary_pauses == 1
    await agent.aclose()


async def test_raised_error_and_metric_report_the_same_reason():
    class Changing(Exception):
        calls = 0

        def __str__(self):
            Changing.calls += 1
            return f"call {Changing.calls}"

    agent, summarizer, ctx = setup()
    summarizer.config = summarizer.config.model_copy(update={"on_failure": "raise"})
    summarizer.summarize = AsyncMock(side_effect=Changing())
    with harness_metrics_session() as metrics:
        with pytest.raises(SummarizationError) as raised:
            await trigger(agent, ctx)
    (detail,) = metrics.summary_failure_errors
    assert str(raised.value).endswith(detail)
    await agent.aclose()


async def test_a_long_failure_detail_keeps_its_root_cause(caplog):
    """The metric keeps the end of a long chain, where the provider's error is."""
    agent, summarizer, ctx = setup()
    root = ValueError("provider says: the root cause")
    try:
        raise RuntimeError("wrapper " + "x" * 2000) from root
    except RuntimeError as exc:
        summarizer.summarize = AsyncMock(side_effect=exc)
    with harness_metrics_session() as metrics:
        await trigger(agent, ctx)
    (detail,) = metrics.summary_failure_errors
    assert detail.startswith("RuntimeError: wrapper")
    assert detail.endswith("ValueError: provider says: the root cause")
    assert "chars omitted" in detail
    assert len(detail) < 700
    assert "provider says: the root cause" in caplog.text
    await agent.aclose()


def history_keys(agent):
    """Event keys without SummaryFailed records, which #805 adds on every failure."""
    return [k for k, e in agent.event_manager.items() if not isinstance(e, SummaryFailed)]


def failure_events(agent):
    """SummaryFailed events in the agent's history."""
    return [e for e in agent.event_manager.values() if isinstance(e, SummaryFailed)]


@pytest.mark.parametrize("on_failure", ["warn", "raise"])
async def test_a_failed_tools_off_retry_is_one_failure_with_its_own_cause(on_failure):
    """A cached summary retried with tool_choice "none" fails once, with the retry's error."""
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=str(i)))
    summarizer = TokenBudgetSummarizer.install(
        agent,
        config=TokenBudgetConfig(max_tokens=1, preserve_recent=1, on_failure=on_failure),
    )
    work_cell = LLMResponse(
        tool_calls=[
            ToolCall(id="c", name="python_cell", arguments=json.dumps({"code": "print(states)"}))
        ]
    )
    agent.llm.acall = AsyncMock(side_effect=[work_cell, TimeoutError("retry timed out")])
    ctx = LLMCallContext(
        messages=[{"role": "user", "content": "parent"}],
        params={"tools": [{"type": "function", "name": "python_cell"}], "tool_choice": "auto"},
        client=agent.llm,
        event_ids=frozenset(event.id for event in agent.event_manager.values()),
    )

    async def dispatch(request):
        request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=100))
        return request

    try:
        with harness_metrics_session() as metrics:
            if on_failure == "raise":
                with pytest.raises(SummarizationError, match="retry timed out") as raised:
                    await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
                assert isinstance(raised.value.__cause__, TimeoutError)
            else:
                await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        assert agent.llm.acall.await_count == 2
        assert agent.llm.acall.call_args_list[1].kwargs["tool_choice"] == "none"
        assert metrics.summary_failures == 1
        assert metrics.summary_failure_errors == ["TimeoutError: retry timed out"]
        assert summarizer._pending_summary is None
        assert history_keys(agent) == ["1", "2", "3"]
        assert len(failure_events(agent)) == 1
    finally:
        await agent.aclose()


@pytest.mark.parametrize("on_failure", ["warn", "raise"])
async def test_a_recovered_summary_overflow_names_the_provider_error(caplog, on_failure):
    """The source check after a recovery keeps the provider's error as its cause."""
    agent, summarizer, ctx = setup()
    summarizer.config = summarizer.config.model_copy(update={"on_failure": on_failure})
    ctx.client.acall = AsyncMock(
        side_effect=[
            RuntimeError(
                "This model's maximum context length is 10000 tokens. "
                "However, your request has 8000 input tokens."
            )
        ]
    )
    summarizer.runtime._archive_on_context_error = lambda *args, **kwargs: (
        summarizer.event_manager.clear()
    )
    with harness_metrics_session() as metrics:
        if on_failure == "raise":
            with pytest.raises(SummarizationError, match="maximum context length"):
                await trigger(agent, ctx)
        else:
            await trigger(agent, ctx)
    (detail,) = metrics.summary_failure_errors
    assert "Summary source task is no longer active" in detail
    assert "maximum context length is 10000 tokens" in detail
    assert history_keys(agent) == ["1", "2", "3", "4"]
    [failure] = failure_events(agent)
    assert "Summary source task is no longer active" in failure.message
    assert "maximum context length is 10000 tokens" in failure.message
    assert failure.exception_type == "builtins.RuntimeError"
    assert "maximum context length is 10000 tokens" in (failure.exception_message or "")
    await agent.aclose()


async def test_raise_mode_failure_reaches_its_own_request_when_turns_overlap():
    """Another turn that clears the finished summary and starts a new one cannot hide the error."""
    agent, summarizer, ctx = setup()
    summarizer.config = summarizer.config.model_copy(update={"on_failure": "raise"})
    other_turn = asyncio.Event()
    outcomes = []

    async def summarize(*_args):
        if not outcomes:
            outcomes.append("A")
            other_turn.set()  # the other turn runs before this request resumes
            raise RuntimeError("A failed")
        outcomes.append("B")
        return "summary B"

    async def other():
        await other_turn.wait()
        summarizer._apply_pending_summary()
        agent.event_manager.add(Message(content="other work"))
        await trigger(agent, ctx)

    summarizer.summarize = AsyncMock(side_effect=summarize)
    other_task = asyncio.create_task(other())
    with pytest.raises(SummarizationError, match="A failed"):
        await trigger(agent, ctx)
    await other_task
    assert outcomes == ["A", "B"]
    await agent.aclose()


async def test_only_summarization_errors_skip_the_request_recoveries():
    """Registered and context-window recoveries still see every other error."""
    from nooa.runtime.actor import ActorRuntime
    from nooa.unifiedllm import AdmissionCallCapError

    offered = []

    class Recovery:
        def recover(self, exc):
            offered.append(type(exc).__name__)
            return True if isinstance(exc, AdmissionCallCapError) else None

    class Runtime:
        _request_recoveries = [Recovery()]

    async def rebuild():
        pass

    errors = [AdmissionCallCapError("exhausted")]

    async def call():
        if errors:
            raise errors.pop(0)
        return "ok"

    run = ActorRuntime._call_with_recovery
    assert await run(Runtime(), call, rebuild, lambda exc: True) == "ok"
    assert offered == ["AdmissionCallCapError"]

    summary_error = SummarizationError("History summary failed")
    summary_error.__cause__ = RuntimeError("context length exceeded")
    errors[:] = [summary_error]
    with pytest.raises(SummarizationError):
        await run(Runtime(), call, rebuild, lambda exc: pytest.fail("window recovery ran"))
    assert offered == ["AdmissionCallCapError"]


async def test_raise_mode_ends_the_request_with_a_summarization_error():
    agent, summarizer, ctx = setup()
    summarizer.config = summarizer.config.model_copy(update={"on_failure": "raise"})
    summarizer.summarize = AsyncMock(side_effect=RuntimeError("summary transport failed"))
    with pytest.raises(SummarizationError, match="summary transport failed") as raised:
        await trigger(agent, ctx)
    assert isinstance(raised.value.__cause__, RuntimeError)
    summarizer._apply_pending_summary()
    assert history_keys(agent) == ["1", "2", "3", "4"]
    assert len(failure_events(agent)) == 1
    await agent.aclose()


@pytest.mark.parametrize("outer_strategy", ["codeact", "pure_python"])
async def test_a_failed_summary_in_a_nested_call_reaches_the_outer_caller(outer_strategy):
    """A nested call's SummarizationError is cell feedback, as any terminal error in a cell
    is; the outer call's next over-budget request fails its own summary and ends there."""

    class SummaryOverflowClient(FakeLLMClient):
        async def acall(self, messages, **kwargs):
            if "Write a context checkpoint" in str(messages[-1]):
                raise ValueError("context length exceeded: 2048 tokens > 1024 maximum")
            return await super().acall(messages, **kwargs)

    def python(code, call_id, tokens):
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))
            ],
            finish_reason="tool_calls",
            usage=LLMUsage(input_tokens=tokens),
        )

    def outer_reply(code, call_id, tokens):
        if outer_strategy == "codeact":
            return python(code, call_id, tokens)
        return LLMResponse(content=code, usage=LLMUsage(input_tokens=tokens))

    client = SummaryOverflowClient(
        [
            outer_reply("r = await self.inner('q')", "c1", tokens=10),  # under budget
            python("return_result('x')", "c2", tokens=1000),  # inner, over budget
            outer_reply("return_result('done')", "c3", tokens=1000),  # over budget
            outer_reply("return_result('never')", "c4", tokens=10),
        ],
        strict_exhaustion=True,
    )

    class Solver(Agent, llm=client):
        @strategy(PurePythonStrategy() if outer_strategy == "pure_python" else CodeActStrategy())
        async def outer(self, problem: str) -> str:
            """Solve."""
            ...

        async def inner(self, question: str) -> str:
            """Answer."""
            ...

    agent = Solver()
    for i in range(4):
        agent.event_manager.add(Message(content=f"STORED FACT {i}"))
    TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1, on_failure="raise")
    )
    try:
        with pytest.raises(SummarizationError, match="context length exceeded"):
            await agent.outer("PROBLEM")
        assert len(client.calls) == 3  # outer, inner, outer: no request after the failure
        # The outer's second request carried the nested failure back as cell feedback.
        assert "SummarizationError" in str(client.calls[2].messages)
    finally:
        await agent.aclose()


@pytest.mark.parametrize("on_failure", ["warn", "raise"])
async def test_codeact_caller_sees_a_failed_summary_only_in_raise_mode(on_failure, monkeypatch):
    """A summary that hits the context window is not retried or recovered as the parent's error."""
    flushed = []
    monkeypatch.setattr(HarnessMetrics, "flush_to_span", lambda metrics: flushed.append(metrics))

    class SummaryOverflowClient(FakeLLMClient):
        async def acall(self, messages, **kwargs):
            if "Write a context checkpoint" in str(messages[-1]):
                raise ValueError("context length exceeded: 2048 tokens > 1024 maximum")
            return await super().acall(messages, **kwargs)

    def python(code, call_id, tokens):
        return LLMResponse(
            content="",
            tool_calls=[
                ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))
            ],
            finish_reason="tool_calls",
            usage=LLMUsage(input_tokens=tokens),
        )

    client = SummaryOverflowClient(
        [python("print('STEP')", "c1", tokens=1000), python("return_result('done')", "c2", 10)],
        strict_exhaustion=True,
    )

    class Solver(Agent, llm=client):
        async def solve(self, problem: str) -> str:
            """Solve."""
            ...

    agent = Solver()
    for i in range(4):
        agent.event_manager.add(Message(content=f"STORED FACT {i}"))
    TokenBudgetSummarizer.install(
        agent,
        config=TokenBudgetConfig(max_tokens=100, preserve_recent=1, on_failure=on_failure),
    )
    try:
        if on_failure == "warn":
            assert await agent.solve("PROBLEM") == "done"
        else:
            with pytest.raises(SummarizationError, match="context length exceeded"):
                await agent.solve("PROBLEM")
            assert len(client.calls) == 1  # the parent request was not sent again
        assert [e.content for e in agent.event_manager.values() if isinstance(e, Message)] == [
            f"STORED FACT {i}" for i in range(4)
        ]
        # The method call's own metrics carry the failure.
        (metrics,) = flushed
        assert metrics.summary_failures == 1
        assert "context length exceeded" in metrics.summary_failure_errors[0]
    finally:
        await agent.aclose()
