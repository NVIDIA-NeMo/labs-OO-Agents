# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import json
from unittest.mock import AsyncMock

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.agents.summarization import copy_request_structure, summary_fork_active
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.decorators import strategy
from nooa.events import Message, Summary, Task
from nooa.runtime.actor import RUNTIME_NAMES
from nooa.runtime.execution_namespace import ExecutionNamespace
from nooa.runtime.middleware import LLMCallContext
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.unifiedllm import CacheBoundary, FakeLLMClient, LLMResponse, LLMUsage, ToolCall


def all_event_ids(agent):
    return frozenset(event.id for event in agent.event_manager.values())


def test_copy_request_structure_detaches_mutable_data_only():
    response = LLMResponse(content="native")
    boundary = CacheBoundary()
    original = [{"content": [{"text": "parent"}]}, response, boundary]
    copied = copy_request_structure(original)
    copied[0]["content"][0]["text"] = "summary"
    assert original[0]["content"][0]["text"] == "parent"
    assert copied[1] is response and copied[2] is boundary


@pytest.mark.parametrize("mode", ["omits-source", "no-running-call"])
async def test_summary_uses_stored_state_without_a_parent_call_to_continue(mode):
    """A request that omits the source, or no running generation to nest in, uses stored state."""
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    summarizer.summarize = AsyncMock(return_value="independent")
    agent.llm.acall = AsyncMock(return_value=LLMResponse(content="cached"))
    ctx = LLMCallContext(
        messages=[{"role": "user", "content": "facts"}, CacheBoundary()],
        params={"tools": [{"name": "execute_python"}]},
        client=agent.llm,
        runtime=agent.runtime,
        event_ids=frozenset() if mode == "omits-source" else all_event_ids(agent),
    )

    async def dispatch(request):
        request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=100))
        return request

    try:
        result = await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        assert result.response.content == "parent"
        agent.llm.acall.assert_not_awaited()
        assert "fact 0" in summarizer.summarize.call_args.args[0]
        summarizer._apply_pending_summary()
        assert agent.event_manager.keys() == ["1..2", "3"]
    finally:
        await agent.aclose()


TOOLS = [{"type": "function", "name": "python_cell"}]


def cached_setup(replies):
    """An over-budget parent request that carries the source, so the summary reuses it."""
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=str(i)))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    agent.llm.acall = AsyncMock(side_effect=replies)
    ctx = LLMCallContext(
        messages=[{"role": "user", "content": "parent"}],
        params={"tools": TOOLS, "tool_choice": "auto"},
        client=agent.llm,
        event_ids=all_event_ids(agent),
    )
    return agent, summarizer, ctx


async def parent_dispatch(request):
    request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=100))
    return request


async def test_fork_pause_counts_only_calls_that_would_summarize():
    agent, summarizer, ctx = cached_setup([LLMResponse(content="summary")])
    summarizer.config = summarizer.config.model_copy(update={"preserve_recent": 10})
    summarizer._fork_pause = 1
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._fork_pause == 1  # nothing to summarize: the pause is kept
        summarizer.config = summarizer.config.model_copy(update={"preserve_recent": 1})
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._fork_pause == 0
        agent.llm.acall.assert_not_awaited()
    finally:
        await agent.aclose()


def test_summary_instruction_excludes_itself_from_quoted_messages() -> None:
    """The checkpoint instruction is a user message, so it must say not to quote it."""
    from nooa.agents.summarization import _summary_instruction

    text = _summary_instruction("1", "10", 1000)
    assert "This instruction is not one of those events: do not quote or summarize it." in text


# --- The checkpoint as a nested generation of the parent's CodeAct call ----------


def cell(code, call_id, tokens=10):
    """A python_cell reply whose usage reports ``tokens`` input tokens."""
    return LLMResponse(
        tool_calls=[ToolCall(id=call_id, name="python_cell", arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
        usage=LLMUsage(input_tokens=tokens, output_tokens=1),
    )


SHARED = "shared"


def nested_setup(replies):
    """A CodeActV2 agent whose calls share one namespace (as Atom's ``handle`` does)."""
    shared = ExecutionNamespace(reserved=RUNTIME_NAMES)

    class Parent(Agent):
        def execution_namespace_for(self, call):
            return shared

        @strategy(CodeActV2())
        async def handle(self, task: str) -> str:
            """Do the task."""
            ...

    llm = FakeLLMClient(replies, strict_exhaustion=True)
    agent = Parent(llm=llm)
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=50, preserve_recent=2)
    )
    return agent, summarizer, llm


async def test_checkpoint_is_a_nested_call_in_the_live_namespace_and_its_events_are_archived():
    agent, summarizer, llm = nested_setup(
        [
            cell("jobs = ['build']", "p1"),
            cell("print('next')", "p2", tokens=100),  # over budget: the checkpoint runs here
            cell(
                "from nooa.agents.summarization import summary_fork_active\n"
                "print(jobs, summary_fork_active())",
                "n1",
            ),
            cell("return_result(f'checkpoint: jobs={jobs}')", "n2"),
            cell("return_result('done')", "p3"),
        ]
    )
    try:
        assert await agent.handle("go") == "done"
        assert llm.call_count == 5
        events = agent.event_manager
        summaries = [e for e in events.values() if isinstance(e, Summary)]
        main, marker = summaries
        # The summary of the old events was applied at the parent's next turn.
        assert main.summary_text == "checkpoint: jobs=['build']"
        assert not main.metadata.get("checkpoint_call")
        # The nested call's events left the history as one short marker ...
        assert marker.metadata["checkpoint_call"] is True
        assert marker.doc == ""
        assert marker.replaced_range[0] > main.replaced_range[1]
        children = [events[tag] for tag in marker.children_tags]
        assert isinstance(children[0], Task) and "write_checkpoint" in children[0].prompt
        # ... and stay readable: its cell read the parent's live variable.
        outputs = [getattr(e, "stdout", "") or "" for e in children]
        assert any("['build'] True" in text for text in outputs)
        # The parent's next request sees the marker, not the nested call.
        last = json.dumps(llm.calls[4].messages, default=str)
        assert (
            "Context checkpoint: the harness summarized events" in last
            and "write_checkpoint" not in last
        )
        assert summarizer._failed_summaries == 0
    finally:
        await agent.aclose()


async def test_checkpoint_runs_without_live_context():
    agent, summarizer, llm = nested_setup(
        [
            cell("x = 1", "p1"),
            cell("print('next')", "p2", tokens=100),  # over budget: the checkpoint runs here
            cell(
                "from nooa.runtime.actor import _current_context_view_var\n"
                "print('view', type(_current_context_view_var.get().live_context).__name__)",
                "n1",
            ),
            cell("return_result('checkpoint')", "n2"),
            cell("return_result('done')", "p3"),
        ]
    )
    try:
        assert await agent.handle("go") == "done"
        marker = [e for e in agent.event_manager.values() if isinstance(e, Summary)][-1]
        children = [agent.event_manager[tag] for tag in marker.children_tags]
        outputs = " ".join(getattr(e, "stdout", "") or "" for e in children)
        assert "view NoLiveContext" in outputs
        assert not any(type(e).__name__ == "LiveContextSnapshot" for e in children)
    finally:
        await agent.aclose()


async def test_checkpoint_request_continues_the_parent_request():
    agent, summarizer, llm = nested_setup(
        [
            cell("x = 1", "p1"),
            cell("print('next')", "p2", tokens=100),
            cell("return_result('checkpoint')", "n1"),
            cell("return_result('done')", "p3"),
        ]
    )
    try:
        assert await agent.handle("go") == "done"
        parent, nested = llm.calls[1], llm.calls[2]

        def items(call):
            return [m for m in call.messages if not isinstance(m, CacheBoundary)]

        # Same messages plus the nested Task: the provider can reuse the cached prefix.
        assert items(nested)[: len(items(parent))] == items(parent)
        assert len(items(nested)) == len(items(parent)) + 1
        assert "write_checkpoint" in str(items(nested)[-1])
        assert [t.name for t in nested.tools or ()] == [t.name for t in parent.tools or ()]
    finally:
        await agent.aclose()


async def test_checkpoint_turns_do_not_summarize_or_apply_summaries():
    agent, summarizer, llm = nested_setup(
        [
            cell("x = 1", "p1"),
            cell("print('next')", "p2", tokens=100),
            # Over budget inside the nested call too: it must not start another summary.
            cell("print(1)", "n1", tokens=100),
            cell("return_result('checkpoint')", "n2", tokens=100),
            cell("return_result('done')", "p3"),
        ]
    )
    applied = []
    original = summarizer._apply_pending_summary

    def spy():
        applied.append(summary_fork_active())
        original()

    object.__setattr__(summarizer, "_apply_pending_summary", spy)
    try:
        assert await agent.handle("go") == "done"
        assert llm.call_count == 5
        assert True not in applied  # never called from the nested call's turns
        summaries = [e for e in agent.event_manager.values() if isinstance(e, Summary)]
        assert len(summaries) == 2  # one summary and one marker, no nested summary
    finally:
        await agent.aclose()


async def test_failed_checkpoint_keeps_history_and_archives_its_attempt():
    agent, summarizer, llm = nested_setup(
        [
            cell("x = 1", "p1"),
            cell("print('next')", "p2", tokens=100),
            cell("return_result('   ')", "n1"),
            cell("return_result('done')", "p3"),
        ]
    )
    try:
        assert await agent.handle("go") == "done"
        summaries = [e for e in agent.event_manager.values() if isinstance(e, Summary)]
        assert [s.metadata.get("checkpoint_call") for s in summaries] == [True]
        assert summarizer._failed_summaries == 1
        assert all(not isinstance(e, Summary) for e in list(agent.event_manager.values())[:3])
    finally:
        await agent.aclose()


async def test_codeact_runs_a_call_in_an_already_entered_parent_namespace():
    """``parent_namespace`` lets a nested call use the namespace without entering it again."""
    from nooa.strategies.current_call import CurrentCall

    shared = ExecutionNamespace(reserved=RUNTIME_NAMES)
    with shared.enter({}), pytest.raises(RuntimeError, match="reentrant"):
        with shared.enter({}):
            pass
    agent, summarizer, llm = nested_setup([])
    call = CurrentCall(id="c", method_name="m", decorator="agent", parent_namespace=shared)
    seen = {}

    async def run_generation(runtime, current, holder):
        seen["namespace"] = current.execution_namespace
        return "ok"

    strategy_ = CodeActV2()
    object.__setattr__(strategy_, "_run_generation", run_generation)
    try:
        with shared.enter({}):
            assert await strategy_.execute(agent.runtime, call) == "ok"
        assert seen["namespace"] is shared
    finally:
        await agent.aclose()


@pytest.mark.parametrize("keep", [1, 2, 3, 4])
async def test_checkpoints_in_a_row_never_split_a_tool_call_turn(keep):
    """Each cut keeps a response with its cell output, so every checkpoint applies."""
    from nooa.events import Summary

    agent, summarizer, llm = nested_setup(
        [
            cell("a=1", "p1"),
            cell("print('x')", "p2", tokens=100),
            cell("return_result('ck1')", "n1"),
            cell("b=2", "p3"),
            cell("print('y')", "p4"),
            cell("print('z')", "p5", tokens=100),
            cell("return_result('ck2')", "n2"),
            cell("c=3", "p6"),
            cell("print('w')", "p7"),
            cell("print('v')", "p8", tokens=100),
            cell("return_result('ck3')", "n3"),
        ]
        + [cell("return_result('done')", f"d{i}") for i in range(10)]
    )
    summarizer.config = summarizer.config.model_copy(update={"preserve_recent": keep})
    try:
        await agent.handle("go")
        texts = [
            event.summary_text
            for event in agent.event_manager.values()
            if isinstance(event, Summary)
            and not event.summary_text.startswith("Context checkpoint")
        ]
        assert texts == ["ck3"]
    finally:
        await agent.aclose()
