# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import AsyncMock

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.agents.summarization import summary_fork_active
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import Message
from nooa.llm import (
    CacheBoundary,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Text,
    Tool,
    ToolCall,
)
from nooa.llm.testing import fake_llm
from nooa.runtime.middleware import LLMCallContext
from nooa.unifiedllm import FakeLLMClient


def all_event_ids(agent):
    return frozenset(event.id for event in agent.event_manager.values())


def parent_reply(text="parent"):
    return LLMResponse(
        output=Output(parts=(Text(text=text),)),
        usage=LLMUsage(input_tokens=100, output_tokens=1),
        model_name="fake",
    )


def execute_python(code: str) -> str:
    """Run code."""
    return code


@pytest.mark.parametrize("placement", ["before", "after"])
async def test_summary_middleware_edits_reach_dispatch_without_changing_parent(placement):
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    seen = []

    async def middleware(call, nxt):
        turns = call.request.turns
        if summary_fork_active():
            seen.append("summary")
            turns = (*turns, Input(parts=("summary-only",)))
        else:
            seen.append("parent")
            turns = (Instructions(text="policy"), *turns)
        call.request = call.request.model_copy(update={"turns": turns})
        return await nxt(call)

    if placement == "before":
        agent.event_manager.intercept("llm_call", middleware)
    TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1))
    if placement == "after":
        agent.event_manager.intercept("llm_call", middleware)
    llm = fake_llm("summary")
    ctx = LLMCallContext(
        request=LLMRequest(turns=(Input(parts=("facts",)),)),
        client=llm,
        event_ids=all_event_ids(agent),
    )

    async def dispatch(call):
        call.response = parent_reply()
        return call

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        await agent._summarizers[0]._pending_task
        assert seen == ["parent", "summary"]
        (sent,) = llm.requests
        assert sent.turns[-1] == Input(parts=("summary-only",))
        assert sent.turns[0] == Instructions(text="policy")
        assert sum(isinstance(turn, Instructions) for turn in sent.turns) == 1
        # The summary fork's edits never reach the parent's request.
        assert ctx.request.turns == (Instructions(text="policy"), Input(parts=("facts",)))
    finally:
        await agent.aclose()


@pytest.mark.parametrize("mode", ["default", "omits-source", "rewritten"])
async def test_summary_request_mode_preserves_prefix_or_uses_state(mode):
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    summarizer.summarize = AsyncMock(return_value="independent")
    llm = fake_llm("cached")
    tools = (Tool.from_callable(execute_python),)
    ctx = LLMCallContext(
        request=LLMRequest(
            turns=(Input(parts=("facts",)), CacheBoundary()), tools=tools, output_type=None
        ),
        client=llm,
        event_ids=frozenset() if mode == "omits-source" else all_event_ids(agent),
    )

    async def dispatch(call):
        if mode == "rewritten":
            # Rewrites keep the source events, as event_ids still claims them.
            call.request = call.request.model_copy(
                update={"turns": (Input(parts=("fact 0\nfact 1 (rewritten)",)),)}
            )
        call.response = parent_reply()
        return call

    try:
        result = await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        assert result.response.output.parts == (Text(text="parent"),)
        await summarizer._pending_task
        assert agent.event_manager.keys() == ["1", "2", "3"]
        if mode != "omits-source":
            (sent,) = llm.requests
            # The same prefix and tools (the cached prefix), plus the instruction.
            assert sent.turns[:-1] == ctx.request.turns
            assert sent.tools == ctx.request.tools
            assert sent.output_type is None
            assert len(ctx.request.turns) == (1 if mode == "rewritten" else 2)
            if mode == "rewritten":
                assert "fact 0" in str(sent.turns) and "fact 1" in str(sent.turns)
            summarizer.summarize.assert_not_awaited()
        else:
            assert llm.requests == []
            assert "fact 0" in summarizer.summarize.call_args.args[0]
        summarizer._apply_pending_summary()
        assert agent.event_manager.keys() == ["1..2", "3"]
    finally:
        await agent.aclose()


async def test_cached_summary_never_executes_tools_or_collapses_on_tool_reply():
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=str(i)))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    llm = fake_llm(
        Output(
            parts=(
                ToolCall(
                    id="tool", name="execute_python", arguments='{"code":"raise Exception()"}'
                ),
            )
        )
    )
    ctx = LLMCallContext(request=LLMRequest(turns=()), client=llm, event_ids=all_event_ids(agent))

    async def dispatch(call):
        call.response = parent_reply()
        return call

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        await summarizer._pending_task
        summarizer._apply_pending_summary()
        assert agent.event_manager.keys() == ["1", "2", "3"]
    finally:
        await agent.aclose()
