# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context archiving never splits a replay unit (a tool-call response and its executions).

Kept apart from ``test_context_guard.py``: that module's own namespace is part of
its agents' prompts, which its size-calibrated tests depend on.
"""

from __future__ import annotations

import pytest

from nooa.events import Message
from nooa.runtime.actor import _collapse_oldest
from nooa.unifiedllm import LLMResponse
from tests.runtime.test_context_guard import (
    EVENT_CHARS,
    MAX_TOKENS,
    WINDOW,
    A,
    generate,
    guard_summaries,
    make_agent,
)


def tool_turn(agent: A, call_ids: list[str], *, results: bool = True) -> list[str]:
    """Add a tool-call LLMResponse and its linked executions; return their tags."""
    from nooa.context_blocks.events import ToolCallEvent, ToolResult
    from nooa.llm_types import ToolCall

    response = LLMResponse(
        tool_calls=[
            ToolCall(id=call_id, name="execute_python", arguments='{"code":"work()"}')
            for call_id in call_ids
        ],
        finish_reason="tool_calls",
    )
    agent.event_manager.add(response)
    tags = [agent.event_manager.keys()[-1]]
    for call_id in call_ids:
        agent.event_manager.add(
            ToolCallEvent(
                tool_call_id=call_id,
                name="execute_python",
                arguments={"code": "work()"},
                llm_response_id=response.id,
                result=ToolResult(tool_call_id=call_id, content="x" * EVENT_CHARS)
                if results
                else None,
            )
        )
        tags.append(agent.event_manager.keys()[-1])
    return tags


def test_collapse_oldest_extends_past_a_split_tool_turn():
    # Archiving 3 of [m, m, response, exec, exec, m] would end between the response and
    # its executions; the range grows to the end of the turn.
    agent, _ = make_agent(WINDOW, 2)
    turn = tool_turn(agent, ["a", "b"])
    agent.event_manager.add(Message(content="newest"))
    tags = list(agent.event_manager.keys())
    assert _collapse_oldest(agent.event_manager, tags, 3, "s") == 5
    remaining = list(agent.event_manager.keys())
    assert len(remaining) == 2
    assert not set(turn) & set(remaining)


def test_collapse_oldest_shrinks_before_a_tool_turn_at_the_limit():
    # Growing past the turn would reach the kept newest event: archive up to the turn instead.
    agent, _ = make_agent(WINDOW, 2)
    turn = tool_turn(agent, ["a"])
    tags = list(agent.event_manager.keys())
    assert _collapse_oldest(agent.event_manager, tags, 3, "s", limit=len(tags) - 1) == 2
    assert list(agent.event_manager.keys())[-2:] == turn
    # A turn at the very start that cannot be archived whole archives nothing.
    agent2, _ = make_agent(WINDOW, 0)
    turn2 = tool_turn(agent2, ["a", "b"])
    assert _collapse_oldest(agent2.event_manager, turn2, 1, "s", limit=2) == 0
    assert list(agent2.event_manager.keys()) == turn2


@pytest.mark.asyncio
async def test_guard_never_archives_half_a_tool_turn():
    # The guard's cut lands inside a tool turn; every kept execution still has its response.
    from nooa.context_blocks.events import ToolCallEvent

    # Without unit-aware cuts this layout keeps 2 executions whose response was archived.
    agent, llm = make_agent(WINDOW, 10)
    tool_turn(agent, [f"c{i}" for i in range(12)])
    for _ in range(2):
        agent.event_manager.add(Message(content="y" * EVENT_CHARS))
    await generate(agent, llm, max_tokens=MAX_TOKENS)
    assert guard_summaries(agent)
    kept = [agent.event_manager[tag] for tag in agent.event_manager.keys()]
    responses = {e.id for e in kept if isinstance(e, LLMResponse) and e.replay_tool_calls}
    executions = [e for e in kept if isinstance(e, ToolCallEvent)]
    assert all(e.llm_response_id in responses for e in executions)
    assert not responses or len(executions) == 12


def test_replay_safe_cut_terminates_on_interleaved_turns():
    # Two turns whose executions interleave (a nested generation on the same history):
    # [A, B, a1, b1, a2, b2, m]. The old retreat/advance loop alternated between the
    # two spans forever; merged spans give a cut in one step.
    from nooa.runtime.actor import _replay_safe_cut

    agent, _ = make_agent(WINDOW, 0)
    turn_a = tool_turn(agent, ["a1", "a2"], results=False)
    turn_b = tool_turn(agent, ["b1", "b2"], results=False)
    manager = agent.event_manager
    a_resp, a1, a2 = turn_a
    b_resp, b1, b2 = turn_b
    tags = [a_resp, b_resp, a1, b1, a2, b2]
    manager.add(Message(content="newest"))
    tags.append(manager.keys()[-1])
    # Inside the merged span [0, 5]: forward to 6 when allowed, else back to 0.
    assert _replay_safe_cut(manager, tags, 3, 7) == 6
    assert _replay_safe_cut(manager, tags, 3, 5) == 0
    # The old loop hung here: A spans [0, 3], B [2, 5]; from 4, passing B would exceed
    # limit 5, so it retreated to B's start 2, inside A, then advanced past A to 4 again.
    layout = [a_resp, tags[-1], b_resp, a1, b1, b2]
    assert _replay_safe_cut(manager, layout, 4, 5) == 0


def test_replay_safe_cut_keeps_a_suspended_generation_turn():
    # The parent generation's newest tool turn is still executing (a nested generation
    # runs inside one of its calls): it and everything after it stay, even when the
    # cut would otherwise grow past it.
    from nooa.runtime.actor import _pop_generation_id, _push_generation_id, _replay_safe_cut

    agent, _ = make_agent(WINDOW, 0)
    manager = agent.event_manager
    old_turn = tool_turn(agent, ["o1"])
    open_turn = tool_turn(agent, ["p1"], results=False)
    manager.add(Message(content="nested input"))
    manager.add(Message(content="nested newest"))
    for tag in old_turn + open_turn:
        event = manager[tag]
        if isinstance(event, LLMResponse):
            event.generation_id = "parent"
    tags = list(manager.keys())
    _push_generation_id("parent")
    _push_generation_id("child")
    try:
        # n=3 is inside the open turn [2, 3]: it may not grow past it, so the cut
        # retreats to its start; a larger n is capped there too.
        assert _replay_safe_cut(manager, tags, 3, len(tags)) == 2
        assert _replay_safe_cut(manager, tags, 5, len(tags)) == 2
        # The parent's older, finished turn can still be archived.
        assert _collapse_oldest(manager, tags, 5, "s") == 2
        assert list(manager.keys())[-4:] == tags[2:]
    finally:
        _pop_generation_id()
        _pop_generation_id()
    # Once the parent is no longer suspended below the current generation, its turn is
    # an ordinary unit again.
    _push_generation_id("parent")
    try:
        tags = list(manager.keys())
        assert _replay_safe_cut(manager, tags, 2, len(tags)) == 3
    finally:
        _pop_generation_id()
