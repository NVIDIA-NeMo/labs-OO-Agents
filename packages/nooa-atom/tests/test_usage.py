# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Token usage over a whole session: counted, rolled up, kept on disk, and /usage."""

import asyncio

import pytest
from atom_test_agents import ScriptedModels, cell, done, work_done
from nooa_atom.session.items import Usage
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.session import TurnFailedError
from nooa_atom.session.store import SessionStore
from nooa_atom.workspace.controls import UsageControl

from nooa.llm_types import LLMUsage

TIMEOUT = 20

CALL = LLMUsage(
    input_tokens=100,
    output_tokens=20,
    cached_input_tokens=60,
    cache_write_input_tokens=10,
    reasoning_tokens=5,
    total_tokens=120,
    cost_usd=0.5,
)
TWO_CALLS = Usage(
    input_tokens=200,
    output_tokens=40,
    cached_input_tokens=120,
    cache_write_input_tokens=20,
    reasoning_tokens=10,
    total_tokens=240,
    cost_usd=1.0,
    attributed_cost_usd=0.0,
)


async def _reloaded(sessions_dir, session_id):
    fresh = SessionRegistry(SessionStore(sessions_dir), agent_factory=ScriptedModels())
    session = await fresh.load(session_id)
    return fresh, session


async def test_every_token_count_is_kept_over_the_whole_trajectory(
    registry, root_options, models, sessions_dir
):
    models.scripts[None] = [done("one", usage=CALL), done("two", usage=CALL)]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    await asyncio.wait_for(root.prompt("two"), TIMEOUT)
    # The latest call's input is the context in use; it is live state, not a total.
    assert root.info.usage == TWO_CALLS.model_copy(update={"last_input_tokens": 100})
    await registry.close_all()

    assert SessionStore(sessions_dir).get(root.id).usage == TWO_CALLS
    fresh, loaded = await _reloaded(sessions_dir, root.id)
    try:
        assert loaded.info.usage == TWO_CALLS
    finally:
        await fresh.close_all()


async def test_every_model_call_is_announced_with_the_new_totals(registry, root_options, models):
    models.scripts[None] = [done("one", usage=CALL)]
    root = await registry.create(root_options)
    seen = []
    root.subscribe(lambda e: seen.append(e.usage) if e.kind == "usage_changed" else None)
    await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    [usage] = seen
    assert (usage.input_tokens, usage.cost_usd, usage.last_input_tokens) == (100, 0.5, 100)


async def test_a_childs_cached_tokens_roll_up_and_survive_a_reload(
    registry, root_options, models, sessions_dir
):
    models.scripts[None] = [
        cell(
            "a = await self.session.delegate('A', 'a', kept=True, name='a')\n"
            "await a.wait()\n"
            "return_result(Done(explanation='ok'))",
            usage=LLMUsage(),  # a reply without usage would make the own totals unknown
        )
    ]
    models.scripts["a"] = [work_done("a done", usage=CALL)]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("go"), TIMEOUT)
    totals = root._agent.session.usage()
    assert (totals.cached_input_tokens, totals.attributed_cached_input_tokens) == (0, 60)
    assert totals.attributed_reasoning_tokens == 5
    await registry.close_all()

    fresh, loaded = await _reloaded(sessions_dir, root.id)
    try:
        assert loaded.info.usage == totals
    finally:
        await fresh.close_all()


async def test_usage_reports_this_session_then_with_its_subagents(registry, root_options, models):
    models.scripts[None] = [
        cell(
            "a = await self.session.delegate('A', 'a', kept=True, name='a')\n"
            "await a.wait()\n"
            "return_result(Done(explanation='ok'))",
            usage=CALL,
        )
    ]
    models.scripts["a"] = [work_done("a done", usage=CALL)]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("go"), TIMEOUT)

    text = str(await UsageControl(root._agent, None).invoke(""))
    own, _, rest = text.partition("Including subagents")
    assert "This session" in own
    assert _row(own, "Input tokens") == "100"
    assert _row(own, "Cached input tokens (cache reads)") == "60"
    assert _row(own, "Cache-write input tokens") == "10"
    assert _row(own, "Reasoning tokens") == "5"
    assert _row(own, "Total tokens") == "120"
    assert _row(own, "Cost (USD)") == "0.5000"
    assert _row(rest, "Input tokens") == "200"
    assert _row(rest, "Cached input tokens (cache reads)") == "120"
    assert "Turns: 1" in rest


async def test_usage_without_subagents_has_one_block(registry, root_options, models):
    models.scripts[None] = [
        done("one", usage=LLMUsage(input_tokens=3, output_tokens=1, cost_usd=0.0))
    ]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    text = str(await UsageControl(root._agent, None).invoke(""))
    assert "Including subagents" not in text
    assert "Cost (USD)" not in text  # nothing was spent
    assert _row(text, "Output tokens") == "1"


async def test_one_call_of_unknown_cost_makes_the_total_unknown(
    registry, root_options, models, sessions_dir
):
    unknown = LLMUsage(input_tokens=3, output_tokens=1)  # the provider reported no cost
    models.scripts[None] = [done("one", usage=CALL), done("two", usage=unknown)]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    await asyncio.wait_for(root.prompt("two"), TIMEOUT)
    assert root.info.usage.cost_usd is None
    assert root.info.usage.input_tokens == 103
    text = str(await UsageControl(root._agent, None).invoke(""))
    assert _row(text, "Cost (USD)") == "unknown"  # never a smaller sum or $0
    await registry.close_all()

    assert SessionStore(sessions_dir).get(root.id).usage.cost_usd is None
    fresh, loaded = await _reloaded(sessions_dir, root.id)
    try:
        assert loaded.info.usage.cost_usd is None
    finally:
        await fresh.close_all()


async def test_a_turn_reports_its_own_cost_after_a_turn_of_unknown_cost(
    registry, root_options, models
):
    unknown = LLMUsage(input_tokens=3, output_tokens=1)  # the provider reported no cost
    known = LLMUsage(input_tokens=5, output_tokens=2, cost_usd=0.02)
    models.scripts[None] = [done("one", usage=unknown), done("two", usage=known)]
    root = await registry.create(root_options)
    ended = []
    root.subscribe(lambda e: ended.append(e.usage) if e.kind == "turn_ended" else None)
    await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    await asyncio.wait_for(root.prompt("two"), TIMEOUT)
    first, second = ended
    assert (first.input_tokens, first.cost_usd) == (3, None)
    assert (second.input_tokens, second.output_tokens) == (5, 2)
    assert second.cost_usd == pytest.approx(0.02)
    assert root.info.usage.cost_usd is None  # the session's total stays unknown


async def test_one_call_of_unknown_tokens_makes_those_totals_unknown(
    registry, root_options, models, sessions_dir
):
    # The provider reported the output but not the input of the second call.
    unknown = LLMUsage.from_provider({"input_tokens": None, "output_tokens": 1, "cost_usd": 0.1})
    models.scripts[None] = [done("one", usage=CALL), done("two", usage=unknown)]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    await asyncio.wait_for(root.prompt("two"), TIMEOUT)
    usage = root.info.usage
    assert (usage.input_tokens, usage.total_tokens, usage.last_input_tokens) == (None, None, None)
    assert usage.output_tokens == 21
    text = str(await UsageControl(root._agent, None).invoke(""))
    assert _row(text, "Input tokens") == "unknown"  # never a smaller sum
    assert _row(text, "Output tokens") == "21"
    await registry.close_all()

    stored = SessionStore(sessions_dir).get(root.id).usage
    assert (stored.input_tokens, stored.output_tokens) == (None, 21)
    fresh, loaded = await _reloaded(sessions_dir, root.id)
    try:
        assert loaded.info.usage.input_tokens is None
    finally:
        await fresh.close_all()


@pytest.mark.parametrize("agent", [object(), None])
async def test_usage_without_a_session_port_says_so(agent):
    result = await UsageControl(agent, None).invoke("")
    assert not result.success
    assert "not available" in str(result)


def _row(text: str, label: str) -> str:
    for line in text.splitlines():
        if line.strip().startswith(label + " "):
            return line.strip()[len(label) :].strip().replace(",", "")
    raise AssertionError(f"no {label!r} row in:\n{text}")


async def test_a_refused_reply_counts_its_usage_and_is_sent_back_as_a_marker(
    registry, root_options, models
):
    from nooa.llm import LLMResponse, Output, Refused, Text
    from nooa.llm import LLMUsage as Reported
    from nooa.runtime.actor import REFUSED_MARKER

    partial = LLMResponse(
        output=Output(parts=(Text(text="no"),)),
        usage=Reported(input_tokens=200, output_tokens=12),
        model_name="fake",
    )
    models.scripts[None] = [Refused("content_filter", partial=partial), done("two")]
    root = await registry.create(root_options)
    ended = []
    root.subscribe(lambda e: ended.append(e.usage) if e.kind == "turn_ended" else None)
    with pytest.raises(TurnFailedError):
        await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    assert (root.info.usage.input_tokens, root.info.usage.output_tokens) == (200, 12)
    assert (ended[0].input_tokens, ended[0].output_tokens) == (200, 12)

    await asyncio.wait_for(root.prompt("two"), TIMEOUT)
    later = models.llms[None].requests[1]
    replies = [
        part.text
        for turn in later.turns
        if isinstance(turn, Output)
        for part in turn.parts
        if isinstance(part, Text)
    ]
    assert REFUSED_MARKER in replies
    await registry.close_all()


async def test_a_call_without_usage_makes_every_total_unknown(
    registry, root_options, models, sessions_dir
):
    # As the runtime's own counter: a reply with no usage at all is unknown, not zero.
    models.scripts[None] = [done("one", usage=CALL), done("two", usage=None)]
    root = await registry.create(root_options)
    await asyncio.wait_for(root.prompt("one"), TIMEOUT)
    await asyncio.wait_for(root.prompt("two"), TIMEOUT)
    usage = root.info.usage
    assert (usage.input_tokens, usage.output_tokens, usage.cost_usd) == (None, None, None)
    assert usage.last_input_tokens is None
    await registry.close_all()

    stored = SessionStore(sessions_dir).get(root.id).usage
    assert (stored.input_tokens, stored.output_tokens, stored.cost_usd) == (None, None, None)
    fresh, loaded = await _reloaded(sessions_dir, root.id)
    try:
        reloaded = loaded.info.usage
        assert (reloaded.input_tokens, reloaded.output_tokens, reloaded.cost_usd) == (
            None,
            None,
            None,
        )
    finally:
        await fresh.close_all()
