# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""TurnLoop.return_soon: a CodeAct turn gives way to queued input at its next cell boundary."""

import asyncio
import json

import pytest

from nooa import strategy
from nooa.events import PythonOutput, ResultStatus
from nooa.interactive import Done, InteractiveAgent
from nooa.runtime.turn_loop import SOFT_RETURN_NOTE, TurnCancelled
from nooa.strategies.codeact import CodeActStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

TIMEOUT = 10

# Module globals are visible to generated cells.
CELL_STARTED: asyncio.Event | None = None
CELL_BLOCKER: asyncio.Event | None = None

BLOCKING = "CELL_STARTED.set()\nawait CELL_BLOCKER.wait()\nprint('cell released')"


def _cell(code: str) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[ToolCall(id="", name="execute_python", arguments=json.dumps({"code": code}))],
        finish_reason="tool_calls",
    )


def _done(text: str) -> LLMResponse:
    return _cell(f"return_result(Done(explanation={text!r}))")


class Coder(InteractiveAgent, llm=FakeLLMClient()):
    @strategy(CodeActStrategy())
    async def handle(self, notification: dict[str, list]) -> Done:
        """Handle the notification."""
        ...

    @strategy(CodeActStrategy())
    async def inner(self) -> str:
        """Do the inner work."""
        ...


@pytest.fixture(autouse=True)
def _events():
    global CELL_STARTED, CELL_BLOCKER
    CELL_STARTED, CELL_BLOCKER = asyncio.Event(), asyncio.Event()


async def _run(*responses: LLMResponse):
    llm = FakeLLMClient(list(responses))
    agent = Coder(llm=llm)
    settled: list = []
    agent.event_manager.on("TurnSettled", settled.append)
    began: list = []
    agent.event_manager.on("TurnBegan", began.append)
    agent.turns.start()
    return agent, llm, settled, began


async def _until(predicate):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), TIMEOUT)


def _soft(agent):
    return [e for e in agent.event_manager.values() if isinstance(e, TurnCancelled) and e.soft]


async def test_a_request_during_a_cell_ends_the_turn_after_the_cell():
    agent, llm, settled, began = await _run(_cell(BLOCKING), _done("second"))
    try:
        messages = agent.queue_manager.get_channel("user_messages")
        messages.put("go")
        await asyncio.wait_for(CELL_STARTED.wait(), TIMEOUT)
        assert agent.turns.return_soon(by="user") is True
        messages.put("more")
        CELL_BLOCKER.set()
        await _until(lambda: len(settled) == 2)

        assert [s.kind for s in settled] == ["returned_early", "done"]
        assert settled[0].cancelled_by == "user"
        assert settled[0].interrupted is None
        # The cell finished and was recorded; no model call followed in that turn.
        [output] = [
            e
            for e in agent.event_manager.values()
            if isinstance(e, PythonOutput) and "cell released" in (e.stdout or "")
        ]
        assert output.execution_status is ResultStatus.COMPLETE
        assert llm.call_count == 2
        assert began[1].notification == {"user_messages": ["more"]}
        [soft] = _soft(agent)
        assert (soft.by, soft.interrupted, soft.note) == ("user", None, SOFT_RETURN_NOTE)
        assert SOFT_RETURN_NOTE in str(llm.calls[1].messages)
    finally:
        await agent.turns.stop()


async def test_a_request_while_idle_does_nothing():
    agent, llm, settled, _ = await _run()
    try:
        assert agent.turns.return_soon() is False
        assert settled == [] and llm.call_count == 0
    finally:
        await agent.turns.stop()


async def test_a_request_lapses_when_nothing_is_queued_at_the_boundary():
    agent, llm, settled, _ = await _run(_cell(BLOCKING), _done("ran on"))
    try:
        agent.queue_manager.get_channel("user_messages").put("go")
        await asyncio.wait_for(CELL_STARTED.wait(), TIMEOUT)
        assert agent.turns.return_soon() is True
        CELL_BLOCKER.set()
        await _until(lambda: settled)
        assert [s.kind for s in settled] == ["done"]
        assert settled[0].result == Done(explanation="ran on")
        assert not _soft(agent)
    finally:
        await agent.turns.stop()


async def test_a_nested_method_runs_on_and_the_turn_ends_at_its_own_boundary():
    agent, llm, settled, _ = await _run(
        _cell("r = await self.inner()\nprint('inner said', r)"),
        _cell(BLOCKING),  # the nested call's cell
        _cell("return_result('inner done')"),  # the nested call's next model call
        _done("next turn"),
    )
    try:
        messages = agent.queue_manager.get_channel("user_messages")
        messages.put("go")
        await asyncio.wait_for(CELL_STARTED.wait(), TIMEOUT)
        assert agent.turns.return_soon() is True
        messages.put("more")
        CELL_BLOCKER.set()
        await _until(lambda: len(settled) == 2)
        assert [s.kind for s in settled] == ["returned_early", "done"]
        assert llm.call_count == 4
        outputs = [e.stdout for e in agent.event_manager.values() if isinstance(e, PythonOutput)]
        assert any("inner said inner done" in (out or "") for out in outputs)
    finally:
        await agent.turns.stop()


async def test_two_requests_end_the_turn_once():
    agent, llm, settled, began = await _run(_cell(BLOCKING), _done("both"))
    try:
        messages = agent.queue_manager.get_channel("user_messages")
        messages.put("go")
        await asyncio.wait_for(CELL_STARTED.wait(), TIMEOUT)
        assert agent.turns.return_soon(by="a") is True
        messages.put("one")
        assert agent.turns.return_soon(by="b") is True
        messages.put("two")
        CELL_BLOCKER.set()
        await _until(lambda: len(settled) == 2)
        assert [s.kind for s in settled] == ["returned_early", "done"]
        assert settled[0].cancelled_by == "a"
        assert len(_soft(agent)) == 1
        assert began[1].notification == {"user_messages": ["one", "two"]}
    finally:
        await agent.turns.stop()


async def test_a_hard_cancel_wins_over_a_request():
    agent, llm, settled, _ = await _run(_cell(BLOCKING), _done("after"))
    try:
        messages = agent.queue_manager.get_channel("user_messages")
        messages.put("go")
        await asyncio.wait_for(CELL_STARTED.wait(), TIMEOUT)
        assert agent.turns.return_soon() is True
        messages.put("more")
        assert await asyncio.wait_for(agent.turns.cancel(by="host"), TIMEOUT) is True
        await _until(lambda: len(settled) == 2)
        assert [s.kind for s in settled] == ["cancelled", "done"]
        assert settled[0].cancelled_by == "host"
        assert settled[0].interrupted is not None  # the cell was cut
        assert not _soft(agent)
    finally:
        await agent.turns.stop()


async def test_a_stop_request_on_any_call_ends_it_after_the_running_cell():
    """``call_stop.request_stop`` works on a plain method call, with no turn loop."""
    from nooa.runtime.call_stop import request_stop

    llm = FakeLLMClient([_cell(BLOCKING), _done("never")])
    agent = Coder(llm=llm)
    generations: list[str] = []
    agent.event_manager.on(
        "BeforeTurn",
        lambda e: generations.append(e.generation_id) if not e.parent_generation_id else None,
    )
    task = asyncio.ensure_future(agent.inner())
    await asyncio.wait_for(CELL_STARTED.wait(), TIMEOUT)
    request_stop(generations[0])
    CELL_BLOCKER.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, TIMEOUT)
    assert llm.call_count == 1
    outputs = [e for e in agent.event_manager.values() if isinstance(e, PythonOutput)]
    assert any("cell released" in (o.stdout or "") for o in outputs)


async def test_a_request_before_the_first_model_call_waits_for_one_step():
    llm = FakeLLMClient([_cell("print('first cell ran')"), _done("next turn")])
    agent = Coder(llm=llm)
    settled: list = []
    began: list = []
    agent.event_manager.on("TurnSettled", settled.append)
    agent.event_manager.on("TurnBegan", began.append)
    messages = agent.queue_manager.get_channel("user_messages")

    def early(event):
        # Subscribed before the turn loop: the request is in place at the
        # turn's first boundary, before its first model call.
        if event.turn_number == 1 and not event.parent_generation_id and not began[1:]:
            assert agent.turns.return_soon() is True
            messages.put("more")

    agent.event_manager.on("BeforeTurn", early)
    agent.turns.start()
    try:
        messages.put("go")
        await _until(lambda: len(settled) == 2)
        assert [s.kind for s in settled] == ["returned_early", "done"]
        assert llm.call_count == 2  # one model call and its cell, then the early end
        outputs = [e.stdout for e in agent.event_manager.values() if isinstance(e, PythonOutput)]
        assert any("first cell ran" in (out or "") for out in outputs)
        assert began[1].notification == {"user_messages": ["more"]}
    finally:
        await agent.turns.stop()


async def test_a_stop_request_needs_a_running_call():
    from nooa.runtime.call_stop import _requests, request_stop

    assert request_stop("no-such-call") is False
    assert "no-such-call" not in _requests
