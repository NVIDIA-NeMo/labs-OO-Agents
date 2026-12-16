# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skill-owned channels (#664) on Atom: ``Waiting``, the status block, and the turn guide.

A skill's named outside source and its labelled jobs are running producers,
so both of Atom's ``Waiting`` checks accept their channel and label, and a
quiet skill channel with nothing registered to feed it is still refused.
The first cell of a turn prints the guide for the skill channels it delivers.
"""

import pytest
from atom_test_agents import python_cell
from nooa_atom.agent.agent import AtomAgent, _check_waiting
from nooa_atom.agent.base import AtomAgentBase
from nooa_atom.agent.conditions import (
    UNATTENDED_FIX,
    WaitingTargetNotRunning,
    check_waiting_targets,
)

from nooa.interactive import Waiting
from nooa.skill import Skill
from nooa.strategy_validation import InvariantError
from nooa.unifiedllm import FakeLLMClient


class RobotSkill(Skill):
    """Robot monitors, fed from the robot's own thread."""

    def attach(self, agent):
        super().attach(agent)
        self._inbox = self.register_channel(
            "monitors", producer="camera", description="Camera events at the door"
        )
        self.events = self._inbox.reader
        self._quiet = self.register_channel("quiet")

    def acknowledge(self, item) -> None:
        """Mark the event handled."""


def _wait(*on: str) -> Waiting:
    return Waiting(explanation="w", on=list(on))


@pytest.fixture(params=["AtomAgent", "AtomAgentBase"])
async def agent(request, tmp_path):
    cls = AtomAgent if request.param == "AtomAgent" else AtomAgentBase
    agent = cls(llm=FakeLLMClient(), cwd=tmp_path)
    agent.skills.register("tools.robot", RobotSkill())
    yield agent
    await agent.aclose()


def _check(agent, *on: str) -> None:
    if isinstance(agent, AtomAgent):
        _check_waiting(agent, _wait(*on), fix="fix")
    else:
        check_waiting_targets(agent, _wait(*on), fix=UNATTENDED_FIX)


def _refused(agent) -> type[Exception]:
    return InvariantError if isinstance(agent, AtomAgent) else WaitingTargetNotRunning


async def test_waiting_on_a_named_source_is_accepted(agent):
    _check(agent, "monitors")
    _check(agent, "camera")


async def test_waiting_on_a_quiet_channel_with_no_producer_is_refused(agent):
    with pytest.raises(_refused(agent), match="'quiet'"):
        _check(agent, "quiet")


async def test_a_closed_source_is_no_longer_waitable(agent):
    [camera] = [h for h in agent.queue_manager.running_handles() if h.label == "camera"]
    camera.close()
    with pytest.raises(_refused(agent), match="'camera'"):
        _check(agent, "camera")


async def test_an_unread_item_is_waitable_after_its_source_closed(agent):
    agent.robot._inbox.put("person at the door")
    [camera] = [h for h in agent.queue_manager.running_handles() if h.label == "camera"]
    camera.close()
    _check(agent, "monitors")


async def test_the_status_block_lists_the_source_and_guides_unread_items(agent):
    status = agent._status() if isinstance(agent, AtomAgent) else agent._queue_status()
    assert "camera → monitors" in status
    assert "queue_manager" not in status
    assert "to handle:" not in status  # nothing unread yet
    agent.robot._inbox.put("person at the door")
    status = agent._status() if isinstance(agent, AtomAgent) else agent._queue_status()
    assert (
        "  • monitors: 1\n"
        "    - description: Camera events at the door\n"
        "    - to fetch: await self.robot.events.get()\n"
        "    - to handle: see print(doc(self.robot))"
    ) in status


def _done_llm() -> FakeLLMClient:
    return FakeLLMClient(
        [
            python_cell(
                "return_result(Done(explanation='finished', result=TaskResult("
                "solution_description='a', evidence='b', how_to_verify='c')))",
                "done",
            )
        ],
        strict_exhaustion=True,
    )


def _first_cell(llm: FakeLLMClient) -> tuple[str, str]:
    """The first prefill cell's code and printed output, as the model received them."""
    messages = llm.calls[0].messages
    code = next(str(m) for m in messages if m["role"] == "assistant" and "pprint(" in str(m))
    # A cell's output is its tool result (PythonOutput.result_of); older
    # layouts showed it as a separate user message.
    output = next(
        str(m["content"])
        for m in messages
        if m["role"] == "tool"
        or (m["role"] == "user" and "PythonOutput(" in str(m.get("content", "")))
    )
    return code, output


@pytest.mark.parametrize("cls", [AtomAgent, AtomAgentBase])
async def test_the_first_cell_prints_the_guide_for_delivered_skill_channels(cls, tmp_path):
    llm = _done_llm()
    agent = cls(llm=llm, cwd=tmp_path)
    agent.skills.register("tools.robot", RobotSkill())
    try:
        await agent.handle({"user_messages": ["hi"], "monitors": ["person at the door"]})
    finally:
        await agent.aclose()
    code, output = _first_cell(llm)
    assert "print(self._channel_guide(notification))" in code
    assert "Skill channels in this notification:" in output
    assert "monitors (from skill self.robot)" in output
    assert "description: Camera events at the door" in output
    assert "to handle: see print(doc(self.robot))" in output


@pytest.mark.parametrize("cls", [AtomAgent, AtomAgentBase])
async def test_a_turn_without_skill_channels_keeps_the_same_first_cell(cls, tmp_path):
    llm = _done_llm()
    agent = cls(llm=llm, cwd=tmp_path)
    agent.skills.register("tools.robot", RobotSkill())
    try:
        await agent.handle({"user_messages": ["hi"]})
    finally:
        await agent.aclose()
    code, output = _first_cell(llm)
    assert "_channel_guide" not in code
    assert "Skill channels" not in output
