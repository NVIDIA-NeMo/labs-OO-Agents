# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Skill-owned channels (#664): ``Skill.register_channel`` / ``register_producer``.

Covers the producer forms (a job the runtime runs, a named outside source),
starting a job registered before the event loop runs, ``put()`` from another
thread waking a turn, the fixed channel guide (status block and
``QueueManager.guide``), and removal on detach.
"""

import asyncio
import gc
import threading
import warnings
from unittest.mock import patch

import pytest

from nooa.interactive import Done, InteractiveAgent
from nooa.llm.testing import fake_llm
from nooa.runtime.channels import JobHandle, QueueManager
from nooa.skill import Skill
from nooa.skill_registry import SkillRegistry

TIMEOUT = 5


class CISkill(Skill):
    """Watches merge requests. Retry a failed item with ``self.ci.retry(item)``."""

    def attach(self, agent):
        super().attach(agent)
        self._inbox = self.register_channel(
            "gitlab_ci", description="CI and review events for watched MRs"
        )
        self.events = self._inbox.reader

    def retry(self, item) -> None:
        """Retry the item's pipeline."""

    def watch(self, mr: int, events: list[str]) -> JobHandle:
        async def monitor():
            for event in events:
                yield f"mr-{mr}: {event}"

        return self.register_producer("gitlab_ci", monitor(), label=f"mr-{mr}")


class RobotSkill(Skill):
    """Robot monitors, fed from the robot's own thread."""

    def attach(self, agent):
        super().attach(agent)
        self._inbox = self.register_channel("monitors", producer="camera")
        self.events = self._inbox.reader


class Host(InteractiveAgent, llm=fake_llm()):
    """A host-driven agent whose turns record what they were handed."""

    def __init__(self, *skills: tuple[str, Skill], **kwargs):
        super().__init__(**kwargs)
        self.seen: list[dict] = []
        self.skills = SkillRegistry(self)
        for name, skill in skills:
            self.skills.register(name, skill)

    async def handle(self, notification: dict[str, list]):
        self.seen.append(notification)
        return Done(explanation="ok")


@pytest.fixture(autouse=True)
def _no_entry_points():
    with patch("nooa.skill_registry.entry_points", return_value=[]):
        yield


async def _until(predicate, timeout=TIMEOUT):
    async def poll():
        while not predicate():
            await asyncio.sleep(0.01)

    await asyncio.wait_for(poll(), timeout)


# ---- registering ---------------------------------------------------------


async def test_a_skill_registers_a_channel_it_owns():
    skill = CISkill()
    agent = Host(("tools.ci", skill))
    channel = agent.queue_manager.get_channel("gitlab_ci")
    assert channel.owner is skill
    assert channel.description == "CI and review events for watched MRs"
    assert channel.mode == "queue"
    assert skill.events is channel.reader
    await agent.aclose()


async def test_registering_again_from_the_same_skill_updates_it():
    skill = CISkill()
    agent = Host(("tools.ci", skill))
    first = agent.queue_manager.get_channel("gitlab_ci")
    again = skill.register_channel("gitlab_ci", description="new")
    assert again is first
    assert again.description == "new"
    await agent.aclose()


async def test_a_name_registered_by_something_else_is_refused():
    agent = Host(("tools.ci", CISkill()))
    other = CISkill.__new__(CISkill)
    Skill.attach(other, agent)
    with pytest.raises(ValueError, match="already registered by"):
        other.register_channel("gitlab_ci")
    with pytest.raises(ValueError, match="already registered by"):
        other.register_channel("user_messages")
    await agent.aclose()


def test_the_channel_api_has_no_actions_or_mode():
    """v1 keeps handling instructions in the skill's docs; see SKILL.md, "Design notes"."""
    import inspect

    params = inspect.signature(Skill.register_channel).parameters
    assert "actions" not in params and "mode" not in params


def test_registering_needs_an_attached_interactive_agent():
    skill = CISkill()
    with pytest.raises(RuntimeError, match="not attached"):
        skill.register_channel("x")

    class Plain:
        pass

    with pytest.raises(RuntimeError, match="no queue_manager"):
        CISkill().attach(Plain())


async def test_a_producer_is_a_job_or_a_name():
    skill = CISkill()
    agent = Host(("tools.ci", skill))
    with pytest.raises(TypeError, match="coroutine, an async generator, or a string"):
        skill.register_producer("gitlab_ci", lambda: None)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="not registered by this skill"):
        skill.register_producer("user_messages", "camera")
    await agent.aclose()


async def test_a_running_label_is_not_registered_twice():
    skill = RobotSkill()
    agent = Host(("tools.robot", skill))
    [camera] = agent.queue_manager.running_handles()
    assert skill.register_producer("monitors", "camera") is camera

    async def job():
        return 1

    coro = job()
    with pytest.raises(ValueError, match="already feeds"):
        skill.register_producer("monitors", coro, label="camera")
    assert coro.cr_frame is None  # the rejected job was closed, not left unawaited
    await agent.aclose()


# ---- producers -------------------------------------------------------------


async def test_a_job_producer_puts_what_it_yields():
    skill = CISkill()
    agent = Host(("tools.ci", skill))
    handle = skill.watch(42, ["failed", "passed"])
    await _until(lambda: handle.done())
    assert handle.state == "done"
    assert agent.queue_manager.get_channel("gitlab_ci").snapshot() == [
        "mr-42: failed",
        "mr-42: passed",
    ]
    await agent.aclose()


def test_a_job_registered_before_the_loop_runs_starts_with_the_turn_loop():
    """Open question 1: attach() during construction, with no event loop yet."""

    class Watching(CISkill):
        def attach(self, agent):
            super().attach(agent)
            self.handle = self.watch(7, ["failed"])

    skill = Watching()
    agent = Host(("tools.ci", skill))  # no running loop here
    assert skill.handle.state == "running"
    assert skill.handle._task is None
    assert [h.label for h in agent.queue_manager.running_handles()] == ["mr-7"]

    async def run():
        agent.turns.start()
        try:
            await _until(lambda: agent.seen)
        finally:
            await agent.turns.stop()
            await agent.aclose()

    asyncio.run(run())
    assert agent.seen == [{"gitlab_ci": ["mr-7: failed"]}]
    assert skill.handle.state == "done"


def test_a_source_name_does_not_take_over_a_job_waiting_for_the_loop():
    class Watching(CISkill):
        def attach(self, agent):
            super().attach(agent)
            self.handle = self.watch(7, ["failed"])

    skill = Watching()
    agent = Host(("tools.ci", skill))  # no running loop: the job waits to start
    with pytest.raises(ValueError, match="already feeds"):
        skill.register_producer("gitlab_ci", "mr-7")
    assert skill.handle.state == "running"
    assert skill.handle._pending is not None  # the job still starts later

    async def run():
        agent.turns.start()
        try:
            await _until(lambda: agent.seen)
        finally:
            await agent.turns.stop()
            await agent.aclose()

    asyncio.run(run())
    assert agent.seen == [{"gitlab_ci": ["mr-7: failed"]}]


def test_a_job_removed_before_the_loop_runs_is_closed_without_a_warning():
    class Watching(CISkill):
        def attach(self, agent):
            super().attach(agent)

            async def never():
                return "x"

            self.handle = self.register_producer("gitlab_ci", never(), label="never")

    skill = Watching()
    agent = Host(("tools.ci", skill))
    ended: list[str] = []
    skill.handle.add_done_callback(lambda h: ended.append(h.state))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        agent.queue_manager.remove_channel("gitlab_ci")
        gc.collect()
    assert skill.handle.state == "cancelled"
    assert ended == ["cancelled"]


def test_a_named_source_wakes_a_turn_with_a_put_from_another_thread():
    """Validation 2: ``Channel.put`` from another thread starts a turn."""
    skill = RobotSkill()
    agent = Host(("tools.robot", skill))

    async def run():
        agent.turns.start()
        await asyncio.sleep(0.05)  # the loop is idle, waiting on its channels
        thread = threading.Thread(target=skill._inbox.put, args=("person at the door",))
        thread.start()
        thread.join()
        try:
            await _until(lambda: agent.seen)
        finally:
            await agent.turns.stop()
            await agent.aclose()

    asyncio.run(run())
    assert agent.seen == [{"monitors": ["person at the door"]}]


async def test_a_source_has_no_task_and_ends_when_closed_or_cancelled():
    """Validation 4: a JobHandle with no task."""
    qm = QueueManager()
    qm.queue("monitors")
    camera = qm.add_source("monitors", label="camera")
    lidar = qm.add_source("monitors", label="lidar")
    ended: list[tuple[str, str]] = []
    camera.add_done_callback(lambda h: ended.append((h.label, h.state)))
    assert (camera.state, camera.done(), camera._task) == ("running", False, None)
    assert qm.running_handles() == [camera, lidar]
    assert "  • camera → monitors" in qm.status()

    camera.close()
    assert (camera.state, camera.done()) == ("done", True)
    assert ended == [("camera", "done")]
    camera.close()  # once ended, closing again changes nothing
    assert ended == [("camera", "done")]

    assert lidar.cancel_nowait() is True
    assert lidar.cancel_nowait() is False
    assert lidar.state == "cancelled"
    assert qm.running_handles() == []
    assert "camera" not in qm.status()

    late: list[str] = []
    camera.add_done_callback(lambda h: late.append(h.state))
    assert late == ["done"]  # already ended: called at once

    radar = qm.add_source("monitors", label="radar")
    await radar.cancel()
    assert radar.state == "cancelled"
    radio = qm.add_source("monitors", label="radio")
    qm.remove_channel("monitors")
    assert radio.state == "cancelled"
    await qm.shutdown()


def test_a_source_needs_a_registered_channel_and_a_label():
    qm = QueueManager()
    with pytest.raises(ValueError, match="not registered"):
        qm.add_source("monitors", label="camera")
    qm.queue("monitors")
    with pytest.raises(ValueError, match="label"):
        qm.add_source("monitors", label=" ")


# ---- status block ------------------------------------------------------------


async def test_the_status_block_guides_unread_skill_channels():
    skill = CISkill()
    agent = Host(("tools.ci", skill))
    qm = agent.queue_manager
    assert "gitlab_ci" not in agent._queue_status()  # nothing unread yet

    skill._inbox.put("mr-42: failed")
    agent._user_messages_in.put("hi")
    status = agent._queue_status()
    assert (
        "Unread:\n"
        "  • user_messages: 1\n"
        "  • gitlab_ci: 1\n"
        "    - description: CI and review events for watched MRs\n"
        "    - to fetch: await self.ci.events.get()\n"
        "    - to handle: see print(doc(self.ci))\n"
        "Read now: await self.user_messages.get()"
    ) in status
    # Channels without an owner keep their "Read now:" line, as before.
    assert "Then:" not in status

    # The path follows the attribute the skill is attached under.
    agent.watcher = agent.__dict__.pop("ci")
    assert "to handle: see print(doc(self.watcher))" in qm.status()
    await agent.aclose()


async def test_without_a_public_reader_the_guide_points_to_the_next_notification():
    skill = RobotSkill()
    agent = Host(("tools.robot", skill))
    del skill.events
    skill._inbox.put("frame")
    status = agent._queue_status()
    assert '    - to fetch: arrives in the next turn\'s notification["monitors"]' in status
    assert "description:" not in status  # none was given
    await agent.aclose()


async def test_the_turn_guide_lists_only_skill_channels_in_the_notification():
    skill = CISkill()
    agent = Host(("tools.ci", skill))
    guide = agent._channel_guide({"user_messages": ["hi"], "gitlab_ci": ["mr-42: failed"]})
    assert guide == (
        "Skill channels in this notification:\n"
        "  • gitlab_ci (from skill self.ci)\n"
        "    - description: CI and review events for watched MRs\n"
        "    - to handle: see print(doc(self.ci))"
    )
    assert agent._channel_guide({"user_messages": ["hi"]}) is None
    assert agent._channel_guide({"unknown": [1]}) is None
    assert agent._channel_guide("not a dict") is None
    await agent.aclose()


async def test_a_running_producer_is_listed_without_the_hidden_manager():
    skill = RobotSkill()
    agent = Host(("tools.robot", skill))
    status = agent._queue_status()
    assert "Running:\n  • camera → monitors" in status
    assert "queue_manager" not in status
    await agent.aclose()


# ---- detach ------------------------------------------------------------------


async def test_closing_the_registry_removes_the_skills_channels_and_producers():
    skill = RobotSkill()
    agent = Host(("tools.robot", skill))
    [camera] = agent.queue_manager.running_handles()
    await agent.skills.aclose()
    assert "monitors" not in agent.queue_manager.channels()
    assert camera.state == "cancelled"
    await agent.aclose()


async def test_a_skill_that_skips_super_detach_still_loses_its_channels():
    class Careless(RobotSkill):
        def detach(self):
            pass  # no super().detach()

    agent = Host(("tools.robot", Careless()))
    await agent.skills.aclose()
    assert "monitors" not in agent.queue_manager.channels()
    await agent.aclose()


async def test_reloading_a_skill_lets_the_new_instance_register_the_same_name():
    old = RobotSkill()
    agent = Host(("tools.robot", old))
    old_attr, old_skill = agent.skills._attr_map["tools.robot"], old
    _, detached = await agent.skills._detach_old_for_reload(old_attr)
    assert detached
    assert "monitors" not in agent.queue_manager.channels()
    new = RobotSkill()
    new.attach(agent)  # would raise "already registered by" if the old channel stayed
    assert agent.queue_manager.get_channel("monitors").owner is new
    assert old_skill is not new
    await agent.aclose()


async def test_a_failed_reload_removes_the_channels_of_the_failed_instance():
    class Broken(RobotSkill):
        def attach(self, agent):
            super().attach(agent)
            self.register_channel("lidar", producer="lidar")
            raise RuntimeError("boom")

    old = RobotSkill()
    agent = Host(("tools.robot", old))
    attr = agent.skills._attr_map["tools.robot"]
    result = await agent.skills._install_reloaded_instance("tools.robot", attr, Broken())
    assert result.startswith("Reload failed")
    assert "lidar" not in agent.queue_manager.channels()
    assert agent.queue_manager.get_channel("monitors").owner is old
    assert [h.label for h in agent.queue_manager.running_handles()] == ["camera"]
    await agent.aclose()


class _BrokenRobot(RobotSkill):
    def attach(self, agent):
        super().attach(agent)
        raise RuntimeError("boom")


async def test_a_failed_first_registration_removes_its_channels():
    agent = Host()
    with pytest.raises(RuntimeError, match="boom"):
        agent.skills.register("tools.robot", _BrokenRobot())
    assert "monitors" not in agent.queue_manager.channels()
    assert agent.queue_manager.running_handles() == []
    assert not hasattr(agent, "robot")  # the half-attached skill is not left behind
    await agent.aclose()


async def test_a_discovered_skill_that_fails_to_attach_leaves_no_channel():
    from types import SimpleNamespace

    from nooa.skill_registry import _SkillEntry

    agent = Host()
    point = SimpleNamespace(load=lambda: _BrokenRobot)
    agent.skills._discovered["tools.robot"] = _SkillEntry(
        name="tools.robot", entry_point=point, category="tools"
    )
    agent.skills.load(["tools.robot"])  # logs the failure and goes on
    assert "monitors" not in agent.queue_manager.channels()
    assert agent.queue_manager.running_handles() == []
    assert not hasattr(agent, "robot")
    await agent.aclose()


def test_a_skill_needing_channels_on_a_plain_agent_leaves_no_attribute():
    from types import SimpleNamespace

    from nooa import Agent
    from nooa.skill_registry import _SkillEntry

    class Plain(Agent, llm=fake_llm()):
        pass

    agent = Plain()
    registry = SkillRegistry(agent)
    with pytest.raises(RuntimeError, match="no queue_manager"):
        registry.register("tools.robot", RobotSkill())
    assert not hasattr(agent, "robot")
    registry._discovered["tools.robot"] = _SkillEntry(
        name="tools.robot", entry_point=SimpleNamespace(load=lambda: RobotSkill), category="tools"
    )
    registry.load(["tools.robot"])  # logs the failure and goes on
    assert not hasattr(agent, "robot")
    assert registry.loaded() == []


def test_a_failed_registration_over_a_method_leaves_the_method():
    from nooa import Agent

    class Plain(Agent, llm=fake_llm()):
        def robot(self) -> str:
            return "beep"

    agent = Plain()
    with pytest.raises(RuntimeError, match="no queue_manager"):
        SkillRegistry(agent).register("tools.robot", RobotSkill())
    assert agent.robot() == "beep"
    assert "robot" not in vars(agent)


async def test_a_failed_replacement_keeps_the_skill_it_would_replace():
    old = RobotSkill()
    agent = Host(("tools.robot", old))
    with pytest.raises(RuntimeError, match="boom"):
        agent.skills.register("tools.robot", _BrokenRobot())
    assert agent.robot is old
    # The new skill had taken over "monitors" before failing; that channel goes
    # with it and is not handed back (see #770).
    assert "monitors" not in agent.queue_manager.channels()
    await agent.aclose()


def test_removing_an_owners_channels_spares_a_name_another_owner_took_meanwhile():
    qm = QueueManager()
    first, second = object(), object()
    qm.queue("a", owner=first)
    qm.queue("b", owner=first)

    def hand_b_over(_handle):
        qm.remove_channel("b")
        qm.queue("b", owner=second)
        qm.add_source("b", label="lidar")

    camera = qm.add_source("a", label="camera")
    camera.add_done_callback(hand_b_over)
    assert qm.remove_owned(first) == ["a"]
    assert qm.channels()["b"].owner is second
    assert camera.state == "cancelled"
    assert [h.label for h in qm.running_handles()] == ["lidar"]  # the new producer is tracked


def test_a_replacement_registered_while_discarding_items_keeps_its_producer():
    class Events:
        def add(self, event, record=False):
            if type(event).__name__ == "ChannelItemsDiscarded" and "a" not in qm.channels():
                qm.queue("a")
                qm.add_source("a", label="lidar")

    qm = QueueManager(event_manager=Events())
    qm.queue("a")
    camera = qm.add_source("a", label="camera")
    qm.get_channel("a").put("frame")
    qm.remove_channel("a")  # discarding "frame" publishes the event inline
    assert camera.state == "cancelled"
    assert [h.label for h in qm.running_handles()] == ["lidar"]


async def test_a_skill_moved_to_another_agent_leaves_the_first_one():
    skill = RobotSkill()
    first = Host(("tools.robot", skill))
    second = Host(("tools.robot", skill))
    assert "monitors" not in first.queue_manager.channels()
    assert second.queue_manager.get_channel("monitors").owner is skill
    await first.aclose()
    await second.aclose()


def test_a_job_spawned_before_the_loop_runs_starts_on_race():
    """Hosts that race the channels themselves (the ACP dispatcher) start it too."""
    qm = QueueManager()
    qm.queue("ci")

    async def job():
        return "built"

    handle = qm.spawn(job(), channel="ci", label="build")
    assert (handle.state, handle._task) == ("running", None)
    assert asyncio.run(qm.race()) == [("ci", "built")]
    assert handle.state == "done"


async def test_the_model_does_not_see_the_registration_helpers():
    from nooa.agentdoc import doc

    agent = Host(("tools.ci", CISkill()))
    text = doc(agent.ci)
    assert "events" in text
    for name in ("register_channel", "register_producer", "_inbox", "_agent_path"):
        assert name not in text
    await agent.aclose()


async def test_a_library_reload_without_detach_hands_the_channel_to_the_new_skill():
    """``LibraryManager`` reloads by replacing the attribute; it does not detach."""
    old = RobotSkill()
    agent = Host(("tools.robot", old))
    [old_camera] = agent.queue_manager.running_handles()
    new = RobotSkill()
    agent.robot = new
    new.attach(agent)
    assert agent.queue_manager.get_channel("monitors").owner is new
    assert old_camera.state == "cancelled"
    await agent.aclose()


def test_a_prefill_plugin_sees_the_agent_the_call_runs_on():
    from nooa.strategies.current_call import CurrentCall
    from nooa.strategies.prefill import with_agent

    call = CurrentCall(id="c1", method_name="handle", decorator="", kwargs={"notification": {}})
    agent, other = object(), object()
    assert with_agent(call, agent).agent is agent
    assert call.agent is None  # the original call is not changed
    already = with_agent(call, agent)
    assert with_agent(already, other).agent is agent
    assert with_agent(call, None) is call
