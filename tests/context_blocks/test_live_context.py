# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live-context policies: how the default context views send the live blocks.

``dynamic`` sends them after the cache boundary on every request. ``off`` leaves
them out. ``append`` records them as a ``LiveContextSnapshot`` in the history
when one is due, so every request extends the previous one.
"""

import pytest
from pydantic import ValidationError

from nooa import Agent, Block, collect_context_items
from nooa.context_blocks import (
    AppendedLiveContext,
    DynamicLiveContext,
    NoLiveContext,
    RenderConfig,
    coerce_live_context,
    snapshot_preface,
)
from nooa.context_blocks.events import LiveContextSnapshot, UserEvent
from nooa.context_blocks.formatter import OpenAIProviderFormatter, XMLBlockFormatter
from nooa.context_blocks.live_context import snapshot_due
from nooa.context_blocks.renderer import render_context
from nooa.default_context_view import ManagedContextView
from nooa.llm.testing import fake_llm
from nooa.llm_types import AssistantText, LLMResponse
from nooa.strategies.current_call import CurrentCall
from nooa.unifiedllm import CacheBoundary


class LiveAgent(Agent, llm=fake_llm()):
    """You are X."""

    status: str = "s0"

    async def run(self): ...


def _call(agent):
    return CurrentCall(
        id="live-call",
        method_name="run",
        decorator="plan",
        agent=agent,
        _method=type(agent).run,
        _context_format=agent._truncation.context_block_format,
    )


def _agent(**kwargs) -> LiveAgent:
    agent = LiveAgent(**kwargs)
    agent.event_manager.add(UserEvent(content="do the task"))
    return agent


async def _request(view, agent) -> tuple:
    return await collect_context_items(view, agent, _call(agent))


def _snapshots(agent) -> list[LiveContextSnapshot]:
    return [e for e in agent.event_manager.values() if isinstance(e, LiveContextSnapshot)]


def _after_boundary(items) -> list:
    return list(items[items.index(CacheBoundary()) + 1 :])


def _respond(agent, text="reply") -> None:
    agent.event_manager.add(LLMResponse(parts=(AssistantText(text=text),)))


def _render(items) -> list:
    return render_context(
        items, block_formatter=XMLBlockFormatter(), provider_formatter=OpenAIProviderFormatter()
    ).output


class TestPolicy:
    def test_default_is_append_every_five_turns(self):
        assert AppendedLiveContext().every_n_turns == 5
        assert RenderConfig().live_context == AppendedLiveContext()

    def test_each_kind_carries_only_its_own_parameters(self):
        assert DynamicLiveContext().model_dump() == {"kind": "dynamic"}
        assert NoLiveContext().model_dump() == {"kind": "off"}
        assert AppendedLiveContext(every_n_turns=3).model_dump() == {
            "kind": "append",
            "every_n_turns": 3,
        }
        with pytest.raises(ValidationError):
            DynamicLiveContext(every_n_turns=3)

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            ("dynamic", DynamicLiveContext()),
            ("off", NoLiveContext()),
            (False, NoLiveContext()),  # YAML reads a bare ``off`` as false
            ("append", AppendedLiveContext()),
            ({"kind": "append", "every_n_turns": 2}, AppendedLiveContext(every_n_turns=2)),
            ({"kind": False}, NoLiveContext()),
            (NoLiveContext(), NoLiveContext()),
        ],
    )
    def test_coercion_accepts_objects_dicts_and_kind_names(self, value, expected):
        assert coerce_live_context(value) == expected

    @pytest.mark.parametrize(
        "bad",
        [
            "sometimes",
            {"kind": "sometimes"},
            {"kind": "append", "every_n_turns": 0},
            {"kind": "append", "extra": 1},
            {"kind": "dynamic", "every_n_turns": 2},
            {"every_n_turns": 2},
        ],
    )
    def test_rejects_unknown_values(self, bad):
        with pytest.raises((ValidationError, ValueError)):
            coerce_live_context(bad)

    def test_render_config_reads_the_policy_from_any_mapping(self):
        from collections import UserDict

        config = RenderConfig.model_validate(UserDict({"live_context": {"kind": "off"}}))
        assert config.live_context == NoLiveContext()


class TestViewPlacement:
    async def test_dynamic_sends_the_live_blocks_after_the_boundary_and_records_nothing(self):
        agent = _agent()
        items = await _request(ManagedContextView(live_context=DynamicLiveContext()), agent)
        assert [b.key for b in _after_boundary(items)] == ["state"]
        assert _snapshots(agent) == []

    async def test_off_leaves_the_live_blocks_out(self):
        agent = _agent()
        items = await _request(ManagedContextView(live_context=NoLiveContext()), agent)
        assert _after_boundary(items) == []
        assert not any(isinstance(i, Block) and i.key == "state" for i in items)
        assert _snapshots(agent) == []

    async def test_append_records_a_snapshot_and_sends_it_as_history(self):
        agent = _agent()
        items = await _request(ManagedContextView(), agent)
        (snapshot,) = _snapshots(agent)
        assert items[items.index(CacheBoundary()) - 1] is snapshot
        assert _after_boundary(items) == []
        assert snapshot.content.startswith(snapshot_preface(5) + "\n<context>\n")
        assert snapshot.content.endswith("\n</context>")
        assert list(snapshot.comparable) == ["state"]

    async def test_the_snapshot_renders_raw_as_the_user_message_the_model_saw(self):
        agent = _agent()
        rendered = _render(await _request(ManagedContextView(), agent))
        (snapshot,) = _snapshots(agent)
        assert rendered[-2] == {"role": "user", "content": snapshot.content}

    async def test_the_view_option_wins_over_the_agents_render_config(self):
        agent = _agent(render_config=RenderConfig(live_context=NoLiveContext()))
        items = await _request(ManagedContextView(live_context="dynamic"), agent)
        assert [b.key for b in _after_boundary(items)] == ["state"]
        await _request(ManagedContextView(), agent)  # the agent's ``off``
        assert _snapshots(agent) == []


class TestAppend:
    async def test_a_rebuild_records_nothing_new(self):
        agent = _agent()
        view = ManagedContextView()
        first = await _request(view, agent)
        assert await _request(view, agent) == first
        assert len(_snapshots(agent)) == 1

    async def test_a_due_snapshot_records_only_when_a_live_block_changed(self):
        agent = _agent()
        view = ManagedContextView(live_context=AppendedLiveContext(every_n_turns=2))
        await _request(view, agent)
        _respond(agent)
        _respond(agent)
        await _request(view, agent)  # due, but nothing changed
        assert len(_snapshots(agent)) == 1
        agent.status = "s1"
        await _request(view, agent)
        assert len(_snapshots(agent)) == 2
        assert "s1" in _snapshots(agent)[-1].content

    async def test_not_due_before_n_responses_even_when_state_changed(self):
        agent = _agent()
        view = ManagedContextView(live_context=AppendedLiveContext(every_n_turns=3))
        await _request(view, agent)
        _respond(agent)
        agent.status = "s1"
        await _request(view, agent)
        assert len(_snapshots(agent)) == 1

    async def test_every_request_extends_the_previous_one(self):
        agent = _agent()
        view = ManagedContextView(live_context=AppendedLiveContext(every_n_turns=1))
        previous: list = []
        for turn in range(4):
            agent.status = f"s{turn}"
            rendered = [m for m in _render(await _request(view, agent)) if m != CacheBoundary()]
            assert rendered[: len(previous)] == previous
            previous = rendered
            _respond(agent, f"r{turn}")
        assert len(_snapshots(agent)) == 4


class TestSnapshotDue:
    """The cadence over the visible history, as the runtime evaluates it before a request."""

    @staticmethod
    def _snapshot():
        return LiveContextSnapshot(content="snap")

    @staticmethod
    def _response(text="r"):
        return LLMResponse(parts=(AssistantText(text=text),))

    def test_the_first_request_is_due(self):
        assert snapshot_due([], 5) is True
        assert snapshot_due([self._response()], 5) is True  # no snapshot yet

    @pytest.mark.parametrize("every_n", [1, 3])
    def test_due_once_every_n_responses_follow_the_last_snapshot(self, every_n):
        events = [self._snapshot()]
        for count in range(1, every_n + 2):
            events.append(self._response())
            # Not before N responses; from N on it stays due until a snapshot is recorded.
            assert snapshot_due(events, every_n) is (count >= every_n)

    def test_the_count_restarts_at_the_latest_snapshot(self):
        events = [self._snapshot(), self._response(), self._response(), self._snapshot()]
        assert snapshot_due(events, 2) is False
        events.append(self._response())
        assert snapshot_due(events, 2) is False
        events.append(self._response())
        assert snapshot_due(events, 2) is True

    def test_an_archived_snapshot_makes_the_next_request_due(self):
        """Only visible events are passed in; a collapsed snapshot is simply absent."""
        assert snapshot_due([self._response(), self._response()], 5) is True
