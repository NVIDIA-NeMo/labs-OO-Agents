# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Session's data API for hosts: channels, model info, reasoning, commands changed.

A host (the ACP adapter) reads and changes these through the Session and
never holds the agent.
"""

import pytest
from atom_test_agents import LeveledModelFactory, ModelFactory, plain_agent_factory
from nooa_atom.session.items import CommandsChangedUpdate, ModelInfo, ReasoningChangedUpdate
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.store import SessionStore

from nooa.llm.testing import FAKE_CAPABILITIES, fake_llm


def _leveled_llm():
    return fake_llm(
        capabilities=FAKE_CAPABILITIES.model_copy(update={"reasoning_levels": ("low", "high")}),
        strict=False,
    )


@pytest.fixture
async def leveled_registry(sessions_dir):
    factory = LeveledModelFactory()
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=plain_agent_factory, llm_factory=factory
    )
    yield registry, factory
    await registry.close_all()


async def test_channels_names_the_agents_queue_channels(make_session):
    session, _ = make_session(start=False)
    channels = session.channels()
    assert "user_messages" in channels
    assert channels == list(session._agent.queue_manager.channels())


async def test_model_info_reads_the_loaded_model(leveled_registry, root_options):
    registry, _ = leveled_registry
    session = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
    assert session.model_info() == ModelInfo(
        alias="alias-a",
        context_window=session._loaded_llm.capabilities.context_window,
        reasoning_level=None,
        reasoning_levels=["low", "high"],
    )


@pytest.mark.parametrize("alias", ["", "alias-a"])
async def test_a_model_the_host_gave_reports_no_reasoning_levels(make_session, alias):
    # A loaded LLM with no llm_factory to load it again: its level can't be
    # changed, so none is offered, even though the model declares some.
    from nooa_atom.acp.server import AtomACPAgent

    session, llm = make_session(start=False, llm=_leveled_llm())
    session.info.model = alias
    assert llm.capabilities.reasoning_levels == ("low", "high")
    assert session.model_info() == ModelInfo(
        alias=alias,
        context_window=llm.capabilities.context_window,
        reasoning_level=None,
        reasoning_levels=[],
    )
    assert AtomACPAgent._reasoning_option(session) is None  # no reasoning control


async def test_set_reasoning_on_a_model_the_host_gave_is_a_clear_error(make_session):
    session, _ = make_session(start=False, llm=_leveled_llm())
    for level in ("high", None):
        with pytest.raises(RuntimeError, match="given by the host as a loaded LLM"):
            await session.set_reasoning(level)
    assert session.info.reasoning is None
    assert session.handle.info.reasoning is None


async def test_model_info_without_declared_levels(make_session):
    session, _ = make_session(start=False)
    info = session.model_info()
    assert info.reasoning_levels == []


async def test_set_reasoning_reloads_records_and_says_so(leveled_registry, root_options):
    registry, factory = leveled_registry
    session = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
    seen = []
    session.subscribe(seen.append)
    await session.set_reasoning("high")
    assert factory.loads[-1] == ("alias-a", {"reasoning_level": "high"})
    assert session.model_info().reasoning_level == "high"
    assert session.info.reasoning == "high"
    assert [u for u in seen if isinstance(u, ReasoningChangedUpdate)] == [
        ReasoningChangedUpdate(session_id=session.id, level="high")
    ]
    assert registry.store.get(session.id).reasoning == "high"


async def test_set_reasoning_rejects_undeclared_levels(
    sessions_dir, leveled_registry, root_options
):
    plain = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=plain_agent_factory, llm_factory=ModelFactory()
    )
    try:
        session = await plain.create(root_options.model_copy(update={"model": "alias-a"}))
        with pytest.raises(ValueError, match="none for this model"):
            await session.set_reasoning("high")
    finally:
        await plain.close_all()
    registry, factory = leveled_registry
    leveled = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
    loads = len(factory.loads)
    with pytest.raises(ValueError, match="low, high"):
        await leveled.set_reasoning("max")
    assert len(factory.loads) == loads  # nothing was loaded
    assert leveled.info.reasoning is None


async def test_a_load_restores_the_reasoning_level_and_a_model_switch_resets_it(
    leveled_registry, root_options
):
    registry, factory = leveled_registry
    root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
    await root.set_reasoning("high")
    session_id = root.id
    await registry.close(session_id)
    loaded = await registry.load(session_id)
    assert loaded.model_info().reasoning_level == "high"
    assert factory.loads[-1] == ("alias-a", {"reasoning_level": "high"})

    # A new model starts from its own default; the level is not carried over.
    await loaded.set_model("alias-b")
    assert factory.loads[-1] == ("alias-b", {})
    assert loaded.info.reasoning is None
    assert loaded.model_info().reasoning_level is None
    await loaded.set_reasoning("high")  # reloads the model the next turn uses
    assert factory.loads[-1] == ("alias-b", {"reasoning_level": "high"})
    await registry.close(session_id)
    assert registry.store.get(session_id).reasoning == "high"


async def test_clearing_the_reasoning_level_is_restored_as_cleared(leveled_registry, root_options):
    registry, factory = leveled_registry
    root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
    await root.set_reasoning("high")
    await root.set_reasoning(None)
    session_id = root.id
    await registry.close(session_id)
    assert registry.store.get(session_id).reasoning is None
    loaded = await registry.load(session_id)
    assert loaded.model_info().reasoning_level is None
    assert factory.loads[-1] == ("alias-a", {})
    await registry.close(session_id)


async def test_a_model_switch_is_recorded_as_resetting_the_level(leveled_registry, root_options):
    registry, _ = leveled_registry
    root = await registry.create(root_options.model_copy(update={"model": "alias-a"}))
    await root.set_reasoning("high")
    await root.set_model("alias-b")
    assert registry.store.get(root.id).reasoning is None


async def test_commands_changed_is_emitted_when_the_registry_changes(make_session):
    session, _ = make_session(agent_spec="atom_test_agents:CommandAgent", start=False)
    seen = []
    session.subscribe(seen.append)
    session._agent.slash_commands.add("review", "Review the diff")
    [update] = [u for u in seen if isinstance(u, CommandsChangedUpdate)]
    assert update.session_id == session.id
    assert [command.name for command in update.commands] == ["model", "clear", "review"]
    assert update.commands == session.commands()


# ---- the agent's events, as session updates ---------------------------------


async def test_agent_events_reach_subscribers_as_agent_event_updates(make_session):
    from nooa_atom.agent.activity import TerminalCommandStarted
    from nooa_atom.session.items import AgentEventUpdate

    from nooa.interactive import AgentMessage

    session, _ = make_session(start=False)
    seen = []
    session.subscribe(seen.append)
    message = AgentMessage(content="hello")
    session._agent.event_manager.add(message)
    # Runtime events (never recorded for the model) are forwarded too.
    started = TerminalCommandStarted(command_id="c1", command="ls", working_directory="/")
    session._agent.event_manager.add(started)
    updates = [u for u in seen if isinstance(u, AgentEventUpdate)]
    assert [u.event for u in updates] == [message, started]
    assert updates[0].event is message  # the event itself, not a copy
    assert all(u.session_id == session.id for u in updates)
    assert updates[0].model_dump(mode="json")["event"]["content"] == "hello"


async def test_a_model_response_arrives_before_the_usage_it_changes(make_session):
    from nooa_atom.session.items import AgentEventUpdate, UsageChangedUpdate

    from nooa.events import LLMResponse
    from nooa.llm_types import LLMUsage

    session, _ = make_session(start=False)
    seen = []
    session.subscribe(seen.append)
    session._agent.event_manager.add(LLMResponse(usage=LLMUsage(input_tokens=10)))
    kinds = [type(u) for u in seen]
    assert kinds == [AgentEventUpdate, UsageChangedUpdate]


# ---- host status ----------------------------------------------------------------


async def test_the_plan_is_empty_for_an_agent_without_one(make_session):
    session, _ = make_session(start=False)
    assert session.plan() == []


async def test_the_plan_is_the_agents_as_entries(make_session):
    from nooa_atom.session.items import PlanEntry

    session, _ = make_session(agent_spec="atom_test_agents:PlanAgent", start=False)
    assert session.plan() == [
        PlanEntry(content="write the test", status="in_progress"),
        PlanEntry(content="run it"),
    ]


async def test_a_failing_plan_is_empty(make_session, caplog):
    session, _ = make_session(agent_spec="atom_test_agents:BrokenPlanAgent", start=False)
    assert session.plan() == []
    assert "plan" in caplog.text


async def test_the_atom_agent_plans_from_its_todos(tmp_path):
    from nooa_atom.agent.agent import AtomAgent
    from nooa_atom.session.items import PlanEntry

    from nooa.unifiedllm import FakeLLMClient

    agent = AtomAgent(llm=FakeLLMClient(), cwd=tmp_path)
    try:
        first = agent.todo.add("Write the test")
        second = agent.todo.add("Make it pass")
        agent.todo.activate(first.id)
        agent.todo.complete(second.id)
        assert agent.plan() == [
            PlanEntry(content="Write the test", status="in_progress"),
            PlanEntry(content="Make it pass", status="completed"),
        ]
    finally:
        await agent.aclose()


async def test_prepare_tools_runs_the_agents_hook_and_returns_its_warnings(make_session):
    session, _ = make_session(agent_spec="atom_test_agents:ToolPrepAgent", start=False)
    assert await session.prepare_tools() == ["server 'x' was not connected"]
    assert session._agent.prepared == 1


async def test_prepare_tools_without_a_hook_does_nothing(make_session):
    session, _ = make_session(start=False)
    assert await session.prepare_tools() == []


class _Tool:
    """A tool a host hands to the agent."""

    def ping(self) -> str:
        return "pong"


async def test_register_tools_registers_and_activates_each_tool(make_session):
    session, _ = make_session(agent_spec="nooa_atom.agent:AtomAgent", start=False)
    tool = _Tool()
    assert await session.register_tools({"mcp.remote": tool, "todo": _Tool()}) == {
        "todo": "Cannot register skill 'todo' as agent attr 'todo': already provided by 'nemo.todo'"
    }
    assert "mcp.remote" in session._agent.skills.activated()
    assert session._agent.skills["mcp.remote"] is tool


async def test_register_tools_reports_a_name_atom_never_offers(make_session):
    """``nemo.repo`` is refused before it is attached, and the host sees why."""
    session, _ = make_session(agent_spec="nooa_atom.agent:AtomAgent", start=False)
    assert await session.register_tools({"nemo.repo": _Tool()}) == {
        "nemo.repo": "Atom does not offer 'nemo.repo'"
    }
    assert "nemo.repo" not in session._agent.skills.activated()
    assert not hasattr(session._agent, "repo")


async def test_register_tools_on_an_agent_without_skills(make_session):
    session, _ = make_session(start=False)
    assert await session.register_tools({"mcp.remote": _Tool()}) == {
        "mcp.remote": "the agent has no skills"
    }


class _SharedTool:
    """An MCP tool object a parent holds; records a detach so a test sees a close."""

    def __init__(self) -> None:
        self.detached = 0

    async def ping(self) -> str:
        return "pong"

    def detach(self) -> None:
        self.detached += 1


@pytest.mark.parametrize("kept", [False, True], ids=["one_shot", "kept"])
async def test_children_share_the_parents_mcp_servers_and_closing_one_closes_nothing(
    root_options, sessions_dir, tmp_path_factory, monkeypatch, kept
):
    """Client-provided (``mcp.<name>``) and connected configured servers reach every child."""
    from nooa_atom.agent.factory import create_session_agent

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path_factory.mktemp("user-config")))
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    client_tool, configured_tool = _Tool(), _SharedTool()
    try:
        options = root_options.model_copy(
            update={"agent_spec": "nooa_atom.agent:AtomAgent", "llm": _fake_llm()}
        )
        root = await registry.create(options)
        assert await root.register_tools({"mcp.hcb_resources": client_tool}) == {}
        servers = root._agent.skills.mcp
        servers.register("docs", url="https://docs.example/mcp")
        servers._attach("docs", configured_tool)  # as connect() does
        servers.activate(["docs"])

        child = await registry.create(options.inherit(name="c", kept=kept), parent_id=root.id)
        grandchild = await registry.create(
            child.options.inherit(name="g", kept=kept), parent_id=child.id
        )
        for session in (child, grandchild):
            agent = session._agent
            assert agent.hcb_resources is client_tool
            assert agent.docs is configured_tool
            assert agent.skills.mcp.connected() == ["docs"]
            status = agent.skills.status()
            # Both servers are on the skills block's MCP line, with the call form.
            assert "self.docs (" in status and "self.hcb_resources (" in status
            assert "call: await self.<server>.<tool>(...)" in status
            assert "call: await self.hcb_resources.<tool>(...)" in agent.skills.search(
                "hcb_resources"
            )

        await registry.close(grandchild.id)
        await registry.close(child.id)
        assert configured_tool.detached == 0
        assert root._agent.hcb_resources is client_tool
        assert root._agent.docs is configured_tool
        assert root._agent.skills.mcp.state("docs") == "active"
        assert "mcp.hcb_resources" in root._agent.skills.activated()
    finally:
        await registry.close_all()


async def test_a_child_loaded_under_a_live_parent_shares_its_mcp_servers(
    root_options, sessions_dir, tmp_path_factory, monkeypatch
):
    from nooa_atom.agent.factory import create_session_agent

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path_factory.mktemp("user-config")))
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    tool = _Tool()
    try:
        options = root_options.model_copy(
            update={"agent_spec": "nooa_atom.agent:AtomAgent", "llm": _fake_llm()}
        )
        root = await registry.create(options)
        await root.register_tools({"mcp.remote": tool})
        child = await registry.create(options.inherit(name="c", kept=True), parent_id=root.id)
        child_id = child.id
        await child.close()
        registry.sessions.pop(child_id, None)
        loaded = await registry.load(child_id)
        assert loaded._agent.remote is tool
    finally:
        await registry.close_all()


async def test_the_atom_agent_connects_the_servers_its_workspace_remembers(
    root_options, sessions_dir, tmp_path_factory, monkeypatch
):
    import yaml
    from nooa_atom.agent.factory import create_session_agent

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path_factory.mktemp("user-config")))
    workspace = root_options.workspace
    (workspace / ".nooa").mkdir(exist_ok=True)
    (workspace / ".nooa" / "settings.yaml").write_text(
        yaml.safe_dump({"atom": {"mcp_auto_connect": ["docs", "nowhere"]}})
    )
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    try:
        options = root_options.model_copy(
            update={"agent_spec": "nooa_atom.agent:AtomAgent", "llm": _fake_llm()}
        )
        session = await registry.create(options)
        asked = []

        async def connect(names):
            asked.extend(names)
            if names == ["nowhere"]:
                raise RuntimeError("not approved")
            return names

        session._agent.skills.mcp.connect = connect
        assert await session.prepare_tools() == [
            "MCP server 'nowhere' was not connected: not approved"
        ]
        assert asked == ["docs", "nowhere"]
    finally:
        await registry.close_all()


def _fake_llm():
    from nooa.unifiedllm import FakeLLMClient

    return FakeLLMClient()
