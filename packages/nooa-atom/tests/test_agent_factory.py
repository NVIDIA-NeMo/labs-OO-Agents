# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""create_session_agent() as the registry's default factory, and the model factory."""

import asyncio

import pytest
from atom_test_agents import ATOM_SPEC, PUBLIC_ATOM_SPEC, CellLLM, ModelFactory, cell
from nooa_atom.agent.agent import AtomAgent
from nooa_atom.agent.factory import create_session_agent, default_llm_factory
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.registry import SessionRegistry
from nooa_atom.session.store import SessionStore

from nooa.interactive import Done
from nooa.storage import InMemoryStorageManager
from nooa.unifiedllm import FakeLLMClient

TIMEOUT = 30

CHILD_RESULT = (
    "return_result(Done(explanation='fixed', result=TaskResult("
    "solution_description='a', evidence='b', how_to_verify='c', report='child report')))"
)

_FORWARDING_AGENT = """\
from nooa_atom.agent.agent import AtomAgent


class ForwardingAgent(AtomAgent):
    '''The normal subclass-extension pattern: forwards **kwargs to super().'''

    def __init__(self, llm=None, storage=None, **kwargs):
        super().__init__(llm=llm, storage=storage, **kwargs)
"""

_UNRELATED_AGENT = """\
from nooa.interactive import InteractiveAgent


class Unrelated(InteractiveAgent):
    '''Declares **kwargs but understands none of the Atom keywords.'''

    def __init__(self, llm=None, storage=None, **kwargs):
        if kwargs:
            raise TypeError(f"unexpected keyword arguments: {sorted(kwargs)}")
        super().__init__(llm=llm, storage=storage)
"""


@pytest.fixture(autouse=True)
def _no_settings_env(monkeypatch):
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)


@pytest.fixture
def workspace(tmp_path):
    path = tmp_path / "workspace"
    path.mkdir()
    return path


def _options(workspace, sessions_dir, **values):
    values.setdefault("agent_spec", ATOM_SPEC)
    return SessionOptions(workspace=workspace, sessions_dir=sessions_dir, **values)


async def _close(agent):
    await agent.queue_manager.shutdown()
    await agent.aclose()


async def test_the_registry_builds_a_workspace_atom_agent_by_default(workspace, sessions_dir):
    llm = FakeLLMClient()
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    try:
        root = await registry.create(
            _options(workspace, sessions_dir, llm=llm, agent_spec=PUBLIC_ATOM_SPEC)
        )
        agent = root._agent
        assert type(agent) is AtomAgent
        assert agent.cwd == workspace.resolve()
        assert agent.llm is llm
        assert agent.skill_writing._path == workspace / ".nooa" / "skills"
        # configure_session_skills ran: the MCP servers and workspace settings.
        assert "nooa.workspace_settings" in agent.skills.activated()
        assert agent.skills.mcp.project_dir == workspace.resolve() / ".nooa"
    finally:
        await registry.close_all()


async def test_the_mcp_and_skills_controls_are_installed_without_a_host(workspace, sessions_dir):
    """/mcp approve is what MCPApprovalRequired tells the user to run: it must exist."""
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    try:
        root = await registry.create(_options(workspace, sessions_dir, llm=FakeLLMClient()))
        names = {command.name for command in root.commands()}
        assert {"mcp", "skills"} <= names
        result = await root._agent.slash_commands.invoke("mcp", "status")
        assert "MCP servers" in str(result.value)
    finally:
        await registry.close_all()


async def test_the_factory_installs_the_skills_and_mcp_controls(workspace):
    options = SessionOptions(workspace=workspace, agent_spec=ATOM_SPEC, llm=FakeLLMClient())
    agent = create_session_agent(options, InMemoryStorageManager())
    try:
        assert {"mcp", "skills"} <= {c.name for c in agent.slash_commands.commands()}
    finally:
        await _close(agent)


async def test_a_settings_file_from_before_legacy_agent_was_removed_still_loads(workspace):
    from nooa_atom.workspace.options import AtomOptions

    (workspace / ".nooa").mkdir()
    (workspace / ".nooa" / "settings.yaml").write_text(
        "atom:\n  legacy_agent: true\n  default_model: m\n"
    )
    options = AtomOptions.load(workspace)
    assert options.default_model == "m"
    assert not hasattr(options, "legacy_agent")


async def test_a_mistyped_setting_does_not_abort_session_creation(workspace, sessions_dir, caplog):
    settings = workspace / ".nooa" / "settings.yaml"
    settings.parent.mkdir()
    settings.write_text('atom:\n  active_skills: "just-one"\n')
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    try:
        with caplog.at_level("WARNING"):
            root = await registry.create(
                _options(workspace, sessions_dir, llm=FakeLLMClient(), agent_spec=PUBLIC_ATOM_SPEC)
            )
        assert type(root._agent) is AtomAgent
        assert root._agent.cwd == workspace.resolve()
        [warning] = [r.getMessage() for r in caplog.records if str(settings) in r.getMessage()]
        assert "active_skills" in warning
    finally:
        await registry.close_all()


async def test_workspace_settings_reach_the_agent(workspace):
    (workspace / ".nooa").mkdir()
    (workspace / ".nooa" / "settings.yaml").write_text(
        "atom:\n  summarization:\n    policy: none\n"
    )
    options = SessionOptions(workspace=workspace, agent_spec=ATOM_SPEC, llm=FakeLLMClient())
    agent = create_session_agent(options, InMemoryStorageManager())
    try:
        assert agent.get_summarization_status()["policy"] == "none"
    finally:
        await _close(agent)


async def test_a_kwargs_forwarding_subclass_gets_the_real_workspace(workspace):
    """An AtomAgent subclass using **kwargs still gets cwd and libs_dir.

    A literal-name-only check would drop them and fall back to cwd='.',
    the process's own directory. (From atom/3-engine's test_coding_factory.)
    """
    (workspace / "forwarding.py").write_text(_FORWARDING_AGENT)
    options = SessionOptions(
        workspace=workspace, agent_spec="./forwarding.py:ForwardingAgent", llm=FakeLLMClient()
    )
    agent = create_session_agent(options, InMemoryStorageManager())
    try:
        assert type(agent).__name__ == "ForwardingAgent"
        assert agent.cwd == workspace.resolve()
        assert agent.skill_writing._path == workspace / ".nooa" / "skills"
    finally:
        await _close(agent)


_NARROW_AGENT = """\
from nooa_atom.agent.agent import AtomAgent


class NarrowAgent(AtomAgent):
    '''Overrides __init__ with explicit keywords and no **kwargs.'''

    def __init__(self, llm=None, *, storage=None):
        super().__init__(llm=llm, storage=storage)
"""

_OWN_CWD_AGENT = """\
from nooa.interactive import InteractiveAgent


class OwnCwd(InteractiveAgent):
    '''An unrelated agent with its own cwd and summarization parameters.'''

    def __init__(self, llm=None, storage=None, cwd="/opt/mydata", summarization="off"):
        assert isinstance(summarization, str)
        super().__init__(llm=llm, storage=storage)
        self.my_cwd = cwd
"""


async def test_a_narrow_subclass_keeps_the_workspace_wiring_and_is_warned(workspace, caplog):
    (workspace / "narrow.py").write_text(_NARROW_AGENT)
    options = SessionOptions(
        workspace=workspace, agent_spec="./narrow.py:NarrowAgent", llm=FakeLLMClient()
    )
    with caplog.at_level("WARNING", logger="nooa_atom.agent.factory"):
        agent = create_session_agent(options, InMemoryStorageManager())
    try:
        assert "nooa.workspace_settings" in agent.skills.activated()
        assert agent.skills.mcp is not None
        assert "mcp" in {c.name for c in agent.slash_commands.commands()}
        warnings = [r.getMessage() for r in caplog.records if "NarrowAgent" in r.getMessage()]
        assert len(warnings) == 1
        assert "cwd" in warnings[0] and "libs_dir" in warnings[0]
    finally:
        await _close(agent)
    # Once per class: a second session does not repeat it.
    caplog.clear()
    with caplog.at_level("WARNING", logger="nooa_atom.agent.factory"):
        agent = create_session_agent(options, InMemoryStorageManager())
    try:
        assert not [r for r in caplog.records if "NarrowAgent" in r.getMessage()]
    finally:
        await _close(agent)


def test_an_unrelated_agent_keeps_its_own_cwd_and_summarization(workspace):
    (workspace / "own.py").write_text(_OWN_CWD_AGENT)
    options = SessionOptions(workspace=workspace, agent_spec="./own.py:OwnCwd", llm=FakeLLMClient())
    agent = create_session_agent(options, InMemoryStorageManager())
    assert agent.my_cwd == "/opt/mydata"


def test_kwargs_are_not_forced_on_an_unrelated_agent(workspace):
    (workspace / "unrelated.py").write_text(_UNRELATED_AGENT)
    llm = FakeLLMClient()
    options = SessionOptions(workspace=workspace, agent_spec="./unrelated.py:Unrelated", llm=llm)
    agent = create_session_agent(options, InMemoryStorageManager())
    assert type(agent).__name__ == "Unrelated"
    assert agent.llm is llm


@pytest.mark.parametrize(
    "spec",
    [
        "nooa_cli.coding.agent:CodingAgent",
        "nooa_coder.coding.agent:CodingAgent",
    ],
)
def test_legacy_agent_specs_load_the_moved_class(spec):
    """Saved specs from nooa_cli keep loading after the move to nooa_atom."""
    from nooa_atom.session.loader import load_agent_class

    assert load_agent_class(spec) is AtomAgent


async def test_a_child_with_another_model_loads_its_own(workspace, sessions_dir):
    models = ModelFactory({"other": [[cell(CHILD_RESULT)]]})
    registry = SessionRegistry(
        SessionStore(sessions_dir), agent_factory=create_session_agent, llm_factory=models
    )
    parent_llm = CellLLM(
        [
            cell(
                "done = await self.delegate('other', 'use the other model', model='other', name='other')\n"
                "return_result(Done(explanation=done.result.report))"
            )
        ]
    )
    try:
        root = await registry.create(_options(workspace, sessions_dir, llm=parent_llm))
        outcome = await asyncio.wait_for(root.prompt("go"), TIMEOUT)
        assert outcome == Done(explanation="child report")
        assert [alias for alias, _ in models.calls] == ["other"]
        [child] = registry.children(root.id)
        assert child.model == "other"
    finally:
        await registry.close_all()


async def test_stale_memory_context_is_dropped_after_a_reload(workspace, sessions_dir):
    """Keys an older snapshot carries are gone after load (restore is additive)."""
    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    try:
        root = await registry.create(_options(workspace, sessions_dir, llm=FakeLLMClient()))
        session_id = root.id
        root._agent.context["memory_system"] = "stale memory prompt"
        root._agent.context["recalled_memories"] = "stale recall"
        root._checkpoint()
        await root.wait_for_checkpoint()
        await registry.close(session_id)
        loaded = await registry.load(session_id, llm=FakeLLMClient())
        assert "memory_system" not in loaded._agent.context
        assert "recalled_memories" not in loaded._agent.context
    finally:
        await registry.close_all()


async def test_skills_are_configured_before_and_stale_context_dropped_after_a_restore(
    workspace, sessions_dir, monkeypatch
):
    """Skills are configured before the snapshot is restored; the stale-context
    cleanup runs after it, since restoring is additive and would re-add the keys."""
    import nooa_atom.agent.factory as factory
    import nooa_atom.workspace.options as atom_options

    from nooa.storage.sqlite import SQLiteStorageManager

    order: list[str] = []
    configure = factory.configure_session_skills
    restore = SQLiteStorageManager.restore_snapshot
    cleanup = atom_options.drop_stale_memory_context

    def spy_configure(agent, options):
        order.append("configure")
        return configure(agent, options)

    def spy_restore(self, snapshot_id, agent):
        order.append("restore")
        return restore(self, snapshot_id, agent)

    def spy_cleanup(agent):
        order.append("cleanup")
        return cleanup(agent)

    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    try:
        root = await registry.create(_options(workspace, sessions_dir, llm=FakeLLMClient()))
        session_id = root.id
        root._checkpoint()
        await root.wait_for_checkpoint()
        await registry.close(session_id)
        monkeypatch.setattr(factory, "configure_session_skills", spy_configure)
        monkeypatch.setattr(SQLiteStorageManager, "restore_snapshot", spy_restore)
        monkeypatch.setattr(atom_options, "drop_stale_memory_context", spy_cleanup)
        await registry.load(session_id, llm=FakeLLMClient())
        assert order == ["configure", "restore", "cleanup"]
    finally:
        await registry.close_all()


async def test_a_restore_that_skips_a_context_block_leaves_a_note(
    workspace, sessions_dir, monkeypatch
):
    """A partial restore is reported: the skipped context block is named in the transcript."""
    from nooa.storage.sqlite import SQLiteStorageManager

    restore = SQLiteStorageManager.restore_snapshot

    def partial_restore(self, snapshot_id, agent):
        skipped = restore(self, snapshot_id, agent)
        return {**skipped, "context:note": "DeserializationError: not restorable"}

    registry = SessionRegistry(SessionStore(sessions_dir), agent_factory=create_session_agent)
    try:
        root = await registry.create(_options(workspace, sessions_dir, llm=FakeLLMClient()))
        session_id = root.id
        root._checkpoint()
        await root.wait_for_checkpoint()
        await registry.close(session_id)
        monkeypatch.setattr(SQLiteStorageManager, "restore_snapshot", partial_restore)
        await registry.load(session_id, llm=FakeLLMClient())
        expected = "context:note (DeserializationError: not restorable)"
        [note] = [
            e.content for e in registry.store.load_transcript(session_id) if expected in e.content
        ]
        assert note.startswith("The saved agent state was restored only in part")
        assert "empty state" not in note
    finally:
        await registry.close_all()


def test_the_default_llm_factory_chooses_the_default_model_as_acp_does(workspace, monkeypatch):
    import nooa_atom.agent.factory as factory

    monkeypatch.delenv("NOOA_MODEL", raising=False)
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(workspace / "package-project"))
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(workspace / "user"))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    (workspace / ".nooa").mkdir()
    (workspace / ".nooa" / "model_config.yaml").write_text(
        "models:\n"
        "  first:\n    adapter: openai-chat\n    model: first-model\n"
        "  second:\n    adapter: openai-chat\n    model: second-model\n"
    )
    built: list[tuple[str, dict]] = []

    def fake_load(alias, workspace, **settings):
        built.append((alias, settings))
        return alias

    monkeypatch.setattr(factory, "load_workspace_llm", fake_load)
    make = default_llm_factory()
    assert make(None, workspace) == "first", "the workspace's first alias"
    assert make("named", workspace, reasoning_level="high") == "named"
    (workspace / ".nooa" / "settings.yaml").write_text("atom:\n  default_model: second\n")
    assert make(None, workspace) == "second", "the saved atom.default_model"
    monkeypatch.setenv("NOOA_MODEL", "third")
    assert default_llm_factory()(None, workspace) == "third", "NOOA_MODEL wins"
    assert [alias for alias, _ in built] == ["first", "named", "second", "third"]
    assert built[1][1] == {"reasoning_level": "high", "max_output_tokens": None}


def test_the_default_llm_factory_has_no_built_in_model(workspace, monkeypatch):
    from nooa.llm import ConfigError

    monkeypatch.delenv("NOOA_MODEL", raising=False)
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(workspace / "package-project"))
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(workspace / "user"))
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    with pytest.raises(ConfigError, match="no model configured"):
        default_llm_factory()(None, workspace)


def test_without_any_default_the_factory_refuses_to_guess(workspace, monkeypatch):
    import nooa_atom.agent.factory as factory

    from nooa.llm import ConfigError

    make = factory.WorkspaceLLMFactory()
    with pytest.raises(ConfigError, match="no model configured"):
        make(None, workspace)


async def test_a_host_registry_builds_the_workspace_default_model(
    workspace, sessions_dir, monkeypatch
):
    """default_llm_factory() as the registry's llm_factory, for a session without a model."""
    import nooa_atom.agent.factory as factory

    from nooa.llm.testing import fake_llm

    monkeypatch.delenv("NOOA_MODEL", raising=False)
    monkeypatch.delenv("NOOA_MODEL_CONFIG", raising=False)
    monkeypatch.setenv("NEMO_OO_PROJECT_DIR", str(workspace / "package-project"))
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(workspace / "user"))
    (workspace / ".nooa").mkdir()
    (workspace / ".nooa" / "model_config.yaml").write_text(
        "models:\n  ws-model:\n    adapter: openai-chat\n    model: ws-model\n"
    )
    built: list[tuple[str, object]] = []

    def fake_load(alias, workspace, **settings):
        built.append((alias, fake_llm(model=f"provider/{alias}", strict=False)))
        return built[-1][1]

    monkeypatch.setattr(factory, "load_workspace_llm", fake_load)
    registry = SessionRegistry(
        SessionStore(sessions_dir),
        agent_factory=create_session_agent,
        llm_factory=default_llm_factory(),
    )
    try:
        root = await registry.create(_options(workspace, sessions_dir))
        [(alias, llm)] = built
        assert alias == "ws-model"
        assert root._agent.llm is llm
        assert root.info.model == "ws-model"  # the session keeps the alias
        assert root._agent.llm.model == "provider/ws-model"  # the LLM, the provider id
    finally:
        await registry.close_all()
