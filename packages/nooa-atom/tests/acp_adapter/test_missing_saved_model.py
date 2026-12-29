# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A saved session whose model no longer loads waits for the user to choose one.

No other model (the launch model, a default) is loaded in its place. The
agent here has no class model of its own (``HostModelAgent``); an agent
whose class model does not load either can't be opened.
"""

import asyncio

import pytest
from acp import RequestError, text_block
from acp.schema import AgentMessageChunk
from atom_test_agents import ModelFactory, plain_agent_factory, reply, until

NOTICE = "This session's model 'retired' could not be loaded"
# An agent without a class model: one with its own model would run on it.
AGENT = "atom_test_agents:HostModelAgent"


class RemovableFactory(ModelFactory):
    """Scripted models; an alias in ``removed`` no longer loads."""

    def __init__(self, scripts=None):
        super().__init__(scripts)
        self.removed: set[str] = set()

    def __call__(self, alias, workspace, **settings):
        if self.resolve(alias, workspace) in self.removed:
            raise ValueError(f"no model config entry named {alias!r}")
        return super().__call__(alias, workspace, **settings)


async def saved_session(make_adapter, workspace, factory, *, queued=False):
    """A session saved on ``retired``, with a title (and optionally an input left queued)."""
    adapter = await make_adapter(
        plain_agent_factory, agent_spec=AGENT, llm_factory=factory, model="retired"
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    session = adapter.session(session_id)
    await session.set_title("Saved conversation")
    if queued:
        session.pause_dispatch()
        await session.submit("Saved pending message")
    await adapter.close_session(session_id)
    return session_id


def assert_selection_required(caught):
    assert caught.value.code == -32000
    assert caught.value.data == {"reason": "model_selection_required"}
    assert str(caught.value).startswith(NOTICE)
    assert "Choose a model" in str(caught.value)


async def test_a_removed_alias_refuses_every_prompt_without_admitting_it(
    make_adapter, workspace, client
):
    factory = RemovableFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    factory.removed.add("retired")
    made = len(factory.made)
    # The launch model is not loaded in place of the saved one.
    adapter = await make_adapter(
        plain_agent_factory, agent_spec=AGENT, llm_factory=factory, model="replacement"
    )
    loaded = await adapter.load_session(str(workspace), session_id)
    option = next(o for o in loaded.config_options if o.id == "model")
    assert option.current_value == "retired"
    assert any(o.name == "retired (not available)" for o in option.options)
    session = adapter.session(session_id)
    store = adapter.registry_for(workspace).store
    before = store.load_rows(session_id)
    for _ in range(2):
        with pytest.raises(RequestError) as caught:
            await adapter.prompt(session_id, [text_block("Do not queue me")])
        assert_selection_required(caught)
    assert store.load_rows(session_id) == before
    assert not session.has_queued_input()
    assert len(factory.made) == made  # nothing else was loaded
    assert session.info.model == "retired" and store.get(session_id).model == "retired"
    assert session.info.title == "Saved conversation"
    await client.wait_for(
        lambda: any(NOTICE in text for text in client.texts(AgentMessageChunk, session_id))
    )


@pytest.mark.parametrize("queued", [False, True])
async def test_the_session_goes_on_only_after_a_model_is_chosen(make_adapter, workspace, queued):
    factory = RemovableFactory({"replacement": [[reply("Ready"), reply("Next")]]})
    session_id = await saved_session(make_adapter, workspace, factory, queued=queued)
    factory.removed.add("retired")
    adapter = await make_adapter(plain_agent_factory, agent_spec=AGENT, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    await asyncio.sleep(0.02)
    assert session._agent.turns.paused
    assert session.has_queued_input() == queued
    store = adapter.registry_for(workspace).store
    with pytest.raises(ValueError, match="'retired'"):
        session.resume_dispatch()
    for alias in ("retired", "bad-alias"):  # failed choices keep it waiting
        with pytest.raises(RequestError) as caught:
            await adapter.set_config_option("model", session_id, alias)
        assert caught.value.code == -32602
    with pytest.raises(RequestError) as caught:
        await adapter.set_config_option("reasoning", session_id, "high")
    assert_selection_required(caught)
    assert session.model_selection_required and session._agent.turns.paused
    assert store.get(session_id).model == "retired"

    loaded = await adapter.set_config_option("model", session_id, "replacement")
    option = next(o for o in loaded.config_options if o.id == "model")
    assert option.current_value == "replacement"
    assert all("(not available)" not in o.name for o in option.options)
    assert store.get(session_id).model == "replacement"
    assert session.model_notice() is None
    if queued:
        await until(lambda: session.info.status == "idle" and factory.made[-1].calls)
    result = await asyncio.wait_for(adapter.prompt(session_id, [text_block("Continue")]), 10)
    assert result.stop_reason == "end_turn"
    assert len(factory.made[-1].calls) == (2 if queued else 1)
    await adapter.close_session(session_id)
    await adapter.load_session(str(workspace), session_id)
    assert not adapter.session(session_id).model_selection_required


async def test_a_saved_alias_that_loads_wins_over_the_launch_model(make_adapter, workspace):
    factory = RemovableFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    adapter = await make_adapter(
        plain_agent_factory, agent_spec=AGENT, llm_factory=factory, model="replacement"
    )
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    assert session.info.model == "retired" and not session.model_selection_required
    assert factory.calls[-1][0] == "retired"


async def test_inject_steer_and_reattach_keep_the_session_waiting(make_adapter, workspace):
    factory = RemovableFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    factory.removed.add("retired")
    adapter = await make_adapter(plain_agent_factory, agent_spec=AGENT, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    # Attaching again to the live session keeps it waiting.
    await adapter.load_session(str(workspace), session_id)
    for mode in ("queue", "steer"):
        with pytest.raises(RequestError) as caught:
            await adapter._inject({"sessionId": session_id, "mode": mode, "text": "Blocked"})
        assert_selection_required(caught)
    with pytest.raises(RequestError) as caught:
        await adapter._pool_steer(
            {
                "sessionId": session_id,
                "inputId": "input",
                "prompt": [{"type": "text", "text": "Blocked"}],
            }
        )
    assert_selection_required(caught)
    with pytest.raises(ValueError, match="'retired'"):
        session.send_message("Blocked")
    assert not session.has_queued_input()
    await adapter.close_session(session_id)
    await adapter.load_session(str(workspace), session_id)
    with pytest.raises(RequestError) as caught:
        await adapter.prompt(session_id, [text_block("Still blocked")])
    assert_selection_required(caught)


@pytest.mark.parametrize("failure", ["factory", "store"])
async def test_a_failed_choice_keeps_the_saved_alias_and_the_wait(
    make_adapter, workspace, monkeypatch, failure
):
    factory = RemovableFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    factory.removed.add("retired")
    adapter = await make_adapter(plain_agent_factory, agent_spec=AGENT, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)

    def fail(*args, **kwargs):
        raise ValueError("selection failed")

    if failure == "factory":
        monkeypatch.setattr(session, "_llm_factory", fail)
    else:
        monkeypatch.setattr(session.handle, "set_model", fail)
    with pytest.raises(RequestError):
        await adapter.set_config_option("model", session_id, "replacement")
    assert session.info.model == "retired" and session._agent.turns.paused
    with pytest.raises(RequestError) as caught:
        await adapter.prompt(session_id, [text_block("Still blocked")])
    assert_selection_required(caught)


async def test_a_command_for_the_agent_is_refused_while_local_commands_work(
    make_adapter, workspace, monkeypatch
):
    from nooa_atom.session.items import CommandInfo, CommandResult

    factory = RemovableFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    factory.removed.add("retired")
    adapter = await make_adapter(plain_agent_factory, agent_spec=AGENT, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)

    async def invoke(name, raw_args):
        return CommandResult(text="Compact the conversation", output_to_agent=True)

    monkeypatch.setattr(session, "commands", lambda: [CommandInfo(name="compact")])
    monkeypatch.setattr(session, "invoke_command", invoke)
    with pytest.raises(RequestError) as caught:
        await adapter.prompt(session_id, [text_block("/compact")])
    assert_selection_required(caught)
    response = await adapter.prompt(session_id, [text_block("/connect")])
    assert response.stop_reason == "end_turn"
    assert not session.has_queued_input()


@pytest.mark.parametrize("path", ["command", "confirmation", "title"])
async def test_every_admission_path_answers_with_the_same_error(
    make_adapter, workspace, monkeypatch, client, path
):
    """The model can become unavailable after the prompt's first check, on any path."""
    from types import SimpleNamespace

    from nooa_atom.session.items import CommandConfirm, CommandInfo, CommandResult

    factory = RemovableFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    adapter = await make_adapter(plain_agent_factory, agent_spec=AGENT, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    store = adapter.registry_for(workspace).store
    before = store.load_rows(session_id)

    async def submit(*args):
        session._model_error = "ValueError: no model config entry named 'retired'"
        await session.submit("Do not admit", channel="system_messages")
        return CommandResult(text="Unreachable")

    async def confirm(*args):
        return CommandResult(
            text="Confirm",
            confirm=CommandConfirm(
                id="confirmation", title="Confirm", question="Run?", review="A test action"
            ),
        )

    if path == "title":
        await session.set_title("")  # the first prompt asks for a title
        before = store.load_rows(session_id)
        monkeypatch.setattr(adapter, "_request_title", submit)
        text = "First prompt"
    else:
        monkeypatch.setattr(session, "commands", lambda: [CommandInfo(name="test")])
        monkeypatch.setattr(
            session, "invoke_command", confirm if path == "confirmation" else submit
        )
        if path == "confirmation":
            client.permission_answers = [
                SimpleNamespace(outcome=SimpleNamespace(outcome="selected", option_id="approve"))
            ]
            monkeypatch.setattr(session, "answer_command", submit)
        text = "/test"
    with pytest.raises(RequestError) as caught:
        await adapter.prompt(session_id, [text_block(text)])
    assert_selection_required(caught)
    assert store.load_rows(session_id) == before
    if path == "confirmation":
        # The approved card does not stay pending.
        statuses = [
            getattr(update, "status", None)
            for update in client.updates(session_id)
            if getattr(update, "tool_call_id", None) == "confirm-confirmation"
        ]
        assert statuses[-1:] == ["failed"]


async def test_a_model_config_that_cannot_be_read_fails_the_load_until_repaired(
    make_adapter, workspace, tmp_path, monkeypatch
):
    from nooa_atom.workspace.models import workspace_models

    config = tmp_path / "models.yaml"
    healthy = "models:\n  healthy: {adapter: fake}\n"
    config.write_text(healthy, encoding="utf-8")
    monkeypatch.setenv("NOOA_MODEL_CONFIG", str(config))

    class ConfigReading(ModelFactory):
        def __call__(self, alias, workspace, **settings):
            workspace_models(workspace)  # as the workspace factory reads it
            return super().__call__(alias, workspace, **settings)

    factory = ConfigReading({"healthy": [[], [reply("Recovered")]]})
    adapter = await make_adapter(
        plain_agent_factory, agent_spec=AGENT, llm_factory=factory, model="healthy"
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.close_session(session_id)
    config.write_text("models: [", encoding="utf-8")
    for _ in range(2):
        with pytest.raises(RequestError) as caught:
            await adapter.load_session(str(workspace), session_id)
        assert caught.value.code == -32000
        assert caught.value.data == {"reason": "model_configuration_error"}
        assert "repair the file and try again" in str(caught.value)
        assert "could not be loaded" not in str(caught.value)
        assert adapter.session(session_id) is None
    with pytest.raises(RequestError) as caught:
        await adapter.new_session(str(workspace))
    assert caught.value.data == {"reason": "model_configuration_error"}
    assert len(factory.made) == 1  # nothing was loaded while the file was broken
    config.write_text(healthy, encoding="utf-8")
    await adapter.load_session(str(workspace), session_id)
    assert not adapter.session(session_id).model_selection_required
    result = await adapter.prompt(session_id, [text_block("Continue")])
    assert result.stop_reason == "end_turn"


async def test_the_saved_alias_can_be_chosen_again_once_it_is_back(make_adapter, workspace):
    factory = RemovableFactory({"retired": [[], [reply("Back")]]})
    session_id = await saved_session(make_adapter, workspace, factory)
    factory.removed.add("retired")
    adapter = await make_adapter(plain_agent_factory, agent_spec=AGENT, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    factory.removed.clear()
    await adapter.set_config_option("model", session_id, "retired")
    assert not adapter.session(session_id).model_selection_required
    result = await adapter.prompt(session_id, [text_block("Continue")])
    assert result.stop_reason == "end_turn"


async def test_a_class_model_that_does_not_load_either_fails_the_load_with_a_clear_error(
    make_adapter, workspace
):
    # The agent class names its own model, and that alias is not configured:
    # session/load is refused with the reason, not run without a model.
    spec = "atom_test_agents:ClassAliasAgent"
    factory = RemovableFactory()
    adapter = await make_adapter(
        plain_agent_factory, agent_spec=spec, llm_factory=factory, model="retired"
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.close_session(session_id)
    factory.removed.add("retired")
    adapter = await make_adapter(plain_agent_factory, agent_spec=spec, llm_factory=factory)
    for _ in range(2):  # nothing is left open: a second load fails the same way
        with pytest.raises(RequestError) as caught:
            await adapter.load_session(str(workspace), session_id)
        assert caught.value.code == -32602
        message = str(caught.value)
        assert "'retired'" in message
        assert "'class-alias-not-configured'" in message and "ClassAliasAgent" in message
        assert caught.value.data["sessionId"] == session_id
        assert "ClassAliasAgent" in caught.value.data["reason"]
        assert adapter.session(session_id) is None
