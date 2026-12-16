# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A removed saved alias requires explicit model selection before any turn."""

import asyncio

import pytest
from acp import RequestError, text_block
from acp.schema import AgentMessageChunk
from atom_test_agents import ModelFactory, plain_agent_factory, reply, until


@pytest.fixture
def configured(monkeypatch):
    from nooa_atom.workspace import models

    entries = {"retired": {}, "replacement": {}}
    monkeypatch.setattr(models, "workspace_models", lambda workspace: dict(entries))
    return entries


async def saved_session(make_adapter, workspace, factory, *, queued=False):
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory, model="retired")
    session_id = (await adapter.new_session(str(workspace))).session_id
    session = adapter.session(session_id)
    await session.set_title("Saved conversation")
    if queued:
        session.pause_dispatch()
        await session.submit("Saved pending message")
    await adapter.close_session(session_id)
    return session_id


async def test_removed_alias_rejects_every_prompt_without_admitting_it(
    make_adapter, workspace, client, configured
):
    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    del configured["retired"]
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory, model="replacement")
    loaded = await adapter.load_session(str(workspace), session_id)
    option = next(o for o in loaded.config_options if o.id == "model")
    assert option.current_value == "retired"
    session = adapter.session(session_id)
    store = adapter.registry_for(workspace).store
    before = store.load_rows(session_id)
    for _ in range(2):
        with pytest.raises(RequestError) as caught:
            await adapter.prompt(session_id, [text_block("Do not queue me")])
        assert caught.value.code == -32600
        assert str(caught.value) == (
            "This session's model, 'retired', is no longer configured. Choose a model to continue."
        )
    assert store.load_rows(session_id) == before
    assert all(not llm.calls for llm in factory.made)
    assert session.info.model == "retired"
    await client.wait_for(
        lambda: any("'retired'" in text for text in client.texts(AgentMessageChunk, session_id))
    )


@pytest.mark.parametrize("queued", [False, True])
async def test_selection_resumes_only_after_valid_explicit_choice(
    make_adapter, workspace, configured, queued
):
    factory = ModelFactory({"replacement": [[reply("Ready"), reply("Next")]]})
    session_id = await saved_session(make_adapter, workspace, factory, queued=queued)
    del configured["retired"]
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    await asyncio.sleep(0.02)
    assert all(not llm.calls for llm in factory.made)
    assert session._agent.turns.paused
    saved = adapter.registry_for(workspace).store
    assert saved.get(session_id).model == "retired"
    with pytest.raises(ValueError, match="retired"):
        session.resume_dispatch()
    for alias in ("retired", "unknown"):
        with pytest.raises(RequestError) as caught:
            await adapter.set_config_option("model", session_id, alias)
        assert caught.value.code == -32602
    assert session.model_selection_notice is not None
    assert session._agent.turns.paused

    loaded = await adapter.set_config_option("model", session_id, "replacement")
    option = next(o for o in loaded.config_options if o.id == "model")
    assert option.current_value == "replacement"
    assert saved.get(session_id).model == "replacement"
    assert session.model_selection_notice is None
    if queued:
        await until(lambda: session.info.status == "idle" and factory.made[-1].calls)
    result = await asyncio.wait_for(adapter.prompt(session_id, [text_block("Continue")]), 10)
    assert result.stop_reason == "end_turn"
    assert len(factory.made[-1].calls) == (2 if queued else 1)
    await adapter.close_session(session_id)
    await adapter.load_session(str(workspace), session_id)
    assert adapter.session(session_id).model_selection_notice is None


async def test_configured_saved_alias_wins_over_launch_model(make_adapter, workspace, configured):
    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory, model="replacement")
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    assert session.info.model == "retired"
    assert session.model_selection_notice is None
    assert factory.calls[-1][0] == "retired"


async def test_no_configured_models_still_opens_and_rejects_alternate_admissions(
    make_adapter, workspace, configured
):
    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    configured.clear()
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    # Reattachment must keep the gate even though the session is now live.
    await adapter.load_session(str(workspace), session_id)
    for mode in ("queue", "steer"):
        with pytest.raises(RequestError, match="retired"):
            await adapter._inject({"sessionId": session_id, "mode": mode, "text": "Blocked"})
    with pytest.raises(RequestError, match="retired"):
        await adapter._pool_steer(
            {
                "sessionId": session_id,
                "inputId": "input",
                "prompt": [{"type": "text", "text": "Blocked"}],
            }
        )
    with pytest.raises(ValueError, match="retired"):
        session.send_message("Blocked")
    assert all(not llm.calls for llm in factory.made)
    await adapter.close_session(session_id)
    await adapter.load_session(str(workspace), session_id)
    with pytest.raises(RequestError, match="retired"):
        await adapter.prompt(session_id, [text_block("Still blocked")])


async def test_restored_history_is_available_but_restart_work_waits_for_selection(
    make_adapter, workspace, configured, monkeypatch
):
    import atom_test_agents

    factory = ModelFactory({"retired": [[reply("Saved reply")]]})
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory, model="retired")
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.prompt(session_id, [text_block("Saved question")])
    await adapter.close_session(session_id)

    class RestartAgent(atom_test_agents.EchoAgent):
        def after_restore(self):
            super().after_restore()
            self.queue_manager.queue("system_messages").put("Session restarted")

    monkeypatch.setattr(atom_test_agents, "EchoAgent", RestartAgent)
    del configured["retired"]
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    await asyncio.sleep(0.02)
    assert session._agent.queue_manager.get_channel("system_messages").qsize() == 1
    assert not factory.made[-1].calls
    assert [(entry.role, entry.content) for entry in session.transcript()] == [
        ("user", "Saved question"),
        ("agent", "Saved reply"),
    ]


@pytest.mark.parametrize("failure", ["factory", "metadata"])
async def test_failed_selection_preserves_gate_and_saved_alias(
    make_adapter, workspace, configured, monkeypatch, failure
):
    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    del configured["retired"]
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)

    def fail(*args):
        raise ValueError("Selection failed")

    if failure == "factory":
        monkeypatch.setattr(session, "_llm_factory", fail)
    else:
        monkeypatch.setattr(session.handle, "set_model", fail)
    with pytest.raises(RequestError):
        await adapter.set_config_option("model", session_id, "replacement")
    assert session.info.model == "retired"
    assert session._agent.turns.paused
    with pytest.raises(RequestError, match="retired"):
        await adapter.prompt(session_id, [text_block("Still blocked")])
    await adapter.close_session(session_id)
    assert all(llm.closed for llm in factory.made)


async def test_model_bound_command_errors_while_local_commands_still_work(
    make_adapter, workspace, configured, monkeypatch
):
    from nooa_atom.session.items import CommandInfo, CommandResult

    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    del configured["retired"]
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)

    async def invoke(name, raw_args):
        return CommandResult(text="Compact the conversation", output_to_agent=True)

    monkeypatch.setattr(session, "commands", lambda: [CommandInfo(name="compact")])
    monkeypatch.setattr(session, "invoke_command", invoke)
    with pytest.raises(RequestError, match="retired"):
        await adapter.prompt(session_id, [text_block("/compact")])
    response = await adapter.prompt(session_id, [text_block("/connect")])
    assert response.stop_reason == "end_turn"
    assert all(not llm.calls for llm in factory.made)
