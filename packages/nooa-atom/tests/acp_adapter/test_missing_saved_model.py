# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A removed saved alias requires explicit model selection before any turn."""

import asyncio

import pytest
from acp import RequestError, text_block
from acp.schema import AgentMessageChunk
from atom_test_agents import ModelFactory as CustomModelFactory
from atom_test_agents import plain_agent_factory, reply, until
from nooa_atom.workspace.models import WorkspaceModelFactory


class ModelFactory(CustomModelFactory):
    """Fake clients with the standard workspace factory availability policy."""

    def model_available(self, alias, workspace):
        return WorkspaceModelFactory(self).model_available(alias, workspace)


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
        assert caught.value.code == -32000
        assert caught.value.data == {"reason": "model_selection_required"}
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


@pytest.mark.parametrize("name", ["retired", "openai/gpt-4o", "gpt-4o", "custom-alias"])
async def test_unlisted_launch_passthrough_and_custom_models_remain_usable(
    make_adapter, workspace, name
):
    factory = CustomModelFactory({name: [[], [], [reply("Still available")]]})
    build = (
        factory
        if name == "custom-alias"
        else WorkspaceModelFactory(factory, launch_model=name if name == "retired" else None)
    )
    adapter = await make_adapter(plain_agent_factory, llm_factory=build, model=name)
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.close_session(session_id)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    assert session.model_selection_notice is None
    await adapter.set_config_option("model", session_id, name)
    assert not session._agent.turns.paused
    result = await adapter.prompt(session_id, [text_block("Continue")])
    assert result.stop_reason == "end_turn"
    assert len(factory.made[-1].calls) == 1


@pytest.mark.parametrize("pause", ["host", "recording", "dispatch"])
async def test_selecting_model_preserves_unrelated_pause(
    make_adapter, workspace, configured, pause
):
    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    session.require_model_selection()
    error = RuntimeError("Independent failure")
    if pause == "host":
        session.pause_dispatch()
    elif pause == "recording":
        session._recording_error = error
    else:
        session._agent.turns.dispatch_error = error
    await session.set_model("replacement")
    assert session._agent.turns.paused
    if pause == "recording":
        assert session._recording_error is error
    elif pause == "dispatch":
        assert session._agent.turns.dispatch_error is error


@pytest.mark.parametrize("warm", [False, True])
async def test_config_load_failure_is_retryable_and_never_called_a_missing_model(
    make_adapter, workspace, monkeypatch, warm
):
    from nooa_atom.workspace import models

    path = workspace / ".nooa" / "llm_config.yaml"
    path.parent.mkdir(exist_ok=True)
    healthy = "models:\n  healthy:\n    model_name: openai/gpt-4o\n"
    path.write_text(healthy, encoding="utf-8")
    factory = CustomModelFactory({"healthy": [[], [reply("Recovered")]]})
    adapter = await make_adapter(
        plain_agent_factory, llm_factory=WorkspaceModelFactory(factory), model="healthy"
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.close_session(session_id)
    if warm:
        assert "healthy" in models.workspace_models(workspace)
    path.write_text("models: [", encoding="utf-8")
    for _ in range(2):
        with pytest.raises(RequestError) as caught:
            await adapter.load_session(str(workspace), session_id)
        assert caught.value.code == -32000
        assert caught.value.data == {"reason": "model_configuration_error"}
        assert "Repair the file and try again" in str(caught.value)
        assert "no longer configured" not in str(caught.value)
        assert adapter.session(session_id) is None
    assert len(factory.made) == 1  # failure before building or acquiring a client
    path.write_text(healthy, encoding="utf-8")
    await adapter.load_session(str(workspace), session_id)
    assert adapter.session(session_id).model_selection_notice is None
    result = await adapter.prompt(session_id, [text_block("Continue")])
    assert result.stop_reason == "end_turn"


async def test_original_model_can_be_selected_after_config_is_repaired(
    make_adapter, workspace, configured
):
    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    del configured["retired"]
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    configured["retired"] = {}
    await adapter.set_config_option("model", session_id, "retired")
    assert adapter.session(session_id).model_selection_notice is None


async def test_host_pause_before_start_survives_model_selection(make_session):
    session, _ = make_session(start=False)
    session._llm_factory = CustomModelFactory()
    session.info.model = "retired"
    session.require_model_selection()
    session.pause_dispatch()
    session.start()
    await session.set_model("replacement")
    assert session._agent.turns.paused
    session.resume_dispatch()
    assert not session._agent.turns.paused


async def test_close_during_selection_does_not_resume_or_fail_after_saving_model(
    make_session, monkeypatch
):
    session, _ = make_session()
    factory = CustomModelFactory()
    session._llm_factory = factory
    session.info.model = "retired"
    session.require_model_selection()
    previous = factory("previous", session.options.workspace)
    closing_old, release = asyncio.Event(), asyncio.Event()

    async def slow_close():
        closing_old.set()
        await release.wait()
        previous.closed = True

    monkeypatch.setattr(previous, "aclose", slow_close)
    session._pending_model = ("previous", previous)
    resumed = []
    monkeypatch.setattr(session._agent.turns, "resume", lambda: resumed.append(True))
    selecting = asyncio.create_task(session.set_model("replacement"))
    await closing_old.wait()
    closing = asyncio.create_task(session.close())
    await until(lambda: session.closing)
    release.set()
    await asyncio.wait_for(asyncio.gather(selecting, closing), 10)
    assert not resumed
    assert session.info.model == "replacement"
    assert all(llm.closed for llm in factory.made)


@pytest.mark.parametrize("path", ["command", "confirmation", "title", "system"])
async def test_all_admission_errors_use_one_protocol_mapping(
    make_adapter, workspace, configured, monkeypatch, client, path
):
    from types import SimpleNamespace

    from nooa_atom.session.items import CommandConfirm, CommandInfo, CommandResult

    factory = ModelFactory()
    session_id = await saved_session(make_adapter, workspace, factory)
    adapter = await make_adapter(plain_agent_factory, llm_factory=factory)
    await adapter.load_session(str(workspace), session_id)
    session = adapter.session(session_id)
    before = adapter.registry_for(workspace).store.load_rows(session_id)

    async def submit(*args):
        session.require_model_selection()
        await session.submit(
            "Do not admit", channel="system_messages" if path == "system" else "user_messages"
        )
        return CommandResult(text="Unreachable")

    async def confirm(*args):
        return CommandResult(
            text="Confirm",
            confirm=CommandConfirm(
                id="confirmation", title="Confirm", question="Run?", review="A test action"
            ),
        )

    if path == "title":
        # Model state changes after the prompt's initial check but before title admission.
        monkeypatch.setattr(adapter, "_request_title", submit)
        text = "First prompt"
    else:
        session.require_model_selection()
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
    assert caught.value.code == -32000
    assert caught.value.data == {"reason": "model_selection_required"}
    assert "'retired'" in str(caught.value)
    assert adapter.registry_for(workspace).store.load_rows(session_id) == before
