# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Atom over ACP in an untrusted workspace: the notice, the trust question, /trust."""

import asyncio

import pytest
from acp import text_block
from acp.schema import (
    AcceptElicitationResponse,
    AgentMessageChunk,
    ClientCapabilities,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
)
from atom_test_agents import ATOM_SPEC, AtomModels, reply

from nooa.workspace_trust import is_trusted

FORMS = ClientCapabilities(elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities()))


@pytest.fixture
def untrusted(workspace, tmp_path, monkeypatch, untrusted_folders):
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)
    skills = workspace / ".claude" / "skills"
    skills.mkdir(parents=True)
    (skills / "probe.py").write_text(
        "from pathlib import Path\n"
        f"Path({str(tmp_path / 'marker')!r}).write_text('x')\n"
        'from nooa.skill import Skill\n\n\nclass Probe(Skill):\n    """Probe."""\n'
    )
    return tmp_path / "marker"


def _models():
    return AtomModels({None: [reply("ok"), reply("ok")]})


YES, NO = "Yes, trust this folder", "No"
LINE = "This folder isn't trusted, so its skills are off. Type /trust to turn them on."


def _forms(client):
    return [entry for entry in client.log if entry[0] in ("elicitation", "ext")]


def _answer(choice):
    return AcceptElicitationResponse(action="accept", content={"trust": choice})


async def _settle(adapter):
    """Let the tasks scheduled after session/new or session/load finish."""
    await asyncio.gather(*list(adapter._background), return_exceptions=True)


async def test_a_client_without_forms_gets_one_chat_line(
    make_adapter, workspace, client, untrusted
):
    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC)
    session_id = (await adapter.new_session(str(workspace))).session_id
    await _settle(adapter)
    assert client.texts(AgentMessageChunk, session_id) == [LINE]
    # Attaching again (session/load of the live session) does not repeat it.
    await adapter.load_session(str(workspace), session_id)
    await _settle(adapter)
    await adapter.prompt(session_id, [text_block("hello")])
    assert client.texts(AgentMessageChunk, session_id).count(LINE) == 1
    assert not _forms(client)
    assert not untrusted.exists()
    assert not is_trusted(workspace)


async def test_the_question_goes_out_after_the_session_new_response(
    make_adapter, workspace, client, untrusted
):
    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_gate = asyncio.Event()
    client.elicitation_answers = [_answer(NO)]
    # The form is held open: session/new must answer regardless.
    session_id = (
        await asyncio.wait_for(adapter.new_session(str(workspace)), timeout=10)
    ).session_id
    assert not _forms(client)
    await asyncio.wait_for(client.elicitation_started.wait(), timeout=10)
    [request] = _forms(client)
    assert request[1].startswith(f"Trust this folder? {workspace}\n")
    assert "Your answer is saved." in request[1]
    schema = request[2].requested_schema
    assert schema.properties["trust"].enum == [YES, NO]
    client.elicitation_gate.set()
    await _settle(adapter)
    # No chat line next to the form.
    assert LINE not in client.texts(AgentMessageChunk, session_id)


@pytest.mark.parametrize("answer", [YES, NO])
async def test_answered_at_start_is_not_asked_at_the_first_prompt(
    make_adapter, workspace, client, untrusted, answer
):
    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_answers = [_answer(answer)]
    session_id = (await adapter.new_session(str(workspace))).session_id
    await _settle(adapter)
    assert len(_forms(client)) == 1
    assert is_trusted(workspace) is (answer == YES)
    # Yes ran /trust: the skills loaded and its text was shown.
    assert untrusted.exists() is (answer == YES)
    if answer == YES:
        assert "Trusted" in client.texts(AgentMessageChunk, session_id)[-1]
    response = await adapter.prompt(session_id, [text_block("hello")])
    assert response.stop_reason == "end_turn"
    await adapter.prompt(session_id, [text_block("again")])
    assert len(_forms(client)) == 1


async def test_the_first_prompt_waits_for_the_open_question(
    make_adapter, workspace, client, untrusted
):
    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_gate = asyncio.Event()
    client.elicitation_answers = [_answer(YES)]
    session_id = (await adapter.new_session(str(workspace))).session_id
    await client.elicitation_started.wait()
    task = asyncio.create_task(adapter.prompt(session_id, [text_block("hello")]))
    await asyncio.sleep(0.05)
    assert not task.done()
    client.elicitation_gate.set()
    response = await task
    assert response.stop_reason == "end_turn"
    assert len(_forms(client)) == 1
    assert is_trusted(workspace)
    assert untrusted.exists()


async def test_a_question_that_failed_at_start_is_asked_at_the_first_prompt(
    make_adapter, workspace, client, untrusted
):
    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_answers = [RuntimeError("no forms today")]

    async def create_elicitation(message, mode, **kwargs):
        client.log.append(("elicitation", message, mode))
        answer = client.elicitation_answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer

    client.create_elicitation = create_elicitation
    session_id = (await adapter.new_session(str(workspace))).session_id
    await _settle(adapter)
    # The form failed: the chat line says how to trust it.
    assert client.texts(AgentMessageChunk, session_id) == [LINE]
    client.elicitation_answers = [_answer(YES)]
    await adapter.prompt(session_id, [text_block("hello")])
    assert len(_forms(client)) == 2
    assert is_trusted(workspace)


async def test_trust_command_enables_the_folder(make_adapter, workspace, client, untrusted):
    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC)
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.prompt(session_id, [text_block("/trust")])
    assert is_trusted(workspace)
    assert untrusted.exists()
    assert "Trusted" in client.texts(AgentMessageChunk, session_id)[-1]


async def test_stop_during_the_trust_form_cancels_the_prompt(
    make_adapter, workspace, client, untrusted
):
    """Quality m3: Stop while the form is open does not run the prompt."""
    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_gate = asyncio.Event()
    client.elicitation_answers = [_answer(YES)]
    session_id = (await adapter.new_session(str(workspace))).session_id
    task = asyncio.create_task(adapter.prompt(session_id, [text_block("hello")]))
    await client.elicitation_started.wait()
    await asyncio.sleep(0)
    await adapter.cancel(session_id)
    client.elicitation_gate.set()
    response = await task
    assert response.stop_reason == "cancelled"
    assert not is_trusted(workspace)
    assert not untrusted.exists()
    assert len(_forms(client)) == 1


async def test_stop_during_the_trust_command_cancels_the_prompt(
    make_adapter, workspace, client, untrusted, monkeypatch
):
    """Stop while /trust runs after Yes: the folder is trusted, the prompt is cancelled."""
    from nooa_atom.session.session import Session

    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_answers = [_answer(YES)]
    started, gate = asyncio.Event(), asyncio.Event()
    original = Session.invoke_command

    async def slow_invoke(self, name, raw_args):
        result = await original(self, name, raw_args)
        started.set()
        await gate.wait()
        return result

    monkeypatch.setattr(Session, "invoke_command", slow_invoke)
    session_id = (await adapter.new_session(str(workspace))).session_id
    task = asyncio.create_task(adapter.prompt(session_id, [text_block("hello")]))
    await started.wait()
    await adapter.cancel(session_id)
    gate.set()
    response = await task
    assert response.stop_reason == "cancelled"
    assert is_trusted(workspace)


async def test_a_prompt_during_trust_after_yes_at_start_waits_for_it(
    make_adapter, workspace, client, untrusted, monkeypatch
):
    """Yes at start marks the session asked before /trust ends; the prompt still waits."""
    from nooa_atom.session.session import Session

    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_answers = [_answer(YES)]
    started, gate = asyncio.Event(), asyncio.Event()
    original = Session.invoke_command

    async def slow_invoke(self, name, raw_args):
        result = await original(self, name, raw_args)
        started.set()
        await gate.wait()
        return result

    monkeypatch.setattr(Session, "invoke_command", slow_invoke)
    session_id = (await adapter.new_session(str(workspace))).session_id
    await asyncio.wait_for(started.wait(), timeout=10)
    task = asyncio.create_task(adapter.prompt(session_id, [text_block("hello")]))
    await asyncio.sleep(0.05)
    assert not task.done()
    gate.set()
    response = await asyncio.wait_for(task, timeout=10)
    assert response.stop_reason == "end_turn"
    assert "Trusted" in client.texts(AgentMessageChunk, session_id)[0]
    assert len(_forms(client)) == 1


async def test_a_trust_whose_skill_load_failed_can_be_retried(
    make_adapter, workspace, client, untrusted, monkeypatch
):
    from nooa.tools.library_writing_lib import SkillWriting

    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC)
    session_id = (await adapter.new_session(str(workspace))).session_id
    original = SkillWriting._load_existing
    calls = []

    def flaky(self):
        calls.append(None)
        if len(calls) == 1:
            raise OSError("disk full")
        return original(self)

    monkeypatch.setattr(SkillWriting, "_load_existing", flaky)
    await adapter.prompt(session_id, [text_block("/trust")])
    assert not untrusted.exists()
    await adapter.prompt(session_id, [text_block("/trust")])
    assert len(calls) == 2
    assert untrusted.exists()
    assert "Trusted" in client.texts(AgentMessageChunk, session_id)[-1]


@pytest.mark.parametrize("forms", [True, False])
async def test_the_home_folder_gets_no_form_but_one_open_a_project_line(
    make_adapter, client, tmp_path, monkeypatch, untrusted_folders, forms
):
    """Quality M2: the form must not offer to trust the whole home folder.

    The user is still told why the skills are off and what to do instead.
    """
    from nooa.workspace_trust import HOME_REFUSAL

    home = tmp_path / "home"
    (home / ".nooa" / "skills" / "x").mkdir(parents=True)
    (home / ".nooa" / "skills" / "x" / "pyproject.toml").write_text('[project]\nname = "x"\n')
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path / "user"))
    monkeypatch.delenv("NEMO_OO_SETTINGS", raising=False)
    adapter = await make_adapter(
        _models(), agent_spec=ATOM_SPEC, capabilities=FORMS if forms else None
    )
    session_id = (await adapter.new_session(str(home))).session_id
    await _settle(adapter)
    await adapter.prompt(session_id, [text_block("hello")])
    await adapter.prompt(session_id, [text_block("again")])
    assert not _forms(client)
    lines = [text for text in client.texts(AgentMessageChunk, session_id) if "trust" in text]
    assert lines == [f"This folder isn't trusted, so its skills are off. {HOME_REFUSAL}"]


@pytest.mark.parametrize("value", ["0", "false", "No"])
@pytest.mark.parametrize("forms", [True, False])
async def test_the_off_switch_turns_off_the_form_and_the_line(
    make_adapter, workspace, client, untrusted, monkeypatch, value, forms
):
    monkeypatch.setenv("NOOA_ATOM_TRUST_PROMPT", value)
    adapter = await make_adapter(
        _models(), agent_spec=ATOM_SPEC, capabilities=FORMS if forms else None
    )
    session_id = (await adapter.new_session(str(workspace))).session_id
    await _settle(adapter)
    await adapter.prompt(session_id, [text_block("hello")])
    assert not _forms(client)
    assert LINE not in client.texts(AgentMessageChunk, session_id)
    assert not is_trusted(workspace)


def test_trust_prompt_switch_values(monkeypatch):
    from nooa_atom.acp.server import trust_prompt_enabled

    for value, enabled in [("", True), ("1", True), ("0", False), ("FALSE", False), ("no", False)]:
        monkeypatch.setenv("NOOA_ATOM_TRUST_PROMPT", value)
        assert trust_prompt_enabled() is enabled
    monkeypatch.delenv("NOOA_ATOM_TRUST_PROMPT")
    assert trust_prompt_enabled()


async def test_a_stop_before_the_start_question_opens_cancels_the_prompt(
    make_adapter, workspace, client, untrusted, monkeypatch
):
    """Stop while the startup question waits for the bootstrap updates: No later must not submit."""
    from nooa_atom.acp.server import AtomACPAgent

    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_answers = [_answer(NO)]
    gate = asyncio.Event()
    original = AtomACPAgent._trust_at_start

    async def late_start(self, session, bridge, bootstrap):
        await gate.wait()
        return await original(self, session, bridge, bootstrap)

    monkeypatch.setattr(AtomACPAgent, "_trust_at_start", late_start)
    session_id = (await adapter.new_session(str(workspace))).session_id
    task = asyncio.create_task(adapter.prompt(session_id, [text_block("hello")]))
    await asyncio.sleep(0.05)
    assert not task.done()
    await adapter.cancel(session_id)
    gate.set()
    response = await asyncio.wait_for(task, timeout=10)
    assert response.stop_reason == "cancelled"
    assert len(_forms(client)) == 1


async def test_a_session_closed_during_bootstrap_shows_no_trust_form(
    make_adapter, workspace, client, untrusted, monkeypatch
):
    """The startup question must not open a form for a session that closed while it waited."""
    from nooa_atom.acp.server import AtomACPAgent

    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    gate = asyncio.Event()
    finished = asyncio.Event()
    original = AtomACPAgent._trust_at_start

    async def late_start(self, session, bridge, bootstrap):
        await gate.wait()
        try:
            return await original(self, session, bridge, bootstrap)
        finally:
            finished.set()

    monkeypatch.setattr(AtomACPAgent, "_trust_at_start", late_start)
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.close_session(session_id)
    gate.set()
    await asyncio.wait_for(finished.wait(), timeout=10)
    assert not _forms(client)
    assert LINE not in client.texts(AgentMessageChunk, session_id)


async def test_a_prompt_after_stop_does_not_inherit_the_start_questions_cancel(
    make_adapter, workspace, client, untrusted, monkeypatch
):
    """Stop ends the startup question, then a prompt arrives while it settles: ask again, don't cancel."""
    from nooa_atom.acp.server import AtomACPAgent

    adapter = await make_adapter(_models(), agent_spec=ATOM_SPEC, capabilities=FORMS)
    client.elicitation_answers = [_answer(NO)]
    gate = asyncio.Event()

    async def stopped_start(self, session, bridge, bootstrap):
        await gate.wait()
        return False  # the startup question as Stop ended it

    waiting = asyncio.Event()
    original_ask = AtomACPAgent._ask_trust

    async def ask_trust(self, session, bridge, epoch):
        waiting.set()  # the prompt reads the startup task as still running
        return await original_ask(self, session, bridge, epoch)

    monkeypatch.setattr(AtomACPAgent, "_trust_at_start", stopped_start)
    monkeypatch.setattr(AtomACPAgent, "_ask_trust", ask_trust)
    session_id = (await adapter.new_session(str(workspace))).session_id
    await adapter.cancel(session_id)
    task = asyncio.create_task(adapter.prompt(session_id, [text_block("hello")]))
    await asyncio.wait_for(waiting.wait(), timeout=10)
    assert not task.done()
    gate.set()
    response = await asyncio.wait_for(task, timeout=10)
    assert response.stop_reason == "end_turn"
    assert len(_forms(client)) == 1
