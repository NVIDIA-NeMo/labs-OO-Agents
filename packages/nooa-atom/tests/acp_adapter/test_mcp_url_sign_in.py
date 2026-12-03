# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP sign-ins go to a client that opens URLs as ACP URL elicitations."""

import asyncio

import pytest
from acp import PROTOCOL_VERSION, text_block
from acp.schema import (
    AgentMessageChunk,
    ClientCapabilities,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
    ElicitationUrlCapabilities,
    ElicitationUrlSessionMode,
)
from atom_test_agents import ScriptedModels
from nooa_atom.session.session import Session

TIMEOUT = 10
URL = "https://auth.example/authorize?redirect_uri=http%3A%2F%2F127.0.0.1%3A5%2Fcallback"
URL_CAPABLE = ClientCapabilities(
    elicitation=ElicitationCapabilities(url=ElicitationUrlCapabilities())
)


class FakeServers:
    """The part of ``MCPServers`` the ACP server drives."""

    def __init__(self) -> None:
        self.handler = None
        self.cancelled: list[str] = []
        self.pasted: list[str] = []
        self.finished = asyncio.Event()
        self.outcome: str | BaseException = (
            "Signed in; MCP server 'remote' is connected (tools: echo)."
        )

    def set_url_sign_in(self, handler):
        self.handler = handler

    async def wait_sign_in(self, name):
        await self.finished.wait()
        if isinstance(self.outcome, BaseException):
            raise self.outcome
        return self.outcome

    async def cancel_sign_in(self, name):
        self.cancelled.append(name)
        return True

    paste_state = "STATE_SENTINEL"
    by_paste = False

    async def pasted_sign_in(self, text):
        # The real matching is MCPServers.pasted_sign_in_name (tested there).
        if f"state={self.paste_state}" not in text or " " in text.strip():
            return None
        self.pasted.append(text)
        self.by_paste = True
        self.finished.set()
        return "Signed in; MCP server 'remote' is connected (tools: echo)."

    def finished_by_paste(self, name):
        by_paste, self.by_paste = self.by_paste, False
        return by_paste


@pytest.fixture
def fake_servers(monkeypatch):
    servers = FakeServers()
    monkeypatch.setattr(Session, "mcp_servers", lambda self: servers)
    return servers


async def _session(make_adapter, workspace, capabilities=URL_CAPABLE):
    adapter = await make_adapter(ScriptedModels(), capabilities=capabilities)
    session_id = (await adapter.new_session(str(workspace))).session_id
    return adapter, session_id


def _elicitations(client):
    return [entry for entry in client.log if entry[0] == "elicitation"]


async def test_a_sign_in_is_a_url_elicitation_completed_after_it_connects(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace)
    assert fake_servers.handler is not None
    client.elicitation_answers = [{"action": "accept"}]
    fake_servers.handler("remote", URL)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    [(_, message, mode)] = _elicitations(client)
    assert message == (
        "Sign in to MCP server 'remote'. "
        "If the page doesn't load after you sign in, copy its address and paste it here."
    )
    assert isinstance(mode, ElicitationUrlSessionMode)
    assert mode.session_id == session_id and str(mode.url) == URL
    assert mode.elicitation_id
    assert not any(entry[0] == "elicitation_complete" for entry in client.log)
    fake_servers.finished.set()
    await client.wait_for(
        lambda: any(entry[0] == "elicitation_complete" for entry in client.log), TIMEOUT
    )
    assert ("elicitation_complete", mode.elicitation_id) in client.log
    await client.wait_for(
        lambda: any("is connected" in t for t in client.texts(AgentMessageChunk, session_id)),
        TIMEOUT,
    )
    assert fake_servers.cancelled == []


async def test_a_failed_sign_in_is_completed_and_reported(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace)
    client.elicitation_answers = [{"action": "accept"}]
    fake_servers.outcome = RuntimeError("Connection failed: SignInTimeoutError")
    fake_servers.finished.set()
    fake_servers.handler("remote", URL)
    await client.wait_for(
        lambda: any("did not connect" in t for t in client.texts(AgentMessageChunk, session_id)),
        TIMEOUT,
    )
    assert any(entry[0] == "elicitation_complete" for entry in client.log)
    assert "SignInTimeoutError" in client.texts(AgentMessageChunk, session_id)[-1]


@pytest.mark.parametrize("action", ["decline", "cancel"])
async def test_declining_the_prompt_cancels_the_sign_in(
    make_adapter, workspace, client, fake_servers, action
):
    adapter, session_id = await _session(make_adapter, workspace)
    client.elicitation_answers = [{"action": action}]
    fake_servers.handler("remote", URL)
    await client.wait_for(
        lambda: any("cancelled" in t for t in client.texts(AgentMessageChunk, session_id)),
        TIMEOUT,
    )
    assert fake_servers.cancelled == ["remote"]
    assert client.texts(AgentMessageChunk, session_id)[-1].strip() == (
        "Sign-in to MCP server 'remote' cancelled."
    )
    assert not any(entry[0] == "elicitation_complete" for entry in client.log)


async def test_a_failed_elicitation_shows_the_paste_instructions(
    make_adapter, workspace, client, fake_servers, monkeypatch
):
    adapter, session_id = await _session(make_adapter, workspace)

    async def fail(message, mode, **kwargs):
        raise RuntimeError("no url elicitation after all")

    monkeypatch.setattr(client, "create_elicitation", fail)
    fake_servers.handler("remote", URL)
    await client.wait_for(
        lambda: any("paste it here" in t for t in client.texts(AgentMessageChunk, session_id)),
        TIMEOUT,
    )
    text = client.texts(AgentMessageChunk, session_id)[-1]
    assert text.startswith(
        "MCP server 'remote' needs a sign-in. Open this link and sign in. "
        "If the page doesn't load after you sign in, copy its address and paste it here."
    )
    assert URL in text
    assert fake_servers.cancelled == []


@pytest.mark.parametrize(
    "capabilities",
    [
        None,
        ClientCapabilities(elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities())),
    ],
    ids=["no-capabilities", "forms-only"],
)
async def test_without_url_elicitation_the_sign_in_stays_pasted(
    make_adapter, workspace, fake_servers, capabilities
):
    await _session(make_adapter, workspace, capabilities)
    assert fake_servers.handler is None


async def test_a_reinitialize_without_url_elicitation_turns_url_mode_off(make_adapter, workspace):
    adapter = await make_adapter(ScriptedModels(), capabilities=URL_CAPABLE)
    assert adapter._client_opens_urls()
    await adapter.initialize(PROTOCOL_VERSION, client_capabilities=ClientCapabilities())
    assert not adapter._client_opens_urls()
    await adapter.initialize(PROTOCOL_VERSION, client_capabilities=URL_CAPABLE)
    assert adapter._client_opens_urls()


PASTED = "http://127.0.0.1:5/callback?code=CODE_SENTINEL&state=STATE_SENTINEL"


async def test_a_pasted_address_finishes_the_url_sign_in_without_the_model(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace)
    session = adapter.session(session_id)
    client.elicitation_answers = [{"action": "accept"}]
    fake_servers.handler("remote", URL)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    [(_, _message, mode)] = _elicitations(client)
    response = await adapter.prompt(session_id, [text_block(f"  {PASTED}\n")])
    assert response.stop_reason == "end_turn"
    assert fake_servers.pasted == [f"  {PASTED}\n"]
    await client.wait_for(
        lambda: ("elicitation_complete", mode.elicitation_id) in client.log, TIMEOUT
    )
    await asyncio.sleep(0.05)
    texts = client.texts(AgentMessageChunk, session_id)
    # The prompt's reply only: the URL sign-in does not report it again.
    assert [t.strip() for t in texts if "is connected" in t] == [
        "Signed in; MCP server 'remote' is connected (tools: echo)."
    ]
    assert session.info.turn_count == 0
    assert not session.handle.events.filter(type="ItemAdmitted")
    assert "CODE_SENTINEL" not in str(session.transcript())
    assert "CODE_SENTINEL" not in str(session.handle.events.all_events())


async def test_an_address_with_another_state_goes_to_the_model(
    make_adapter, workspace, client, fake_servers
):
    adapter = await make_adapter(ScriptedModels(), capabilities=URL_CAPABLE)
    session_id = (await adapter.new_session(str(workspace))).session_id
    session = adapter.session(session_id)
    other = "http://127.0.0.1:5/callback?code=CODE_SENTINEL&state=OTHER"
    submitted = []

    async def submit(item, **kwargs):
        submitted.append(item)
        raise RuntimeError("stop here")

    session.submit = submit
    with pytest.raises(Exception, match="stop here"):
        await adapter.prompt(session_id, [text_block(other)])
    assert fake_servers.pasted == []
    assert other in submitted
