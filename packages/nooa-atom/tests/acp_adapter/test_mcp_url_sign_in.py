# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP sign-ins go to the client as ACP form (link plus address box) or URL elicitations."""

import asyncio

import pytest
from acp import PROTOCOL_VERSION, text_block
from acp.agent.connection import _create_elicitation_request
from acp.schema import (
    AgentMessageChunk,
    ClientCapabilities,
    ElicitationCapabilities,
    ElicitationFormCapabilities,
    ElicitationFormSessionMode,
    ElicitationUrlCapabilities,
    ElicitationUrlSessionMode,
)
from acp.utils import serialize_params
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

    def pasted_sign_in_name(self, text):
        return "remote" if f"state={self.paste_state}" in text else None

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
    fake_servers.handler("remote", URL, False)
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
    fake_servers.handler("remote", URL, False)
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
    fake_servers.handler("remote", URL, False)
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
    fake_servers.handler("remote", URL, False)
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


async def test_without_elicitation_the_sign_in_stays_pasted(make_adapter, workspace, fake_servers):
    await _session(make_adapter, workspace, None)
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
    fake_servers.handler("remote", URL, False)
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

    def send_message(text, **kwargs):
        submitted.append(text)
        raise RuntimeError("stop here")

    session.send_message = send_message
    with pytest.raises(Exception, match="stop here"):
        await adapter.prompt(session_id, [text_block(other)])
    assert fake_servers.pasted == []
    assert other in submitted


async def test_a_pasted_address_with_a_picture_says_the_picture_was_not_sent(
    make_adapter, workspace, client, fake_servers
):
    import base64

    from acp.schema import ImageContentBlock
    from nooa_atom.session.session import PASTED_SIGN_IN_MEDIA_NOTE

    png = bytes.fromhex(
        "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
        "0000000d49444154789c6360f8cfc0f01f00050001ff8d4d9d0000000049454e44ae426082"
    )
    picture = ImageContentBlock(
        type="image", data=base64.b64encode(png).decode(), mimeType="image/png"
    )
    adapter, session_id = await _session(make_adapter, workspace)
    session = adapter.session(session_id)
    response = await adapter.prompt(session_id, [text_block(PASTED), picture])
    assert response.stop_reason == "end_turn"
    assert fake_servers.pasted == [PASTED]
    assert PASTED_SIGN_IN_MEDIA_NOTE in client.texts(AgentMessageChunk, session_id)[-1]
    assert not session.handle.events.filter(type="ItemAdmitted")


FORM_CAPABLE = ClientCapabilities(
    elicitation=ElicitationCapabilities(form=ElicitationFormCapabilities())
)
BOTH_CAPABLE = ClientCapabilities(
    elicitation=ElicitationCapabilities(
        form=ElicitationFormCapabilities(), url=ElicitationUrlCapabilities()
    )
)


class FakeRpc:
    """The JSON-RPC connection under the fake client: request ids and notifications."""

    def __init__(self, client) -> None:
        self.client = client
        self._next_request_id = 7

    async def send_notification(self, method, params=None):
        self.client.log.append(("notification", method, params))
        self.client.changed.set()


def _texts(client, session_id):
    return [t.strip() for t in client.texts(AgentMessageChunk, session_id)]


@pytest.mark.parametrize(
    ("capabilities", "client_name"),
    [(FORM_CAPABLE, ""), (BOTH_CAPABLE, "t3-code")],
    ids=["form", "t3-code form+url"],
)
async def test_a_form_client_gets_one_form_with_the_link_and_an_address_box(
    make_adapter, workspace, client, fake_servers, capabilities, client_name
):
    adapter, session_id = await _session(make_adapter, workspace, capabilities)
    adapter._client_name = client_name
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    [(_, message, mode)] = _elicitations(client)
    # The form is plain text in some clients (Roy): the bare URL, no Markdown.
    assert message == (
        f"Sign in to MCP server 'remote' in your browser:\n{URL}\n\n"
        "The sign-in finishes on its own once you're signed in. If the page doesn't load "
        "afterwards, copy its address from the browser and paste it below."
    )
    # The clickable link goes to the thread first.
    assert _texts(client, session_id) == [
        f"Sign in to MCP server 'remote': [open the sign-in page]({URL})."
    ]
    assert isinstance(mode, ElicitationFormSessionMode)
    # What goes on the wire (the acp library's serialization).
    payload = serialize_params(_create_elicitation_request(message, mode, None))
    assert payload == {
        "sessionId": session_id,
        "message": message,
        "mode": "form",
        # The library leaves out the schema's default "type": "object", as for
        # every other form (_ask_choice).
        "requestedSchema": {
            "properties": {
                "address": {
                    "type": "string",
                    "title": "Sign-in address",
                    "description": (
                        "The whole address from the browser's address bar after you sign in."
                    ),
                }
            },
        },
    }
    [prop] = payload["requestedSchema"]["properties"].values()
    assert prop["type"] == "string" and "enum" not in prop and "oneOf" not in prop
    assert not payload["requestedSchema"].get("required")
    client.elicitation_answers = [{"action": "cancel"}]
    client.elicitation_gate.set()
    await client.wait_for(lambda: fake_servers.cancelled == ["remote"], TIMEOUT)


async def test_a_pasted_address_in_the_form_finishes_the_sign_in_without_the_model(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    session = adapter.session(session_id)
    client.elicitation_answers = [{"action": "accept", "content": {"address": f" {PASTED} "}}]
    fake_servers.handler("remote", URL, False)
    await client.wait_for(
        lambda: any("is connected" in t for t in _texts(client, session_id)), TIMEOUT
    )
    await asyncio.sleep(0.05)
    assert fake_servers.pasted == [PASTED]
    assert [t for t in _texts(client, session_id) if "is connected" in t] == [
        "Signed in; MCP server 'remote' is connected (tools: echo)."
    ]
    assert len(_elicitations(client)) == 1
    assert fake_servers.cancelled == []
    assert session.info.turn_count == 0
    assert not session.handle.events.filter(type="ItemAdmitted")
    assert "CODE_SENTINEL" not in str(session.transcript())
    assert "CODE_SENTINEL" not in str(client.log[1:])


@pytest.mark.parametrize("answer", ["", "http://127.0.0.1:5/callback?code=C&state=OTHER"])
async def test_an_empty_or_wrong_address_says_so_and_shows_the_form_again(
    make_adapter, workspace, client, fake_servers, answer
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    client.elicitation_answers = [
        {"action": "accept", "content": {"address": answer}},
        {"action": "accept", "content": {"address": PASTED}},
    ]
    fake_servers.handler("remote", URL, False)
    await client.wait_for(
        lambda: any("is connected" in t for t in _texts(client, session_id)), TIMEOUT
    )
    assert len(_elicitations(client)) == 2
    # The link goes to the thread once per sign-in, not once per form.
    links = [t for t in _texts(client, session_id) if "[open the sign-in page]" in t]
    assert len(links) == 1
    expected = "hasn't finished yet" if not answer else "isn't the address"
    assert any(expected in t for t in _texts(client, session_id))
    assert fake_servers.pasted == [PASTED]


@pytest.mark.parametrize("action", ["decline", "cancel"])
async def test_declining_the_form_cancels_the_sign_in(
    make_adapter, workspace, client, fake_servers, action
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    client.elicitation_answers = [{"action": action}]
    fake_servers.handler("remote", URL, False)
    await client.wait_for(
        lambda: any("cancelled" in t for t in _texts(client, session_id)), TIMEOUT
    )
    assert fake_servers.cancelled == ["remote"]
    assert _texts(client, session_id)[-1] == "Sign-in to MCP server 'remote' cancelled."


async def test_the_loopback_finishing_first_withdraws_the_form(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    client._conn = FakeRpc(client)
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    fake_servers.finished.set()
    await client.wait_for(
        lambda: any("is connected" in t for t in _texts(client, session_id)), TIMEOUT
    )
    assert ("notification", "$/cancel_request", {"requestId": 7}) in client.log
    # The withdrawal goes before the outcome.
    withdrawn = client.log.index(("notification", "$/cancel_request", {"requestId": 7}))
    [connected] = [
        i
        for i, e in enumerate(client.log)
        if e[0] == "update"
        and "is connected" in getattr(getattr(e[2], "content", None), "text", "")
    ]
    assert withdrawn < connected
    # A late answer from the client is harmless.
    client.elicitation_answers = [{"action": "cancel"}]
    client.elicitation_gate.set()
    await asyncio.sleep(0.05)
    assert fake_servers.cancelled == []
    assert [t for t in _texts(client, session_id) if "is connected" in t] == [
        "Signed in; MCP server 'remote' is connected (tools: echo). "
        "If the sign-in dialog is still open, you can close it."
    ]


async def test_a_composer_paste_withdraws_the_form_and_reports_once(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    client._conn = FakeRpc(client)
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    response = await adapter.prompt(session_id, [text_block(PASTED)])
    assert response.stop_reason == "end_turn"
    await client.wait_for(
        lambda: ("notification", "$/cancel_request", {"requestId": 7}) in client.log, TIMEOUT
    )
    await asyncio.sleep(0.05)
    assert [t for t in _texts(client, session_id) if "is connected" in t] == [
        "Signed in; MCP server 'remote' is connected (tools: echo)."
    ]


async def test_a_failed_form_request_shows_the_paste_instructions(
    make_adapter, workspace, client, fake_servers, monkeypatch
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)

    async def fail(message, mode, **kwargs):
        raise RuntimeError("no forms after all")

    monkeypatch.setattr(client, "create_elicitation", fail)
    fake_servers.handler("remote", URL, False)
    await client.wait_for(
        lambda: any("paste it here" in t for t in _texts(client, session_id)), TIMEOUT
    )
    assert URL in _texts(client, session_id)[-1]
    assert fake_servers.cancelled == []


async def test_withdrawing_sends_cancel_request_over_a_real_acp_connection():
    """``_withdrawable`` with the acp library: the request's own id is cancelled."""
    import json
    import socket
    from types import SimpleNamespace

    from acp.agent.connection import AgentSideConnection
    from acp.schema import ElicitationSchema
    from nooa_atom.acp.server import _withdrawable

    left, right = socket.socketpair()
    agent_reader, agent_writer = await asyncio.open_connection(sock=left)
    client_reader, client_writer = await asyncio.open_connection(sock=right)
    conn = AgentSideConnection(
        SimpleNamespace(on_connect=lambda conn: None),
        agent_writer,
        agent_reader,
        listening=False,
        use_unstable_protocol=True,
    )
    conn._conn._next_request_id = 40
    listener = asyncio.ensure_future(conn.listen())
    try:
        request = _withdrawable(
            conn,
            conn.create_elicitation(
                message="m",
                mode=ElicitationFormSessionMode(
                    session_id="s", requested_schema=ElicitationSchema()
                ),
            ),
        )
        task = asyncio.ensure_future(request)
        sent = json.loads(await asyncio.wait_for(client_reader.readline(), TIMEOUT))
        assert sent["method"] == "elicitation/create" and sent["id"] == 40
        task.cancel()
        withdrawn = json.loads(await asyncio.wait_for(client_reader.readline(), TIMEOUT))
        assert withdrawn["method"] == "$/cancel_request"
        assert withdrawn["params"] == {"requestId": 40}
        with pytest.raises(asyncio.CancelledError):
            await task
        # A late answer to the withdrawn request is dropped.
        late = {"jsonrpc": "2.0", "id": 40, "result": {"action": "accept"}}
        client_writer.write((json.dumps(late) + "\n").encode())
        await client_writer.drain()
        await asyncio.sleep(0.05)
        assert not listener.done()
    finally:
        listener.cancel()
        await asyncio.gather(listener, return_exceptions=True)
        await conn.close()
        client_writer.close()


async def test_the_open_prompt_waits_for_the_sign_in_dialog(
    make_adapter, workspace, client, fake_servers
):
    """Clients drop a dialog when its turn ends, so the prompt answers after it."""
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    waiting = asyncio.ensure_future(adapter._wait_sign_ins(session_id))
    await asyncio.sleep(0.05)
    assert not waiting.done()  # the form is still open
    client.elicitation_answers = [{"action": "cancel"}]
    client.elicitation_gate.set()
    assert await asyncio.wait_for(waiting, TIMEOUT) is True
    assert fake_servers.cancelled == ["remote"]


async def test_stop_ends_the_sign_in_dialog_the_prompt_waits_for(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    waiting = asyncio.ensure_future(adapter._wait_sign_ins(session_id))
    await asyncio.sleep(0.05)
    await adapter.cancel(session_id)
    assert await asyncio.wait_for(waiting, TIMEOUT) is False
    # Stop ends the sign-in too, not just its form.
    assert fake_servers.cancelled == ["remote"]


async def test_stop_while_waiting_for_a_url_sign_in_cancels_the_sign_in(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace)
    client.elicitation_answers = [{"action": "accept"}]
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    waiting = asyncio.ensure_future(adapter._wait_sign_ins(session_id))
    await asyncio.sleep(0.05)
    assert not waiting.done()  # accepted: waiting for the browser
    await adapter.cancel(session_id)
    assert await asyncio.wait_for(waiting, TIMEOUT) is False
    assert fake_servers.cancelled == ["remote"]


async def test_a_later_waiter_does_not_erase_stop_for_an_earlier_one(
    make_adapter, workspace, client, fake_servers, monkeypatch
):
    adapter, session_id = await _session(make_adapter, workspace)
    client.elicitation_answers = [{"action": "accept"}]
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    gate = asyncio.Event()
    cancel_sign_in = fake_servers.cancel_sign_in

    async def slow_cancel(name):
        await gate.wait()  # the stopped sign-in is still cleaning up
        return await cancel_sign_in(name)

    monkeypatch.setattr(fake_servers, "cancel_sign_in", slow_cancel)
    first = asyncio.ensure_future(adapter._wait_sign_ins(session_id))
    await asyncio.sleep(0.05)
    await adapter.cancel(session_id)
    await asyncio.sleep(0.05)
    # A prompt that ends now waits for the same cleanup; Stop came before it.
    second = asyncio.ensure_future(adapter._wait_sign_ins(session_id))
    await asyncio.sleep(0.05)
    gate.set()
    assert await asyncio.wait_for(first, TIMEOUT) is False
    assert await asyncio.wait_for(second, TIMEOUT) is True


@pytest.mark.parametrize(
    "outcome",
    [
        "Signed in; MCP server 'remote' is connected (tools: echo).",
        RuntimeError("Sign-in cancelled."),
    ],
)
async def test_a_sign_in_that_ends_first_withdraws_the_link_dialog(
    make_adapter, workspace, client, fake_servers, outcome
):
    """The browser, a paste, the timeout or a revoke ends it while the client has not answered."""
    adapter, session_id = await _session(make_adapter, workspace)
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    [(_, _message, mode)] = _elicitations(client)
    waiting = asyncio.ensure_future(adapter._wait_sign_ins(session_id))
    fake_servers.outcome = outcome
    fake_servers.finished.set()
    # The prompt does not wait for the client any more.
    assert await asyncio.wait_for(waiting, TIMEOUT) is True
    assert ("elicitation_complete", mode.elicitation_id) in client.log
    expected = "is connected" if isinstance(outcome, str) else "did not connect"
    assert expected in client.texts(AgentMessageChunk, session_id)[-1]
    # A late dismissal of the withdrawn dialog stops nothing (not a newer sign-in).
    client.elicitation_answers = [{"action": "decline"}]
    client.elicitation_gate.set()
    await asyncio.sleep(0.05)
    assert fake_servers.cancelled == []


async def test_the_form_goes_out_with_the_schema_type():
    """acp serializes with exclude_defaults (drops "type": "object"); T3 needs it."""
    from nooa_atom.acp.server import _form_elicitation, _sign_in_form

    sent = []

    class Rpc:
        async def send_request(self, method, params):
            sent.append((method, params))
            return {"action": "cancel"}

    class Conn:
        _conn = Rpc()

    message, schema = _sign_in_form("remote", URL, False)
    assert await _form_elicitation(Conn(), "sess_1", message, schema) == {"action": "cancel"}
    [(method, params)] = sent
    assert method == "elicitation/create"
    assert params["mode"] == "form" and params["sessionId"] == "sess_1"
    assert params["requestedSchema"]["type"] == "object"
    assert params["requestedSchema"]["properties"]["address"]["type"] == "string"


@pytest.mark.parametrize(
    ("client_name", "paste", "form"),
    [
        ("zed", False, False),
        # No live listener (a fixed redirect, even a loopback one, or a bind failure).
        ("zed", True, True),
        ("t3-code", False, True),
        ("t3-code-provider-auth", False, True),
    ],
)
async def test_a_client_with_both_gets_its_link_dialog_unless_t3_or_a_paste_is_needed(
    make_adapter, workspace, client, fake_servers, client_name, paste, form
):
    adapter, session_id = await _session(make_adapter, workspace, BOTH_CAPABLE)
    adapter._client_name = client_name
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, paste)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    [(_, message, mode)] = _elicitations(client)
    expected = ElicitationFormSessionMode if form else ElicitationUrlSessionMode
    assert isinstance(mode, expected)
    if form:
        assert ("the page won't load: that's expected" in message) == paste
    client.elicitation_gate.set()


async def test_stop_while_the_form_link_is_sent_cancels_the_sign_in(
    make_adapter, workspace, client, fake_servers, monkeypatch
):
    adapter, session_id = await _session(make_adapter, workspace, FORM_CAPABLE)
    gate, sending = asyncio.Event(), asyncio.Event()

    async def slow_publish(session, text):
        sending.set()
        await gate.wait()  # the link is still flushing to the client

    monkeypatch.setattr(adapter, "_publish_text", slow_publish)
    fake_servers.handler("remote", URL, False)
    await asyncio.wait_for(sending.wait(), TIMEOUT)
    waiting = asyncio.ensure_future(adapter._wait_sign_ins(session_id))
    await asyncio.sleep(0.05)
    await adapter.cancel(session_id)
    assert await asyncio.wait_for(waiting, TIMEOUT) is False
    assert fake_servers.cancelled == ["remote"]


async def test_without_a_listener_the_link_dialog_says_the_paste_is_needed(
    make_adapter, workspace, client, fake_servers
):
    adapter, session_id = await _session(make_adapter, workspace)
    client.elicitation_gate = asyncio.Event()
    fake_servers.handler("remote", URL, True)
    await asyncio.wait_for(client.elicitation_started.wait(), TIMEOUT)
    [(_, message, mode)] = _elicitations(client)
    assert isinstance(mode, ElicitationUrlSessionMode)
    assert message == (
        "Sign in to MCP server 'remote'. "
        "After you sign in, copy the address the browser ended on and paste it here."
    )
    client.elicitation_answers = [{"action": "cancel"}]
    client.elicitation_gate.set()
    await client.wait_for(lambda: fake_servers.cancelled == ["remote"], TIMEOUT)
