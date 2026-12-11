# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP sign-in through the host's client: the loopback callback and URL mode."""

import asyncio
import json

import httpx
import pytest
import test_mcp_servers as fixtures
from mcp.shared.auth import AuthorizationCodeResult
from nooa_atom.skills import mcp_servers
from nooa_atom.skills.mcp_auth import (
    DEFAULT_REDIRECT_URI,
    FileTokenStorage,
    LoopbackCallback,
    PastedSignIn,
    same_state,
)
from nooa_atom.skills.mcp_servers import MCPSignInRequired
from test_mcp_servers import approve

servers = fixtures.servers
oauth_server = fixtures.oauth_server


@pytest.fixture(autouse=True)
def _local_session(monkeypatch):
    """Not over SSH or in a sandbox, whatever shell runs the tests; a test may set them."""
    for variable in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "SANDBOX_VM_ID", "SBX_NO_DISPLAY"):
        monkeypatch.delenv(variable, raising=False)


async def _get(url: str) -> httpx.Response:
    async with httpx.AsyncClient(trust_env=False) as client:
        return await client.get(url)


# ---- the loopback callback ---------------------------------------------

AUTHORIZE = "https://auth.example/authorize?state=the-state"


async def test_the_callback_completes_the_sign_in_and_closes():
    signin = PastedSignIn()
    listener = LoopbackCallback(signin, "remote")
    redirect = await listener.start()
    assert redirect.startswith("http://127.0.0.1:") and redirect.endswith("/callback")
    assert signin.listener is listener
    await signin.redirect(AUTHORIZE)
    waiting = asyncio.create_task(signin.callback())
    response = await _get(f"{redirect}?code=the-code&state=the-state")
    assert response.status_code == 200
    # The SDK still exchanges the code: the page does not claim success.
    assert "Sign-in response for remote received. Return to the client for the result." in (
        response.text
    )
    assert "Signed in" not in response.text
    assert "the-code" not in response.text
    assert await waiting == AuthorizationCodeResult(code="the-code", state="the-state")
    assert listener.closed
    with pytest.raises(httpx.ConnectError):
        await _get(f"{redirect}?code=again")


@pytest.mark.parametrize(
    ("query", "reason"),
    [
        ("state=the-state", "no authorisation code"),
        ("error=access_denied&state=the-state", "refused: access_denied"),
    ],
)
async def test_a_callback_without_a_code_fails_the_sign_in_with_an_error_page(query, reason):
    signin = PastedSignIn()
    listener = LoopbackCallback(signin, "<remote>")
    redirect = await listener.start()
    await signin.redirect(AUTHORIZE)
    waiting = asyncio.create_task(signin.callback())
    response = await _get(f"{redirect}?{query}")
    assert response.status_code == 400
    assert "Signing in to &lt;remote&gt; did not work" in response.text
    with pytest.raises(ValueError, match=reason):
        await waiting
    assert listener.closed


@pytest.mark.parametrize(
    "query",
    ["", "code=c", "error=access_denied", "code=c&state=other", "code=c&state=%C3%A9"],
)
async def test_a_callback_without_the_sign_in_state_is_not_found_and_changes_nothing(query):
    """Another local process reaching the port cannot end the sign-in."""
    signin = PastedSignIn()
    listener = LoopbackCallback(signin, "remote")
    redirect = await listener.start()
    await signin.redirect(AUTHORIZE)
    waiting = asyncio.create_task(signin.callback())
    response = await _get(f"{redirect}?{query}")
    assert response.status_code == 404
    assert not listener.closed and not waiting.done()
    # The real redirect still finishes it.
    response = await _get(f"{redirect}?code=the-code&state=the-state")
    assert response.status_code == 200
    assert await waiting == AuthorizationCodeResult(code="the-code", state="the-state")


async def test_other_paths_are_not_found_and_the_listener_keeps_waiting():
    signin = PastedSignIn()
    listener = LoopbackCallback(signin, "remote")
    redirect = await listener.start()
    await signin.redirect(AUTHORIZE)
    waiting = asyncio.create_task(signin.callback())
    response = await _get(redirect.replace("/callback", "/favicon.ico"))
    assert response.status_code == 404
    assert not listener.closed and not waiting.done()
    signin.cancel()
    assert listener.closed
    with pytest.raises(asyncio.CancelledError):
        await waiting


async def test_the_listener_closes_when_the_sign_in_times_out():
    signin = PastedSignIn(timeout=0.05)
    listener = LoopbackCallback(signin, "remote")
    await listener.start()
    await signin.redirect("https://auth.example/authorize")
    with pytest.raises(TimeoutError):
        await signin.callback()
    assert listener.closed


# ---- MCPServers in URL mode ------------------------------------------------


def _url_mode(servers):
    shown: list[tuple[str, str, bool]] = []
    servers.set_url_sign_in(lambda name, url, paste: shown.append((name, url, paste)))
    return shown


def _redirect_of(url: str) -> str:
    from urllib.parse import parse_qs, urlsplit

    return parse_qs(urlsplit(url).query)["redirect_uri"][0]


async def test_url_mode_signs_in_through_the_loopback_listener(servers, oauth_server):
    shown = _url_mode(servers)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        assert needed.value.via_url
        assert str(needed.value) == ("MCP server 'remote' needs a sign-in.")
        [(name, url, paste)] = shown
        assert name == "remote" and url == servers.sign_in_url("remote") and not paste
        redirect = _redirect_of(url)
        assert redirect.startswith("http://127.0.0.1:") and redirect.endswith("/callback")
        # The browser follows the authorisation server's redirect to the listener.
        location = await asyncio.to_thread(oauth_server.consent, url)
        assert location.startswith(redirect + "?")
        page = await _get(location)
        assert "Sign-in response for remote received" in page.text
        message = await servers.wait_sign_in("remote")
        assert message.startswith("Signed in; MCP server 'remote' is connected (tools: echo")
        assert await servers.agent.remote.echo(text="hi") == "hi"
        # The token exchange used the link's redirect address.
        stored = json.loads(servers._token_path.read_text())[oauth_server.url]
        assert stored["client_info"]["redirect_uris"] == [redirect]
    finally:
        await servers.aclose()


async def test_url_mode_registers_again_when_the_stored_registration_differs(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    # A first, pasted sign-in stores a registration for the default address.
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    assert not needed.value.via_url
    assert _redirect_of(servers.sign_in_url("remote")) == DEFAULT_REDIRECT_URI
    pasted = await asyncio.to_thread(oauth_server.consent, servers.sign_in_url("remote"))
    await servers.complete_sign_in("remote", pasted)
    assert oauth_server.registrations == 1
    await servers.disconnect(["remote"])
    FileTokenStorage(oauth_server.url, servers._token_path).clear_tokens()

    _url_mode(servers)
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        assert needed.value.via_url
        assert oauth_server.registrations == 2
        redirect = _redirect_of(servers.sign_in_url("remote"))
        assert redirect.startswith("http://127.0.0.1:")
        location = await asyncio.to_thread(oauth_server.consent, servers.sign_in_url("remote"))
        await _get(location)
        assert "connected" in await servers.wait_sign_in("remote")
    finally:
        await servers.aclose()


@pytest.mark.parametrize(
    "settings",
    [
        {"oauth_redirect_uri": "http://localhost:9/cb"},
        {"oauth_client_id": "fixed"},
    ],
)
async def test_a_configured_redirect_or_client_id_shows_the_prompt_and_is_pasted(
    servers, oauth_server, settings
):
    """The client still shows the link; no listener, so the pasted address finishes it."""
    shown = _url_mode(servers)
    servers.register("remote", url=oauth_server.url, **settings)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        assert needed.value.via_url and needed.value.paste
        # The handler is told: no listener catches the return, even a loopback one.
        assert [(name, paste) for name, _, paste in shown] == [("remote", True)]
        assert str(needed.value) == "MCP server 'remote' needs a sign-in."
        redirect = settings.get("oauth_redirect_uri", DEFAULT_REDIRECT_URI)
        assert _redirect_of(servers.sign_in_url("remote")) == redirect
    finally:
        await servers.aclose()


async def test_without_a_url_handler_the_text_asks_to_paste_the_address(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        url = servers.sign_in_url("remote")
        assert str(needed.value) == (
            "MCP server 'remote' needs a sign-in. Open this link and sign in. "
            # No listener: only the pasted address finishes it.
            "After you sign in, copy the address the browser ended on and paste it here."
            f"\n\nSign-in link:\n{url}"
        )
        assert _redirect_of(url) == DEFAULT_REDIRECT_URI
    finally:
        await servers.aclose()


async def test_a_listener_that_cannot_bind_falls_back_to_pasting(
    servers, oauth_server, monkeypatch
):
    async def refuse(self):
        raise OSError("no loopback")

    monkeypatch.setattr(mcp_servers.LoopbackCallback, "start", refuse)
    shown = _url_mode(servers)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        assert needed.value.via_url and needed.value.paste
        # The handler is told: no listener catches the return, even a loopback one.
        assert [(name, paste) for name, _, paste in shown] == [("remote", True)]
        assert _redirect_of(servers.sign_in_url("remote")) == DEFAULT_REDIRECT_URI
    finally:
        await servers.aclose()


@pytest.mark.parametrize(
    "environment",
    [{"SSH_CONNECTION": "10.0.0.1 22 10.0.0.2 22"}, {"SANDBOX_VM_ID": "vm", "SBX_NO_DISPLAY": "1"}],
    ids=["ssh", "sandbox"],
)
async def test_a_remote_session_skips_the_listener_and_is_pasted(
    servers, oauth_server, monkeypatch, environment
):
    """Over SSH or in a sandbox the browser cannot reach a loopback listener: paste."""
    for variable, value in environment.items():
        monkeypatch.setenv(variable, value)
    shown = _url_mode(servers)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        assert needed.value.via_url and needed.value.paste
        assert [(name, paste) for name, _, paste in shown] == [("remote", True)]
        assert _redirect_of(servers.sign_in_url("remote")) == DEFAULT_REDIRECT_URI
    finally:
        await servers.aclose()


def test_without_a_listener_the_text_says_the_paste_is_needed():
    """No listener (``paste``): pasting is not just for a page that doesn't load."""
    text = str(MCPSignInRequired("remote", "https://auth.example/a", paste=True))
    assert "After you sign in, copy the address the browser ended on and paste it here." in text
    assert "doesn't load" not in text


async def test_cancel_sign_in_stops_the_sign_in_and_closes_the_listener(servers, oauth_server):
    _url_mode(servers)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    pending = servers._signins["remote"]
    waiter = asyncio.create_task(servers.wait_sign_in("remote"))
    assert await servers.cancel_sign_in("remote")
    try:
        assert pending.task.done() and pending.signin.listener.closed
        assert servers.state("remote") == "failed"
        assert servers.error("remote") == "Sign-in cancelled."
        with pytest.raises(RuntimeError, match="Sign-in cancelled."):
            await waiter
        assert not await servers.cancel_sign_in("remote")
    finally:
        await servers.aclose()


async def test_the_agent_facing_line_says_the_client_opened_a_prompt():
    from types import SimpleNamespace

    from nooa_atom.skills.manager import SkillManager

    sent: list[str] = []

    class Servers:
        def connected(self):
            return []

        async def connect(self, patterns):
            raise MCPSignInRequired("remote", "https://auth.example/a", via_url=True)

    manager = SkillManager.__new__(SkillManager)
    manager._owner = SimpleNamespace(message=sent.append)
    manager.mcp = Servers()
    text = await manager._connect(SimpleNamespace(key="remote"))
    assert sent == ["MCP server 'remote' needs a sign-in."]
    assert "client opened a sign-in prompt" in text and "/mcp auth" not in text
    assert "you get a notice when it connects" in text


# ---- a pasted redirect address -------------------------------------------


def _state_of(url: str) -> str:
    from urllib.parse import parse_qs, urlsplit

    return parse_qs(urlsplit(url).query)["state"][0]


async def test_the_signin_exposes_its_link_state_until_it_is_stopped():
    signin = PastedSignIn()
    assert signin.state is None
    await signin.redirect("https://auth.example/authorize?state=abc&client_id=x")
    assert signin.state == "abc"
    assert not signin.answered
    signin.complete("http://localhost/callback?code=c&state=abc")
    # Still recognised once taken (a paste of it must not reach the model) ...
    assert signin.answered and signin.state == "abc"
    # ... but not once the sign-in was stopped.
    signin.cancel()
    assert signin.state is None


@pytest.mark.parametrize(
    "text",
    [
        "",
        "hello",
        "http://localhost/callback?code=c",
        "http://localhost/callback?state=s",
        "see http://localhost/callback?code=c&state=s",
        "/mcp auth remote http://localhost/callback?code=c&state=s",
        "ftp://localhost/callback?code=c&state=s",
    ],
)
def test_only_a_bare_address_with_code_and_state_is_a_pasted_callback(text):
    assert mcp_servers.pasted_callback(text) is None


async def test_a_pasted_address_finishes_the_matching_sign_in(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    try:
        url = servers.sign_in_url("remote")
        address = await asyncio.to_thread(oauth_server.consent, url)
        assert _state_of(address) == _state_of(url)
        other = address.replace(_state_of(address), "not-the-state")
        assert servers.pasted_sign_in_name(other) is None
        assert await servers.pasted_sign_in(other) is None
        # A non-ASCII state is no match, not an error.
        non_ascii = address.replace(_state_of(address), "%C3%A9")
        assert servers.pasted_sign_in_name(non_ascii) is None
        assert await servers.pasted_sign_in(non_ascii) is None
        assert servers.pasted_sign_in_name(f"  {address}\n") == "remote"
        message = await servers.pasted_sign_in(f"  {address}\n")
        assert message.startswith("Signed in; MCP server 'remote' is connected (tools: echo")
        assert servers.finished_by_paste("remote") and not servers.finished_by_paste("remote")
        # Finished: the same address is still taken, never an ordinary message.
        again = await servers.pasted_sign_in(address)
        assert again.startswith("Signed in; MCP server 'remote' is connected")
        assert not servers.finished_by_paste("remote")
    finally:
        await servers.aclose()


def test_same_state_compares_any_text_exactly():
    assert same_state("the-state", "the-state")
    assert not same_state("the-state", "é")
    assert not same_state("é", "e")
    assert same_state("é", "é")
    assert not same_state(None, "s") and not same_state("s", None) and not same_state("", "")


async def test_a_new_sign_in_clears_a_stale_paste_marker(servers, oauth_server):
    """A paste marker the host never read must not hide the next sign-in's outcome."""
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    servers._pasted_names.add("remote")  # left by an earlier sign-in nobody reported
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    try:
        assert not servers.finished_by_paste("remote")
    finally:
        await servers.aclose()


async def test_a_pasted_address_finishes_a_url_mode_sign_in_and_closes_the_listener(
    servers, oauth_server
):
    _url_mode(servers)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    try:
        pending = servers._signins["remote"]
        waiter = asyncio.create_task(servers.wait_sign_in("remote"))
        # The browser could not reach the listener; the person pastes the address.
        address = await asyncio.to_thread(oauth_server.consent, servers.sign_in_url("remote"))
        message = await servers.pasted_sign_in(address)
        assert "is connected" in message
        assert pending.signin.listener.closed
        assert "is connected" in await waiter
    finally:
        await servers.aclose()


async def test_session_prompt_takes_a_pasted_address_without_admitting_it(monkeypatch):
    from nooa_atom.session.session import Session

    from nooa.interactive import Done

    class Servers:
        async def pasted_sign_in(self, text):
            if "state=good" in text:
                return "Signed in; MCP server 'remote' is connected (tools: echo)."
            return None

    submitted = []

    def send_message(self, text, **kwargs):
        submitted.append(text)
        raise RuntimeError("admitted")

    monkeypatch.setattr(Session, "mcp_servers", lambda self: Servers())
    monkeypatch.setattr(Session, "send_message", send_message)
    session = Session.__new__(Session)
    session._closed = session._closing = False
    outcome = await session.prompt("http://localhost/callback?code=SECRET&state=good")
    assert isinstance(outcome, Done)
    assert outcome.message == "Signed in; MCP server 'remote' is connected (tools: echo)."
    assert "SECRET" not in outcome.model_dump_json()
    assert submitted == []
    with pytest.raises(RuntimeError, match="admitted"):
        await session.prompt("http://localhost/callback?code=SECRET&state=other")
    assert submitted == ["http://localhost/callback?code=SECRET&state=other"]


async def test_session_prompt_with_attachments_says_they_were_not_sent(monkeypatch):
    from nooa_atom.session.session import PASTED_SIGN_IN_MEDIA_NOTE, Session

    class Servers:
        async def pasted_sign_in(self, text):
            return "Signed in; MCP server 'remote' is connected (tools: echo)."

    monkeypatch.setattr(Session, "mcp_servers", lambda self: Servers())
    session = Session.__new__(Session)
    session._closed = session._closing = False
    picture = object()  # never looked at: the sign-in takes the prompt first
    outcome = await session.prompt(
        "http://localhost/callback?code=SECRET&state=good", media=[picture]
    )
    assert outcome.message.endswith(PASTED_SIGN_IN_MEDIA_NOTE)
    assert "SECRET" not in outcome.model_dump_json()


async def test_a_closing_session_does_not_take_a_pasted_address(monkeypatch):
    from nooa_atom.session.session import Session, SessionClosedError

    taken = []

    class Servers:
        async def pasted_sign_in(self, text):
            taken.append(text)
            return "Signed in."

    monkeypatch.setattr(Session, "mcp_servers", lambda self: Servers())
    session = Session.__new__(Session)
    session.id = "s1"
    session._closed, session._closing = False, True
    with pytest.raises(SessionClosedError):
        await session.take_pasted_sign_in("http://localhost/callback?code=c&state=s")
    assert taken == []


def _confirming_session(on_yes):
    from nooa_atom.session.session import Session
    from nooa_atom.workspace.controls import ControlConfirm

    session = Session.__new__(Session)
    session.id = "s1"
    session._closed = session._closing = False
    session._command_confirms = {
        "q1": ControlConfirm(review="r", question="q", title="t", fallback="f", on_yes=on_yes)
    }
    return session


async def test_answer_command_says_when_the_confirmed_action_failed():
    from nooa_atom.workspace.controls import ControlResult

    async def fails():
        return ControlResult.err("The definition changed while you reviewed it.")

    answered = await _confirming_session(fails).answer_command("q1", True)
    assert answered.failed and "changed" in answered.text
    assert not (await _confirming_session(fails).answer_command("q1", False)).failed


async def test_a_closing_session_drops_and_refuses_its_questions():
    from nooa_atom.session.session import SessionClosedError

    ran = []

    async def on_yes():
        ran.append(True)

    session = _confirming_session(on_yes)
    session._closing = True
    with pytest.raises(SessionClosedError):
        await session.answer_command("q1", True)
    assert ran == []


async def test_a_session_that_closes_while_answering_keeps_no_new_question():
    """close() dropped the questions: a follow-up asked meanwhile is not kept."""
    from nooa_atom.workspace.controls import ControlConfirm, ControlResult

    async def never():
        raise AssertionError("not asked")

    session = None

    async def on_yes():
        session._closing = True  # close() began while the action ran
        session._command_confirms.clear()
        follow_up = ControlConfirm(review="r", question="q", title="t", fallback="f", on_yes=never)
        return ControlResult.ok(follow_up)

    session = _confirming_session(on_yes)
    answered = await session.answer_command("q1", True)
    assert answered.confirm is None
    assert session._command_confirms == {}


async def test_an_address_the_listener_took_is_still_taken_when_pasted(
    servers, oauth_server, monkeypatch
):
    """While its code is exchanged, and after, the address never reaches the model."""
    from nooa.mcp import MCPManager

    # The connection cannot finish before the paste reaches complete_sign_in: the
    # paste then finds the sign-in still waiting, so it is the paste that reports it.
    pasted = asyncio.Event()
    original_connect = MCPManager.create_url_server
    original_complete = servers.complete_sign_in

    async def held(*args, **kwargs):
        await pasted.wait()
        return await original_connect(*args, **kwargs)

    async def complete(name, address):
        pasted.set()
        return await original_complete(name, address)

    monkeypatch.setattr(MCPManager, "create_url_server", held)
    monkeypatch.setattr(servers, "complete_sign_in", complete)
    _url_mode(servers)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    try:
        location = await asyncio.to_thread(oauth_server.consent, servers.sign_in_url("remote"))
        await _get(location)  # the listener takes it; the exchange may still run
        assert servers.pasted_sign_in_name(location) == "remote"
        assert "is connected" in await servers.pasted_sign_in(location)
        # The pasted prompt showed the outcome: the URL handler does not show it again.
        assert servers.finished_by_paste("remote")
        assert "is connected" in await servers.wait_sign_in("remote")
        # Pasted again after the connection finished: taken, not marked as finished by it.
        assert servers.pasted_sign_in_name(location) == "remote"
        assert "is connected" in await servers.pasted_sign_in(location)
    finally:
        await servers.aclose()


async def test_a_refused_paste_does_not_hide_the_later_outcome(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    try:
        address = await asyncio.to_thread(oauth_server.consent, servers.sign_in_url("remote"))
        refused = f"{address}&error=access_denied"
        assert "did not connect" in await servers.pasted_sign_in(refused)
        assert not servers.finished_by_paste("remote")
        assert "is connected" in await servers.pasted_sign_in(address)
    finally:
        await servers.aclose()


async def test_a_pasted_sign_in_waits_for_a_slow_connection(servers, oauth_server, monkeypatch):
    """A connection still listing its tools is not reported as failed: the paste waits."""
    from nooa.mcp import MCPManager

    original = MCPManager.create_url_server

    async def slow(*args, **kwargs):
        await asyncio.sleep(0.3)
        return await original(*args, **kwargs)

    monkeypatch.setattr(MCPManager, "create_url_server", slow)
    # Any caller-side wait shorter than the connection (there was one of 60 s).
    monkeypatch.setattr(mcp_servers, "_FINISH_SIGN_IN_SECONDS", 0.05, raising=False)
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    try:
        address = await asyncio.to_thread(oauth_server.consent, servers.sign_in_url("remote"))
        assert "is connected" in await servers.pasted_sign_in(address)
    finally:
        await servers.aclose()


async def test_a_new_registration_drops_the_old_clients_tokens(tmp_path):
    from mcp.shared.auth import OAuthClientInformationFull, OAuthToken

    storage = FileTokenStorage("https://mcp.example/mcp", tmp_path / "tokens.json")

    def client(client_id):
        return OAuthClientInformationFull(
            client_id=client_id, redirect_uris=["http://localhost/callback"]
        )

    await storage.set_client_info(client("a"))
    await storage.set_tokens(OAuthToken(access_token="t", refresh_token="r"))
    await storage.set_client_info(client("a"))  # the same registration keeps them
    assert (await storage.get_tokens()).refresh_token == "r"
    await storage.set_client_info(client("b"))
    assert await storage.get_tokens() is None
    assert (await storage.get_client_info()).client_id == "b"
