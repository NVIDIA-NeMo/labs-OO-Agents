# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""MCP sign-in through the host's client: the loopback callback and URL mode."""

import asyncio
import json

import httpx
import pytest
import test_mcp_servers as fixtures
from nooa_atom.skills import mcp_servers
from nooa_atom.skills.mcp_auth import (
    DEFAULT_REDIRECT_URI,
    FileTokenStorage,
    LoopbackCallback,
    PastedSignIn,
)
from nooa_atom.skills.mcp_servers import MCPSignInRequired
from test_mcp_servers import approve

servers = fixtures.servers
oauth_server = fixtures.oauth_server


async def _get(url: str) -> httpx.Response:
    async with httpx.AsyncClient(trust_env=False) as client:
        return await client.get(url)


# ---- the loopback callback ---------------------------------------------


async def test_the_callback_completes_the_sign_in_and_closes():
    signin = PastedSignIn()
    listener = LoopbackCallback(signin, "remote")
    redirect = await listener.start()
    assert redirect.startswith("http://127.0.0.1:") and redirect.endswith("/callback")
    assert signin.listener is listener
    await signin.redirect("https://auth.example/authorize")
    waiting = asyncio.create_task(signin.callback())
    response = await _get(f"{redirect}?code=the-code&state=the-state")
    assert response.status_code == 200
    assert "Signed in to remote. You can close this tab." in response.text
    assert "the-code" not in response.text
    assert await waiting == ("the-code", "the-state")
    assert listener.closed
    with pytest.raises(httpx.ConnectError):
        await _get(f"{redirect}?code=again")


@pytest.mark.parametrize(
    ("query", "reason"),
    [("state=s", "no authorisation code"), ("error=access_denied", "refused: access_denied")],
)
async def test_a_callback_without_a_code_fails_the_sign_in_with_an_error_page(query, reason):
    signin = PastedSignIn()
    listener = LoopbackCallback(signin, "<remote>")
    redirect = await listener.start()
    await signin.redirect("https://auth.example/authorize")
    waiting = asyncio.create_task(signin.callback())
    response = await _get(f"{redirect}?{query}")
    assert response.status_code == 400
    assert "Signing in to &lt;remote&gt; did not work" in response.text
    with pytest.raises(ValueError, match=reason):
        await waiting
    assert listener.closed


async def test_other_paths_are_not_found_and_the_listener_keeps_waiting():
    signin = PastedSignIn()
    listener = LoopbackCallback(signin, "remote")
    redirect = await listener.start()
    await signin.redirect("https://auth.example/authorize")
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
    shown: list[tuple[str, str]] = []
    servers.set_url_sign_in(lambda name, url: shown.append((name, url)))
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
        assert str(needed.value) == (
            "MCP server 'remote' needs a sign-in; your client opened a sign-in prompt for it."
        )
        [(name, url)] = shown
        assert name == "remote" and url == servers.sign_in_url("remote")
        redirect = _redirect_of(url)
        assert redirect.startswith("http://127.0.0.1:") and redirect.endswith("/callback")
        # The browser follows the authorisation server's redirect to the listener.
        location = await asyncio.to_thread(oauth_server.consent, url)
        assert location.startswith(redirect + "?")
        page = await _get(location)
        assert "Signed in to remote" in page.text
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
    [{"oauth_redirect_uri": "http://localhost:9/cb"}, {"oauth_client_id": "fixed"}],
)
async def test_a_configured_redirect_or_client_id_keeps_the_pasted_sign_in(
    servers, oauth_server, settings
):
    shown = _url_mode(servers)
    servers.register("remote", url=oauth_server.url, **settings)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        assert not needed.value.via_url and shown == []
        assert "/mcp auth remote <address>" in str(needed.value)
        assert not _redirect_of(servers.sign_in_url("remote")).startswith("http://127.0.0.1:")
    finally:
        await servers.aclose()


async def test_without_a_url_handler_the_text_is_as_before(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired) as needed:
        await servers.connect(["remote"])
    try:
        url = servers.sign_in_url("remote")
        assert str(needed.value) == (
            "MCP server 'remote' needs a sign-in. Open this link, sign in, then copy the "
            "address the browser ends on (the page may fail to load) and run:\n"
            f"  /mcp auth remote <address>\n\nSign-in link:\n{url}"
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
        assert not needed.value.via_url and shown == []
        assert _redirect_of(servers.sign_in_url("remote")) == DEFAULT_REDIRECT_URI
    finally:
        await servers.aclose()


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
    assert sent == [
        "MCP server 'remote' needs a sign-in; your client opened a sign-in prompt for it."
    ]
    assert "client opened a sign-in prompt" in text and "/mcp auth" not in text
    assert "you get a notice when it connects" in text
