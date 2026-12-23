# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Offline OAuth lifetime regressions: human wait is not an MCP response timeout."""

import asyncio
import json
from datetime import timedelta

import httpx2
import pytest
import test_mcp_servers as fixtures
from mcp.client.auth.exceptions import OAuthFlowError, OAuthRegistrationError, OAuthTokenError
from mcp.shared.exceptions import MCPError
from mcp.types import ErrorData
from nooa_atom.skills import mcp_servers
from nooa_atom.skills.mcp_auth import PastedSignIn, SignInTimeoutError, _AuthorizedSession
from nooa_atom.skills.mcp_servers import MCPSignInRequired, _PendingSignIn
from test_mcp_servers import approve

servers = fixtures.servers
oauth_server = fixtures.oauth_server


async def test_sign_in_survives_the_tool_response_budget(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"], tool_call_timeout=timedelta(seconds=0.5))
    try:
        # connect returned; other host turns can run while the human signs in.
        # This also exceeds the HTTPX read timeout: OAuth callback wait is not I/O.
        await asyncio.sleep(1)
        assert servers.state("remote") == "needs-auth", servers.error("remote")
        pasted = await asyncio.to_thread(oauth_server.consent, servers.sign_in_url("remote"))
        assert "connected" in await servers.complete_sign_in("remote", pasted)
        assert await servers.agent.remote.echo(text="after waiting") == "after waiting"
    finally:
        await servers.aclose()


async def test_human_expiry_with_a_longer_call_budget_is_distinct(
    servers, oauth_server, monkeypatch
):
    # Model 600s human / 1200s call budgets without waiting ten minutes.
    monkeypatch.setattr(mcp_servers, "PastedSignIn", lambda: PastedSignIn(timeout=0.1))
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"], tool_call_timeout=timedelta(seconds=2))
    pending = servers._signins["remote"]
    try:
        with pytest.raises(BaseExceptionGroup):
            await pending.task
        await asyncio.sleep(0)  # run the completion callback
        assert servers.state("remote") == "failed"
        assert "SignInTimeoutError" in servers.error("remote")
        assert servers.sign_in_url("remote") is None
        with pytest.raises(ValueError, match="no longer waiting"):
            pending.signin.complete("http://localhost/callback?code=late&state=late")
        with pytest.raises(ValueError, match="No sign-in"):
            await servers.complete_sign_in("remote", "http://localhost/callback?code=late")
        assert oauth_server.grants == []
    finally:
        await servers.aclose()


@pytest.mark.parametrize("operation", ["disconnect", "aclose"])
async def test_stopping_the_host_cancels_and_drains_sign_in(servers, oauth_server, operation):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    pending = servers._signins["remote"]
    if operation == "aclose":
        await servers.aclose()
    else:
        assert await servers.disconnect(["remote"]) == ["remote"]
    assert pending.task.done()
    assert pending.signin._pasted.cancelled()
    assert servers.state("remote") == "available"
    assert not hasattr(servers.agent, "remote")
    with pytest.raises(ValueError, match="no longer waiting"):
        pending.signin.complete("http://localhost/callback?code=late&state=late")
    assert oauth_server.grants == []


async def test_a_stale_done_callback_cannot_attach_or_remove_a_new_sign_in(servers):
    servers.register("remote", url="http://localhost/mcp")
    approve(servers, "remote")
    request = servers.approval_request("remote")
    old = asyncio.create_task(asyncio.sleep(0, result=object()))
    await old
    fresh = asyncio.create_task(asyncio.sleep(10))
    pending = _PendingSignIn(PastedSignIn(), fresh, False)
    servers._signins["remote"] = pending
    try:
        servers._signed_in("remote", request, {}, old)
        assert servers._signins["remote"] is pending
        assert servers.connected() == []
    finally:
        await servers.aclose()


async def test_a_response_without_human_input_still_times_out():
    signin = PastedSignIn()
    with pytest.raises(TimeoutError):
        async with signin.response_budget(0.05):
            await asyncio.sleep(1)
    assert signin._budgets == {}


async def test_the_response_budget_resumes_after_the_pasted_callback():
    signin = PastedSignIn(timeout=1)
    with pytest.raises(TimeoutError):
        async with signin.response_budget(0.1) as budget:
            await asyncio.sleep(0.03)  # pre-sign-in work consumes response allowance
            callback = asyncio.create_task(signin.callback())
            await asyncio.sleep(0.2)  # does not consume the response budget
            assert budget.when() is None
            signin.complete("http://localhost/callback?code=fake&state=fake")
            result = await callback
            assert (result.code, result.state) == ("fake", "fake")
            remaining = budget.when() - asyncio.get_running_loop().time()
            assert 0 < remaining < 0.09  # retains the remainder, not a fresh budget
            await asyncio.sleep(1)


async def test_each_sign_in_flow_waits_for_its_own_pasted_address():
    # One PastedSignIn lives as long as its MCP client; a later 401 starts a
    # second flow, which must not reuse the first flow's code and state.
    signin = PastedSignIn(timeout=1)
    await signin.redirect("https://auth.example/authorize?state=one")
    assert signin.url_ready.is_set()
    first = asyncio.create_task(signin.callback())
    await asyncio.sleep(0)
    signin.complete("http://localhost/callback?code=c1&state=one")
    result = await first
    assert (result.code, result.state) == ("c1", "one")
    assert not signin.url_ready.is_set()
    with pytest.raises(ValueError, match="no longer waiting"):
        signin.complete("http://localhost/callback?code=between&state=x")

    await signin.redirect("https://auth.example/authorize?state=two")
    assert signin.url_ready.is_set()
    assert signin.url == "https://auth.example/authorize?state=two"
    second = asyncio.create_task(signin.callback())
    await asyncio.sleep(0.02)
    assert not second.done()  # waits for the new paste, not the old result
    signin.complete("http://localhost/callback?code=c2&state=two")
    result = await second
    assert (result.code, result.state) == ("c2", "two")


async def test_an_expired_callback_is_invalidated():
    signin = PastedSignIn(timeout=0.01)
    with pytest.raises(SignInTimeoutError):
        await signin.callback()
    with pytest.raises(ValueError, match="no longer waiting"):
        signin.complete("http://localhost/callback?code=late")


def test_grouped_diagnostics_show_only_safe_leaf_metadata(servers):
    servers.register("remote", url="http://localhost/mcp")
    secret = "https://auth.example/authorize?code=secret&state=secret"
    request = httpx2.Request("GET", secret)
    error = ExceptionGroup(
        secret,
        [
            ExceptionGroup(secret, [MCPError.from_error_data(ErrorData(code=408, message=secret))]),
            httpx2.HTTPStatusError(
                secret, request=request, response=httpx2.Response(401, request=request)
            ),
            httpx2.ReadTimeout(secret, request=request),
            SignInTimeoutError(secret),
        ],
    )
    message = mcp_servers._connection_error(servers.approval_request("remote"), error, {})
    assert "MCPError (MCP code 408)" in message
    assert "HTTPStatusError (HTTP status 401)" in message
    assert "ReadTimeout" in message
    assert "SignInTimeoutError" in message
    assert "secret" not in message
    assert "https://" not in message


@pytest.mark.parametrize("override", [None, 0.02])
async def test_sdk_session_response_timeout_and_explicit_override(override):
    import anyio
    from mcp import types

    # Room for the request and the SDK's courtesy cancel after the timeout; nothing reads them.
    outgoing, reader = anyio.create_memory_object_stream(10)
    incoming, writer = anyio.create_memory_object_stream(10)
    signin = PastedSignIn()
    session = _AuthorizedSession(reader, incoming, signin, 0.05)
    async with outgoing, reader, incoming, writer, session:
        with pytest.raises(MCPError) as raised:
            await asyncio.wait_for(
                session.send_request(
                    types.PingRequest(method="ping"),
                    types.EmptyResult,
                    override,
                    None,  # preserve positional SDK metadata/progress API
                    None,
                ),
                1,
            )
        assert raised.value.error.code == types.REQUEST_TIMEOUT
        assert signin._budgets == {}


async def test_cancelling_connect_before_url_registration_drains_discovery(servers, monkeypatch):
    signin = PastedSignIn()
    monkeypatch.setattr(mcp_servers, "PastedSignIn", lambda: signin)
    entered = asyncio.Event()
    stopped = asyncio.Event()

    async def discover(*args):
        entered.set()
        try:
            await asyncio.sleep(10)
        finally:
            stopped.set()

    monkeypatch.setattr(servers, "_discover", discover)
    servers.register("remote", url="http://localhost/mcp")
    approve(servers, "remote")
    connecting = asyncio.create_task(servers.connect(["remote"]))
    await entered.wait()
    connecting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await connecting
    assert stopped.is_set()
    assert signin._pasted.cancelled()
    assert servers._connecting == set()
    assert servers._signins == {}


async def test_external_pending_task_cancellation_is_reported(servers, oauth_server):
    servers.register("remote", url=oauth_server.url)
    approve(servers, "remote")
    with pytest.raises(MCPSignInRequired):
        await servers.connect(["remote"])
    pending = servers._signins["remote"]
    pending.task.cancel()
    await asyncio.gather(pending.task, return_exceptions=True)
    assert servers.state("remote") == "failed"
    assert "cancelled" in servers.error("remote")
    assert servers.sign_in_url("remote") is None
    assert pending.signin._pasted.cancelled()
    await servers.aclose()


@pytest.mark.parametrize(
    "error",
    [
        httpx2.ReadTimeout("https://auth.example/authorize?state=secret"),
        MCPError.from_error_data(
            ErrorData(code=408, message="https://auth.example/authorize?state=secret")
        ),
        SignInTimeoutError("https://auth.example/authorize?state=secret"),
    ],
)
def test_direct_transport_auth_errors_also_hide_messages(servers, error):
    servers.register("remote", url="http://localhost/mcp")
    message = mcp_servers._connection_error(servers.approval_request("remote"), error, {})
    assert type(error).__name__ in message
    assert "secret" not in message
    assert "https://" not in message


ECI_BODY = (
    '{"error":"invalid_grant","error_description":"Slack granted access to the whole '
    "organization, which ECI does not support. Sign in again and choose 'A workspace' "
    "instead of 'An organization' on Slack's screen.\"}"
)
ECI_MESSAGE = (
    "OAuthTokenError (HTTP status 400): invalid_grant: Slack granted access to the whole "
    "organization, which ECI does not support. Sign in again and choose 'A workspace' "
    "instead of 'An organization' on Slack's screen."
)


def _oauth_message(servers, error):
    servers.register("remote", url="http://localhost/mcp")
    return mcp_servers._connection_error(servers.approval_request("remote"), error, {})


def test_oauth_token_error_shows_the_server_error_and_description(servers):
    error = OAuthTokenError(f"Token exchange failed (400): {ECI_BODY}")
    assert _oauth_message(servers, error) == f"Connection failed: {ECI_MESSAGE}"


def test_oauth_error_inside_exception_groups(servers):
    secret = "https://auth.example/authorize?code=secret&state=secret"
    error = ExceptionGroup(
        secret,
        [
            ExceptionGroup(secret, [OAuthTokenError(f"Token exchange failed (400): {ECI_BODY}")]),
            httpx2.ReadTimeout(secret),
        ],
    )
    message = _oauth_message(servers, error)
    assert message == f"Connection failed: {ECI_MESSAGE}, ReadTimeout"
    assert "secret" not in message


def test_oauth_error_body_fields_beyond_the_error_never_show(servers):
    body = (
        '{"access_token":"at-secret","refresh_token":"rt-secret","id_token":"id-secret",'
        '"error":"server_error","error_uri":"https://auth.example/secret",'
        '"error_description":"try\\nlater\\u0007"}'
    )
    note = " (redirected to https://auth.example/secret; not followed)"
    error = OAuthTokenError(f"Token exchange failed (500){note}: {body}")
    message = _oauth_message(servers, error)
    assert (
        message == "Connection failed: OAuthTokenError (HTTP status 500): server_error: try later"
    )
    assert "secret" not in message


def test_oauth_success_body_with_tokens_shows_only_the_status(servers):
    body = '{"access_token":"at-secret","refresh_token":"rt-secret","token_type":"Bearer"}'
    error = OAuthTokenError(f"Token exchange failed (299): {body}")
    assert _oauth_message(servers, error) == "Connection failed: OAuthTokenError (HTTP status 299)"


@pytest.mark.parametrize(
    "error",
    [
        OAuthTokenError("Token exchange failed (502): <html>secret proxy page</html>"),
        OAuthTokenError('Token exchange failed (502): {"error": "x", "secret": truncated'),
        OAuthTokenError('Token exchange failed (502): ["invalid_grant", "secret"]'),
    ],
)
def test_oauth_non_json_body_shows_only_the_status(servers, error):
    assert _oauth_message(servers, error) == "Connection failed: OAuthTokenError (HTTP status 502)"


def test_oauth_error_code_must_be_a_token_and_description_is_capped(servers):
    body = json.dumps({"error": 'bad code\n"secret"', "error_description": "x" * 1000})
    message = _oauth_message(servers, OAuthTokenError(f"Token exchange failed (400): {body}"))
    assert message.startswith("Connection failed: OAuthTokenError (HTTP status 400): xxx")
    assert "secret" not in message and "bad code" not in message
    assert len(message) < 400 and message.endswith("...")


def test_oauth_registration_and_flow_errors(servers):
    body = '{"error":"invalid_client_metadata","error_description":"bad redirect_uris"}'
    registration = OAuthRegistrationError(f"Registration failed: 400 {body}")
    assert _oauth_message(servers, registration) == (
        "Connection failed: OAuthRegistrationError (HTTP status 400): "
        "invalid_client_metadata: bad redirect_uris"
    )
    flow = OAuthFlowError("State parameter mismatch: secret != secret")
    assert _oauth_message(servers, flow) == "Connection failed: OAuthFlowError"


def test_failed_sign_in_outcome_carries_the_oauth_reason(servers):
    error = OAuthTokenError(f"Token exchange failed (400): {ECI_BODY}")
    servers._errors["remote"] = _oauth_message(servers, error)
    with pytest.raises(RuntimeError) as raised:
        servers._sign_in_outcome("remote")
    assert ECI_MESSAGE in str(raised.value)
