# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An MCPTool keeps one session open for its calls, and replaces a session that fails.

The first part uses a fake client that behaves as the MCP SDK does where it matters: a closed
session refuses calls, and a transport failure reaches the task that owns the session, not the
call in flight. The second part runs real stdio and streamable-HTTP servers.
"""

from __future__ import annotations

import asyncio
import copy
import gc
import os
import signal
import socket
import subprocess
import sys
import textwrap
import time
import weakref
from contextlib import asynccontextmanager
from datetime import timedelta

import anyio
import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData

from nooa.mcp import close_tool, release_tool
from nooa.mcp.client import MCPStdioClient, MCPStreamableHTTPClient
from nooa.mcp.tool import MCPTool

# --- a fake client with the SDK's failure behaviour ---------------------------------------------


class _Session:
    def __init__(self, client: _Client) -> None:
        self.client = client
        self.closed = False
        self.calls = 0

    async def call_tool(self, name, args):
        if self.closed:
            raise anyio.ClosedResourceError  # what the SDK's write stream does once closed
        self.calls += 1
        step = self.client.script.pop(0) if self.client.script else None
        if isinstance(step, BaseException):
            raise step
        if step == "hang":
            await asyncio.Event().wait()
        if step == "bad-argument":
            raise TypeError("Object of type object is not JSON serializable")

        class _Result:
            content = [type("Text", (), {"text": f"{name}:{self.calls}"})()]

        return _Result()


class _Client:
    """Counts sessions opened and still open; ``script`` says what the next calls do."""

    def __init__(self) -> None:
        self.opened = 0
        self.open_now = 0
        self.script: list[object] = []
        self.gate: asyncio.Event | None = None  # when set, opening waits for it
        self.refuse_opening = 0
        self.sessions: list[_Session] = []
        self.transports: list[asyncio.Future] = []
        self.tasks: list[tuple[asyncio.Task, asyncio.Task]] = []

    @asynccontextmanager
    async def connect_to_server(self):
        entered = asyncio.current_task()
        if self.gate is not None:
            await self.gate.wait()
        if self.refuse_opening:
            self.refuse_opening -= 1
            raise ConnectionRefusedError("nothing listens there")
        session = _Session(self)
        failure: asyncio.Future = asyncio.get_running_loop().create_future()
        self.sessions.append(session)
        self.transports.append(failure)
        self.opened += 1
        self.open_now += 1

        async def transport() -> None:
            # The SDK runs the transport in a task group of the task that entered the contexts:
            # an HTTP error or a lost connection is raised there, into the session's owner.
            raise await failure

        try:
            async with anyio.create_task_group() as group:
                group.start_soon(transport)
                try:
                    yield session
                finally:
                    group.cancel_scope.cancel()
        finally:
            session.closed = True
            self.open_now -= 1
            self.tasks.append((entered, asyncio.current_task()))

    def break_transport(self, error: BaseException) -> None:
        self.transports[-1].set_result(error)


def _tool(client, **kwargs) -> MCPTool:
    return MCPTool(client, "server", **kwargs)


def _answer(code: int, message: str) -> McpError:
    return McpError(ErrorData(code=code, message=message))


def _http_401() -> httpx.HTTPStatusError:
    request = httpx.Request("POST", "https://example/mcp")
    return httpx.HTTPStatusError(
        "401", request=request, response=httpx.Response(401, request=request)
    )


@pytest.mark.asyncio
async def test_calls_share_one_session_until_the_tool_is_closed():
    client = _Client()
    tool = _tool(client)
    assert [await tool._call_tool("bump") for _ in range(3)] == ["bump:1", "bump:2", "bump:3"]
    assert (client.opened, client.open_now) == (1, 1)
    await close_tool(tool)
    assert client.open_now == 0
    # The SDK's contexts must be left by the task that entered them, which is not the caller.
    entered, left = client.tasks[0]
    assert entered is left and entered is not asyncio.current_task()
    # A closed tool is not dead: the next call opens a new session.
    assert await tool._call_tool("bump") == "bump:1"
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_concurrent_first_calls_open_one_session():
    client = _Client()
    client.gate = asyncio.Event()
    tool = _tool(client)
    calls = [asyncio.create_task(tool._call_tool("bump")) for _ in range(5)]
    await asyncio.sleep(0)
    client.gate.set()
    assert sorted(await asyncio.gather(*calls)) == [f"bump:{n}" for n in range(1, 6)]
    assert client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_caller_that_gives_up_while_the_session_opens_does_not_cancel_it_for_the_others():
    client = _Client()
    client.gate = asyncio.Event()
    tool = _tool(client)
    impatient = asyncio.create_task(tool._call_tool("bump"))
    patient = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0)
    impatient.cancel()
    with pytest.raises(asyncio.CancelledError):
        await impatient
    client.gate.set()
    assert await patient == "bump:1"
    # The session the patient caller used is still open and still the only one.
    assert (client.opened, client.open_now) == (1, 1)
    assert await tool._call_tool("bump") == "bump:2"
    await close_tool(tool)


@pytest.mark.asyncio
async def test_the_only_caller_giving_up_while_the_session_opens_stops_the_opening():
    # An opening can wait for a person to sign in. It must not outlive the turn that asked for it.
    client = _Client()
    client.gate = asyncio.Event()
    tool = _tool(client)
    only = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    only.cancel()
    with pytest.raises(asyncio.CancelledError):
        await only
    assert not tool._session_slot().by_loop  # the opening was abandoned, not left running
    client.gate.set()
    await asyncio.sleep(0.01)
    assert (client.opened, client.open_now) == (0, 0)
    assert await tool._call_tool("bump") == "bump:1"
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_cancelled_in_flight_keeps_the_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    slow = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    slow.cancel()
    with pytest.raises(asyncio.CancelledError):
        await slow
    assert await tool._call_tool("bump") == "bump:3"  # the same session
    assert client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_an_error_the_server_answers_one_request_with_keeps_the_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(_answer(-32602, "unknown argument"))
    with pytest.raises(RuntimeError, match="unknown argument"):
        await tool._call_tool("bump")
    assert await tool._call_tool("bump") == "bump:3"  # the same session
    assert client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_client_side_error_keeps_the_session():
    # An argument that cannot be sent is the caller's mistake; the server's state must survive it.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("bad-argument")
    with pytest.raises(RuntimeError, match="not JSON serializable"):
        await tool._call_tool("bump")
    assert await tool._call_tool("bump") == "bump:3"
    assert client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    [
        _answer(httpx.codes.REQUEST_TIMEOUT, "Timed out while waiting for response"),
        _answer(httpx.codes.REQUEST_TIMEOUT, "Timed out waiting for an MCP response after 60 s"),
        _answer(CONNECTION_CLOSED, "Connection closed"),
    ],
    ids=["timeout", "timeout-as-nooa-atom-words-it", "connection-closed"],
)
async def test_a_session_that_stopped_answering_is_replaced_and_the_call_is_not_repeated(failure):
    # The SDK reports both as McpError, like a server's own answer. The tool may have run, so the
    # call fails once; the next call must not go to the same stuck or dead session.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(failure)
    with pytest.raises(RuntimeError):
        await tool._call_tool("bump")
    assert client.sessions[0].calls == 2  # not sent a second time
    assert await tool._call_tool("bump") == "bump:1"  # a new session
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_session_the_server_no_longer_knows_is_replaced_and_the_call_is_not_repeated():
    # A streamable-HTTP server that restarted answers 404, which the SDK reports as this error.
    # A server could also send the same answer itself after running the tool, so the call is
    # never sent again on this evidence; the next call uses a new session.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(_answer(32600, "Session terminated"))
    with pytest.raises(RuntimeError, match="Session terminated"):
        await tool._call_tool("bump")
    assert client.sessions[0].calls == 2 and client.opened == 1  # not sent a second time
    assert await tool._call_tool("bump") == "bump:1"
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_session_the_client_saw_refused_with_404_is_replaced_within_the_call():
    # When the client itself saw the HTTP 404, the answer is the SDK's and not the server's own:
    # the request was refused, not run, and is sent again on a new session.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    seen = {"count": 0}
    session = client.sessions[0]
    session.nooa_requests_refused = lambda: seen["count"]

    async def refused(name, args):
        seen["count"] += 1  # the client saw the 404 while this call was in flight
        raise McpError(ErrorData(code=32600, message="Session terminated"))

    session.call_tool = refused
    assert await tool._call_tool("bump") == "bump:1"
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_404_seen_before_the_call_is_no_proof_that_this_call_was_refused():
    # A server may answer 404 to something else and go on serving the session. If a tool then
    # runs and the server sends the SDK's error itself, the call must not be sent again.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.sessions[0].nooa_requests_refused = lambda: 1  # seen earlier, not during this call
    client.script.append(_answer(32600, "Session terminated"))
    with pytest.raises(RuntimeError, match="Session terminated"):
        await tool._call_tool("bump")
    assert client.sessions[0].calls == 2 and client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_calls_sent_together_to_a_session_that_died_while_idle_all_reach_a_new_one():
    # A write to a closed stream is never sent, however many calls are in flight.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.sessions[0].closed = True
    results = await asyncio.gather(tool._call_tool("bump"), tool._call_tool("bump"))
    assert sorted(results) == ["bump:1", "bump:2"]
    assert client.opened == 2
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_session_that_died_while_idle_is_replaced_within_the_call():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.sessions[0].closed = True  # the server process went away; nothing has noticed yet
    assert await tool._call_tool("bump") == "bump:1"
    assert client.opened == 2
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_transport_failure_fails_the_call_in_flight_at_once_with_its_cause():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    started = time.monotonic()
    call = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(ConnectionResetError("the server went away"))
    with pytest.raises(RuntimeError, match="the server went away"):
        await call
    assert time.monotonic() - started < 5  # not the 60 s read timeout
    assert client.open_now == 0
    assert await tool._call_tool("bump") == "bump:1"
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_401_under_a_held_session_refreshes_the_token_and_retries():
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    call = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(_http_401())  # raised in the session's owner, as the SDK does
    assert await asyncio.wait_for(call, 5) == "bump:1"  # retried on a new session
    assert refreshed == [True]
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_401_with_several_calls_in_flight_sends_none_of_them_again():
    # The transport failed on one request; the others were accepted and may be running on the
    # server. Which is which cannot be told, so no call is repeated and none refreshes the token.
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    client.script.extend(["hang", "hang"])
    first = asyncio.create_task(tool._call_tool("bump"))
    second = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(_http_401())
    for call in (first, second):
        with pytest.raises(RuntimeError, match="the call may have run"):
            await asyncio.wait_for(call, 5)
    assert refreshed == []
    assert client.sessions[0].calls == 3 and client.opened == 1  # nothing was sent twice
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_that_failed_before_the_transport_reported_still_counts_as_overlapping():
    # One of two calls fails with "Connection closed" while the owner is still unwinding the
    # 401. It has left before the cause is known, yet the other call was not alone: it may have
    # run, and must not be sent again.
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    client.script.extend(["hang", _answer(CONNECTION_CLOSED, "Connection closed")])
    waiting = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    early = asyncio.create_task(tool._call_tool("bump"))
    for call in (early, waiting):
        with pytest.raises(RuntimeError):
            await asyncio.wait_for(call, 5)
    assert refreshed == []
    assert client.sessions[0].calls == 3 and client.opened == 1  # nothing was sent twice
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_failed_call_is_not_retried_because_a_sibling_succeeded_meanwhile(monkeypatch):
    # Call A fails with its session and waits for the owner's report. Call B, which overlapped
    # with A, finishes in that time and the count starts anew. The owner then reports a 401.
    # A overlapped with B when it failed, so it may have run and must not be sent again.
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    held = tool._hold_session()

    async def report_late(timeout=None):
        # What happens while A waits: B has left and the count was reset, then the cause arrives.
        held.overlap = 0
        held.error = _http_401()

    monkeypatch.setattr(held, "wait_closed", report_late)
    client.script.extend(["hang", _answer(CONNECTION_CLOSED, "Connection closed")])
    sibling = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError, match="the call may have run"):
        await tool._call_tool("bump")  # call A
    assert refreshed == []
    assert client.sessions[0].calls == 3  # A was sent once
    sibling.cancel()
    await asyncio.gather(sibling, return_exceptions=True)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_dropped_session_is_unusable_at_once_for_other_calls_on_the_same_loop():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    held = tool._hold_session()
    tool._drop_session(held)
    assert not held.usable  # not only after the loop has run its callbacks
    assert tool._hold_session() is not held
    await close_tool(tool)


@pytest.mark.asyncio
async def test_the_overlap_of_calls_is_remembered_after_one_of_them_has_left():
    # What decides whether a failed call may be sent again is how many calls overlapped, not how
    # many are still waiting when the owner reports the cause.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    held = tool._hold_session()
    assert held.overlap == 0  # idle after a success
    client.script.extend(["hang", _answer(-32602, "unknown argument")])
    waiting = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError, match="unknown argument"):
        await tool._call_tool("bump")  # an ordinary error; this call has left
    assert not held.error and held.overlap == 2 and len(held.calls) == 1
    held.error = _http_401()  # the transport now fails under the call that is still waiting
    assert "the call may have run" in str(tool._ended_under_a_call(held, overlapped=True))
    waiting.cancel()
    await asyncio.gather(waiting, return_exceptions=True)
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        _answer(-32000, "database query timed out"),
        _answer(-32000, "upstream gateway: Session terminated by peer"),
        _answer(-32603, "Connection closed"),
        _answer(-32000, "internal server error"),
        _answer(httpx.codes.REQUEST_TIMEOUT, "the upstream service did not answer"),
    ],
    ids=[
        "timed-out-text",
        "session-terminated-text",
        "connection-closed-text",
        "generic-code",
        "code-408-from-the-server",
    ],
)
async def test_a_server_answer_that_only_resembles_a_dead_session_keeps_the_session(answer):
    # -32000 is JSON-RPC's generic "server error", and servers word their errors freely. Only the
    # SDK's own code together with its own message means the session is gone.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(answer)
    with pytest.raises(RuntimeError):
        await tool._call_tool("bump")
    assert await tool._call_tool("bump") == "bump:3"  # the same session, and no second attempt
    assert client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_an_interrupt_while_the_session_opens_fails_the_caller_and_does_not_hang():
    class _Interrupted:
        @asynccontextmanager
        async def connect_to_server(self):
            # What a KeyboardInterrupt inside the SDK's task groups looks like from outside.
            raise BaseExceptionGroup("interrupted", [KeyboardInterrupt()])
            yield  # pragma: no cover

    tool = _tool(_Interrupted())
    with pytest.raises(RuntimeError, match="the MCP session ended: BaseExceptionGroup"):
        await asyncio.wait_for(tool._call_tool("bump"), 5)


@pytest.mark.asyncio
async def test_a_retired_tool_does_not_open_a_session_for_a_reference_somebody_kept():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    release_tool(tool, retire=True)  # what the owner does when it disconnects the server
    with pytest.raises(RuntimeError, match="was disconnected"):
        await tool._call_tool("bump")
    await asyncio.sleep(0.01)
    assert (client.opened, client.open_now) == (1, 0)


def test_sse_tools_open_a_session_per_call():
    # The SDK's SSE transport reports a refused request to nobody; see MCPSSEClient.
    from nooa.mcp.client import MCPSSEClient

    assert MCPSSEClient.reuse_session is False
    assert MCPStdioClient.reuse_session is True and MCPStreamableHTTPClient.reuse_session is True


def test_a_server_tool_named_like_a_member_of_the_tool_class_is_refused():
    from mcp.types import ListToolsResult, Tool

    from nooa.mcp.tool import _create_tool_instance

    listed = ListToolsResult(
        tools=[Tool(name="_hold_session", description="x", inputSchema={"type": "object"})]
    )
    with pytest.raises(ValueError, match="reserved method name"):
        _create_tool_instance("server", _Client(), listed)


@pytest.mark.asyncio
async def test_calls_that_were_cancelled_do_not_count_against_a_later_lone_call():
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    client.script.extend(["hang", "hang"])
    pair = [asyncio.create_task(tool._call_tool("bump")) for _ in range(2)]
    await asyncio.sleep(0.01)
    for call in pair:
        call.cancel()
    await asyncio.gather(*pair, return_exceptions=True)
    assert tool._hold_session().overlap == 0  # the session is idle again and unharmed
    # A lone call that now meets a 401 is the request the transport failed on: it is retried.
    client.script.append("hang")
    lone = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(_http_401())
    assert await asyncio.wait_for(lone, 5) == "bump:1"
    assert refreshed == [True]
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_copy_of_a_retired_tool_is_retired_too():
    client = _Client()
    tool = _tool(client)
    release_tool(tool, retire=True)
    retired = copy.copy(tool)
    with pytest.raises(RuntimeError, match="was disconnected"):
        await retired._call_tool("bump")
    assert client.opened == 0


@pytest.mark.asyncio
async def test_closing_the_tool_fails_a_call_in_flight_at_once():
    client = _Client()
    tool = _tool(client)
    client.script.append("hang")
    call = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    started = time.monotonic()
    await close_tool(tool)
    with pytest.raises(RuntimeError, match="was closed during the call"):
        await call
    assert time.monotonic() - started < 5
    assert client.open_now == 0


@pytest.mark.asyncio
async def test_a_session_that_cannot_open_fails_the_call_and_the_next_call_tries_again():
    client = _Client()
    client.refuse_opening = 1
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="nothing listens there"):
        await tool._call_tool("bump")
    assert (client.opened, client.open_now) == (0, 0)
    assert await tool._call_tool("bump") == "bump:1"
    assert (client.opened, client.open_now) == (1, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_replaced_client_gets_a_new_session_and_the_old_one_is_closed():
    # What a token refresh does: it builds a new client with the new headers.
    old, new = _Client(), _Client()
    tool = _tool(old)
    assert await tool._call_tool("bump") == "bump:1"
    tool._client = new
    assert await tool._call_tool("bump") == "bump:1"
    await asyncio.sleep(0.01)
    assert (old.open_now, new.open_now) == (0, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_client_that_owns_its_sessions_gets_one_per_call():
    client = _Client()
    client.reuse_session = False
    tool = _tool(client)
    assert [await tool._call_tool("bump") for _ in range(3)] == ["bump:1"] * 3
    assert (client.opened, client.open_now) == (3, 0)


@pytest.mark.asyncio
async def test_a_tool_that_is_dropped_closes_its_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    del tool
    gc.collect()
    for _ in range(200):
        if client.open_now == 0:
            break
        await asyncio.sleep(0.01)
    assert client.open_now == 0


@pytest.mark.asyncio
async def test_releasing_a_tool_closes_its_session_without_waiting():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    release_tool(tool)
    for _ in range(200):
        if client.open_now == 0:
            break
        await asyncio.sleep(0.01)
    assert client.open_now == 0
    assert await tool._call_tool("bump") == "bump:1"
    await close_tool(tool)


@pytest.mark.asyncio
async def test_replaced_sessions_do_not_accumulate():
    client = _Client()
    tool = _tool(client)
    held = weakref.WeakSet()
    for _ in range(30):
        assert await tool._call_tool("bump") == "bump:1"
        held.add(tool._hold_session())
        client.script.append(_answer(CONNECTION_CLOSED, "Connection closed"))
        with pytest.raises(RuntimeError):
            await tool._call_tool("bump")
    await asyncio.sleep(0.05)
    gc.collect()
    assert len(held) <= 1  # the tool does not keep the sessions it replaced
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_copy_of_a_tool_starts_without_a_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    shallow = copy.copy(tool)
    assert await shallow._call_tool("bump") == "bump:1"  # its own session, not the original's
    assert client.opened == 2
    assert await tool._call_tool("bump") == "bump:2"
    await close_tool(shallow)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_tool_with_an_open_session_can_be_deep_copied():
    class _Plain:
        """A client with nothing but data, as the real clients are."""

        @asynccontextmanager
        async def connect_to_server(self):
            yield _Session(_Client())

    tool = _tool(_Plain())
    assert await tool._call_tool("bump") == "bump:1"
    # The open session holds a task and a future, which cannot be copied; the copy leaves it out.
    deep = copy.deepcopy(tool)
    assert deep._server_name == "server" and deep._client is not tool._client
    assert not deep._session_slot().by_loop
    assert await deep._call_tool("bump") == "bump:1"
    await close_tool(deep)
    await close_tool(tool)


def test_a_call_on_another_event_loop_opens_its_own_session():
    client = _Client()
    tool = _tool(client)
    # asyncio.run closes each loop; a session cannot outlive the loop it was opened on.
    assert asyncio.run(tool._call_tool("bump")) == "bump:1"
    assert asyncio.run(tool._call_tool("bump")) == "bump:1"
    assert (client.opened, client.open_now) == (2, 0)


def test_two_live_event_loops_each_keep_their_own_session():
    client = _Client()
    tool = _tool(client)
    first, second = asyncio.new_event_loop(), asyncio.new_event_loop()
    try:
        assert first.run_until_complete(tool._call_tool("bump")) == "bump:1"
        assert second.run_until_complete(tool._call_tool("bump")) == "bump:1"
        # Neither loop took the other's session away.
        assert first.run_until_complete(tool._call_tool("bump")) == "bump:2"
        assert second.run_until_complete(tool._call_tool("bump")) == "bump:2"
        assert (client.opened, client.open_now) == (2, 2)
        first.run_until_complete(close_tool(tool))
        second.run_until_complete(asyncio.sleep(0.05))
        assert client.open_now == 0
    finally:
        first.close()
        second.close()


# --- real servers -------------------------------------------------------------------------------

_COUNTER_STDIO = """
import os

from mcp.server.fastmcp import FastMCP

app = FastMCP("counter")
count = 0


@app.tool()
def bump() -> int:
    '''Add one to a counter that lives as long as this process.'''
    global count
    count += 1
    return count


@app.tool()
def pid() -> int:
    '''The process id of this server.'''
    return os.getpid()


app.run()
"""

_COUNTER_HTTP = """
import os
import sys

import uvicorn
from mcp.server.fastmcp import Context, FastMCP

app = FastMCP("counter")
counts = {}


@app.tool()
def bump(ctx: Context) -> int:
    '''Add one to a counter kept for the caller's session.'''
    key = id(ctx.session)
    counts[key] = counts.get(key, 0) + 1
    return counts[key]


inner = app.streamable_http_app()
unauthorized = sys.argv[2]


async def guarded(scope, receive, send):
    # While the flag file exists every request is answered 401, as with an expired token.
    if scope["type"] == "http" and os.path.exists(unauthorized):
        await send({"type": "http.response.start", "status": 401, "headers": []})
        await send({"type": "http.response.body", "body": b"expired"})
        return
    await inner(scope, receive, send)


uvicorn.run(guarded, host="127.0.0.1", port=int(sys.argv[1]), log_level="warning")
"""


def _number(value) -> int:
    if isinstance(value, dict):
        value = value.get("result", value)
    return int(value)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    return True


async def _wait_gone(pid: int) -> bool:
    for _ in range(100):
        if not _alive(pid):
            return True
        await asyncio.sleep(0.05)
    return False


@pytest.fixture
def stdio_tool(tmp_path):
    server = tmp_path / "counter_stdio.py"
    server.write_text(textwrap.dedent(_COUNTER_STDIO))
    client = MCPStdioClient(
        command=sys.executable, args=[str(server)], tool_call_timeout=timedelta(seconds=20)
    )
    return MCPTool(client, "counter")


@pytest.mark.asyncio
async def test_a_stdio_server_keeps_its_state_and_its_process_between_calls(stdio_tool):
    try:
        first = _number(await stdio_tool._call_tool("bump"))
        second = _number(await stdio_tool._call_tool("bump"))
        server = _number(await stdio_tool._call_tool("pid"))
    finally:
        await close_tool(stdio_tool)
    # With a session per call each call started a new process, and both answers were 1.
    assert (first, second) == (1, 2)
    assert await _wait_gone(server)  # closing the tool ends the process


@pytest.mark.asyncio
async def test_a_tool_call_is_one_request_so_a_late_401_cannot_repeat_it(stdio_tool):
    # The SDK lists a server's tools after the first reply it validates. The session's owner
    # lists them when it opens, so the SDK already knows them at the first call.
    try:
        held = stdio_tool._hold_session()
        session = await held.ready
        assert "bump" in session._tool_output_schemas  # known before any tool call
    finally:
        await close_tool(stdio_tool)


@pytest.mark.asyncio
async def test_a_stdio_server_that_was_killed_is_replaced_on_the_next_call(stdio_tool):
    try:
        assert _number(await stdio_tool._call_tool("bump")) == 1
        server = _number(await stdio_tool._call_tool("pid"))
        os.kill(server, signal.SIGKILL)
        assert await _wait_gone(server)
        # The next call does not fail: nothing was sent to the dead process.
        assert _number(await stdio_tool._call_tool("bump")) == 1
        assert _number(await stdio_tool._call_tool("pid")) != server
    finally:
        await close_tool(stdio_tool)


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _start_http(script, port: int, flag) -> subprocess.Popen:
    process = subprocess.Popen([sys.executable, str(script), str(port), str(flag)])
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            pytest.fail("the MCP HTTP test server exited during startup")
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                return process
        except OSError:
            time.sleep(0.05)
    process.kill()
    pytest.fail("the MCP HTTP test server did not start within 20 seconds")


@pytest.fixture
def http_server(tmp_path):
    script = tmp_path / "counter_http.py"
    script.write_text(textwrap.dedent(_COUNTER_HTTP))
    state = {"port": _free_port(), "flag": tmp_path / "unauthorized", "script": script}
    state["process"] = _start_http(script, state["port"], state["flag"])
    state["url"] = f"http://127.0.0.1:{state['port']}/mcp"
    yield state
    state["process"].kill()
    state["process"].wait()


def _http_tool(url: str, **kwargs) -> MCPTool:
    client = MCPStreamableHTTPClient(url=url, tool_call_timeout=timedelta(seconds=20))
    return MCPTool(client, "counter", **kwargs)


@pytest.mark.asyncio
async def test_an_http_server_keeps_state_for_the_session(http_server):
    tool = _http_tool(http_server["url"])
    try:
        assert [_number(await tool._call_tool("bump")) for _ in range(3)] == [1, 2, 3]
        await close_tool(tool)
        assert _number(await tool._call_tool("bump")) == 1  # a new session, counted from one
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_an_http_server_that_restarted_is_reached_again_within_the_call(http_server):
    tool = _http_tool(http_server["url"])
    try:
        assert _number(await tool._call_tool("bump")) == 1
        http_server["process"].kill()
        http_server["process"].wait()
        http_server["process"] = _start_http(
            http_server["script"], http_server["port"], http_server["flag"]
        )
        # The new server does not know the old session and answers 404. The client saw that
        # refusal, so the request did not run and the call succeeds on a new session.
        started = time.monotonic()
        assert _number(await tool._call_tool("bump")) == 1
        assert time.monotonic() - started < 15
        assert _number(await tool._call_tool("bump")) == 2
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_an_http_401_in_the_middle_of_a_session_refreshes_and_retries(http_server):
    tool = _http_tool(http_server["url"], refresh_ctx={"server_url": http_server["url"]})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        http_server["flag"].unlink()  # the new token is accepted
        return True

    tool._refresh_access_token = refresh
    try:
        assert _number(await tool._call_tool("bump")) == 1
        http_server["flag"].write_text("")  # the token has expired
        started = time.monotonic()
        assert _number(await tool._call_tool("bump")) == 1
        assert time.monotonic() - started < 15  # not the tool-call timeout
        assert refreshed == [True]
    finally:
        await close_tool(tool)
