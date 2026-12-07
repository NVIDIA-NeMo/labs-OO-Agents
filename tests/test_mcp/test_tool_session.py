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
from collections import Counter
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, ErrorData

from nooa.mcp import close_tool, release_tool
from nooa.mcp.client import (
    MCPStdioClient,
    MCPStreamableHTTPClient,
    RefusedToolCalls,
    SessionWatch,
    post_read_timeout,
)
from nooa.mcp.tool import MCPTool

# --- a fake client with the SDK's failure behaviour ---------------------------------------------


class _Session:
    def __init__(self, client: _Client) -> None:
        self.client = client
        self.closed = False
        self.calls = 0
        # What ``RefusedToolCalls`` records on a real HTTP client: 404 answers by tool name.
        self.refused: Counter[str] = Counter()
        # What ``SessionWatch`` counts: requests whose POST has not ended.
        self.in_flight = 0

    def nooa_requests_in_flight(self) -> int:
        return self.in_flight

    def nooa_take_refused_call(self, name: str) -> bool:
        if self.refused[name] <= 0:
            return False
        self.refused[name] -= 1
        return True

    async def call_tool(self, name, args):
        if self.closed:
            raise anyio.ClosedResourceError  # what the SDK's write stream does once closed
        self.in_flight += 1
        lingers = False
        try:
            return await self._call(name, args)
        except asyncio.CancelledError:
            # A request the caller gave up stays in flight on the server until ``linger`` is set.
            lingers = self.client.linger is not None and not self.client.linger.is_set()
            raise
        finally:
            if lingers:
                asyncio.ensure_future(self._end_later())
            else:
                self.in_flight -= 1

    async def _end_later(self) -> None:
        await self.client.linger.wait()
        self.in_flight -= 1

    async def _call(self, name, args):
        self.calls += 1
        number = self.calls
        step = self.client.script.pop(0) if self.client.script else None
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, tuple):  # (gate, error): fail once the gate opens
            gate, error = step
            await gate.wait()
            raise error
        if step == "refused-404":
            # The server no longer knows the session: the client sees HTTP 404 for this request
            # and the SDK reports it with its own error.
            await asyncio.sleep(0)
            self.refused[name] += 1
            raise McpError(ErrorData(code=32600, message="Session terminated"))
        if isinstance(step, asyncio.Event):
            await step.wait()
        if step == "hang":
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                self.client.cancelled += 1  # the request was given up, as the SDK's would be
                raise
        if step == "bad-argument":
            raise TypeError("Object of type object is not JSON serializable")

        class _Result:
            content = [type("Text", (), {"text": f"{name}:{number}"})()]

        return _Result()


class _ListingSession(_Session):
    """A session that lists the server's tools in pages, as the SDK's does."""

    async def list_tools(self, params=None):
        if self.client.list_hangs:
            self.client.list_hangs -= 1
            await asyncio.Event().wait()  # its reply broke off, which the SDK reports to nobody
        index = 0 if params is None else int(params.cursor)
        page = self.client.pages[index]
        if isinstance(page, BaseException):
            raise page
        more = str(index + 1) if index + 1 < len(self.client.pages) else None
        tools = [SimpleNamespace(name=name) for name in page]
        return SimpleNamespace(tools=tools, nextCursor=more)


class _Client:
    """Counts sessions opened and still open; ``script`` says what the next calls do."""

    def __init__(self) -> None:
        self.opened = 0
        self.open_now = 0
        self.script: list[object] = []
        self.gate: asyncio.Event | None = None  # when set, opening waits for it
        self.refuse_opening = 0
        self.cancelled = 0
        # What the server lists, one page per entry; None for a session that cannot list.
        self.pages: list[list[str] | BaseException] | None = None
        self.sessions: list[_Session] = []
        # When set, each session carries ``nooa_failed``, as one ``SessionWatch`` watches does.
        self.watched = False
        self.transports: list[asyncio.Future] = []
        self.tasks: list[tuple[asyncio.Task, asyncio.Task]] = []
        # When set, a call that is cancelled stays in flight until the event is set.
        self.linger: asyncio.Event | None = None
        # How many of the next listings never get their reply.
        self.list_hangs = 0

    @asynccontextmanager
    async def connect_to_server(self):
        entered = asyncio.current_task()
        if self.gate is not None:
            await self.gate.wait()
        if self.refuse_opening:
            self.refuse_opening -= 1
            raise ConnectionRefusedError("nothing listens there")
        session = _Session(self) if self.pages is None else _ListingSession(self)
        if self.watched:
            session.nooa_failed = asyncio.get_running_loop().create_future()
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


async def _until(condition, seconds: float = 2.0) -> None:
    """Wait until ``condition()`` holds; fail the test when it does not within ``seconds``."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.005)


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
    assert client.open_now == 0 and not tool._session_slot().by_loop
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
        ConnectionResetError("peer reset the connection"),
        httpx.HTTPStatusError(
            "500",
            request=httpx.Request("POST", "https://example/mcp"),
            response=httpx.Response(500, request=httpx.Request("POST", "https://example/mcp")),
        ),
        httpx.ReadError("the connection broke"),
    ],
    ids=[
        "timeout",
        "timeout-as-nooa-atom-words-it",
        "connection-closed",
        "connection-error",
        "http-500",
        "transport-error",
    ],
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
async def test_a_call_the_client_saw_refused_with_404_is_sent_again_on_a_new_session():
    # When the client itself saw the HTTP 404 for this call, the error is the SDK's and not the
    # server's own answer: the call was refused, not run, and is sent again on a new session.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("refused-404")
    assert await tool._call_tool("bump") == "bump:1"
    assert client.sessions[0].calls == 2 and (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_calls_in_flight_together_that_were_all_refused_with_404_are_all_sent_again():
    # A server that restarted refuses every call of a batch. Each has its own proof and none ran.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script += ["refused-404", "refused-404", "refused-404"]
    results = await asyncio.gather(*(tool._call_tool("bump") for _ in range(3)))
    assert sorted(results) == ["bump:1", "bump:2", "bump:3"]
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_404_for_one_call_is_no_proof_for_another_call_that_ended_the_same_way():
    # Two calls overlap. The client saw one refused; the server ran the other and then sent the
    # SDK's error itself. One refusal vouches for one call: only one call is sent again.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script += ["refused-404", _answer(32600, "Session terminated")]
    results = await asyncio.gather(
        tool._call_tool("bump"), tool._call_tool("bump"), return_exceptions=True
    )
    # Which of the two is sent again cannot be told; that it is one of them, once, can.
    assert sorted(map(str, results)) == [
        "MCP tool 'bump' on 'server' failed: McpError: Session terminated",
        "bump:1",
    ]
    assert client.opened == 2 and client.sessions[1].calls == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_404_for_another_tool_is_no_proof_that_this_call_was_refused():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.sessions[0].refused["other"] += 1  # the client saw a call of another tool refused
    client.script.append(_answer(32600, "Session terminated"))
    with pytest.raises(RuntimeError, match="Session terminated"):
        await tool._call_tool("bump")
    assert client.sessions[0].calls == 2 and client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [32600, -32600, CONNECTION_CLOSED])
async def test_the_words_session_terminated_under_another_code_are_a_server_answer(code):
    # Only the SDK's own code together with its own words mean an HTTP 404. With the record of a
    # refusal present, a call that failed in any other way is still not sent again.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.sessions[0].refused["bump"] += 1
    if code == 32600:
        client.script.append(_answer(code, "Session terminated by the tool"))
    else:
        client.script.append(_answer(code, "Session terminated"))
    with pytest.raises(RuntimeError, match="Session terminated"):
        await tool._call_tool("bump")
    assert client.sessions[0].calls == 2
    assert await tool._call_tool("bump") == "bump:3"  # the session was kept
    assert client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_that_timed_out_leaves_the_other_calls_in_flight_to_finish():
    # One slow call must not fail its siblings. The session takes no new call and closes after
    # the calls that were in flight.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    release = asyncio.Event()
    client.script += [release, _answer(408, "Timed out while waiting for response to x")]
    sibling = asyncio.ensure_future(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError, match="Timed out"):
        await tool._call_tool("bump")
    assert client.open_now == 1 and not sibling.done()  # still open for the sibling
    assert await tool._call_tool("bump") == "bump:1"  # a new call uses a new session
    release.set()
    assert await sibling == "bump:2"
    await _until(lambda: client.open_now == 1)  # the first session closed after its last call
    assert client.opened == 2
    await close_tool(tool)


@pytest.mark.asyncio
async def test_closing_the_tool_reaches_a_session_that_only_waits_for_its_last_calls():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script += ["hang", _answer(408, "Timed out while waiting for response to x")]
    sibling = asyncio.ensure_future(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError, match="Timed out"):
        await tool._call_tool("bump")
    await close_tool(tool)
    assert client.open_now == 0
    with pytest.raises(RuntimeError, match="closed during the call"):
        await sibling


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
async def test_a_write_that_broke_is_sent_again_like_one_to_a_closed_stream():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(anyio.BrokenResourceError())  # the stream's other end is gone
    assert await tool._call_tool("bump") == "bump:1"
    assert client.opened == 2
    await close_tool(tool)


@pytest.mark.asyncio
async def test_the_session_lists_every_page_of_tools_when_it_opens():
    client = _Client()
    client.pages = [["bump"], ["other"], ["third"]]
    tool = _tool(client)
    assert await tool._call_tool("third") == "third:1"
    assert tool._hold_session().listed == {"bump", "other", "third"}
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "failure",
    ["refused-404", anyio.ClosedResourceError()],
    ids=["refused-with-404", "write-failed"],
)
async def test_a_tool_the_server_did_not_list_is_never_sent_again(failure):
    # The SDK answers the call of an unlisted tool with two requests: the call, then a listing.
    # What fails may be the second, after the tool ran, so no evidence allows a second attempt.
    client = _Client()
    client.pages = [["bump"]]
    tool = _tool(client)
    assert await tool._call_tool("hidden") == "hidden:1"
    client.script.append(failure)
    with pytest.raises(RuntimeError):
        await tool._call_tool("hidden")
    assert client.sessions[0].calls == 2 and client.opened == 1  # not sent a second time
    # The same failures do send a listed tool again.
    client.script.append(failure)
    assert await tool._call_tool("bump") == "bump:1"
    assert client.opened == 3
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_401_under_a_tool_the_server_did_not_list_does_not_refresh_and_retry():
    client = _Client()
    client.pages = [["bump"]]
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    client.script.append("hang")
    call = asyncio.create_task(tool._call_tool("hidden"))
    await _until(lambda: client.sessions and client.sessions[0].calls == 1)
    client.break_transport(_http_401())  # perhaps on the listing that follows the tool's reply
    with pytest.raises(RuntimeError, match="the call may have run"):
        await asyncio.wait_for(call, 5)
    assert refreshed == [] and client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pages",
    [
        [_answer(-32601, "Method not found")],
        [["bump"], RuntimeError("repeated pagination cursor")],
    ],
    ids=["cannot-list", "pages-wrongly"],
)
async def test_a_server_that_cannot_list_its_tools_still_serves_calls_but_none_is_repeated(pages):
    client = _Client()
    client.pages = pages
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    assert tool._hold_session().listed == frozenset()
    client.script.append("refused-404")
    with pytest.raises(RuntimeError, match="Session terminated"):
        await tool._call_tool("bump")
    assert client.sessions[0].calls == 2 and client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_listing_that_fails_with_the_session_fails_the_opening():
    client = _Client()
    client.pages = [_answer(CONNECTION_CLOSED, "Connection closed")]
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="Connection closed"):
        await tool._call_tool("bump")
    assert client.open_now == 0
    client.pages = [["bump"]]
    assert await tool._call_tool("bump") == "bump:1"  # the next call opens a new session
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_caller_that_is_cancelled_gives_up_its_request_on_the_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    call = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.sessions[0].calls == 2)
    call.cancel()
    await asyncio.gather(call, return_exceptions=True)
    await _until(lambda: client.cancelled == 1)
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
    client.break_transport(_http_401())  # on its way to the owner, which has not run yet
    early = asyncio.create_task(tool._call_tool("bump"))
    for call in (early, waiting):
        with pytest.raises(RuntimeError, match="the call may have run"):
            await asyncio.wait_for(call, 5)
    assert refreshed == []
    assert client.sessions[0].calls == 3 and client.opened == 1  # nothing was sent twice
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_failed_call_is_not_retried_when_the_overlap_count_restarted_meanwhile(monkeypatch):
    # Simulated, because the timing cannot be forced through the fake: the owner's report is
    # replaced by a function that does what a finishing sibling and a late 401 would do.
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
    client.break_transport(_http_401())  # the transport now fails under the call still waiting
    with pytest.raises(RuntimeError, match="the call may have run"):
        await asyncio.wait_for(waiting, 5)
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


def test_the_sse_client_asks_for_a_session_per_call_and_the_others_keep_one():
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
    await _until(lambda: client.sessions[0].in_flight == 0)  # their requests ended too
    # A lone call that now meets a 401 is the request the transport failed on: it is retried.
    client.script.append("hang")
    lone = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(_http_401())
    assert await asyncio.wait_for(lone, 5) == "bump:1"
    assert refreshed == [True]
    await close_tool(tool)


@pytest.mark.asyncio
async def test_calls_that_failed_with_a_server_answer_do_not_count_against_a_later_lone_call():
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    first, second = asyncio.Event(), asyncio.Event()
    client.script.extend([first, (second, _answer(-32602, "Invalid arguments"))])
    pair = [asyncio.create_task(tool._call_tool("bump")) for _ in range(2)]
    await asyncio.sleep(0.01)
    first.set()
    assert await pair[0] == "bump:2"
    second.set()  # the last call to leave got the server's answer: the session is idle again
    with pytest.raises(RuntimeError, match="Invalid arguments"):
        await pair[1]
    assert tool._hold_session().overlap == 0
    client.script.append("hang")
    lone = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(_http_401())
    assert await asyncio.wait_for(lone, 5) == "bump:1"
    assert refreshed == [True]
    await close_tool(tool)


@pytest.mark.asyncio
async def test_closing_the_tool_while_its_session_opens_fails_every_caller_waiting_for_it():
    client = _Client()
    client.gate = asyncio.Event()
    tool = _tool(client)
    calls = [asyncio.create_task(tool._call_tool("bump")) for _ in range(2)]
    await asyncio.sleep(0.01)
    await close_tool(tool)
    for call in calls:
        with pytest.raises(RuntimeError, match="closed while it opened"):
            await asyncio.wait_for(call, 5)
    assert (client.opened, client.open_now) == (0, 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate", [copy.copy, copy.deepcopy], ids=["copy", "deepcopy"])
async def test_a_copy_of_a_retired_tool_is_retired_too(duplicate):
    client = _Client()
    tool = _tool(client)
    release_tool(tool, retire=True)
    retired = duplicate(tool)
    with pytest.raises(RuntimeError, match="was disconnected"):
        await retired._call_tool("bump")
    assert client.opened == 0 and retired._client.opened == 0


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


def test_a_session_left_on_a_closed_event_loop_is_forgotten_by_the_next_call():
    from nooa.mcp import tool as tool_module

    client = _Client()
    tool = _tool(client)
    loop = asyncio.new_event_loop()
    assert loop.run_until_complete(tool._call_tool("bump")) == "bump:1"
    (stale,) = tool._session_slot().by_loop.values()
    loop.close()  # without cancelling its tasks: the owner can never run again
    assert asyncio.run(tool._call_tool("bump")) == "bump:1"
    assert stale not in tool._session_slot().by_loop.values()
    assert stale.task not in tool_module._SESSION_OWNERS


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
import json
import os
import sys

import mcp.types as types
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


@app.tool()
def hidden() -> str:
    # A tool that runs but that the server does not list; each run is written to a file.
    with open(sys.argv[2] + ".runs", "a") as runs:
        print("hidden", file=runs)
    return "ok"


listing = app._mcp_server.request_handlers[types.ListToolsRequest]


async def without_hidden(request):
    result = await listing(request)
    result.root.tools = [tool for tool in result.root.tools if tool.name != "hidden"]
    return result


app._mcp_server.request_handlers[types.ListToolsRequest] = without_hidden
inner = app.streamable_http_app()
unauthorized = sys.argv[2]


async def guarded(scope, receive, send):
    # While the flag file exists every request is answered 401, as with an expired token.
    if scope["type"] == "http" and os.path.exists(unauthorized):
        await send({"type": "http.response.start", "status": 401, "headers": []})
        await send({"type": "http.response.body", "body": b"expired"})
        return
    # While the ".lost" file exists the server runs tool calls and answers 404 to every other
    # request, as if the session ended right after the tool's reply.
    lost = os.path.exists(unauthorized + ".lost")
    if scope["type"] == "http" and scope["method"] == "POST" and lost:
        body, more = b"", True
        while more:
            message = await receive()
            body += message.get("body", b"")
            more = message.get("more_body", False)
        if json.loads(body).get("method") != "tools/call":
            await send({"type": "http.response.start", "status": 404, "headers": []})
            await send({"type": "http.response.body", "body": b"Session not found"})
            return
        replayed = False

        async def replay():
            nonlocal replayed
            if replayed:
                return await receive()
            replayed = True
            return {"type": "http.request", "body": body, "more_body": False}

        await inner(scope, replay, send)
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
async def test_a_real_session_knows_the_servers_tools_before_the_first_call(stdio_tool):
    # The SDK lists a server's tools after the first reply it validates, unless it knows them.
    # The session's owner lists them when it opens, so a call of a listed tool is one request.
    try:
        held = stdio_tool._hold_session()
        session = await held.ready
        assert held.listed == {"bump", "pid"}
        assert {"bump", "pid"} <= set(session._tool_output_schemas)  # the SDK's own record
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
        assert _number(await tool._call_tool("bump")) == 2  # and the new session is kept
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_calls_sent_together_to_an_http_server_that_restarted_all_succeed(http_server):
    # An agent sends tool calls in batches. After a restart every call of the batch is refused
    # with 404; each one is sent again on the one new session, and none runs twice.
    tool = _http_tool(http_server["url"])
    try:
        assert _number(await tool._call_tool("bump")) == 1
        http_server["process"].kill()
        http_server["process"].wait()
        http_server["process"] = _start_http(
            http_server["script"], http_server["port"], http_server["flag"]
        )
        results = await asyncio.gather(*(tool._call_tool("bump") for _ in range(3)))
        assert sorted(map(_number, results)) == [1, 2, 3]
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_an_unlisted_tool_whose_second_request_is_refused_runs_once(http_server):
    # The SDK lists the tools again after the reply of a tool it does not know. A 404 on that
    # listing reads like a refused call, but the tool has run: it must not be sent again.
    tool = _http_tool(http_server["url"])
    runs = Path(f"{http_server['flag']}.runs")
    try:
        assert _number(await tool._call_tool("bump")) == 1
        Path(f"{http_server['flag']}.lost").write_text("", encoding="utf-8")
        with pytest.raises(RuntimeError, match="Session terminated"):
            await tool._call_tool("hidden")
        assert runs.read_text(encoding="utf-8").splitlines() == ["hidden"]
    finally:
        await close_tool(tool)


_PAGED_STDIO = """
import sys

import anyio
import mcp.types as types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server

mode = sys.argv[1]
server = Server("paged")


def tool(number):
    return types.Tool(name=f"t{number}", description="", inputSchema={"type": "object"})


async def list_tools(request):
    # The server also asks itself, without a request, to check a call's arguments.
    cursor = request.params.cursor if request is not None and request.params else None
    if mode == "repeats-its-cursor":
        return types.ServerResult(types.ListToolsResult(tools=[tool(0)], nextCursor="more"))
    page = int(cursor or 0)
    more = str(page + 1) if page < 2 else None
    return types.ServerResult(types.ListToolsResult(tools=[tool(page)], nextCursor=more))


server.request_handlers[types.ListToolsRequest] = list_tools


@server.call_tool()
async def call(name, arguments):
    return [types.TextContent(type="text", text=f"ran {name}")]


async def main():
    async with stdio_server() as (read, write):
        await server.run(read, write, server.create_initialization_options())


anyio.run(main)
"""


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("mode", "listed"),
    [("three-pages", {"t0", "t1", "t2"}), ("repeats-its-cursor", set())],
)
async def test_a_real_server_with_paged_or_broken_listing_is_served(tmp_path, mode, listed):
    server = tmp_path / "paged_stdio.py"
    server.write_text(textwrap.dedent(_PAGED_STDIO))
    client = MCPStdioClient(
        command=sys.executable, args=[str(server), mode], tool_call_timeout=timedelta(seconds=20)
    )
    tool = MCPTool(client, "paged")
    try:
        assert await tool._call_tool("t0") == "ran t0"
        assert tool._hold_session().listed == listed
    finally:
        await close_tool(tool)


def _response(method: str, status: int, body: bytes) -> httpx.Response:
    request = httpx.Request(method, "https://example/mcp", content=body)
    return httpx.Response(status, request=request)


@pytest.mark.asyncio
async def test_only_a_tool_call_answered_404_is_recorded_as_refused():
    call = b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"bump"}}'
    listing = b'{"jsonrpc":"2.0","id":8,"method":"tools/list"}'
    prompt = b'{"jsonrpc":"2.0","id":9,"method":"prompts/get","params":{"name":"bump"}}'
    refused = RefusedToolCalls()
    for method, status, body in [
        ("POST", 200, call),  # answered
        ("POST", 500, call),  # failed, but not as an unknown session
        ("GET", 404, b""),  # the listening stream; the server may still serve the session
        ("DELETE", 404, b""),  # the closing request
        ("POST", 404, listing),  # another request of the session
        ("POST", 404, prompt),  # a request that names something else 'bump'
        ("POST", 404, b"not json"),
        ("POST", 404, b"[1, 2]"),
    ]:
        await refused.note(_response(method, status, body))
        assert not refused.take("bump"), (method, status, body)
    await refused.note(_response("POST", 404, call))
    assert not refused.take("other")
    assert refused.take("bump") and not refused.take("bump")  # one refusal vouches for one call


# --- failures the SDK drops: a reply that breaks off, a 404 to a reply, a hung server at close ----

_FRAGILE_HTTP = """
import json
import os
import sys

import anyio
import uvicorn
from mcp.server.fastmcp import Context, FastMCP

port, journal = int(sys.argv[1]), sys.argv[2]
mode, _, extra = sys.argv[3].partition("+")
app = FastMCP("fragile", json_response=mode == "json")
# With "+droplist", the reply to the first tools/list breaks off.
lists_to_drop = 1 if extra == "droplist" else 0


def note(what):
    with open(journal, "a") as runs:
        print(what, file=runs)


@app.tool()
def bump() -> str:
    note("bump")
    return "ok"


@app.tool()
async def slow(seconds: float) -> str:
    note("slow")
    await anyio.sleep(seconds)
    return "done"


@app.tool()
async def slow_broken(seconds: float) -> str:
    # Runs for a while; then the connection breaks while its reply is sent (see ``guarded``).
    note("slow_broken")
    await anyio.sleep(seconds)
    return "ok"


@app.tool()
def broken_reply() -> str:
    # Runs; then the connection breaks while its reply is sent (see ``guarded``).
    note("broken_reply")
    return "ok"


@app.tool()
async def ask_roots(ctx: Context) -> str:
    # Runs; then asks the client for its roots. The server forgets the session meanwhile, so the
    # client's reply is answered 404 (see ``guarded``) and this call never gets its answer.
    note("ask_roots")
    try:
        await ctx.session.list_roots()
    except Exception:
        pass
    return "ok"


inner = app.streamable_http_app()
forgotten = set()


async def guarded(scope, receive, send):
    if scope["type"] != "http" or scope["method"] != "POST":
        return await inner(scope, receive, send)
    body, more = b"", True
    while more:
        message = await receive()
        body += message.get("body", b"")
        more = message.get("more_body", False)
    request = json.loads(body)
    session = dict(scope["headers"]).get(b"mcp-session-id")
    if session in forgotten:
        await send({"type": "http.response.start", "status": 404, "headers": []})
        await send({"type": "http.response.body", "body": b"Session not found"})
        return
    name = request.get("params", {}).get("name") if request.get("method") == "tools/call" else None
    if name == "ask_roots":
        forgotten.add(session)
    replayed = False

    async def replay():
        nonlocal replayed
        if replayed:
            return await receive()
        replayed = True
        return {"type": "http.request", "body": body, "more_body": False}

    global lists_to_drop
    if request.get("method") == "tools/list" and lists_to_drop:
        lists_to_drop -= 1
        kind = b"application/json" if mode == "json" else b"text/event-stream"
        headers = [(b"content-type", kind), (b"content-length", b"100")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": b"", "more_body": True})
        raise RuntimeError("the connection breaks during the listing")
    if name in ("broken_reply", "slow_broken"):

        async def swallow(message):
            pass

        await inner(scope, replay, swallow)
        kind = b"application/json" if mode == "json" else b"text/event-stream"
        headers = [(b"content-type", kind), (b"content-length", b"100")]
        await send({"type": "http.response.start", "status": 200, "headers": headers})
        await send({"type": "http.response.body", "body": b"", "more_body": True})
        raise RuntimeError("the connection breaks after the tool ran")
    await inner(scope, replay, send)


uvicorn.run(guarded, host="127.0.0.1", port=port, log_level="critical")
"""


@pytest.fixture
def fragile_server(tmp_path, request):
    mode = getattr(request, "param", "sse")
    script = tmp_path / "fragile_http.py"
    script.write_text(textwrap.dedent(_FRAGILE_HTTP))
    journal = tmp_path / "journal"
    port = _free_port()
    process = subprocess.Popen(
        [sys.executable, str(script), str(port), str(journal), mode],
        stderr=subprocess.DEVNULL,
    )
    deadline = time.monotonic() + 20
    while True:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.2):
                break
        except OSError:
            assert time.monotonic() < deadline, "the MCP HTTP test server did not start"
            time.sleep(0.05)
    state = {"process": process, "url": f"http://127.0.0.1:{port}/mcp", "journal": journal}
    yield state
    os.kill(process.pid, signal.SIGCONT)
    process.kill()
    process.wait()


def _runs(server) -> list[str]:
    journal = server["journal"]
    return journal.read_text().splitlines() if journal.exists() else []


@pytest.mark.asyncio
@pytest.mark.parametrize("fragile_server", ["sse", "json"], indirect=True)
async def test_a_reply_that_breaks_off_fails_the_call_at_once_and_it_is_not_sent_again(
    fragile_server,
):
    # The SDK drops a failure after the reply's headers: without the watch the call waited for
    # its read timeout (20 s here).
    tool = _http_tool(fragile_server["url"])
    try:
        assert await tool._call_tool("bump") == "ok"
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="RemoteProtocolError"):
            await tool._call_tool("broken_reply")
        assert time.monotonic() - started < 5
        assert _runs(fragile_server).count("broken_reply") == 1
        assert await tool._call_tool("bump") == "ok"  # on a new session
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("fragile_server", ["sse", "json"], indirect=True)
async def test_a_server_that_dies_during_a_call_fails_it_at_once(fragile_server):
    tool = _http_tool(fragile_server["url"])
    try:
        assert await tool._call_tool("bump") == "ok"
        call = asyncio.create_task(tool._call_tool("slow", {"seconds": 30}))
        await _until(lambda: "slow" in _runs(fragile_server), 10)
        fragile_server["process"].kill()
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="RemoteProtocolError"):
            await call
        assert time.monotonic() - started < 5
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_a_404_to_the_clients_reply_fails_the_call_at_once_and_it_is_not_sent_again(
    fragile_server,
):
    tool = _http_tool(fragile_server["url"])
    try:
        assert await tool._call_tool("bump") == "ok"
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="no longer knows the session.*may have run"):
            await tool._call_tool("ask_roots")
        assert time.monotonic() - started < 5
        assert await tool._call_tool("bump") == "ok"  # on a new session
        assert _runs(fragile_server).count("ask_roots") == 1
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_closing_the_tool_under_a_hung_server_fails_the_call_and_returns_at_once(
    fragile_server,
):
    tool = _http_tool(fragile_server["url"])
    try:
        assert await tool._call_tool("bump") == "ok"
        call = asyncio.create_task(tool._call_tool("slow", {"seconds": 30}))
        await _until(lambda: "slow" in _runs(fragile_server), 10)
        os.kill(fragile_server["process"].pid, signal.SIGSTOP)
        started = time.monotonic()
        closing = asyncio.create_task(close_tool(tool))
        with pytest.raises(RuntimeError, match="was closed during the call"):
            await call
        assert time.monotonic() - started < 1
        await closing
        # The session's DELETE gets a short timeout; it was the tool-call timeout (20 s here).
        assert time.monotonic() - started < 5
    finally:
        os.kill(fragile_server["process"].pid, signal.SIGCONT)
        await close_tool(tool)


class _Body(httpx.AsyncByteStream):
    def __init__(self, *chunks: bytes | BaseException) -> None:
        self.chunks = chunks

    async def __aiter__(self):
        for chunk in self.chunks:
            if isinstance(chunk, BaseException):
                raise chunk
            yield chunk


async def _read_watched(watch: SessionWatch, response: httpx.Response) -> None:
    await watch._response(response)
    with pytest.raises(httpx.HTTPError):
        await response.aread()


@pytest.mark.asyncio
async def test_the_watch_reports_a_reply_that_breaks_off_unless_the_sdk_resumes_it():
    request = httpx.Request("POST", "https://example/mcp", content=b"{}")
    broken = httpx.RemoteProtocolError("peer closed connection")
    watch = SessionWatch()
    await _read_watched(watch, httpx.Response(200, request=request, stream=_Body(b": ", broken)))
    assert watch.failed.done() and watch.failed.result() is broken
    # A stream that sent an event id is resumed by the SDK with that id: it did not end.
    watch = SessionWatch()
    resumable = _Body(b"event: message\nid: 7\n", b"data: \n\n", broken)
    await _read_watched(watch, httpx.Response(200, request=request, stream=resumable))
    assert not watch.failed.done()
    # A late reply is the session's read timeout to report, as it always was.
    watch = SessionWatch()
    late = _Body(httpx.ReadTimeout("late"))
    await _read_watched(watch, httpx.Response(200, request=request, stream=late))
    assert not watch.failed.done()


@pytest.mark.asyncio
async def test_the_watch_reports_a_404_only_for_a_message_that_is_not_a_request():
    reply = b'{"jsonrpc":"2.0","id":0,"result":{"roots":[]}}'
    notice = b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":{}}'
    for method, status, body, ends in [
        ("POST", 404, _CALL, False),  # the SDK reports that request's 404 itself
        ("GET", 404, b"", False),  # the listening stream
        ("DELETE", 404, b"", False),  # the close
        ("POST", 500, reply, False),  # the SDK raises a 500 itself
        ("POST", 404, reply, True),  # the client's reply to the server's request
        ("POST", 404, notice, True),
    ]:
        watch = SessionWatch()
        await watch._response(_response(method, status, body))
        assert watch.failed.done() is ends, (method, status, body)
    assert "no longer knows the session" in str(watch.failed.result())


@pytest.mark.asyncio
async def test_the_watch_gives_the_close_a_short_timeout():
    watch = SessionWatch()
    delete = httpx.Request("DELETE", "https://example/mcp")
    post = httpx.Request("POST", "https://example/mcp", extensions={"timeout": {"read": 60}})
    for request in (delete, post):
        await watch._request(request)
    assert delete.extensions["timeout"]["read"] <= 5
    assert post.extensions["timeout"] == {"read": 60}


_CALL = b'{"jsonrpc":"2.0","id":7,"method":"tools/call","params":{"name":"bump"}}'


@pytest.mark.asyncio
async def test_a_failure_the_client_reports_fails_the_call_in_flight_at_once_and_is_not_retried():
    client = _Client()
    client.watched = True
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    session = client.sessions[-1]
    client.script.append("hang")
    call = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: session.calls == 2)
    started = time.monotonic()
    session.nooa_failed.set_result(httpx.RemoteProtocolError("the reply broke off"))
    with pytest.raises(RuntimeError, match="the reply broke off"):
        await call
    assert time.monotonic() - started < 1
    assert client.opened == 1  # not sent again on a new session
    assert await tool._call_tool("bump") == "bump:1"
    await close_tool(tool)


# --- round 6: an opening that breaks off, a timeout's POST, a cancelled call still in flight ----


@pytest.mark.asyncio
async def test_a_listing_whose_reply_broke_off_at_open_sends_the_call_on_a_new_session_at_once():
    # The SDK drops the broken listing; the call waited for its whole read timeout before.
    client = _Client()
    client.pages = [["bump"]]
    client.watched = True
    client.list_hangs = 1
    tool = _tool(client)
    call = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.sessions)
    started = time.monotonic()
    client.sessions[0].nooa_failed.set_result(httpx.RemoteProtocolError("the reply broke off"))
    assert await asyncio.wait_for(call, 5) == "bump:1"
    assert time.monotonic() - started < 1
    assert client.opened == 2 and client.sessions[0].calls == 0  # never sent on the first one
    await close_tool(tool)


@pytest.mark.asyncio
async def test_an_opening_that_breaks_off_twice_fails_the_call_and_sends_nothing():
    client = _Client()
    client.pages = [["bump"]]
    client.watched = True
    client.list_hangs = 2
    tool = _tool(client)
    call = asyncio.create_task(tool._call_tool("bump"))
    for index in range(2):
        await _until(lambda opened=index + 1: len(client.sessions) >= opened)
        client.sessions[index].nooa_failed.set_result(httpx.RemoteProtocolError("broke off"))
    with pytest.raises(RuntimeError, match="failed while it opened.*broke off"):
        await asyncio.wait_for(call, 5)
    assert client.opened == 2 and all(session.calls == 0 for session in client.sessions)
    assert await tool._call_tool("bump") == "bump:1"  # the next call tries again
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_cancelled_call_still_in_flight_counts_as_overlapping_until_its_request_ends():
    client = _Client()
    client.linger = asyncio.Event()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return True

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    cancelled = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.sessions[0].calls == 2)
    cancelled.cancel()
    await asyncio.gather(cancelled, return_exceptions=True)
    # Its request is still in flight, so the server may run it yet. A transport failure (here
    # a 401, perhaps on that request) under the next call may concern it: nothing is sent again.
    client.script.append("hang")
    lone = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.sessions[0].calls == 3)
    client.break_transport(_http_401())
    with pytest.raises(RuntimeError, match="may have run"):
        await asyncio.wait_for(lone, 5)
    assert refreshed == [] and client.sessions[-1].calls == 3
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_cancelled_call_stops_counting_once_the_transport_has_no_request_in_flight():
    client = _Client()
    client.linger = asyncio.Event()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    cancelled = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.sessions[0].calls == 2)
    cancelled.cancel()
    await asyncio.gather(cancelled, return_exceptions=True)
    held = tool._hold_session()
    assert held.lingering == 1 and held.overlap >= 1
    client.linger.set()
    await _until(lambda: client.sessions[0].in_flight == 0)
    assert await tool._call_tool("bump") == "bump:3"
    assert held.lingering == 0 and held.overlap == 0
    await close_tool(tool)


@pytest.mark.asyncio
async def test_the_watch_waits_longer_for_a_requests_reply_than_the_call_does():
    # httpx's read timeout on a JSON reply fired with the SDK's, on the POST of the call that
    # timed out, and ended the transport with every sibling in flight on it.
    watch = SessionWatch(5.0)
    post = httpx.Request(
        "POST", "https://example/mcp", content=_CALL, extensions={"timeout": {"read": 5.0}}
    )
    notice = httpx.Request(
        "POST", "https://example/mcp", content=b'{"jsonrpc":"2.0","method":"notifications/x"}'
    )
    notice.extensions["timeout"] = {"read": 5.0}
    for request in (post, notice):
        await watch._request(request)
    assert post.extensions["timeout"]["read"] == post_read_timeout(5.0) > 2 * 5.0
    assert notice.extensions["timeout"] == {"read": 5.0}


@pytest.mark.asyncio
async def test_the_watch_counts_the_requests_whose_post_has_not_ended():
    watch = SessionWatch()
    first = httpx.Request("POST", "https://example/mcp", content=_CALL)
    second = httpx.Request("POST", "https://example/mcp", content=_CALL)
    notice = httpx.Request("POST", "https://example/mcp", content=b'{"method":"notifications/x"}')
    for request in (first, second, notice):
        await watch._request(request)
    assert watch.requests_in_flight() == 2
    answered = httpx.Response(200, request=first, stream=_Body(b"data: {}\n\n"))
    await watch._response(answered)
    assert watch.requests_in_flight() == 2  # the reply is still being read
    await answered.aread()
    await answered.aclose()
    assert watch.requests_in_flight() == 1
    await watch._response(httpx.Response(500, request=second))
    assert watch.requests_in_flight() == 0


@pytest.mark.asyncio
async def test_the_watch_reports_a_reply_that_breaks_off_inside_the_event_that_carries_an_id():
    # The SDK takes an event's id only once the event is complete: nothing to resume from.
    request = httpx.Request("POST", "https://example/mcp", content=b"{}")
    broken = httpx.RemoteProtocolError("peer closed connection")
    watch = SessionWatch()
    partial = _Body(b"event: message\nid: 7\ndata: {", broken)
    await _read_watched(watch, httpx.Response(200, request=request, stream=partial))
    assert watch.failed.done() and watch.failed.result() is broken
    watch = SessionWatch()
    complete = _Body(b"event: message\r\nid: 7\r\ndata: {}\r\n\r\n", broken)
    await _read_watched(watch, httpx.Response(200, request=request, stream=complete))
    assert not watch.failed.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("fragile_server", ["sse+droplist", "json+droplist"], indirect=True)
async def test_a_real_listing_that_breaks_off_at_open_does_not_hold_the_call(fragile_server):
    tool = _http_tool(fragile_server["url"])
    try:
        started = time.monotonic()
        assert await tool._call_tool("bump") == "ok"  # on a second session
        assert time.monotonic() - started < 5  # the read timeout is 20 s
        assert _runs(fragile_server).count("bump") == 1
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("fragile_server", ["sse", "json"], indirect=True)
async def test_a_real_call_that_times_out_leaves_a_sibling_in_flight_to_finish(fragile_server):
    tool = MCPTool(
        MCPStreamableHTTPClient(url=fragile_server["url"], tool_call_timeout=timedelta(seconds=2)),
        "fragile",
    )
    try:
        assert await tool._call_tool("bump") == "ok"
        late = asyncio.create_task(tool._call_tool("slow", {"seconds": 30}))
        await asyncio.sleep(1)
        sibling = asyncio.create_task(tool._call_tool("slow", {"seconds": 1.5}))
        with pytest.raises(RuntimeError, match="Timed out"):
            await late
        assert await sibling == "done"  # due 0.5 s after the other call timed out
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("fragile_server", ["json"], indirect=True)
async def test_a_real_cancelled_call_that_later_fails_the_transport_makes_the_next_say_may_have_run(
    fragile_server,
):
    tool = _http_tool(fragile_server["url"])
    try:
        assert await tool._call_tool("bump") == "ok"
        cancelled = asyncio.create_task(tool._call_tool("slow_broken", {"seconds": 1.5}))
        await _until(lambda: "slow_broken" in _runs(fragile_server), 10)
        cancelled.cancel()
        await asyncio.gather(cancelled, return_exceptions=True)
        with pytest.raises(RuntimeError, match="may have run"):
            await tool._call_tool("slow", {"seconds": 5})
        assert _runs(fragile_server).count("slow") == 1  # and it was not sent again
    finally:
        await close_tool(tool)
