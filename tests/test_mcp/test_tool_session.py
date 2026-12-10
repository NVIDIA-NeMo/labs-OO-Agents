# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An MCPTool keeps one session open for its calls, and replaces a session that fails.

The first part uses a fake client that behaves as the MCP SDK does where it matters: a closed
session refuses calls, and a transport failure reaches the task that owns the session, not the
call in flight. The second part runs real stdio and streamable-HTTP servers.
"""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import copy
import gc
import json
import os
import signal
import socket
import subprocess
import sys
import textwrap
import threading
import time
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import anyio
import httpx2
import pytest
from mcp import ClientSession
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CONNECTION_CLOSED,
    INTERNAL_ERROR,
    INVALID_REQUEST,
    PARSE_ERROR,
    REQUEST_TIMEOUT,
    CancelledNotification,
    CancelledNotificationParams,
    ErrorData,
    JSONRPCError,
    jsonrpc_message_adapter,
)
from pydantic import ValidationError

from nooa.mcp import client as client_module
from nooa.mcp import close_tool, release_tool
from nooa.mcp import tool as tool_module
from nooa.mcp.client import (
    NOTIFICATION_TIMEOUT_SECONDS,
    MCPStdioClient,
    MCPStreamableHTTPClient,
    SessionExpired,
    SessionOpenFailed,
    SessionOpenRefused,
    SessionWatch,
    _sent,
    post_read_timeout,
)
from nooa.mcp.tool import MCPCallNotSent, MCPTool, _breaks_session, _describe_exception, _refused

# --- a fake client with the SDK's failure behaviour ---------------------------------------------
#
# The tool's sessions live on its owner's thread and event loop (``_SessionOwner``), so what a
# test sets for the fake client to see, and the other way round, crosses threads: ``_Gate`` and
# ``_fail_session`` instead of ``asyncio.Event`` and ``Future.set_result``.


class _Gate:
    """An event that any thread may set and any event loop may wait for."""

    def __init__(self) -> None:
        self._set = False
        self._lock = threading.Lock()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []

    def is_set(self) -> bool:
        return self._set

    def set(self) -> None:
        with self._lock:
            self._set = True
            waiters, self._waiters = self._waiters, []
        for loop, future in waiters:
            # Its loop may close at any time (an owner's ends once its close is answered).
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(lambda f=future: f.done() or f.set_result(None))

    async def wait(self) -> bool:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._set:
                return True
            future = loop.create_future()
            self._waiters.append((loop, future))
        try:
            await future
        finally:
            with self._lock, contextlib.suppress(ValueError):
                self._waiters.remove((loop, future))  # a cancelled waiter waits no more
        return True


def _fail_session(session, error: BaseException) -> None:
    """Report ``error`` on ``session``'s watch, as its client does on the owner's loop."""
    failed = session.nooa_failed
    failed.get_loop().call_soon_threadsafe(failed.set_result, error)


def _owner(tool):
    return tool._session_owner


class _Session:
    def __init__(self, client: _Client) -> None:
        self.client = client
        self.closed = False
        self.gone = False  # its connection closed: the SDK fails every request at once
        self.calls = 0

    async def send_request(self, write_failure=None):
        # What the SDK's send_request raises when the write of the request fails: "Connection
        # closed", with the stream's error as its context.
        if write_failure is not None:
            try:
                raise write_failure
            except (anyio.ClosedResourceError, anyio.BrokenResourceError):
                raise MCPError(CONNECTION_CLOSED, "Connection closed")  # noqa: B904

    async def send_ping(self):
        if self.closed or self.gone:
            raise MCPError(CONNECTION_CLOSED, "Connection closed")

    async def call_tool(self, name, args):
        if self.closed:
            await self.send_request(anyio.ClosedResourceError())  # a closed stream: not written
        self.calls += 1
        number = self.calls
        step = self.client.script.pop(0) if self.client.script else None
        if isinstance(step, anyio.BrokenResourceError):
            self.gone = True
            await self.send_request(step)  # the stream's other end is gone
        if step == "timed-out":  # the SDK gave up on the call after its whole timeout
            self.client.tool_call_timeout = timedelta(seconds=0.05)
            await asyncio.sleep(0.05)
            raise MCPError(REQUEST_TIMEOUT, "Request 'tools/call' timed out")
        if step == "connection-closed":  # the connection ended under the call
            self.gone = True
            raise MCPError(CONNECTION_CLOSED, "Connection closed")
        if isinstance(step, BaseException):
            raise step
        if isinstance(step, tuple):  # (gate, error): fail once the gate opens
            gate, error = step
            await gate.wait()
            raise error
        if isinstance(step, (asyncio.Event, _Gate)):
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


class _Client:
    """Counts sessions opened and still open; ``script`` says what the next calls do."""

    def __init__(self) -> None:
        self.opened = 0
        self.open_now = 0
        self.script: list[object] = []
        self.gate: asyncio.Event | None = None  # when set, opening waits for it
        self.refuse_opening = 0
        # How many of the next openings fail as one whose reply broke off (``SessionOpenFailed``).
        self.open_breaks = 0
        self.cancelled = 0
        self.sessions: list[_Session] = []
        # When set, each session carries ``nooa_failed``, as one ``SessionWatch`` watches does.
        self.watched = False
        self.transports: list[asyncio.Future] = []
        self.tasks: list[tuple[asyncio.Task, asyncio.Task]] = []
        self.session_class = _Session

    @asynccontextmanager
    async def connect_to_server(self):
        entered = asyncio.current_task()
        if self.gate is not None:
            await self.gate.wait()
        if self.refuse_opening:
            self.refuse_opening -= 1
            raise ConnectionRefusedError("nothing listens there")
        if self.open_breaks:
            self.open_breaks -= 1
            self.opened += 1
            raise SessionOpenFailed("the MCP session failed while it opened: the reply broke off")
        session = self.session_class(self)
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
        transport = self.transports[-1]
        transport.get_loop().call_soon_threadsafe(transport.set_result, error)


async def _until(condition, seconds: float = 2.0) -> None:
    """Wait until ``condition()`` holds; fail the test when it does not within ``seconds``."""
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition not reached"
        await asyncio.sleep(0.005)


def _tool(client, **kwargs) -> MCPTool:
    return MCPTool(client, "server", **kwargs)


def _answer(code: int, message: str) -> MCPError:
    return MCPError.from_error_data(ErrorData(code=code, message=message))


def _http_401() -> httpx2.HTTPStatusError:
    request = httpx2.Request("POST", "https://example/mcp")
    return httpx2.HTTPStatusError(
        "401", request=request, response=httpx2.Response(401, request=request)
    )


async def _seen(watch: SessionWatch, response: httpx2.Response) -> httpx2.Response:
    """What ``watch`` makes of ``response``, as its client's ``send`` shows it the answer."""
    return await watch._response(response, _sent(response.request))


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
    # Closed for good: a later call fails at once, opening no session.
    with pytest.raises(RuntimeError, match=r"was not sent \(the server was disconnected\)"):
        await tool._call_tool("bump")
    assert (client.opened, client.open_now) == (1, 0)


@pytest.mark.asyncio
async def test_concurrent_first_calls_open_one_session():
    client = _Client()
    client.gate = _Gate()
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
    client.gate = _Gate()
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
    client.gate = _Gate()
    tool = _tool(client)
    only = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.gate._waiters)  # the opening waits
    only.cancel()
    with pytest.raises(asyncio.CancelledError):
        await only
    await _until(lambda: _owner(tool).state != "opening")  # the owner took the cancel
    client.gate.set()
    await asyncio.sleep(0.01)
    assert (client.opened, client.open_now) == (0, 0)  # the opening was abandoned
    assert await tool._call_tool("bump") == "bump:1"
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_cancelled_in_flight_keeps_the_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    slow = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.sessions[0].calls == 2)  # in flight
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
        "timed-out",
        "connection-closed",
        # The SDK's parse error and "Server returned an error response" are no longer told from a
        # server's answer by their words: they keep the session (see the test below).
        ConnectionResetError("peer reset the connection"),
        httpx2.HTTPStatusError(
            "500",
            request=httpx2.Request("POST", "https://example/mcp"),
            response=httpx2.Response(500, request=httpx2.Request("POST", "https://example/mcp")),
        ),
        httpx2.ReadError("the connection broke"),
    ],
    ids=[
        "timeout",
        "connection-closed",
        "connection-error",
        "http-500",
        "transport-error",
    ],
)
async def test_a_session_that_stopped_answering_is_replaced_and_the_call_is_not_repeated(failure):
    # The SDK reports some as MCPError, like a server's own answer. The tool may have run, so the
    # call fails once, saying so; the next call must not go to the same stuck or dead session.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(failure)
    with pytest.raises(
        RuntimeError, match="failed .*its outcome is unknown, so it was not repeated"
    ) as error:
        await tool._call_tool("bump")
    assert error.value.__cause__ is not None
    assert client.sessions[0].calls == 2  # not sent a second time
    assert await tool._call_tool("bump") == "bump:1"  # a new session
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


class _LosesSessions(_Session):
    """Its client's watch reports the session lost (``SessionExpired``, an HTTP 404 to a request
    that carried the session's id) under the first ``client.lose`` calls."""

    async def call_tool(self, name, args):
        if self.client.lose:
            self.client.lose -= 1
            self.calls += 1
            self.nooa_failed.set_result(
                SessionExpired("the MCP server no longer knows the session")
            )
            raise _answer(INVALID_REQUEST, "Session terminated")
        return await super().call_tool(name, args)


def _losing_tool(lose: int, read_only: set[str]) -> tuple[_Client, MCPTool]:
    client = _Client()
    client.watched, client.lose, client.session_class = True, lose, _LosesSessions
    tool = _tool(client)
    tool._tool_read_only = frozenset(read_only)  # what tools/list said (``readOnlyHint``)
    return client, tool


@pytest.mark.asyncio
async def test_a_read_only_call_whose_session_the_server_lost_is_resent_once_on_a_new_session():
    # Rule 3 (b): HTTP 404 under a stateful session, and the server marked the tool read-only.
    client, tool = _losing_tool(1, {"bump"})
    assert await asyncio.wait_for(tool._call_tool("bump"), 5) == "bump:1"
    assert client.opened == 2 and [s.calls for s in client.sessions] == [1, 1]
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_read_only_call_whose_session_the_server_lost_twice_fails_outcome_unknown():
    client, tool = _losing_tool(2, {"bump"})
    with pytest.raises(RuntimeError, match="no longer knows the session.*its outcome is unknown"):
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    assert client.opened == 2 and [s.calls for s in client.sessions] == [1, 1]  # resent once
    assert await asyncio.wait_for(tool._call_tool("bump"), 5) == "bump:1"  # a new session
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize("read_only", [{"other"}, set()], ids=["not-read-only", "no-annotations"])
async def test_a_call_not_marked_read_only_whose_session_the_server_lost_is_not_resent(read_only):
    # Rule 3 (c): a 404 under a tool the server did not mark read-only: it may have run.
    client, tool = _losing_tool(1, read_only)
    with pytest.raises(RuntimeError) as raised:
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    assert str(raised.value) == (
        "MCP server 'server': the call to 'bump' failed (SessionExpired: the MCP server no longer "
        "knows the session); its outcome is unknown, so it was not repeated. Check whether it "
        "took effect before calling it again."
    )
    assert client.opened == 1
    assert await asyncio.wait_for(tool._call_tool("bump"), 5) == "bump:1"
    assert client.opened == 2
    await close_tool(tool)


def test_the_tool_list_read_only_hint_marks_a_tool_read_only():
    from mcp.types import Tool, ToolAnnotations

    from nooa.mcp.tool import _create_tool_instance

    tools = [
        Tool(
            name="look",
            inputSchema={"type": "object"},
            annotations=ToolAnnotations(readOnlyHint=True),
        ),
        Tool(
            name="poke",
            inputSchema={"type": "object"},
            annotations=ToolAnnotations(readOnlyHint=False),
        ),
        Tool(name="bare", inputSchema={"type": "object"}),
    ]
    tool = _create_tool_instance("server", _Client(), SimpleNamespace(tools=tools))
    assert tool._tool_read_only == frozenset({"look"})


@pytest.mark.asyncio
@pytest.mark.parametrize("code", [INVALID_REQUEST, 32600, INTERNAL_ERROR])
async def test_the_words_session_terminated_alone_are_a_server_answer(code):
    # Only the client's watch (an HTTP 404 to a request with the session's id) says the server
    # lost the session; the SDK's words alone keep it, whatever the code.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(_answer(code, "Session terminated"))
    with pytest.raises(RuntimeError, match="Session terminated.*its outcome is unknown"):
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
    release = _Gate()
    client.script += [release, "timed-out"]
    sibling = asyncio.ensure_future(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError, match="timed out"):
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
    client.script += ["hang", "timed-out"]
    sibling = asyncio.ensure_future(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    with pytest.raises(RuntimeError, match="timed out"):
        await tool._call_tool("bump")
    await close_tool(tool)
    assert client.open_now == 0
    with pytest.raises(RuntimeError, match="closed during the call"):
        await sibling


@pytest.mark.asyncio
async def test_calls_sent_together_to_a_session_that_died_while_idle_are_not_sent_again():
    # Fire and forget: a call handed to a session is not sent again, even when the session had
    # died while idle (a write to a closed stream). The next call opens a new session.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.sessions[0].closed = True
    results = await asyncio.gather(
        tool._call_tool("bump"), tool._call_tool("bump"), return_exceptions=True
    )
    # The two are submitted one after the other: the second may reach the old session, or come
    # after it was dropped and open the replacement. Neither is sent again.
    unknown = [r for r in results if "its outcome is unknown" in str(r)]
    ran = [r for r in results if not isinstance(r, BaseException)]
    assert unknown and ran in ([], ["bump:1"]), results
    assert client.opened == 1 + len(ran)
    assert await tool._call_tool("bump") == f"bump:{1 + len(ran)}"  # the replacement session
    assert client.opened == 2
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_write_that_broke_is_not_sent_again_and_the_next_call_opens_a_new_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(anyio.BrokenResourceError())  # the stream's other end is gone
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await tool._call_tool("bump")
    assert client.opened == 1
    assert await tool._call_tool("bump") == "bump:1"
    assert client.opened == 2
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_write_that_breaks_after_the_call_was_sent_is_not_sent_again():
    # The SDK's call_tool lists the tools after the reply when it has not cached them: a write
    # that finds the stream closed there comes after the call ran, not before it was sent.
    class _ListingSession(_Session):
        async def send_request(self, method):
            if self.closed or method in self.client.closed_at:
                raise anyio.ClosedResourceError
            if method == "tools/call":
                self.client.runs += 1

        async def call_tool(self, name, args):
            await self.send_request("tools/call")
            await self.send_request("tools/list")  # _validate_tool_result

            class _Result:
                content = [type("Text", (), {"text": f"{name}:ok"})()]

            return _Result()

    client = _Client()
    client.session_class = _ListingSession
    client.runs, client.closed_at = 0, {"tools/list"}
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await tool._call_tool("bump")
    assert (client.runs, client.opened) == (1, 1)  # it ran once and was not sent again
    # A write of the call's own request that finds the stream closed: not sent again either.
    client.closed_at = {"tools/call"}
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await tool._call_tool("bump")  # on a new session: the first one broke
    assert (client.runs, client.opened) == (1, 2)
    client.closed_at = set()
    assert await tool._call_tool("bump") == "bump:ok"
    await close_tool(tool)


@pytest.mark.asyncio
async def test_callers_waiting_on_one_opening_refused_with_401_share_one_refresh():
    # Each refresh built a new client, and the next caller's session replaced the session an
    # earlier caller had just sent its call on: healthy calls failed "may have run".
    class _Refused(_Client):
        @asynccontextmanager
        async def connect_to_server(self):
            await self.gate.wait()
            raise _http_401()
            yield

    refused = _Refused()
    refused.gate = _Gate()
    rebuilt: list[_Client] = []
    release = _Gate()
    tool = _tool(refused, refresh_ctx={"server_url": "https://example/mcp"})

    async def refresh():
        await asyncio.sleep(0.01 * (len(rebuilt) + 1))  # network round trips
        client = _Client()
        client.script = [release, release, release]  # the calls stay in flight a while
        rebuilt.append(client)
        return client

    tool._refresh_access_token = refresh
    calls = [asyncio.create_task(tool._call_tool("bump")) for _ in range(3)]
    await asyncio.sleep(0.01)
    refused.gate.set()
    await _until(lambda: rebuilt and rebuilt[0].sessions and rebuilt[0].sessions[0].calls == 3)
    release.set()
    assert sorted(await asyncio.gather(*calls)) == ["bump:1", "bump:2", "bump:3"]
    assert len(rebuilt) == 1 and rebuilt[0].opened == 1
    await close_tool(tool)


class _RefusedAfterGate(_Client):
    """Refuses every opening with HTTP 401 once ``gate`` is set."""

    @asynccontextmanager
    async def connect_to_server(self):
        self.opened += 1
        await self.gate.wait()
        raise _http_401()
        yield


@pytest.mark.asyncio
async def test_a_call_that_starts_while_a_refresh_runs_waits_for_it_and_uses_the_new_client():
    # It opened on the old client, was refused too, and refreshed once more: a second new
    # client and a second session.
    refused = _RefusedAfterGate()
    refused.gate = _Gate()
    refused.gate.set()
    rebuilt: list[_Client] = []
    refreshing, finish = _Gate(), _Gate()
    tool = _tool(refused, refresh_ctx={"server_url": "https://example/mcp"})

    async def refresh():
        refreshing.set()
        await finish.wait()
        client = _Client()
        rebuilt.append(client)
        return client

    tool._refresh_access_token = refresh
    first = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.wait_for(refreshing.wait(), 2)
    late = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.05)
    assert refused.opened == 1  # the late call did not open on the old client
    finish.set()
    assert sorted(await asyncio.gather(first, late)) == ["bump:1", "bump:2"]
    assert len(rebuilt) == 1 and rebuilt[0].opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_an_opening_refused_after_the_client_was_replaced_opens_on_the_new_one_unrefreshed():
    # The token was refreshed while this opening ran (for example on another event loop).
    refused = _RefusedAfterGate()
    refused.gate = _Gate()
    refreshes = 0
    tool = _tool(refused, refresh_ctx={"server_url": "https://example/mcp"})

    async def refresh():
        nonlocal refreshes
        refreshes += 1
        return None

    tool._refresh_access_token = refresh
    call = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: refused.opened == 1)
    new = _Client()
    tool._client = new
    refused.gate.set()
    assert await asyncio.wait_for(call, 2) == "bump:1"
    assert refreshes == 0 and new.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_callers_waiting_on_an_opening_whose_client_was_replaced_open_on_the_new_client():
    # The next caller replaced the opening on the old client: its owner was cancelled and the
    # callers waiting on it failed with "closed while it opened", though nothing was sent.
    old, new = _Client(), _Client()
    old.gate = _Gate()  # the opening hangs
    tool = _tool(old)
    waiting = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: _owner(tool).state == "opening")
    tool._client = new  # what a token refresh does
    later = await tool._call_tool("bump")
    # The queued call goes first, both on the new client's one session.
    assert (await asyncio.wait_for(waiting, 2), later) == ("bump:1", "bump:2")
    assert old.opened == 0 and new.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_whose_session_is_replaced_each_time_says_it_was_not_sent():
    # Each session's client is replaced as the session opens (a token refresh each time): the
    # call is never sent on a session whose client is no longer the tool's.
    clients: list[_Client] = []

    class _ReplacedAsItOpens(_Client):
        @asynccontextmanager
        async def connect_to_server(self):
            async with super().connect_to_server() as session:
                client = _ReplacedAsItOpens()
                clients.append(client)
                tool._client = client
                yield session

    first = _ReplacedAsItOpens()
    tool = _tool(first)
    with pytest.raises(RuntimeError, match="was not sent.*client was replaced twice"):
        await asyncio.wait_for(tool._call_tool("bump"), 2)
    assert not any(session.calls for client in [first, *clients] for session in client.sessions)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_that_waited_for_a_refresh_that_failed_fails_at_once_as_the_opening_did():
    # It opened on the old client, was refused again and refreshed once more: twice the wait.
    refused = _RefusedAfterGate()
    refused.gate = _Gate()
    refused.gate.set()
    refreshes = 0
    refreshing, finish = _Gate(), _Gate()
    tool = _tool(refused, refresh_ctx={"server_url": "https://example/mcp"})

    async def refresh():
        nonlocal refreshes
        refreshes += 1
        refreshing.set()
        await finish.wait()
        return None

    tool._refresh_access_token = refresh
    first = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.wait_for(refreshing.wait(), 2)
    late = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.05)
    finish.set()
    for call in (first, late):
        with pytest.raises(RuntimeError, match="401 Unauthorized"):
            await asyncio.wait_for(call, 2)
    assert refreshes == 1 and refused.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_replaced_client_leaves_the_calls_in_flight_on_the_old_session_to_finish():
    old, new = _Client(), _Client()
    gate = _Gate()
    old.script = [gate]
    tool = _tool(old)
    in_flight = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: old.sessions and old.sessions[0].calls == 1)
    tool._client = new  # what a token refresh does
    assert await tool._call_tool("bump") == "bump:1"
    assert not in_flight.done() and old.open_now == 1
    gate.set()
    assert await in_flight == "bump:1"
    await _until(lambda: old.open_now == 0)  # closed after its last call
    assert new.open_now == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_the_only_caller_cancelled_while_the_session_opens_returns_before_the_teardown():
    # A stdio teardown waits for the process; the cancelled caller does not wait for it.
    class _SlowTeardown(_Client):
        torn_down = False
        entered = False

        @asynccontextmanager
        async def connect_to_server(self):
            self.entered = True
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                await asyncio.sleep(0.5)
                self.torn_down = True
                raise
            yield

    client = _SlowTeardown()
    tool = _tool(client)
    only = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.entered)  # the opening runs
    only.cancel()
    started = time.monotonic()
    with pytest.raises(asyncio.CancelledError):
        await only
    assert time.monotonic() - started < 0.25
    assert not client.torn_down
    await _until(lambda: client.torn_down)  # the opening still stops, in the background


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
async def test_a_sent_call_whose_session_died_is_not_resent_and_the_next_call_opens_a_new_one():
    # Rule (a): the session died (the server process went away; nothing had noticed yet). The
    # call handed to it is not resent: its outcome is unknown. The next call opens a new session.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.sessions[0].closed = True
    with pytest.raises(RuntimeError) as raised:
        await tool._call_tool("bump")
    assert str(raised.value) == (
        "MCP server 'server': the call to 'bump' failed (MCPError: Connection closed); its "
        "outcome is unknown, so it was not repeated. Check whether it took effect before calling "
        "it again."
    )
    assert client.opened == 1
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
async def test_a_401_under_a_held_session_fails_the_call_and_does_not_send_it_again():
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return tool._client

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    call = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(_http_401())  # raised in the session's owner, as the SDK does
    with pytest.raises(RuntimeError, match=r"HTTP 401.*its outcome is unknown"):
        await asyncio.wait_for(call, 5)
    assert refreshed == [] and client.sessions[0].calls == 2 and client.opened == 1
    assert await tool._call_tool("bump") == "bump:1"  # the next call: a new session
    assert (client.opened, client.open_now) == (2, 1)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_401_with_several_calls_in_flight_sends_none_of_them_again():
    # The transport failed on one request; the others were accepted and may be running on the
    # server. Which is which cannot be told, so no call is repeated, none refreshes the token, and
    # none is "refused": each may have run.
    client = _Client()
    tool = _tool(client, refresh_ctx={"server_url": "https://example/mcp"})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        return tool._client

    tool._refresh_access_token = refresh
    assert await tool._call_tool("bump") == "bump:1"
    client.script.extend(["hang", "hang"])
    first = asyncio.create_task(tool._call_tool("bump"))
    second = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.01)
    client.break_transport(_http_401())
    for call in (first, second):
        with pytest.raises(RuntimeError, match=r"HTTP 401.*its outcome is unknown"):
            await asyncio.wait_for(call, 5)
    assert refreshed == []
    assert client.sessions[0].calls == 3 and client.opened == 1  # nothing was sent twice
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        _answer(-32000, "database query timed out"),
        _answer(-32000, "upstream gateway: Session terminated by peer"),
        _answer(-32603, "Connection closed"),
        _answer(-32000, "internal server error"),
        _answer(REQUEST_TIMEOUT, "the upstream service did not answer"),
        _answer(PARSE_ERROR, "Parse error"),
        _answer(INTERNAL_ERROR, "Server returned an error: quota"),
        # The SDK's own codes, with words that only start like the SDK's fixed messages.
        _answer(REQUEST_TIMEOUT, "Request timed out waiting for the upstream API"),
        _answer(REQUEST_TIMEOUT, "Timed out talking to the database"),
        _answer(CONNECTION_CLOSED, "Connection closed by upstream database"),
        _answer(CONNECTION_CLOSED, "SSE stream of the upstream service closed"),
        _answer(INTERNAL_ERROR, "Server returned an error response from the backend"),
        _answer(INVALID_REQUEST, "Unexpected content type in the tool's arguments"),
    ],
    ids=[
        "timed-out-text",
        "session-terminated-text",
        "connection-closed-text",
        "generic-code",
        "timeout-code-from-the-server",
        "parse-error-from-the-server",
        "internal-error-from-the-server",
        "request-timed-out-upstream",
        "timed-out-database",
        "connection-closed-upstream",
        "sse-stream-upstream",
        "error-response-from-backend",
        "unexpected-content-type-in-arguments",
    ],
)
async def test_a_server_answer_that_only_resembles_a_dead_session_keeps_the_session(answer):
    # -32000 is JSON-RPC's generic "server error", and servers word their errors freely. A
    # server's answer keeps the session whatever its code: even the codes the SDK uses for a
    # closed connection and a timeout (the session still answers a ping; the call did not take
    # its whole timeout).
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append(answer)
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await tool._call_tool("bump")
    assert await tool._call_tool("bump") == "bump:3"
    assert client.opened == 1  # and no second attempt of the failed call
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
    release_tool(tool)  # what the owner does when it disconnects the server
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
        tools=[Tool(name="_call_tool", description="x", inputSchema={"type": "object"})]
    )
    with pytest.raises(ValueError, match="reserved method name"):
        _create_tool_instance("server", _Client(), listed)


@pytest.mark.asyncio
async def test_closing_the_tool_while_its_session_opens_fails_every_caller_waiting_for_it():
    client = _Client()
    client.gate = _Gate()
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
    release_tool(tool)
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
    with pytest.raises(RuntimeError, match=r"was not sent \(the server was disconnected\)"):
        await tool._call_tool("bump")
    assert client.opened == 1


@pytest.mark.asyncio
async def test_replaced_sessions_do_not_accumulate():
    client = _Client()
    tool = _tool(client)
    for _ in range(30):
        assert await tool._call_tool("bump") == "bump:1"
        client.script.append("connection-closed")
        with pytest.raises(RuntimeError):
            await tool._call_tool("bump")
    # The owner does not keep the sessions it replaced.
    await _until(lambda: client.open_now == 0 and not _owner(tool)._conns)
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_shallow_copy_of_a_tool_shares_its_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    shallow = copy.copy(tool)
    assert shallow._session_owner is tool._session_owner
    assert await shallow._call_tool("bump") == "bump:2"  # the original's session
    assert await tool._call_tool("bump") == "bump:3"
    assert client.opened == 1
    del tool
    gc.collect()
    assert await shallow._call_tool("bump") == "bump:4"  # dropping one user keeps it open
    await close_tool(shallow)
    assert client.open_now == 0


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
    assert await deep._call_tool("bump") == "bump:1"
    await close_tool(deep)
    await close_tool(tool)


def test_calls_from_successive_event_loops_share_one_session():
    client = _Client()
    tool = _tool(client)
    # The session belongs to the tool's owner, not to the loop of the call that opened it.
    assert asyncio.run(tool._call_tool("bump")) == "bump:1"
    assert asyncio.run(tool._call_tool("bump")) == "bump:2"
    assert (client.opened, client.open_now) == (1, 1)
    asyncio.run(close_tool(tool))
    assert client.open_now == 0


def test_a_callers_loop_that_closes_leaves_the_session_usable():
    client = _Client()
    tool = _tool(client)
    loop = asyncio.new_event_loop()
    assert loop.run_until_complete(tool._call_tool("bump")) == "bump:1"
    loop.close()  # without closing anything: the session is not the loop's
    assert asyncio.run(tool._call_tool("bump")) == "bump:2"
    asyncio.run(close_tool(tool))
    assert (client.opened, client.open_now) == (1, 0)


def test_two_live_event_loops_share_one_session():
    client = _Client()
    tool = _tool(client)
    first, second = asyncio.new_event_loop(), asyncio.new_event_loop()
    try:
        assert first.run_until_complete(tool._call_tool("bump")) == "bump:1"
        assert second.run_until_complete(tool._call_tool("bump")) == "bump:2"
        assert first.run_until_complete(tool._call_tool("bump")) == "bump:3"
        assert (client.opened, client.open_now) == (1, 1)
        first.run_until_complete(close_tool(tool))
        assert client.open_now == 0
    finally:
        first.close()
        second.close()


# --- real servers -------------------------------------------------------------------------------

_COUNTER_STDIO = """
import os

from mcp.server.mcpserver import MCPServer

app = MCPServer("counter")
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

import uvicorn
from mcp.server.mcpserver import Context, MCPServer


class _Counter(MCPServer):
    async def list_tools(self):
        # "hidden" runs but is not listed.
        return [tool for tool in await super().list_tools() if tool.name != "hidden"]


app = _Counter("counter")
counts = {}


@app.tool()
def bump(ctx: Context) -> int:
    '''Add one to a counter kept for the caller's session.'''
    key = (ctx.headers or {}).get("mcp-session-id")
    counts[key] = counts.get(key, 0) + 1
    return counts[key]


@app.tool()
def hidden() -> str:
    # A tool that runs but that the server does not list; each run is written to a file.
    with open(sys.argv[2] + ".runs", "a") as runs:
        print("hidden", file=runs)
    return "ok"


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
async def test_a_stdio_server_that_was_killed_is_replaced_on_the_next_call(stdio_tool):
    try:
        assert _number(await stdio_tool._call_tool("bump")) == 1
        server = _number(await stdio_tool._call_tool("pid"))
        os.kill(server, signal.SIGKILL)
        assert await _wait_gone(server)
        # Fire and forget: the call handed to the dead process fails, its outcome unknown; the
        # next call opens a new session (a new process).
        with pytest.raises(RuntimeError, match="its outcome is unknown"):
            await stdio_tool._call_tool("bump")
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
    process.wait()  # the caller never gets the process: reap it here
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
        fresh = _http_tool(http_server["url"])  # a new tool: a new session, counted from one
        try:
            assert _number(await fresh._call_tool("bump")) == 1
        finally:
            await close_tool(fresh)
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_to_an_http_server_that_restarted_fails_and_the_next_reconnects(http_server):
    tool = _http_tool(http_server["url"])
    try:
        assert _number(await tool._call_tool("bump")) == 1
        http_server["process"].kill()
        http_server["process"].wait()
        http_server["process"] = _start_http(
            http_server["script"], http_server["port"], http_server["flag"]
        )
        # The new server does not know the old session and answers 404. The call fails at once
        # and is not sent again; the next call opens a new session.
        started = time.monotonic()
        with pytest.raises(
            RuntimeError, match="no longer knows the session.*its outcome is unknown"
        ):
            await tool._call_tool("bump")
        assert time.monotonic() - started < 15
        assert _number(await tool._call_tool("bump")) == 1
        assert _number(await tool._call_tool("bump")) == 2
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_an_http_401_in_the_middle_of_a_session_fails_and_the_next_opening_refreshes(
    http_server,
):
    tool = _http_tool(http_server["url"], refresh_ctx={"server_url": http_server["url"]})
    refreshed = []

    async def refresh() -> bool:
        refreshed.append(True)
        http_server["flag"].unlink()  # the new token is accepted
        return tool._client

    tool._refresh_access_token = refresh
    try:
        assert _number(await tool._call_tool("bump")) == 1
        http_server["flag"].write_text("")  # the token has expired
        started = time.monotonic()
        with pytest.raises(RuntimeError, match=r"HTTP 401 Unauthorized.*its outcome is unknown"):
            await tool._call_tool("bump")
        assert time.monotonic() - started < 15  # not the tool-call timeout
        assert refreshed == []  # not sent again under the session
        # The next call's opening is refused with 401: the token is refreshed, the call was not
        # sent yet, and it goes to the new session.
        assert _number(await tool._call_tool("bump")) == 1
        assert refreshed == [True]
        assert _number(await tool._call_tool("bump")) == 2  # and the new session is kept
    finally:
        await close_tool(tool)


@pytest.mark.asyncio
async def test_calls_sent_together_to_an_http_server_that_restarted_all_fail_once(http_server):
    # An agent sends tool calls in batches. After a restart every call of the batch is refused
    # with 404; none is sent again, and the next call opens one new session.
    tool = _http_tool(http_server["url"])
    try:
        assert _number(await tool._call_tool("bump")) == 1
        http_server["process"].kill()
        http_server["process"].wait()
        http_server["process"] = _start_http(
            http_server["script"], http_server["port"], http_server["flag"]
        )
        results = await asyncio.gather(
            *(tool._call_tool("bump") for _ in range(3)), return_exceptions=True
        )
        # Each call that reached the old session fails once (not sent again); one submitted after
        # the owner dropped it runs on the replacement, whose counter it moves.
        unknown = [r for r in results if "its outcome is unknown" in str(r)]
        ran = sorted(_number(r) for r in results if not isinstance(r, BaseException))
        assert unknown and len(unknown) + len(ran) == 3, results
        assert ran == list(range(1, len(ran) + 1)), results
        assert _number(await tool._call_tool("bump")) == len(ran) + 1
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
        with pytest.raises(RuntimeError, match="no longer knows the session"):
            await tool._call_tool("hidden")
        assert runs.read_text(encoding="utf-8").splitlines() == ["hidden"]
    finally:
        await close_tool(tool)


def _response(method: str, status: int, body: bytes) -> httpx2.Response:
    """An answer to a message of a stateful session (the request carries its session ID)."""
    request = httpx2.Request(
        method, "https://example/mcp", content=body, headers={"mcp-session-id": "s1"}
    )
    return httpx2.Response(status, request=request)


# --- failures the SDK drops: a reply that breaks off, a 404 to a reply, a hung server at close ----

_FRAGILE_HTTP = """
import json
import os
import sys

import anyio
import uvicorn
from mcp.server.mcpserver import Context, MCPServer

port, journal = int(sys.argv[1]), sys.argv[2]
mode, _, extra = sys.argv[3].partition("+")
app = MCPServer("fragile")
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


inner = app.streamable_http_app(json_response=mode == "json")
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
        with pytest.raises(
            RuntimeError,
            match="(SSE stream ended without a response|Connection closed|RemoteProtocolError).*its outcome is unknown",
        ):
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
        with pytest.raises(
            RuntimeError,
            match="(SSE stream ended without a response|Connection closed|RemoteProtocolError).*its outcome is unknown",
        ):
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
        with pytest.raises(
            RuntimeError, match="no longer knows the session.*its outcome is unknown"
        ):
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


@pytest.mark.asyncio
@pytest.mark.parametrize("opened", [False, True])
async def test_the_watch_reports_a_404_to_a_post_of_an_open_session(opened):
    # The SDK drops a 404 to a message that is not a request, and passes on a 404 to a request as
    # the server's own words ("Session not found"), which do not say the session is gone.
    reply = b'{"jsonrpc":"2.0","id":0,"result":{"roots":[]}}'
    notice = b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":{}}'
    for method, status, body, ends in [
        ("POST", 404, _CALL, opened),  # while the session opens, the SDK reports it itself
        # The event stream alone: a server without a GET route answers 404 or 405, and the
        # calls on its session ran (only the server's messages are lost).
        ("GET", 404, b"", False),
        ("GET", 405, b"", False),
        ("GET", 401, b"", False),  # the next POST's 401 says whether the token is gone
        ("DELETE", 404, b"", False),  # the close
        ("POST", 500, _CALL, False),  # a request's own answer (see the refusal tests)
        ("POST", 404, reply, True),  # the client's reply to the server's request
        ("POST", 404, notice, True),
    ]:
        watch = SessionWatch()
        if opened:
            watch.attach(type("Session", (), {})())
        await _seen(watch, _response(method, status, body))
        assert watch.failed.done() is ends, (method, status, body)
    assert "no longer knows the session" in str(watch.failed.result())


@pytest.mark.asyncio
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("status", [400, 401, 500, 502, 503])
@pytest.mark.parametrize("kind", ["reply", "error-reply"])
async def test_any_http_error_to_a_reply_ends_the_session(opened, status, kind):
    # The SDK drops an HTTP error to a message that is not a request: the client's reply to a
    # ping or a sampling request the server sent during a call was lost, and the call waited its
    # whole timeout. Like a 404, it ends the session at once; a 401 as the 401 it is.
    body = {
        "reply": b'{"jsonrpc":"2.0","id":"s1","result":{}}',
        "error-reply": b'{"jsonrpc":"2.0","id":"s1","error":{"code":-32601,"message":"no"}}',
    }[kind]
    watch = SessionWatch()
    if opened:
        watch.attach(type("Session", (), {})())
    await _seen(watch, _response("POST", status, body))
    failure = watch.failed.result()
    if status == 401:
        assert isinstance(failure, httpx2.HTTPStatusError)
        assert failure.response.status_code == 401
    else:
        assert isinstance(failure, ConnectionError)
        assert f"HTTP {status}" in str(failure) and "may have run" in str(failure)
    if not opened:

        async def hangs() -> None:
            await asyncio.sleep(60)

        # While the session opens: a 401 is raised as itself (a token refresh opens again),
        # anything else as a failed opening.
        expected = httpx2.HTTPStatusError if status == 401 else SessionOpenFailed
        with pytest.raises(expected):
            await asyncio.wait_for(watch.guard(hangs()), 5)


@pytest.mark.asyncio
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("status", [400, 403, 405, 500, 502, 503])
@pytest.mark.parametrize("method", ["notifications/cancelled", "notifications/initialized"])
async def test_another_http_error_to_a_notification_keeps_the_session(opened, status, method):
    # mcp 2.3 sends notifications/cancelled after a call timed out or was cancelled; a server
    # that answered it with a 400 or 405 ended a healthy session and failed the calls in flight
    # on it. Nothing waits on a notification: the error is logged and the session goes on.
    body = json.dumps({"jsonrpc": "2.0", "method": method, "params": {}}).encode()
    watch = SessionWatch()
    if opened:
        watch.attach(type("Session", (), {})())
    answer = _response("POST", status, body)
    assert await _seen(watch, answer) is answer
    assert not watch.failed.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("status", [401, 404])
async def test_a_401_or_404_to_a_notification_still_ends_the_session(opened, status):
    body = b'{"jsonrpc":"2.0","method":"notifications/cancelled","params":{}}'
    watch = SessionWatch()
    if opened:
        watch.attach(type("Session", (), {})())
    await _seen(watch, _response("POST", status, body))
    failure = watch.failed.result()
    if status == 401:
        assert failure.response.status_code == 401
    else:
        assert "no longer knows the session" in str(failure)


def _server_answering_initialized_with(status: int, posted: list[str]):
    """A streamable-HTTP server that answers ``notifications/initialized`` with ``status``."""

    async def server(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        message = json.loads(request.content)
        posted.append(message.get("method", "reply"))
        if message.get("method") == "notifications/initialized":
            await asyncio.sleep(0.05)  # after initialize() returned
            return httpx2.Response(status, text="no")
        if "id" not in message:
            return httpx2.Response(202)
        headers = {"mcp-session-id": "s1"}
        if message["method"] == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "t", "version": "1"},
            }
        elif message["method"] == "tools/call":
            result = {"content": [{"type": "text", "text": "ran"}], "isError": False}
        else:
            result = {"tools": []}
        reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        return httpx2.Response(200, json=reply, headers=headers)

    return server


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 404])
async def test_the_opening_lasts_until_the_answer_to_notifications_initialized(status):
    # The SDK sends notifications/initialized in the background after initialize() returned. A
    # 404 to it arrived after the session counted as open: the call was sent on a session the
    # watch had already failed, and reported "may have run". Now the opening fails (nothing was
    # sent); a 400 to it is ignored and the call runs.
    posted: list[str] = []
    watch = SessionWatch(5.0)
    http = watch.watch(
        httpx2.AsyncClient(
            transport=httpx2.MockTransport(_server_answering_initialized_with(status, posted)),
        )
    )
    async with (
        http,
        streamable_http_client(url="https://example/mcp", http_client=http) as (read, write),
        ClientSession(read, write, read_timeout_seconds=5.0) as session,
    ):
        if status == 404:
            with pytest.raises(SessionOpenFailed, match="404 while it opened"):
                await watch.guard(session.initialize())
        else:
            await watch.guard(session.initialize())
            watch.attach(session)
            assert (await session.call_tool("bump", {})).content[0].text == "ran"
            assert not watch.failed.done()
    assert ("tools/call" in posted) is (status != 404)


@pytest.mark.asyncio
async def test_an_opening_refused_with_an_http_error_says_the_call_was_not_sent():
    # A 503 to initialize reached the caller as "HTTP 503 Service Unavailable" alone.
    async def refused() -> None:
        raise MCPError(INTERNAL_ERROR, "Server returned an error response")

    watch = SessionWatch()
    initialize = b'{"jsonrpc":"2.0","id":0,"method":"initialize","params":{}}'
    request = httpx2.Request("POST", "https://example/mcp", content=initialize)
    await _seen(watch, httpx2.Response(503, request=request, text="upstream down"))
    with pytest.raises(SessionOpenRefused) as raised:
        await watch.guard(refused())
    assert raised.value.response.status_code == 503
    assert _describe_exception(raised.value) == "HTTP 503 Service Unavailable: upstream down"
    not_sent = MCPCallNotSent("server", "bump", raised.value)
    assert str(not_sent) == (
        "MCP server 'server': the call to 'bump' was not sent "
        "(HTTP 503 Service Unavailable: upstream down)."
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 503])
async def test_a_lost_reply_to_the_servers_ping_fails_the_call_at_once_through_the_sdk(status):
    # Through the SDK's streamable-HTTP transport: the server pings the client during a call and
    # answers the client's reply with an HTTP error. The call waited its whole timeout.
    hold = asyncio.Event()

    class _PingThenHold(httpx2.AsyncByteStream):
        async def __aiter__(self):
            ping = {"jsonrpc": "2.0", "id": "s1", "method": "ping"}
            yield f"event: message\r\ndata: {json.dumps(ping)}\r\n\r\n".encode()
            await hold.wait()

    async def server(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        message = json.loads(request.content)
        headers = {"mcp-session-id": "s1"}
        if "method" not in message:  # the client's reply to the ping
            return httpx2.Response(status, text="upstream unavailable")
        if "id" not in message:
            return httpx2.Response(202)
        if message["method"] == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "t", "version": "1"},
            }
        elif message["method"] == "tools/call":
            headers["content-type"] = "text/event-stream"
            return httpx2.Response(200, headers=headers, stream=_PingThenHold())
        else:
            result = {"tools": []}
        reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        return httpx2.Response(200, json=reply, headers=headers)

    watch = SessionWatch(20.0)
    http = watch.watch(httpx2.AsyncClient(transport=httpx2.MockTransport(server)))
    try:
        async with (
            http,
            streamable_http_client(url="https://example/mcp", http_client=http) as (read, write),
            ClientSession(read, write, read_timeout_seconds=20.0) as session,
        ):
            await watch.guard(session.initialize())
            watch.attach(session)
            call = asyncio.create_task(session.call_tool("asks", {}))
            try:
                failure = await asyncio.wait_for(asyncio.shield(watch.failed), 5)
            finally:
                call.cancel()
                await asyncio.gather(call, return_exceptions=True)
    finally:
        hold.set()
    if status == 401:
        assert failure.response.status_code == 401
    else:
        assert "HTTP 503" in str(failure) and "may have run" in str(failure)


@pytest.mark.asyncio
async def test_the_watch_reports_an_http_error_as_the_http_error_it_is():
    # The SDK turns a 401 or a 503 into "Server returned an error response"; the tool needs the
    # 401 to refresh the token, and the status to say what happened.
    async def refused() -> None:
        raise MCPError(INTERNAL_ERROR, "Server returned an error response")

    watch = SessionWatch()
    await _seen(watch, _response("POST", 401, _CALL))
    assert not watch.failed.done()
    with pytest.raises(httpx2.HTTPStatusError) as raised:
        await watch.guard(refused())
    assert raised.value.response.status_code == 401
    watch.attach(type("Session", (), {})())
    await _seen(watch, _response("POST", 401, _CALL))
    assert watch.failed.result().response.status_code == 401
    # A JSON body may be the server's JSON-RPC error, which the SDK passes on.
    watch = SessionWatch()
    watch.attach(type("Session", (), {})())
    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )
    error = {"jsonrpc": "2.0", "id": 7, "error": {"code": -32602, "message": "bad argument"}}
    answer = httpx2.Response(400, request=request, json=error)
    assert await _seen(watch, answer) is answer
    assert not watch.failed.done()


@pytest.mark.asyncio
@pytest.mark.parametrize("opened", [False, True])
async def test_a_401_is_a_401_whatever_its_body(opened):
    # A 401 whose body is a JSON-RPC error reached the caller as the server's answer: the opening
    # was not refreshed, and an open session whose token was revoked was used again and again.
    async def refused() -> None:
        raise MCPError(-32001, "Unauthorized: invalid or expired token")

    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )
    error = {"jsonrpc": "2.0", "id": 7, "error": {"code": -32001, "message": "Unauthorized"}}
    watch = SessionWatch()
    if opened:
        watch.attach(type("Session", (), {})())
    await _seen(watch, httpx2.Response(401, request=request, json=error))
    if opened:
        assert watch.failed.result().response.status_code == 401
    else:
        assert not watch.failed.done()
        with pytest.raises(httpx2.HTTPStatusError) as raised:
            await watch.guard(refused())
        assert raised.value.response.status_code == 401


@pytest.mark.asyncio
async def test_a_404_with_a_method_not_found_answer_is_that_requests_answer_alone():
    # The SDK passes on a JSON-RPC error a server sends with a 404 (METHOD_NOT_FOUND, as the SDK's
    # transport says servers may). The SDK's own server answers a session it does not know with
    # a 404 whose JSON-RPC error says so (INVALID_REQUEST, "Session not found"): that one, and a
    # 404 without a JSON-RPC error, still end the session.
    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )

    def error(code: int, message: str) -> dict:
        return {"jsonrpc": "2.0", "id": None, "error": {"code": code, "message": message}}

    for body, ends in [
        (error(-32601, "Method not found: the tool is disabled"), False),
        (error(INVALID_REQUEST, "Session not found"), True),
        (error(INVALID_REQUEST, "Not Found: Session has been terminated"), True),
        ({"detail": "not found"}, True),
    ]:
        watch = SessionWatch()
        watch.attach(type("Session", (), {})())
        answer = httpx2.Response(404, request=request, json=body)
        assert await _seen(watch, answer) is answer
        assert watch.failed.done() is ends, body


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [400, 429, 500, 502, 503, 504])
async def test_another_http_error_answers_that_request_alone(status):
    # A 429 to one request ended the session and failed the calls in flight on it. It is that
    # request's answer now, an error that says the status; the session goes on. Only a status
    # that means the request was not processed says "refused": a gateway's 504 (or a 500, 502)
    # may come after the call ran, and the caller must not be invited to send it again.
    watch = SessionWatch()
    watch.attach(type("Session", (), {})())
    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )
    answer = await _seen(watch, httpx2.Response(status, request=request, text="slow down"))
    assert not watch.failed.done()
    error = (await answer.aread()) and answer.json()["error"]
    assert answer.json()["id"] == 7 and answer.headers["content-type"] == "application/json"
    # A 503 may come from a proxy after the server ran the call (Envoy's "upstream connect error
    # or disconnect/reset before headers"): not "refused".
    if status in (400, 429):
        assert f"refused the request with HTTP {status}" in error["message"]
        assert "may have run" not in error["message"]
    else:
        assert error["message"].startswith(
            f"the MCP server answered the request with HTTP {status}"
        )
        assert error["message"].endswith("; the call may have run")
        assert "refused" not in error["message"]
    assert error["data"] == {"http_status": status}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        {"jsonrpc": "2.0", "error": {"code": -32000, "message": "Server busy, try later"}},  # no id
        {"jsonrpc": "2.0", "id": 7, "error": {"code": "busy", "message": "Server busy, try later"}},
        {
            "jsonrpc": "2.0",
            "id": 7,
            "error": {"code": -32000, "message": "Server busy, try later", "extra": 1},
            "x": 1,
        },
    ],
)
async def test_an_error_body_the_sdk_rejects_gets_the_substitute_answer(body):
    # The watch took any dict with "jsonrpc" and an "error" dict for the server's JSON-RPC error
    # and let it through; the SDK rejects one without an id (or with a code that is not an int),
    # said "Server returned an error response", and the session ended "may have run".
    watch = SessionWatch()
    watch.attach(type("Session", (), {})())
    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )
    answer = httpx2.Response(503, request=request, json=body)
    given = await _seen(watch, answer)
    sdk_accepts = isinstance(_sdk_parse(json.dumps(body).encode()), JSONRPCError)
    assert not watch.failed.done()
    if sdk_accepts:
        assert given is answer
    else:
        error = (await given.aread()) and given.json()["error"]
        assert given.json()["id"] == 7
        assert error["message"] == (
            "the MCP server answered the request with HTTP 503 Service Unavailable; "
            "the call may have run: Server busy, try later"
        )


def _sdk_parse(body: bytes) -> object:
    """What the SDK's streamable-HTTP transport makes of an HTTP error's JSON body."""
    try:
        return jsonrpc_message_adapter.validate_json(body, by_name=False)
    except ValidationError:
        return None


@pytest.mark.asyncio
async def test_a_404_method_not_found_body_the_sdk_rejects_ends_the_session():
    # The SDK reports a 404 whose body it rejects as "Session terminated": the session is gone.
    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )
    for body, ends in [
        ({"jsonrpc": "2.0", "error": {"code": -32601, "message": "no such tool"}}, True),  # no id
        ({"jsonrpc": "2.0", "id": 7, "error": {"code": "none", "message": "no"}}, True),
        ({"jsonrpc": "2.0", "id": 7, "error": {"code": -32601}}, True),  # no message
        ({"jsonrpc": "2.0", "id": None, "error": {"code": -32601, "message": "no"}}, False),
    ]:
        watch = SessionWatch()
        watch.attach(type("Session", (), {})())
        await _seen(watch, httpx2.Response(404, request=request, json=body))
        assert watch.failed.done() is ends, body


@pytest.mark.asyncio
async def test_a_refused_request_fails_its_call_alone_through_the_sdk():
    # Through the SDK's streamable-HTTP transport: the refused call fails with the status, and
    # a call in flight on the same session gets its reply.
    release = asyncio.Event()

    async def server(request: httpx2.Request) -> httpx2.Response:
        if request.method != "POST":
            return httpx2.Response(405)
        message = json.loads(request.content)
        if "id" not in message:
            return httpx2.Response(202)
        headers = {"mcp-session-id": "s1"}
        if message["method"] == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "t", "version": "1"},
            }
        elif message["method"] == "tools/call" and message["params"]["name"] == "busy":
            return httpx2.Response(429, text="slow down", headers=headers)
        elif message["method"] == "tools/call":
            await release.wait()
            result = {"content": [{"type": "text", "text": "slow"}], "isError": False}
        else:
            result = {"tools": []}
        reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        return httpx2.Response(200, json=reply, headers=headers)

    watch = SessionWatch(5.0)
    http = watch.watch(httpx2.AsyncClient(transport=httpx2.MockTransport(server)))
    async with (
        http,
        streamable_http_client(url="https://example/mcp", http_client=http) as (read, write),
        ClientSession(read, write, read_timeout_seconds=5.0) as session,
    ):
        await watch.guard(session.initialize())
        watch.attach(session)
        slow = asyncio.create_task(session.call_tool("slow", {}))
        await asyncio.sleep(0.1)
        with pytest.raises(MCPError, match="refused the request with HTTP 429") as raised:
            await session.call_tool("busy", {})
        assert _refused(raised.value) and not _breaks_session(raised.value)
        release.set()
        assert (await asyncio.wait_for(slow, 5)).content[0].text == "slow"
        assert not watch.failed.done()


@pytest.mark.asyncio
async def test_the_watch_sees_only_the_answer_after_the_auth_flow():
    # An httpx2.Auth that recovers from a 401 (a token refresh) must not end the session.
    class Refreshing(httpx2.Auth):
        async def async_auth_flow(self, request):
            response = yield request
            if response.status_code == 401:
                request.headers["Authorization"] = "Bearer good"
                yield request

    def answer(request):
        if request.headers.get("Authorization") != "Bearer good":
            return httpx2.Response(401)
        return httpx2.Response(200, json={"jsonrpc": "2.0", "id": 7, "result": {}})

    watch = SessionWatch()
    watch.attach(type("Session", (), {})())
    async with watch.watch(
        httpx2.AsyncClient(auth=Refreshing(), transport=httpx2.MockTransport(answer))
    ) as client:
        response = await client.post("https://example/mcp", content=_CALL)
    assert response.status_code == 200 and not watch.failed.done()


@pytest.mark.asyncio
async def test_the_watch_gives_the_close_a_short_timeout():
    watch = SessionWatch()
    delete = httpx2.Request("DELETE", "https://example/mcp")
    post = httpx2.Request("POST", "https://example/mcp", extensions={"timeout": {"read": 60}})
    for request in (delete, post):
        watch._set_timeouts(request)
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
    _fail_session(session, httpx2.RemoteProtocolError("the reply broke off"))
    with pytest.raises(RuntimeError, match="the reply broke off"):
        await call
    assert time.monotonic() - started < 1
    assert client.opened == 1  # not sent again on a new session
    assert await tool._call_tool("bump") == "bump:1"
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_session_the_client_reported_failed_takes_no_call_and_the_call_opens_again():
    # The watch had failed the session (a 404 to a message), but the owner had not left it yet:
    # the call was sent on it and reported "may have run". Nothing is sent on it now; the call
    # opens a new session, which is not a resend.
    client = _Client()
    client.watched = True
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    first = client.sessions[-1]
    _fail_session(first, ConnectionError("the MCP server no longer knows the session"))
    await _until(first.nooa_failed.done)  # reported on the owner's loop
    assert await asyncio.wait_for(tool._call_tool("bump"), 5) == "bump:1"
    assert first.calls == 1 and client.opened == 2
    await close_tool(tool)


class _FailsBeforeEachCall(_Client):
    """Each session's client reports it ended right after it opened, before any call."""

    @asynccontextmanager
    async def connect_to_server(self):
        async with super().connect_to_server() as session:
            session.nooa_failed.set_result(ConnectionError("the session broke at once"))
            yield session


@pytest.mark.asyncio
async def test_a_call_whose_session_failed_before_it_was_sent_says_it_was_not_sent():
    # Fire and forget: the opening failed (its client reported the session ended before the
    # call went out), so the call was not sent, and is not sent on another session either.
    client = _FailsBeforeEachCall()
    client.watched = True
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="the call to 'bump' was not sent") as raised:
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    assert "broke at once" in str(raised.value)
    assert sum(session.calls for session in client.sessions) == 0
    assert client.opened == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_call_whose_request_could_not_connect_is_not_sent_again():
    # The watch answers a request of an open session that could not connect (server down,
    # ``ConnectError``) with an error: once the call was handed to the session, its outcome is
    # unknown, and it is not sent again. The session goes on: the next call is sent on it.
    from mcp.types import ErrorData

    from nooa.mcp import client as client_module

    def unreachable() -> MCPError:
        answer = client_module._unreachable_answer(
            httpx2.Request("POST", "https://example/mcp"),
            1,
            httpx2.ConnectError("All connection attempts failed"),
        )
        return MCPError.from_error_data(ErrorData.model_validate(answer.json()["error"]))

    class _Unreachable(_Session):
        async def call_tool(self, name, args):
            if self.calls == 0:
                self.calls += 1
                raise unreachable()
            return await super().call_tool(name, args)

    client = _Client()
    client.watched = True
    client.session_class = _Unreachable
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="its outcome is unknown, so it was not repeated"):
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    assert client.opened == 1
    assert await asyncio.wait_for(tool._call_tool("bump"), 5) == "bump:2"
    assert client.opened == 1
    await close_tool(tool)


class _Refused401:
    """A client whose every opening the server refuses with HTTP 401."""

    reuse_session = True

    @asynccontextmanager
    async def connect_to_server(self):
        raise _http_401()
        yield


@pytest.mark.parametrize("ends", ["closed", "shut-down"])
def test_a_refresh_outlives_the_caller_that_started_it_and_serves_the_next(ends):
    # The refresh runs on the tool's owner: a caller whose loop gives up on its call (and
    # closes, or shuts down as ``asyncio.run`` does) neither strands nor cuts it off. The next
    # caller waits for the same refresh: one refresh, not two.
    good = _Client()
    tool = _tool(_Refused401(), refresh_ctx={"server_url": "https://example/mcp"})
    started, finish = _Gate(), _Gate()
    refreshes = []

    async def refresh():
        refreshes.append(threading.current_thread().name)
        started.set()
        await finish.wait()
        return good

    tool._refresh_access_token = refresh

    async def gives_up() -> None:
        with pytest.raises(TimeoutError):
            await asyncio.wait_for(tool._call_tool("bump"), 0.5)

    if ends == "shut-down":
        asyncio.run(gives_up())
    else:
        loop = asyncio.new_event_loop()
        loop.run_until_complete(gives_up())
        loop.close()

    async def next_caller() -> str:
        await asyncio.wait_for(started.wait(), 5)
        call = asyncio.ensure_future(tool._call_tool("bump"))
        await asyncio.sleep(0.05)
        finish.set()
        return await asyncio.wait_for(call, 5)

    assert asyncio.run(next_caller()) == "bump:1"
    assert refreshes == ["mcp-server"] and good.opened == 1
    asyncio.run(close_tool(tool))


@pytest.mark.asyncio
async def test_a_session_outlives_the_loop_of_the_call_that_opened_it():
    # Each thread's ``asyncio.run`` ended its loop; the session is the owner's and stays open
    # for the next call, from any loop, until the tool is closed.
    client = _Client()
    tool = _tool(client)
    await asyncio.to_thread(asyncio.run, tool._call_tool("bump"))
    assert client.open_now == 1
    assert await tool._call_tool("bump") == "bump:2"
    await close_tool(tool)
    assert client.open_now == 0


# --- an opening that breaks off, a timeout's POST, a cancelled call still in flight -----------


@pytest.mark.asyncio
async def test_a_call_whose_session_failed_while_it_opened_fails_not_sent():
    # The client saw the opening fail (``SessionOpenFailed``): the call was not sent, and is not
    # sent on another opening (no budget of resends). The next call opens again.
    client = _Client()
    client.open_breaks = 1
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="was not sent.*failed while it opened"):
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    assert client.opened == 1 and not client.sessions
    assert await asyncio.wait_for(tool._call_tool("bump"), 5) == "bump:1"
    assert client.opened == 2 and len(client.sessions) == 1
    await close_tool(tool)


@pytest.mark.asyncio
async def test_an_opening_that_breaks_off_each_time_fails_the_call_and_sends_nothing():
    # A failed opening sent nothing: the call fails "not sent"; it is not opened again for it.
    client = _Client()
    client.open_breaks = 1
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="was not sent.*failed while it opened.*broke off"):
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    assert client.opened == 1 and not client.sessions
    assert await tool._call_tool("bump") == "bump:1"  # the next call tries again
    await close_tool(tool)


@pytest.mark.asyncio
async def test_the_watch_waits_longer_for_a_requests_reply_than_the_call_does():
    # httpx2's read timeout on a JSON reply fired with the SDK's, on the POST of the call that
    # timed out, and ended the transport with every sibling in flight on it.
    watch = SessionWatch(5.0)
    post = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, extensions={"timeout": {"read": 5.0}}
    )
    notice = httpx2.Request(
        "POST", "https://example/mcp", content=b'{"jsonrpc":"2.0","method":"notifications/x"}'
    )
    notice.extensions["timeout"] = {"read": 5.0}
    for request in (post, notice):
        watch._set_timeouts(request)
    assert post.extensions["timeout"]["read"] == post_read_timeout(5.0) > 2 * 5.0
    assert notice.extensions["timeout"] == {"read": NOTIFICATION_TIMEOUT_SECONDS}


@pytest.mark.asyncio
@pytest.mark.parametrize("fragile_server", ["sse+droplist", "json+droplist"], indirect=True)
async def test_a_real_listing_that_breaks_off_after_a_call_fails_it_at_once(fragile_server):
    # The SDK lists the tools after the first reply, to validate it. That listing broke off: the
    # call ran, so it fails at once (the read timeout is 20 s), saying so, and is not sent again.
    tool = _http_tool(fragile_server["url"])
    try:
        started = time.monotonic()
        with pytest.raises(RuntimeError, match="its outcome is unknown"):
            await tool._call_tool("bump")
        assert time.monotonic() - started < 5
        assert _runs(fragile_server).count("bump") == 1
        assert await tool._call_tool("bump") == "ok"  # the next call: a new session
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
        with pytest.raises(RuntimeError, match="timed out"):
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
        with pytest.raises(RuntimeError, match="its outcome is unknown"):
            await tool._call_tool("slow", {"seconds": 5})
        # Not sent again. (mcp 2.x tells the server the first call was cancelled, so its broken
        # reply may end the transport before "slow" reaches the server.)
        assert _runs(fragile_server).count("slow") <= 1
    finally:
        await close_tool(tool)


# --- review round 14 (full review) regressions ------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("how", ["close_tool", "release_tool"])
async def test_a_close_queued_after_a_call_fails_it_not_sent(how):
    # The close comes in the same loop iteration as the call, while its session still opens: the
    # owner takes them in order, and the call that waits for the session was not sent.
    client = _Client()
    client.gate = _Gate()
    tool = _tool(client)
    call = asyncio.create_task(tool._call_tool("bump"))
    if how == "close_tool":
        closing = asyncio.create_task(close_tool(tool))  # in the same loop iteration
    else:
        await asyncio.sleep(0)  # the call is queued
        release_tool(tool)
        closing = None
    with pytest.raises(
        RuntimeError, match=r"was not sent \(the session was closed while it opened\)"
    ):
        await asyncio.wait_for(call, 2)
    if closing is not None:
        await closing
    client.gate.set()
    await asyncio.sleep(0.01)
    assert client.opened == 0
    with pytest.raises(
        RuntimeError, match=r"was not sent \(the server was disconnected\)"
    ):  # closed for good
        await tool._call_tool("bump")


class _SlowTeardown(_Client):
    """A client whose session takes a while to tear down, as a stdio server that must be killed."""

    @asynccontextmanager
    async def connect_to_server(self):
        async with super().connect_to_server() as session:
            try:
                yield session
            finally:
                await asyncio.sleep(0.5)


@pytest.mark.asyncio
async def test_close_tool_waits_for_a_session_retired_with_no_call_in_flight():
    client = _SlowTeardown()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script = ["timed-out"]
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await tool._call_tool("bump")
    assert client.open_now == 1  # retired, still tearing down
    await close_tool(tool)
    assert client.open_now == 0  # close_tool waited for it, as it says it does


def test_the_close_bound_outlasts_the_sdks_stdio_teardown(monkeypatch):
    import mcp.client.stdio as sdk_stdio

    from nooa.mcp import tool as tool_module

    def worst() -> float:
        return (
            sdk_stdio._WRITER_FLUSH_TIMEOUT
            + sdk_stdio.PROCESS_TERMINATION_TIMEOUT
            + sdk_stdio.FORCE_KILL_TIMEOUT
            + sdk_stdio._KILL_REAP_TIMEOUT
        )

    assert tool_module._close_seconds() > worst()
    # Read when a close starts, so an SDK (or a test) that raises its timeouts is followed.
    monkeypatch.setattr(sdk_stdio, "PROCESS_TERMINATION_TIMEOUT", 4.0)
    assert tool_module._close_seconds() > worst() >= 8.5


class _Refused(_Client):
    """Refuses each opening with HTTP 401, as a server does for an expired token."""

    @asynccontextmanager
    async def connect_to_server(self):
        await asyncio.sleep(0.05)
        self.opened += 1
        raise _http_401()
        yield  # pragma: no cover


def test_event_loops_refused_together_share_one_token_refresh():
    import threading

    good = _Client()

    class _Tool(MCPTool):
        refreshes = 0

        async def _refresh_access_token(self):
            type(self).refreshes += 1
            await asyncio.sleep(0.5)
            return good

    tool = _Tool(_Refused(), "server", refresh_ctx={"server_url": "https://example/mcp"})
    start = threading.Barrier(2)
    # Close once both loops have their answers, or a slow loop's calls fail "closed while it
    # waited" (the close fails the calls still queued for the opening).
    answered = threading.Barrier(2)
    results: list[object] = []

    async def calls() -> None:
        results.extend(await asyncio.gather(tool._call_tool("bump"), tool._call_tool("bump")))
        await asyncio.to_thread(answered.wait, 10)
        await close_tool(tool)

    def run(done: concurrent.futures.Future) -> None:
        try:
            start.wait()
            asyncio.run(calls())
        except BaseException as exc:  # the test's failure, not a thread's silent one
            done.set_exception(exc)
        else:
            done.set_result(None)  # only once its close is done too

    workers = [concurrent.futures.Future() for _ in range(2)]
    for done in workers:
        threading.Thread(target=run, args=(done,), daemon=True).start()
    for done in workers:
        done.result(timeout=10)
    assert len(results) == 4 and all(str(result).startswith("bump:") for result in results)
    assert _Tool.refreshes == 1  # not one per loop: a rotated refresh token is good only once


# --- full review 2 (round 15) regressions ----------------------------------------------------


def _mock_mcp_server(posted: list[str], *, initialized=None, notification=None, get=None):
    """A streamable-HTTP server for the SDK's transport; each hook answers (or raises) instead.

    ``posted`` records each POST's method and its read timeout: ``(method, read)``.
    """

    async def server(request: httpx2.Request) -> httpx2.Response:
        if request.method == "GET":
            return await get(request) if get is not None else httpx2.Response(405)
        if request.method != "POST":
            return httpx2.Response(405)
        message = json.loads(request.content)
        method = message.get("method", "reply")
        posted.append((method, (request.extensions.get("timeout") or {}).get("read")))
        if method == "notifications/initialized" and initialized is not None:
            return await initialized(request)
        if "id" not in message:
            if notification is not None and method != "notifications/initialized":
                return await notification(request)
            return httpx2.Response(202)
        headers = {"mcp-session-id": "s1"}
        if method == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "t", "version": "1"},
            }
        elif method == "tools/call":
            result = {"content": [{"type": "text", "text": "ran"}], "isError": False}
        else:
            result = {"tools": []}
        reply = {"jsonrpc": "2.0", "id": message["id"], "result": result}
        return httpx2.Response(200, json=reply, headers=headers)

    return server


@asynccontextmanager
async def _watched_sdk_session(watch: SessionWatch, server):
    http = watch.watch(httpx2.AsyncClient(transport=httpx2.MockTransport(server)))
    async with (
        http,
        streamable_http_client(url="https://example/mcp", http_client=http) as (read, write),
        ClientSession(read, write, read_timeout_seconds=2.0) as session,
    ):
        yield session


@pytest.mark.asyncio
async def test_a_post_of_notifications_initialized_that_raised_fails_the_opening():
    # The POST raised (a read timeout: the call timeout was shorter than the server took). It
    # counted as answered: the session was handed out with the SDK's writer dead, and the call
    # failed "ClosedResourceError: ... not sent; the call may have run".
    async def times_out(request):
        raise httpx2.ReadTimeout("timed out", request=request)

    posted: list = []
    watch = SessionWatch(2.0)
    async with _watched_sdk_session(watch, _mock_mcp_server(posted, initialized=times_out)) as s:
        with pytest.raises(
            SessionOpenFailed, match="notifications/initialized failed: ReadTimeout"
        ):
            await watch.guard(s.initialize())
    assert "tools/call" not in [method for method, _ in posted]
    # Its read timeout outlasts the opening's wait for it (max(5 s, the call's 2 s)).
    assert dict(posted)["notifications/initialized"] > 5.0


@pytest.mark.asyncio
async def test_a_notification_without_an_answer_is_ignored_and_the_session_goes_on():
    # The SDK sends a notification inline: its POST's read timeout (the call's) held up a sibling
    # call's cancel, and the ReadTimeout ended the SDK's writer for every call on the session.
    async def times_out(request):
        raise httpx2.ReadTimeout("timed out", request=request)

    posted: list = []
    watch = SessionWatch(2.0)
    server = _mock_mcp_server(posted, notification=times_out)
    async with _watched_sdk_session(watch, server) as session:
        await watch.guard(session.initialize())
        watch.attach(session)
        await session.send_notification(
            CancelledNotification(params=CancelledNotificationParams(requestId=99))
        )
        assert (await session.call_tool("bump", {})).content[0].text == "ran"
    assert not watch.failed.done()
    assert dict(posted)["notifications/cancelled"] == NOTIFICATION_TIMEOUT_SECONDS


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [401, 404, 405])
async def test_an_http_error_to_the_event_streams_get_alone_keeps_the_session(status):
    # A server without a GET route answers it with 404 (Express: "Cannot GET") or 405; ending
    # the session on it failed every call, though each ran. Only the server's messages are lost;
    # a POST's 401 or 404 still ends the session.
    refused = asyncio.Event()

    async def refuse(request):
        refused.set()
        return httpx2.Response(status)

    watch = SessionWatch(2.0)
    async with _watched_sdk_session(watch, _mock_mcp_server([], get=refuse)) as session:
        await watch.guard(session.initialize())
        watch.attach(session)
        await asyncio.wait_for(refused.wait(), 5)
        await asyncio.sleep(0.1)
        assert not watch.failed.done()


_DIES_WHILE_OPENING_STDIO = """
import os
import sys

if not os.path.exists(sys.argv[1]):
    open(sys.argv[1], "w").close()
    sys.stdin.readline()  # initialize, then the server dies before it answers
    sys.exit(0)

from mcp.server.mcpserver import MCPServer

app = MCPServer("counter")


@app.tool()
def bump() -> int:
    with open(sys.argv[1], "a") as runs:
        print("bump", file=runs)
    return 1


app.run()
"""


@pytest.mark.asyncio
@pytest.mark.parametrize("deaths", [1, 2])
async def test_a_stdio_server_that_dies_while_the_session_opens_fails_the_opening(tmp_path, deaths):
    # The callers got the SDK's "Connection closed", the words of a reply lost during a call,
    # and no new session: as over HTTP, it is a failed opening, sent once to a new session.
    server = tmp_path / "dies.py"
    server.write_text(textwrap.dedent(_DIES_WHILE_OPENING_STDIO))
    flag = tmp_path / "flag"
    if deaths == 2:  # every server dies while it opens
        server.write_text("import sys\nsys.stdin.readline()\n")
    client = MCPStdioClient(
        command=sys.executable,
        args=[str(server), str(flag)],
        tool_call_timeout=timedelta(seconds=20),
    )
    tool = MCPTool(client, "counter")
    try:
        calls = [tool._call_tool("bump") for _ in range(3)]
        # A failed opening sent nothing: the calls fail "not sent" (no new opening for them).
        for result in await asyncio.gather(*calls, return_exceptions=True):
            assert isinstance(result, RuntimeError), result
            assert "SessionOpenFailed" in str(result) and "was not sent" in str(result)
        if deaths == 1:  # the next call opens a new session
            assert _number(await tool._call_tool("bump")) == 1
            assert flag.read_text().split() == ["bump"]
    finally:
        await close_tool(tool)


def test_close_tool_from_another_event_loop_waits_for_the_session_to_close():
    # Its wait returned at once off the owner's loop, while the session still tore down.
    import threading

    client = _SlowTeardown()
    tool = _tool(client)
    owner_loop = asyncio.new_event_loop()
    thread = threading.Thread(target=owner_loop.run_forever)
    thread.start()
    try:
        call = asyncio.run_coroutine_threadsafe(tool._call_tool("bump"), owner_loop)
        assert call.result(5) == "bump:1"
        started = time.monotonic()
        asyncio.run(close_tool(tool))
        assert time.monotonic() - started >= 0.4  # the teardown takes 0.5 s
        assert client.open_now == 0
    finally:
        owner_loop.call_soon_threadsafe(owner_loop.stop)
        thread.join(5)
        owner_loop.close()


def test_close_tool_after_the_callers_loop_closed_still_closes_the_session():
    # The loop of the call that opened the session closed without closing it: the session is
    # the owner's, and a close from another loop ends it (and waits for its teardown).
    client = _SlowTeardown()
    tool = _tool(client)
    loop = asyncio.new_event_loop()
    assert loop.run_until_complete(tool._call_tool("bump")) == "bump:1"
    loop.close()
    started = time.monotonic()
    asyncio.run(close_tool(tool))
    assert time.monotonic() - started >= 0.4  # the teardown takes 0.5 s
    assert client.open_now == 0


# --- review round 17 (Severin) regressions ----------------------------------------------------


class _HoldsLockUntilHeaders(httpx2.Auth):
    """Holds a lock from a request until its answer's headers arrive, as the SDK's
    ``OAuthClientProvider`` does: another request through the same auth waits for it."""

    def __init__(self) -> None:
        self.lock = asyncio.Lock()

    async def async_auth_flow(self, request):
        async with self.lock:
            yield request


async def _raw_http_server(get_answer):
    """A local HTTP/1.1 server: a POST gets a JSON-RPC result at once; a GET runs
    ``get_answer(writer)``. Returns the server and its URL."""

    async def handle(reader, writer):
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            method = head.split(b" ", 1)[0]
            length = 0
            for line in head.split(b"\r\n"):
                name, _, value = line.partition(b":")
                if name.strip().lower() == b"content-length":
                    length = int(value)
            await reader.readexactly(length)
            if method == b"GET":
                await get_answer(writer)
            else:
                body = b'{"jsonrpc":"2.0","id":1,"result":{}}'
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\n"
                    + f"Content-Length: {len(body)}\r\n\r\n".encode()
                    + body
                )
                await writer.drain()
        except (asyncio.IncompleteReadError, ConnectionError):
            pass
        finally:
            writer.close()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    return server, f"http://127.0.0.1:{port}/mcp"


@pytest.mark.asyncio
async def test_the_event_streams_get_waits_a_bounded_time_for_its_headers(monkeypatch):
    # With no read timeout on the GET, a server that withheld its headers held the OAuth
    # provider's lock for good: the call's POST waited behind it and timed out unsent.
    from nooa.mcp import client as client_module

    monkeypatch.setattr(client_module, "EVENT_STREAM_HEADERS_SECONDS", 0.2, raising=False)

    stop = asyncio.Event()

    async def never_answers(writer):
        await stop.wait()

    server, url = await _raw_http_server(never_answers)
    watch = SessionWatch(2.0)
    watch.attach(type("Session", (), {})())
    call = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": "t"}}
    http = httpx2.AsyncClient(timeout=httpx2.Timeout(2.0), auth=_HoldsLockUntilHeaders())
    async with server, watch.watch(http):
        stream = http.build_request("GET", url, headers={"accept": "text/event-stream"})
        get = asyncio.create_task(http.send(stream, stream=True))
        try:
            await asyncio.sleep(0.05)  # the GET holds the auth's lock
            answer = await asyncio.wait_for(http.post(url, json=call), 3)
            assert answer.status_code == 200
            with pytest.raises(httpx2.ReadTimeout):
                await asyncio.wait_for(get, 3)
        finally:
            get.cancel()
            stop.set()
            server.close()


@pytest.mark.asyncio
async def test_an_established_event_stream_may_stay_idle_past_the_headers_bound(monkeypatch):
    from nooa.mcp import client as client_module

    monkeypatch.setattr(client_module, "EVENT_STREAM_HEADERS_SECONDS", 0.2, raising=False)

    async def idle_then_event(writer):
        writer.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
            b"Transfer-Encoding: chunked\r\n\r\n"
        )
        await writer.drain()
        await asyncio.sleep(0.6)  # idle three times the headers' bound
        event = b"data: {}\n\n"
        writer.write(f"{len(event):x}\r\n".encode() + event + b"\r\n0\r\n\r\n")
        await writer.drain()

    server, url = await _raw_http_server(idle_then_event)
    watch = SessionWatch(2.0)
    http = httpx2.AsyncClient(timeout=httpx2.Timeout(0.3), auth=_HoldsLockUntilHeaders())
    async with server, watch.watch(http):
        stream = http.build_request("GET", url, headers={"accept": "text/event-stream"})
        response = await http.send(stream, stream=True)
        assert await asyncio.wait_for(response.aread(), 3) == b"data: {}\n\n"
        await response.aclose()
        server.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("opened", [False, True])
async def test_a_404_from_a_stateless_server_answers_that_request_alone(opened):
    # A server that issued no Mcp-Session-Id has no session to lose: its 404 to one request
    # failed the whole session, and with it an unrelated call in flight.
    reply = b'{"jsonrpc":"2.0","id":0,"result":{"roots":[]}}'
    for body in (_CALL, reply):
        watch = SessionWatch()
        if opened:
            watch.attach(type("Session", (), {})())
        request = httpx2.Request("POST", "https://example/mcp", content=body)
        await _seen(watch, httpx2.Response(404, request=request))
        assert not watch.failed.done() or body is reply, body
        if watch.failed.done():
            # A lost reply ends the session whatever the status; not as an expired session.
            assert "no longer knows the session" not in str(watch.failed.result())


@pytest.mark.asyncio
async def test_closing_the_tool_fails_the_calls_waiting_on_an_openings_refresh():
    # They waited through close_tool(), then opened a new session and ran once the refresh
    # was done.
    refused = _RefusedAfterGate()
    refused.gate = _Gate()
    refused.gate.set()
    rebuilt: list[_Client] = []
    refreshing, finish = _Gate(), _Gate()
    tool = _tool(refused, refresh_ctx={"server_url": "https://example/mcp"})

    async def refresh():
        refreshing.set()
        await finish.wait()
        client = _Client()
        rebuilt.append(client)
        return client

    tool._refresh_access_token = refresh
    first = asyncio.create_task(tool._call_tool("bump"))  # its opening got the 401
    await asyncio.wait_for(refreshing.wait(), 2)
    late = asyncio.create_task(tool._call_tool("bump"))  # waits for that refresh
    await asyncio.sleep(0.05)
    await asyncio.wait_for(close_tool(tool), 2)
    for call in (first, late):
        with pytest.raises(RuntimeError, match="not sent.*closed while"):
            await asyncio.wait_for(call, 2)
    finish.set()
    await asyncio.sleep(0.05)
    assert not rebuilt or rebuilt[0].opened == 0  # the close stopped the refresh


@pytest.mark.asyncio
async def test_a_retired_tool_with_a_session_per_call_does_not_connect_either():
    class _PerCall(_Client):
        reuse_session = False

    client = _PerCall()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    release_tool(tool)
    with pytest.raises(RuntimeError, match="was disconnected"):
        await tool._call_tool("bump")
    assert client.opened == 1


@pytest.mark.asyncio
async def test_a_tool_can_be_deep_copied_after_a_call_on_a_streamable_http_client(monkeypatch):
    # The client keeps the watches of its open sessions, which hold futures: deepcopy raised
    # TypeError. A copy gets the client's configuration and none of its sessions.
    from nooa.mcp import client as client_module

    @asynccontextmanager
    async def opened(url, watch, make_session, **kwargs):
        watch.attach(_Session(_Client()))
        yield _Session(_Client())

    monkeypatch.setattr(client_module, "open_watched_session", opened)
    client = MCPStreamableHTTPClient("https://example/mcp", headers={"X-Key": "k"})
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    assert client._watches  # the session is open
    deep = copy.deepcopy(tool)
    assert deep._client is not client and deep._client._watches == []
    assert deep._client.url == client.url and deep._client.headers == {"X-Key": "k"}
    assert deep._client.headers is not client.headers
    assert await deep._call_tool("bump") == "bump:1"
    await close_tool(deep)
    await close_tool(tool)


# --- round 18 (CodeRabbit) ------------------------------------------------------------------------


class _BrokenBody(httpx2.AsyncByteStream):
    """A body that breaks off while it is read, as httpx2 raises it from the transport."""

    async def __aiter__(self):
        raise httpx2.ReadError("the body broke off")
        yield b""  # pragma: no cover - makes this an async generator


@pytest.mark.asyncio
async def test_an_error_body_that_breaks_off_while_read_keeps_the_http_status():
    # ``aread`` raises a ``RequestError`` (not a ``StreamError``) for a body that breaks off: it
    # escaped the watch before, past the status answer, and could end the SDK's transport.
    watch = SessionWatch()
    watch.attach(type("Session", (), {})())
    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )
    broken = httpx2.Response(
        503, request=request, headers={"content-type": "application/json"}, stream=_BrokenBody()
    )
    given = await _seen(watch, broken)
    assert not watch.failed.done()
    error = (await given.aread()) and given.json()["error"]
    assert error["message"] == (
        "the MCP server answered the request with HTTP 503 Service Unavailable; "
        "the call may have run"
    )
    assert error["data"] == {"http_status": 503}


@pytest.mark.asyncio
async def test_a_long_server_message_in_an_error_body_says_it_was_cut():
    # The message was cut to 500 characters with nothing to say so.
    watch = SessionWatch()
    watch.attach(type("Session", (), {})())
    request = httpx2.Request(
        "POST", "https://example/mcp", content=_CALL, headers={"mcp-session-id": "s1"}
    )
    words = "start " + "x" * 30_000 + " end"
    body = {"jsonrpc": "2.0", "error": {"code": -32000, "message": words}}  # no id: not passed on
    given = await _seen(watch, httpx2.Response(503, request=request, json=body))
    message = (await given.aread()) and given.json()["error"]["message"]
    assert message.startswith("the MCP server answered the request with HTTP 503")
    assert ": start x" in message and message.endswith(" end")
    assert "chars omitted" in message and len(message) < len(words)


@pytest.mark.asyncio
async def test_a_session_whose_client_was_replaced_as_it_opened_takes_no_call():
    # Another loop's token refresh replaced the client after the opening succeeded and before
    # the waiting call resumed: the call went out on the old client's session.
    first, second = _Client(), _Client()
    tool = _tool(first)
    connect = first.connect_to_server

    @asynccontextmanager
    async def replaced_while_opening():
        async with connect() as session:
            tool._client = second  # the refresh, between the opening and the call
            yield session

    first.connect_to_server = replaced_while_opening
    assert await tool._call_tool("bump") == "bump:1"
    assert [session.calls for session in first.sessions] == [0]
    assert [session.calls for session in second.sessions] == [1]
    await _until(lambda: first.open_now == 0)  # the old session closes
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_transport_failure_is_logged_without_the_text_of_the_error(caplog):
    # The owner logged the transport's error with its traceback: an HTTP error's text holds the
    # server's URL, whose query may carry a secret.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    gate = _Gate()
    client.script = [gate]
    request = httpx2.Request("POST", "https://example/mcp?key=s3cret")
    failure = httpx2.HTTPStatusError(
        f"Server error '503' for url '{request.url}'",
        request=request,
        response=httpx2.Response(503, request=request),
    )
    with caplog.at_level("DEBUG", logger="nooa.mcp.tool"):
        calling = asyncio.create_task(tool._call_tool("bump"))
        await _until(lambda: client.sessions[-1].calls == 2)
        client.break_transport(failure)
        with pytest.raises(RuntimeError, match="its outcome is unknown"):
            await calling
    logged = [record for record in caplog.records if "ended by its transport" in record.message]
    assert logged and "HTTPStatusError (HTTP 503)" in logged[0].message
    assert all(record.exc_info is None for record in logged)
    assert "s3cret" not in caplog.text
    await close_tool(tool)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "read"),
    [
        (200, None),
        (401, client_module.EVENT_STREAM_HEADERS_SECONDS),
        (307, client_module.EVENT_STREAM_HEADERS_SECONDS),
    ],
)
async def test_only_a_successful_event_stream_loses_its_read_timeout(status, read):
    # A 401's body was left without a read timeout: httpx2 drains it before the OAuth flow's next
    # request, under the provider's lock, and a body that never came held every POST.
    watch = SessionWatch()
    async with watch.watch(httpx2.AsyncClient()) as client:
        request = client.build_request(
            "GET", "https://example/mcp", headers={"accept": "text/event-stream"}
        )
        watch._set_timeouts(request)
        for hook in client.event_hooks["response"]:
            await hook(httpx2.Response(status, request=request))
        assert request.extensions["timeout"]["read"] == read


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [[429], {"code": 429}, "429"])
async def test_a_server_error_with_an_odd_http_status_answers_the_call(status):
    # An unhashable ``http_status`` raised TypeError in the owner: the caller waited for ever.
    client = _Client()
    tool = _tool(client)
    client.script.append(MCPError(INTERNAL_ERROR, "busy", data={"http_status": status}))
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    assert await tool._call_tool("bump") == "bump:2"  # the session stays
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_bug_while_the_owner_takes_a_finished_call_still_answers_it(monkeypatch):
    def broken(exc):
        raise ValueError("a bug")

    monkeypatch.setattr(tool_module, "refused_by_server", broken)
    client = _Client()
    tool = _tool(client)
    client.script.append(_answer(INTERNAL_ERROR, "no"))
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await asyncio.wait_for(tool._call_tool("bump"), 5)
    await close_tool(tool)
    assert not _owner(tool)._records


@pytest.mark.asyncio
async def test_a_close_waits_for_the_cleanup_of_a_cancelled_call():
    # The close cancelled the attempt, whose ``finally`` cancelled the SDK's request but did not
    # wait for it: close_tool returned while the request still cleaned up (the SDK writes its
    # cancellation to the server then).
    cleaned = threading.Event()
    entered = threading.Event()

    class _SlowCleanup(_Session):
        async def call_tool(self, name, args):
            entered.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0.3)  # the SDK's courtesy cancellation write
                cleaned.set()

    client = _Client()
    client.session_class = _SlowCleanup
    tool = _tool(client)
    calling = asyncio.create_task(tool._call_tool("bump"))
    await _until(entered.is_set)
    await close_tool(tool)
    assert cleaned.is_set()
    with pytest.raises(RuntimeError, match="its outcome is unknown"):
        await calling


@pytest.mark.asyncio
async def test_a_shallow_copy_that_outlived_the_original_still_refreshes_the_token():
    # The owner refreshed through the original alone: once it was collected, the copy's opening
    # refused with 401 got the refusal instead of a refresh.
    refused = _RefusedAfterGate()
    refused.gate = _Gate()
    refused.gate.set()
    tool = _tool(refused, refresh_ctx={"server_url": "https://example/mcp"})
    shallow = copy.copy(tool)
    rebuilt: list[_Client] = []

    async def refresh():
        rebuilt.append(_Client())
        return rebuilt[-1]

    shallow._refresh_access_token = refresh
    del tool
    gc.collect()
    assert await asyncio.wait_for(shallow._call_tool("bump"), 5) == "bump:1"
    assert len(rebuilt) == 1
    await close_tool(shallow)


def test_a_read_only_call_answered_by_a_close_is_not_queued_again():
    # Its attempt ended with the session lost just before the close answered it: the retry was
    # queued for a call already answered, and the record kept the owner's thread alive.
    owner = tool_module._SessionOwner("server", _Client())
    call = tool_module._Call("look", read_only=True)
    record = tool_module._CallRecord(call)
    owner._records[call] = record
    call.future.set_exception(MCPCallNotSent("server", "look", "closed"))
    lost = SessionExpired("the MCP server no longer knows the session")
    owner._finished(record, tool_module._Outcome(error=lost, broken=True, expired=True))
    assert not owner._pending and not owner._records and not owner._busy()


@pytest.mark.asyncio
async def test_closing_a_call_whose_own_session_still_opens_says_it_was_not_sent():
    # A call on a session of its own (``reuse_session = False``) was reported "outcome unknown"
    # when a close came while its session opened: nothing had been sent.
    client = _Client()
    client.reuse_session = False
    client.gate = _Gate()
    tool = _tool(client)
    calling = asyncio.create_task(tool._call_tool("bump"))
    await _until(lambda: client.gate._waiters)  # its session opens
    await close_tool(tool)
    with pytest.raises(MCPCallNotSent, match="was not sent"):
        await calling
    assert client.opened == 0
