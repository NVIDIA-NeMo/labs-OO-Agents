# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The session owner takes its inputs in order from one inbox (``_SessionOwner``).

Queue-ordering tests: a close after a call, a forget while the session opens, a submit after a
retire, a caller that gives up while its call waits or runs, calls from two event loops and a
plain thread on one tool, the owner's thread ending, and a deep copy's own owner.
"""

from __future__ import annotations

import asyncio
import copy
import threading
import time
from contextlib import asynccontextmanager

import pytest

from nooa.mcp import close_tool, forget_tool, release_tool
from nooa.mcp.tool import _Call, _Close

from .test_tool_session import _Client, _Gate, _owner, _Refused401, _Session, _tool, _until


def _owner_threads() -> list[threading.Thread]:
    return [thread for thread in threading.enumerate() if thread.name.startswith("mcp-")]


async def _no_owner_thread_left(owner) -> None:
    thread = owner.thread
    await _until(lambda: owner.thread is None, 5)
    if thread is not None:
        await _until(lambda: not thread.is_alive(), 5)


@pytest.fixture(autouse=True)
def _no_leaked_owner_threads():
    # Every owner thread a test starts has ended when it is done (``threading.enumerate``).
    before = set(_owner_threads())
    yield
    deadline = time.monotonic() + 5
    while set(_owner_threads()) - before and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not set(_owner_threads()) - before


@pytest.mark.asyncio
async def test_a_close_submitted_after_a_call_comes_after_it():
    # Submitted back to back from one thread: the call is taken first and sent on the open
    # session; the close then fails it as one that may have run, and answers once it drained.
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    owner = _owner(tool)
    client.script.append("hang")
    call = owner.submit(_Call("bump"))
    closed = owner.submit(_Close())
    await asyncio.wait_for(asyncio.wrap_future(closed), 5)
    with pytest.raises(ConnectionError) as raised:
        call.result(0)
    # The close found the call taken: sent, it may have run; still on its way, it was not sent.
    if client.sessions[0].calls == 2:
        assert "closed during the call); its outcome is unknown" in str(raised.value)
    else:
        assert "was not sent (the session was closed before the call)" in str(raised.value)
    assert client.open_now == 0
    await _no_owner_thread_left(owner)


@pytest.mark.asyncio
async def test_a_close_while_a_call_waits_for_the_opening_fails_it_not_sent():
    client = _Client()
    client.gate = _Gate()
    tool = _tool(client)
    call = asyncio.ensure_future(tool._call_tool("bump"))
    await _until(lambda: _owner(tool).state == "opening")
    await close_tool(tool)
    with pytest.raises(
        RuntimeError, match=r"was not sent \(the session was closed while it opened\)"
    ):
        await asyncio.wait_for(call, 2)
    client.gate.set()
    assert client.opened == 0
    await _no_owner_thread_left(_owner(tool))


@pytest.mark.asyncio
async def test_a_forget_while_the_session_opens_leaves_no_token_write_behind():
    # The opening was refused with 401 and its token refresh runs. A forget stops the refresh
    # and answers only then: nothing writes a token after it returned.
    writes: list[str] = []
    started, finish = _Gate(), _Gate()
    tool = _tool(_Refused401(), refresh_ctx={"server_url": "https://example/mcp"})

    async def refresh():
        started.set()
        await finish.wait()
        writes.append("token")  # what a refresh that got through would store
        return tool._client

    tool._refresh_access_token = refresh
    call = asyncio.ensure_future(tool._call_tool("bump"))
    await asyncio.wait_for(started.wait(), 5)
    await asyncio.wait_for(forget_tool(tool), 5)
    with pytest.raises(RuntimeError, match="not sent.*closed while it waited for a token refresh"):
        await asyncio.wait_for(call, 2)
    finish.set()
    await asyncio.sleep(0.05)
    assert writes == []
    await _no_owner_thread_left(_owner(tool))


@pytest.mark.asyncio
async def test_a_submit_after_a_retire_fails_at_once():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    release_tool(tool, retire=True)
    # Answered in submit itself, from this thread, before the owner ran anything.
    late = _owner(tool).submit(_Call("bump"))
    assert late.done()
    with pytest.raises(ConnectionError, match="was disconnected"):
        late.result(0)
    await _no_owner_thread_left(_owner(tool))
    assert (client.opened, client.open_now, client.sessions[0].calls) == (1, 0, 1)


@pytest.mark.asyncio
async def test_a_caller_that_gives_up_while_its_call_is_queued_sends_nothing():
    client = _Client()
    client.gate = _Gate()
    tool = _tool(client)
    gives_up = asyncio.ensure_future(tool._call_tool("bump"))
    waits = asyncio.ensure_future(tool._call_tool("bump"))
    await _until(lambda: len(_owner(tool)._pending) == 2)
    gives_up.cancel()
    await _until(lambda: len(_owner(tool)._pending) == 1)
    client.gate.set()
    assert await asyncio.wait_for(waits, 2) == "bump:1"
    assert gives_up.cancelled() and client.sessions[0].calls == 1  # it never reached the server
    await close_tool(tool)


@pytest.mark.asyncio
async def test_a_caller_that_gives_up_while_its_call_runs_cancels_its_request():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.script.append("hang")
    call = asyncio.ensure_future(tool._call_tool("bump"))
    await _until(lambda: client.sessions[0].calls == 2)
    call.cancel()
    await _until(lambda: client.cancelled == 1)  # the SDK would tell the server
    assert await tool._call_tool("bump") == "bump:3"  # and the session stays
    await close_tool(tool)


def test_two_event_loops_and_a_plain_thread_share_one_session_and_one_refresh():
    good = _Client()
    refreshes = []
    tool = _tool(_Refused401(), refresh_ctx={"server_url": "https://example/mcp"})

    async def refresh():
        refreshes.append(threading.current_thread().name)
        await asyncio.sleep(0.2)  # long enough for every caller to be refused and wait for it
        return good

    tool._refresh_access_token = refresh
    start = threading.Barrier(3)
    results: list[object] = []

    def on_a_loop() -> None:
        start.wait(5)
        results.append(asyncio.run(asyncio.wait_for(tool._call_tool("bump"), 5)))

    def plain() -> None:
        start.wait(5)
        call = _owner(tool).submit(_Call("bump"))
        results.append(call.result(5).content[0].text)

    threads = [threading.Thread(target=target) for target in (on_a_loop, on_a_loop, plain)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    assert sorted(results) == ["bump:1", "bump:2", "bump:3"]
    assert refreshes == ["mcp-server"] and good.opened == 1
    asyncio.run(close_tool(tool))


@pytest.mark.asyncio
async def test_the_owners_thread_ends_on_close_and_on_retire():
    client = _Client()
    tool = _tool(client)
    owner = _owner(tool)
    assert owner.thread is None and owner.state == "idle"  # not started before the first call
    assert await tool._call_tool("bump") == "bump:1"
    assert owner.state == "open"
    first = owner.thread
    assert first is not None and first.is_alive() and first.name == "mcp-server"
    await close_tool(tool)
    await _no_owner_thread_left(owner)
    await _until(lambda: not first.is_alive(), 5)  # the thread ends after its loop closed
    assert await tool._call_tool("bump") == "bump:1"  # a new thread, a new session
    second = owner.thread
    assert second is not None and second is not first
    release_tool(tool, retire=True)
    assert owner.retired  # at once; the state follows once the owner took the retire
    await _until(lambda: owner.state == "retired")
    await _no_owner_thread_left(owner)
    await _until(lambda: not second.is_alive(), 5)
    assert client.open_now == 0


@pytest.mark.asyncio
async def test_a_dropped_tool_ends_its_owners_thread():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    owner = _owner(tool)
    del tool
    import gc

    gc.collect()
    await _no_owner_thread_left(owner)
    assert client.open_now == 0


@pytest.mark.asyncio
class _Plain:
    """A client with nothing but data, as the real clients are: it can be deep-copied."""

    def __init__(self) -> None:
        self.opened = 0

    @asynccontextmanager
    async def connect_to_server(self):
        self.opened += 1
        yield _Session(_Client())


async def test_a_deep_copy_gets_a_fresh_unstarted_owner():
    client = _Plain()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    deep = copy.deepcopy(tool)
    assert _owner(deep) is not _owner(tool) and _owner(deep).thread is None
    assert deep._client is not client
    copied = deep._client.opened  # the count was copied with the client
    assert await deep._call_tool("bump") == "bump:1"  # its own session on its own client
    assert client.opened == 1 and deep._client.opened == copied + 1
    await close_tool(deep)
    await close_tool(tool)
    release_tool(tool, retire=True)
    retired = copy.deepcopy(tool)
    assert _owner(retired).retired and _owner(retired).thread is None
