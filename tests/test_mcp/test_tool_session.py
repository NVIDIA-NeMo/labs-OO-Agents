# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An MCPTool keeps one session open for its calls."""

import asyncio
import gc
import sys
import textwrap

import pytest
from mcp.shared.exceptions import McpError
from mcp.types import ErrorData

from nooa.mcp.client import MCPStdioClient
from nooa.mcp.tool import MCPTool


class _Session:
    def __init__(self, client):
        self.client = client
        self.calls = 0

    async def call_tool(self, name, args):
        self.calls += 1
        failure = self.client.failures.pop(0) if self.client.failures else None
        if failure is not None:
            raise failure

        class _Result:
            content = [type("Text", (), {"text": f"{name}:{self.calls}"})()]

        return _Result()


class _Client:
    """Counts the sessions it opened and the ones still open; records the task that entered and left each."""

    def __init__(self, *, open_delay: float = 0.0):
        self.opened = 0
        self.open_now = 0
        self.failures: list[BaseException | None] = []
        self.open_delay = open_delay
        self.tasks: list[tuple[asyncio.Task, asyncio.Task]] = []

    def connect_to_server(self):
        client = self

        class _Connection:
            async def __aenter__(self):
                self.entered = asyncio.current_task()
                if client.open_delay:
                    await asyncio.sleep(client.open_delay)
                client.opened += 1
                client.open_now += 1
                return _Session(client)

            async def __aexit__(self, *exc):
                client.open_now -= 1
                client.tasks.append((self.entered, asyncio.current_task()))
                return False

        return _Connection()


def _tool(client) -> MCPTool:
    return MCPTool(client, "server")


@pytest.mark.asyncio
async def test_calls_share_one_session_until_the_tool_is_closed():
    client = _Client()
    tool = _tool(client)
    assert [await tool._call_tool("bump") for _ in range(3)] == ["bump:1", "bump:2", "bump:3"]
    assert (client.opened, client.open_now) == (1, 1)
    await tool.aclose()
    assert client.open_now == 0
    # The SDK's contexts must be left by the task that entered them.
    entered, left = client.tasks[0]
    assert entered is left and entered is not asyncio.current_task()
    # A closed tool is not dead: the next call opens a new session.
    assert await tool._call_tool("bump") == "bump:1"
    assert client.opened == 2
    await tool.aclose()


@pytest.mark.asyncio
async def test_concurrent_first_calls_open_one_session():
    client = _Client(open_delay=0.05)
    tool = _tool(client)
    results = await asyncio.gather(*(tool._call_tool("bump") for _ in range(5)))
    assert sorted(results) == [f"bump:{n}" for n in range(1, 6)]
    assert client.opened == 1
    await tool.aclose()


@pytest.mark.asyncio
async def test_a_caller_that_gives_up_while_the_session_opens_does_not_cancel_it_for_the_others():
    client = _Client(open_delay=0.2)
    tool = _tool(client)
    impatient = asyncio.create_task(tool._call_tool("bump"))
    patient = asyncio.create_task(tool._call_tool("bump"))
    await asyncio.sleep(0.05)
    impatient.cancel()
    with pytest.raises(asyncio.CancelledError):
        await impatient
    assert await patient == "bump:1"
    assert client.opened == 1
    await tool.aclose()


@pytest.mark.asyncio
async def test_a_broken_session_is_replaced_on_the_next_call():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.failures.append(ConnectionResetError("the server went away"))
    with pytest.raises(RuntimeError, match="the server went away"):
        await tool._call_tool("bump")
    assert await tool._call_tool("bump") == "bump:1"  # a new session, counted from one
    assert client.opened == 2
    await tool.aclose()
    assert client.open_now == 0


@pytest.mark.asyncio
async def test_an_error_the_server_answers_one_request_with_keeps_the_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    client.failures.append(McpError(ErrorData(code=-32602, message="unknown argument")))
    with pytest.raises(RuntimeError, match="unknown argument"):
        await tool._call_tool("bump")
    assert await tool._call_tool("bump") == "bump:3"  # the same session
    assert client.opened == 1
    await tool.aclose()


@pytest.mark.asyncio
async def test_a_session_that_cannot_open_fails_the_call_and_the_next_call_tries_again():
    class _Unreachable(_Client):
        def connect_to_server(self):
            if self.opened == 0 and not self.failures:
                self.failures.append(None)  # marks the first attempt as made

                class _Refused:
                    async def __aenter__(self):
                        raise ConnectionRefusedError("nothing listens there")

                    async def __aexit__(self, *exc):
                        return False

                return _Refused()
            self.failures.clear()
            return super().connect_to_server()

    client = _Unreachable()
    tool = _tool(client)
    with pytest.raises(RuntimeError, match="nothing listens there"):
        await tool._call_tool("bump")
    assert await tool._call_tool("bump") == "bump:1"
    await tool.aclose()


@pytest.mark.asyncio
async def test_keep_session_false_opens_a_session_for_each_call():
    client = _Client()
    tool = _tool(client)
    tool.keep_session = False
    assert [await tool._call_tool("bump") for _ in range(3)] == ["bump:1"] * 3
    assert (client.opened, client.open_now) == (3, 0)


@pytest.mark.asyncio
async def test_a_tool_that_is_dropped_closes_its_session():
    client = _Client()
    tool = _tool(client)
    assert await tool._call_tool("bump") == "bump:1"
    del tool
    gc.collect()
    for _ in range(50):
        if client.open_now == 0:
            break
        await asyncio.sleep(0.01)
    assert client.open_now == 0


def test_a_call_on_another_event_loop_opens_its_own_session():
    client = _Client()
    tool = _tool(client)
    # asyncio.run closes each loop; a session cannot outlive the loop it was opened on.
    assert asyncio.run(tool._call_tool("bump")) == "bump:1"
    assert asyncio.run(tool._call_tool("bump")) == "bump:1"
    assert (client.opened, client.open_now) == (2, 0)


@pytest.mark.asyncio
async def test_a_stdio_server_keeps_its_state_between_calls(tmp_path):
    server = tmp_path / "counter_server.py"
    server.write_text(
        textwrap.dedent(
            """
            from mcp.server.fastmcp import FastMCP

            app = FastMCP("counter")
            count = 0


            @app.tool()
            def bump() -> int:
                '''Add one to a counter that lives as long as this process.'''
                global count
                count += 1
                return count


            app.run()
            """
        )
    )
    tool = MCPTool(MCPStdioClient(command=sys.executable, args=[str(server)]), "counter")
    try:
        first = await tool._call_tool("bump")
        second = await tool._call_tool("bump")
    finally:
        await tool.aclose()
    # With a session per call each call started a new process, and both answers were 1.
    assert (_number(first), _number(second)) == (1, 2)


def _number(value) -> int:
    if isinstance(value, dict):
        value = value.get("result", value)
    return int(value)


@pytest.mark.asyncio
async def test_a_client_that_owns_its_sessions_gets_one_per_call():
    client = _Client()
    client.reuse_session = False
    tool = _tool(client)
    assert [await tool._call_tool("bump") for _ in range(2)] == ["bump:1"] * 2
    assert (client.opened, client.open_now) == (2, 0)
