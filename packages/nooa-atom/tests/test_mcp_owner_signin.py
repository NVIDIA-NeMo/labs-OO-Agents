# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A sign-in that waits for a person runs on the tool's session owner, not on the caller's loop.

The owner opens sessions on its own thread, in an empty context. A sign-in started by a call
from a second event loop must still reach the person (the host shows the link and takes the
pasted address on its own loop), and the call must still see its caller's context variables.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from contextlib import asynccontextmanager

from nooa_atom.skills.mcp_auth import PastedSignIn

from nooa.mcp import close_tool
from nooa.mcp.tool import MCPTool

_TURN: contextvars.ContextVar[str] = contextvars.ContextVar("turn", default="none")


class _SignInClient:
    """A client whose opening signs in as the OAuth flow does: a link, then the pasted code."""

    reuse_session = True

    def __init__(self, signin: PastedSignIn) -> None:
        self.signin = signin
        self.opened_on: list[str] = []
        self.codes: list[str] = []

    @asynccontextmanager
    async def connect_to_server(self):
        self.opened_on.append(threading.current_thread().name)
        await self.signin.redirect("https://auth.example/authorize?state=s1")
        result = await self.signin.callback()  # waits for the person
        self.codes.append(result.code)
        yield _Session()


class _Session:
    async def call_tool(self, name, args):
        class _Result:
            content = [type("Text", (), {"text": f"{name}:{_TURN.get()}"})()]

        return _Result()


async def test_a_sign_in_started_by_a_call_from_another_loop_reaches_the_person():
    signin = PastedSignIn(timeout=10)
    client = _SignInClient(signin)
    tool = MCPTool(client, "remote")
    results: list[object] = []

    def caller() -> None:
        async def call() -> object:
            _TURN.set("second-loop")  # the caller's context, which the call sees
            return await tool._call_tool("whoami")

        results.append(asyncio.run(asyncio.wait_for(call(), 10)))

    thread = threading.Thread(target=caller)
    thread.start()
    try:
        # The host: it shows the link and takes the pasted address on its own loop.
        await asyncio.wait_for(signin.url_ready.wait(), 5)
        assert signin.url == "https://auth.example/authorize?state=s1"
        signin.complete("http://localhost/callback?code=c1&state=s1")
        await asyncio.to_thread(thread.join, 10)
    finally:
        await close_tool(tool)
    assert results == ["whoami:second-loop"]
    assert client.codes == ["c1"] and client.opened_on == ["mcp-remote"]  # the owner's thread
