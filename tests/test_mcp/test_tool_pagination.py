# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for complete MCP tool discovery across paginated responses."""

import asyncio
from contextlib import asynccontextmanager
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import pytest

pytest.importorskip("mcp")

import anyio  # noqa: E402
from mcp import ClientSession, types  # noqa: E402
from mcp.server.lowlevel import Server  # noqa: E402
from mcp.types import PaginatedRequestParams  # noqa: E402

import nooa.mcp.tool as tool_module  # noqa: E402
from nooa.mcp.tool import MCPManager, _list_all_tools  # noqa: E402


def _remote_tool(name: str) -> SimpleNamespace:
    """Build the minimum MCP tool shape consumed by the dynamic factory."""
    return SimpleNamespace(
        name=name,
        description=f"Tool {name}",
        input_schema={"type": "object", "properties": {}},
    )


def _page(*tool_names: str, next_cursor: str | None = None) -> SimpleNamespace:
    """Build an MCP list-tools page."""
    return SimpleNamespace(
        tools=[_remote_tool(name) for name in tool_names], next_cursor=next_cursor
    )


def _client_for(session: AsyncMock):
    """Build a client whose connection yields the supplied mock session."""

    @asynccontextmanager
    async def connect():
        """Yield the supplied session as an MCP connection."""
        yield session

    return SimpleNamespace(connect_to_server=connect)


@pytest.mark.asyncio
async def test_list_all_tools_follows_cursors_and_keeps_empty_pages():
    """Discovery must continue when an intermediate page contains no tools."""
    session = AsyncMock()
    session.list_tools.side_effect = [
        _page("page_one", next_cursor="cursor-2"),
        _page(next_cursor="cursor-3"),
        _page("page_three"),
    ]

    result = await _list_all_tools(session)

    assert [tool.name for tool in result.tools] == ["page_one", "page_three"]
    assert session.list_tools.await_args_list == [
        call(),
        call(params=PaginatedRequestParams(cursor="cursor-2")),
        call(params=PaginatedRequestParams(cursor="cursor-3")),
    ]


@pytest.mark.asyncio
async def test_list_all_tools_preserves_an_empty_string_cursor():
    """An empty cursor is still a present cursor and must be sent unchanged."""
    session = AsyncMock()
    session.list_tools.side_effect = [
        _page("page_one", next_cursor=""),
        _page("page_two"),
    ]

    result = await _list_all_tools(session)

    assert [tool.name for tool in result.tools] == ["page_one", "page_two"]
    assert session.list_tools.await_args_list == [
        call(),
        call(params=PaginatedRequestParams(cursor="")),
    ]


@pytest.mark.asyncio
async def test_list_all_tools_with_real_sdk_session_and_paginated_server():
    """Send opaque cursors through a real initialized SDK client and server."""
    requested_cursors: list[str | None] = []

    async def list_page(params: types.PaginatedRequestParams | None) -> types.ListToolsResult:
        """Return an empty intermediate page and preserve an empty-string cursor."""
        cursor = params.cursor if params is not None else None
        requested_cursors.append(cursor)
        if cursor is None:
            return types.ListToolsResult(
                tools=[types.Tool(name="first_page", inputSchema={"type": "object"})],
                nextCursor="",
            )
        if cursor == "":
            return types.ListToolsResult(tools=[], nextCursor="opaque-last-page")
        assert cursor == "opaque-last-page"
        return types.ListToolsResult(
            tools=[types.Tool(name="last_page", inputSchema={"type": "object"})]
        )

    async def list_tools(
        _context: object, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        """The SDK server's list_tools callback."""
        return await list_page(params)

    server = Server("paginated-tools-test", on_list_tools=list_tools)

    client_write, server_read = anyio.create_memory_object_stream(10)
    server_write, client_read = anyio.create_memory_object_stream(10)
    async with (
        client_write,
        server_read,
        server_write,
        client_read,
        anyio.create_task_group() as task_group,
    ):
        task_group.start_soon(
            server.run, server_read, server_write, server.create_initialization_options()
        )
        async with ClientSession(client_read, client_write) as session:
            await session.initialize()
            result = await _list_all_tools(session)
        task_group.cancel_scope.cancel()

    assert [tool.name for tool in result.tools] == ["first_page", "last_page"]
    assert requested_cursors == [None, "", "opaque-last-page"]


@pytest.mark.asyncio
async def test_list_all_tools_rejects_a_repeated_cursor():
    """A malformed server must not trap discovery in a pagination cycle."""
    session = AsyncMock()
    session.list_tools.side_effect = [
        _page("page_one", next_cursor="same"),
        _page("page_two", next_cursor="same"),
    ]

    with pytest.raises(RuntimeError, match="repeated pagination cursor 'same'"):
        await _list_all_tools(session)

    assert session.list_tools.await_count == 2


@pytest.mark.asyncio
async def test_list_all_tools_limits_non_repeating_infinite_pagination(monkeypatch):
    """Unique cursors must still have a finite safety bound."""
    monkeypatch.setattr(tool_module, "_MAX_MCP_TOOL_DISCOVERY_PAGES", 2)
    session = AsyncMock()
    session.list_tools.side_effect = [
        _page("page_one", next_cursor="cursor-2"),
        _page("page_two", next_cursor="cursor-3"),
    ]

    with pytest.raises(RuntimeError, match="exceeded 2 pages"):
        await _list_all_tools(session)

    assert session.list_tools.await_count == 2


@pytest.mark.asyncio
async def test_async_factory_bounds_total_time_across_pages():
    """Fast individual pages must not bypass the overall discovery deadline."""
    page_count = 0
    connection_closed = False
    session = AsyncMock()

    async def list_tools(*args, **kwargs):
        """Return cursor pages slowly enough to exhaust the shared deadline."""
        nonlocal page_count
        page_count += 1
        await asyncio.sleep(0.02)
        return _page(f"page_{page_count}", next_cursor=f"cursor-{page_count + 1}")

    session.list_tools.side_effect = list_tools

    @asynccontextmanager
    async def connect():
        """Track that timeout cancellation closes the connection context."""
        nonlocal connection_closed
        try:
            yield session
        finally:
            connection_closed = True

    client = SimpleNamespace(connect_to_server=connect)

    with (
        patch("nooa.mcp.tool.create_mcp_client", return_value=client),
        pytest.raises(RuntimeError, match="overall 0.05-second timeout"),
    ):
        await MCPManager.create_stdio_server(
            "slow-pages",
            "paged-server",
            discovery_timeout=timedelta(milliseconds=50),
        )

    assert 1 < page_count < 10
    assert connection_closed


@pytest.mark.asyncio
async def test_inner_timeout_is_not_reported_as_the_overall_deadline():
    """A fast inner TimeoutError keeps its own message instead of blaming the deadline."""
    session = AsyncMock()
    session.list_tools.side_effect = TimeoutError("page request timed out")

    @asynccontextmanager
    async def connect():
        """Yield a session whose first page fails well before the deadline."""
        yield session

    client = SimpleNamespace(connect_to_server=connect)

    with (
        patch("nooa.mcp.tool.create_mcp_client", return_value=client),
        pytest.raises(RuntimeError) as exc_info,
    ):
        await MCPManager.create_stdio_server(
            "fast-inner-timeout",
            "paged-server",
            discovery_timeout=timedelta(minutes=5),
        )

    assert "page request timed out" in str(exc_info.value)
    assert "overall" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_async_factory_generates_methods_from_every_page():
    """The async discovery entry point must expose tools beyond page one."""
    session = AsyncMock()
    session.list_tools.side_effect = [
        _page("page_one", next_cursor="cursor-2"),
        _page("page_two", next_cursor="cursor-3"),
        _page("page_three"),
    ]
    client = _client_for(session)

    with patch("nooa.mcp.tool.create_mcp_client", return_value=client):
        tool = await MCPManager.create_stdio_server("paged", "paged-server")

    assert tool._tool_method_names == frozenset(  # type: ignore[attr-defined]
        {"page_one", "page_two", "page_three"}
    )


def test_sync_factory_generates_methods_from_every_page():
    """The synchronous discovery entry point must expose all pages too."""
    session = AsyncMock()
    session.list_tools.side_effect = [
        _page("page_one", next_cursor="cursor-2"),
        _page("page_two"),
    ]
    client = _client_for(session)

    with patch("nooa.mcp.tool.create_mcp_client", return_value=client):
        tool = MCPManager.create_from_server("paged", command="paged-server")

    assert tool._tool_method_names == frozenset(  # type: ignore[attr-defined]
        {"page_one", "page_two"}
    )


@pytest.mark.asyncio
async def test_sync_factory_preserves_timeout_inside_running_loop():
    """A discovery timeout from the worker thread must propagate unchanged."""
    session = AsyncMock()

    async def list_tools(*args, **kwargs):
        """Block until the overall discovery timeout cancels this request."""
        await asyncio.Event().wait()

    session.list_tools.side_effect = list_tools
    client = _client_for(session)

    with (
        patch("nooa.mcp.tool.create_mcp_client", return_value=client),
        pytest.raises(RuntimeError, match="overall 0.02-second timeout"),
    ):
        MCPManager.create_from_server(
            "slow-sync",
            command="paged-server",
            discovery_timeout=timedelta(milliseconds=20),
        )


def test_an_oauth_server_lists_every_page_through_its_one_provider_client(tmp_path, monkeypatch):
    """The provider signs in within the requests: one client lists every page."""
    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path))
    session = AsyncMock()
    session.list_tools.side_effect = [
        _page("page_one", next_cursor="cursor-2"),
        _page("page_two"),
    ]

    with patch("nooa.mcp.tool.create_mcp_client", return_value=_client_for(session)) as create:
        tool = MCPManager.create_from_server(
            "paged",
            url="https://mcp.example.test/mcp",
            transport="streamable-http",
            oauth_open_browser=False,
        )

    assert create.call_count == 1
    assert create.call_args.kwargs["auth"] is not None
    assert create.call_args.kwargs["signin"] is not None
    assert tool._tool_method_names == frozenset(  # type: ignore[attr-defined]
        {"page_one", "page_two"}
    )


def test_oauth_flow_uses_the_shared_discovery_deadline(tmp_path, monkeypatch):
    """A sign-in waiting for the person must not reset or escape the discovery timeout."""
    import asyncio as real_asyncio

    from nooa.mcp import tool as tool_module

    monkeypatch.setenv("NEMO_OO_USER_DIR", str(tmp_path))
    waited = []
    deadlines: list[real_asyncio.Timeout] = []

    class _Asyncio:
        """``asyncio`` for ``nooa.mcp.tool`` that hands the test the discovery deadline."""

        def __getattr__(self, name):
            return getattr(real_asyncio, name)

        @staticmethod
        def timeout(delay):
            scope = real_asyncio.timeout(delay)
            deadlines.append(scope)
            return scope

    monkeypatch.setattr(tool_module, "asyncio", _Asyncio())

    def signing_in_client(**kwargs):
        signin = kwargs["signin"]

        @asynccontextmanager
        async def connect():
            """The provider's sign-in waits for the browser inside the opening."""
            await signin.redirect("https://as.example.test/authorize?state=s")
            waited.append(signin)
            # The deadline expires only now, while the sign-in waits: setup time never counts.
            [deadline] = deadlines
            deadline.reschedule(real_asyncio.get_running_loop().time())
            await signin.callback()
            yield  # pragma: no cover

        return SimpleNamespace(connect_to_server=connect)

    with (
        patch("nooa.mcp.tool.create_mcp_client", side_effect=signing_in_client),
        pytest.raises(RuntimeError, match="overall 60-second timeout"),
    ):
        MCPManager.create_from_server(
            "slow-oauth",
            url="https://mcp.example.test/mcp",
            transport="streamable-http",
            oauth_open_browser=False,
            discovery_timeout=timedelta(seconds=60),
        )

    assert len(waited) == 1
    assert waited[0].url is None  # the deadline cancelled the waiting sign-in


def test_oauth_timeout_cannot_exceed_discovery_timeout():
    """Reject an OAuth wait that cannot fit within the discovery budget."""
    with (
        patch("nooa.mcp.tool.create_mcp_client") as create_client,
        pytest.raises(ValueError, match="oauth_timeout must not exceed discovery_timeout"),
    ):
        MCPManager.create_from_server(
            "invalid-oauth-timeout",
            command="paged-server",
            oauth_timeout=301,
            discovery_timeout=timedelta(minutes=5),
        )

    create_client.assert_not_called()


@pytest.mark.asyncio
async def test_discovery_timeout_must_be_positive():
    """Reject a disabled deadline instead of permitting unbounded discovery."""
    client = _client_for(AsyncMock())

    with (
        patch("nooa.mcp.tool.create_mcp_client", return_value=client),
        pytest.raises(ValueError, match="discovery_timeout must be greater than zero"),
    ):
        await MCPManager.create_stdio_server(
            "invalid-timeout",
            "paged-server",
            discovery_timeout=timedelta(0),
        )
