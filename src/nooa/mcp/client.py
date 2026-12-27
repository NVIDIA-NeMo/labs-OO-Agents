# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import copy
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from typing import Any, Literal, override

import httpx2
from mcp import (
    ClientSession,
    StdioServerParameters,
    stdio_client,
)
from mcp.client.sse import sse_client
from mcp.client.streamable_http import MCP_SESSION_ID, streamable_http_client

# Establishing the connection is not a tool call, so it keeps its own short budget.
# Matches the connect timeout the MCP SDK's own SSE transport defaults to.
CONNECT_TIMEOUT_SECONDS = 5.0
# The SDK leaves a timed-out call's POST open. Unbounded, a server stuck for good hangs every later
# call with no limit and fills the connection pool; at the call timeout + this grace, a slow call
# costs neither its sibling nor the session unless its POST hangs a full minute past its timeout.
STUCK_REQUEST_GRACE_SECONDS = 60.0


class SessionExpired(ConnectionError):
    """The server no longer knows a stateful session: it answered a POST that carried its
    ``Mcp-Session-Id`` with HTTP 404 (``SessionWatch``)."""


class SessionWatch:
    """Marks a streamable-HTTP session dead where the SDK would keep using it.

    The SDK reports a failed POST to its call itself (a JSON-RPC error body as it is, a 404 as
    "Session terminated", any other HTTP error as "Server returned an error response"), but it
    keeps the session open. Two answers mean that every later call on it fails the same way, so
    the session must be replaced (``MCPTool`` then opens a new one):

    - HTTP 404 to a POST that carried the server's ``Mcp-Session-Id``: the server forgot the
      session (``SessionExpired``). A stateless server issues no ID; its 404 answers that request
      alone.
    - HTTP 401 to a POST of a client without an ``httpx2.Auth``: its token is no longer good, and
      only a new session (whose opening is refused, which refreshes the token) gets a new one.
      With an ``httpx2.Auth`` (the SDK's OAuth provider) the 401 is that flow's to handle.

    ``watch(client)`` adds one response event hook to the session's ``httpx2.AsyncClient``;
    ``attach`` puts on the SDK session what ``MCPTool`` reads: ``nooa_failed``, a future whose
    result is the error that ended the session. ``session_id`` is the server's ``Mcp-Session-Id``,
    which the SDK's transport does not hand out. ``refused`` counts the HTTP 401s to POSTs that
    the ``httpx2.Auth`` took over (a token refresh, perhaps a person's sign-in); ``attach`` puts
    its reader on the session as ``nooa_refusals``.
    """

    def __init__(self) -> None:
        self.failed: asyncio.Future[BaseException] = asyncio.get_running_loop().create_future()
        self.session_id: str | None = None
        self.refused = 0

    def fail(self, exc: BaseException) -> None:
        """Report that the session ended with ``exc``; the first report counts."""
        if not self.failed.done():
            self.failed.set_result(exc)

    def failure(self) -> BaseException | None:
        """The error the session ended with, once it did."""
        return self.failed.result() if self.failed.done() else None

    def watch(self, client: httpx2.AsyncClient) -> httpx2.AsyncClient:
        """Show the watch each answer ``client`` gets (a public httpx2 response event hook)."""
        authorizes = client.auth is not None

        async def seen(response: httpx2.Response) -> None:
            request = response.request
            if response.is_success and response.headers.get(MCP_SESSION_ID):
                self.session_id = response.headers[MCP_SESSION_ID]
            if request.method != "POST":
                return
            if response.status_code == httpx2.codes.UNAUTHORIZED and authorizes:
                self.refused += 1  # the auth flow's to handle: it may wait for a sign-in
            elif response.status_code == httpx2.codes.UNAUTHORIZED:
                self.fail(
                    httpx2.HTTPStatusError(
                        f"HTTP 401 {response.reason_phrase} from {request.url}",
                        request=request,
                        response=response,
                    )
                )
            elif response.status_code == httpx2.codes.NOT_FOUND and request.headers.get(
                MCP_SESSION_ID
            ):
                self.fail(
                    SessionExpired(
                        "the MCP server no longer knows the session: it answered a message the "
                        "client sent with HTTP 404"
                    )
                )

        client.event_hooks["response"].append(seen)
        return client

    def refusals(self) -> int:
        """How many 401s the client's ``httpx2.Auth`` took over so far."""
        return self.refused

    def attach(self, session: Any) -> None:
        session.nooa_failed = self.failed
        session.nooa_refusals = self.refusals


@asynccontextmanager
async def open_watched_session(
    url: str,
    watch: SessionWatch,
    make_session: Callable[[Any, Any], ClientSession],
    *,
    headers: dict[str, str] | None,
    call_timeout: float,
    auth: httpx2.Auth | None = None,
) -> AsyncGenerator[ClientSession, None]:
    """Open a streamable-HTTP session that ``watch`` watches; yield the SDK's session once open.

    ``make_session(read, write)`` makes the SDK's session over the transport's streams. Its
    httpx2 client waits ``CONNECT_TIMEOUT_SECONDS`` to connect and reads for ``call_timeout`` +
    ``STUCK_REQUEST_GRACE_SECONDS``: the SDK's request timeout is a call's clock, and the read
    timeout (which ends the whole transport) only a stuck server's. An opening the watch saw refused with HTTP 401 raises
    that ``httpx2.HTTPStatusError`` (the SDK reports it as "Server returned an error response"),
    so that the token can be refreshed.
    """
    http_client = watch.watch(
        httpx2.AsyncClient(
            headers=headers or None,
            timeout=httpx2.Timeout(
                None,
                connect=CONNECT_TIMEOUT_SECONDS,
                read=call_timeout + STUCK_REQUEST_GRACE_SECONDS,
            ),
            auth=auth,
        )
    )
    async with (
        http_client,
        streamable_http_client(url=url, http_client=http_client) as (read, write),
        make_session(read, write) as session,
    ):
        try:
            await session.initialize()
        except Exception as exc:
            failure = watch.failure()
            if failure is None:
                raise
            raise failure from exc
        watch.attach(session)
        yield session


class MCPBaseClient(ABC):
    """Base client for creating an MCP transport session and connecting to an MCP server.

    Args:
        tool_call_timeout: Timeout for tool calls
    """

    def __init__(
        self,
        tool_call_timeout: timedelta = timedelta(seconds=60),
    ):
        self._tool_call_timeout = tool_call_timeout

    @property
    @abstractmethod
    def transport(self) -> Literal["sse", "stdio", "streamable-http"]:
        """Return the transport type."""

    @property
    @abstractmethod
    def server_config(self) -> dict[str, Any]:
        """Return the server configuration."""

    @property
    def tool_call_timeout(self) -> timedelta:
        """Return the timeout for tool calls."""
        return self._tool_call_timeout

    @abstractmethod
    @asynccontextmanager
    async def connect_to_server(self) -> AsyncGenerator[ClientSession, None]:
        """Establish a session with an MCP server within an async context.

        Raises:
            Various exceptions depending on transport:
            - Connection errors (network failures, DNS errors, timeouts)
            - Authentication errors (401 Unauthorized, OAuth errors)
            - Protocol errors (MCP initialization failures)
            - Process errors (for stdio: command not found, permission denied)
        """
        yield  # type: ignore[misc]


class MCPSSEClient(MCPBaseClient):
    """Client for creating a session and connecting to an MCP server using SSE.

    Args:
        url: The URL of the MCP server
        tool_call_timeout: Timeout for tool calls
        headers: Optional custom HTTP headers to include in requests (e.g., for authentication)
    """

    # The SDK's SSE transport reports a refused POST (an HTTP 401 or 500) to nobody: it only ends
    # its writer. The call waits for its timeout, the next call fails at once ("Connection
    # closed"), and the one after opens a new session.

    def __init__(
        self,
        url: str,
        tool_call_timeout: timedelta = timedelta(seconds=60),
        headers: dict[str, str] | None = None,
        auth: httpx2.Auth | None = None,
    ):
        super().__init__(tool_call_timeout=tool_call_timeout)
        self._url = url
        self._headers = headers or {}
        self._auth = auth

    @property
    def transport(self) -> Literal["sse", "stdio", "streamable-http"]:
        """Return the transport type."""
        return "sse"

    @property
    def server_config(self) -> dict[str, Any]:
        """Return the server configuration."""
        return {
            "url": self._url,
            "headers": self._headers,
            "transport": self.transport,
        }

    @property
    def url(self) -> str:
        """Return the server URL."""
        return self._url

    @property
    def headers(self) -> dict[str, str]:
        """Return the custom headers configured for this client."""
        return self._headers

    @asynccontextmanager
    @override
    async def connect_to_server(self):
        """Establish a session with an MCP SSE server within an async context.

        Raises:
            httpx2.ConnectError: If connection to server fails (network error, DNS failure)
            httpx2.TimeoutException: If connection times out
            httpx2.HTTPStatusError: If server returns HTTP error (e.g., 401, 500)
            MCPError: If the server answers ``initialize`` with an error, or it times out
        """
        async with (
            sse_client(
                url=self._url,
                headers=self._headers if self._headers else None,
                auth=self._auth,
            ) as (read, write),
            ClientSession(
                read,
                write,
                read_timeout_seconds=self._tool_call_timeout.total_seconds(),
            ) as session,
        ):
            await session.initialize()
            yield session


class MCPStdioClient(MCPBaseClient):
    """Client for creating a session and connecting to an MCP server using stdio.

    This is a local transport that spawns the MCP server process and communicates
    with it over stdin/stdout.

    Args:
        command: The command to run
        args: Additional arguments for the command
        env: Environment variables to set for the process
        tool_call_timeout: Timeout for tool calls
    """

    def __init__(
        self,
        command: str,
        args: list[str] | None = None,
        env: dict[str, str] | None = None,
        tool_call_timeout: timedelta = timedelta(seconds=60),
    ):
        super().__init__(tool_call_timeout=tool_call_timeout)
        self._command = command
        self._args = args
        self._env = env

    @property
    def transport(self) -> Literal["sse", "stdio", "streamable-http"]:
        """Return the transport type."""
        return "stdio"

    @property
    def server_config(self) -> dict[str, Any]:
        """Return the server configuration."""
        return {
            "command": self._command,
            "args": self._args or [],
            "env": self._env,
            "transport": self.transport,
        }

    @property
    def command(self) -> str:
        """Return the command to run."""
        return self._command

    @property
    def args(self) -> list[str] | None:
        """Return the command arguments."""
        return self._args

    @property
    def env(self) -> dict[str, str] | None:
        """Return the environment variables."""
        return self._env

    @asynccontextmanager
    @override
    async def connect_to_server(self):
        """Establish a session with an MCP server via stdio within an async context.

        Raises:
            FileNotFoundError: If command is not found in PATH
            PermissionError: If command cannot be executed
            RuntimeError: If process spawn fails or session initialization fails (MCP protocol error)
        """

        server_params = StdioServerParameters(
            command=self._command, args=self._args or [], env=self._env
        )
        async with (
            stdio_client(server_params) as (read, write),
            ClientSession(
                read,
                write,
                read_timeout_seconds=self._tool_call_timeout.total_seconds(),
            ) as session,
        ):
            await session.initialize()
            yield session


class MCPStreamableHTTPClient(MCPBaseClient):
    """Client for creating a session and connecting to an MCP server using streamable-http.

    Args:
        url: The URL of the MCP server
        headers: Optional custom HTTP headers to include in requests (e.g., for authentication)
        tool_call_timeout: Timeout for tool calls
    """

    def __init__(
        self,
        url: str,
        headers: dict[str, str] | None = None,
        tool_call_timeout: timedelta = timedelta(seconds=60),
        auth: httpx2.Auth | None = None,
    ):
        super().__init__(tool_call_timeout=tool_call_timeout)
        self._url = url
        self._headers = headers or {}
        self._auth = auth
        # The watches of the sessions open now, oldest first (a retired session may still drain
        # its calls while the next one is open): ``mcp_session_id`` reads the newest.
        self._watches: list[SessionWatch] = []

    @property
    def transport(self) -> Literal["sse", "stdio", "streamable-http"]:
        """Return the transport type."""
        return "streamable-http"

    @property
    def server_config(self) -> dict[str, Any]:
        """Return the server configuration."""
        return {
            "url": self._url,
            "headers": self._headers,
            "transport": self.transport,
        }

    @property
    def url(self) -> str:
        """Return the server URL."""
        return self._url

    @property
    def headers(self) -> dict[str, str]:
        """Return the custom headers configured for this client."""
        return self._headers

    @property
    def mcp_session_id(self) -> str | None:
        """Return the MCP transport-level session ID if available.

        This is the session ID assigned by the MCP server (from the mcp-session-id header),
        which can be used for correlating backend sessions with MCP server sessions.

        Returns:
            The MCP session ID string of the newest open session, or None if not connected or
            not available.
        """
        return self._watches[-1].session_id if self._watches else None

    def __deepcopy__(self, memo: dict[int, Any]) -> MCPStreamableHTTPClient:
        # A copy has the configuration, not the open sessions: their watches hold futures of
        # the loop they run on, which cannot be copied, and belong to this client's sessions.
        clone = object.__new__(type(self))
        memo[id(self)] = clone
        for key, value in self.__dict__.items():
            if key != "_watches":
                setattr(clone, key, copy.deepcopy(value, memo))
        clone._watches = []
        return clone

    @asynccontextmanager
    @override
    async def connect_to_server(self):
        """Establish a session with an MCP server via streamable-http within an async context.

        Raises:
            httpx2.ConnectError: If connection to server fails (network error, DNS failure)
            httpx2.TimeoutException: If connection times out
            httpx2.HTTPStatusError: If the server refuses the opening with HTTP 401
            MCPError: If the server answers ``initialize`` with an error (an HTTP error other
                than 401 reads "Server returned an error response"), or it times out
        """
        seconds = self._tool_call_timeout.total_seconds()
        watch = SessionWatch()
        # The SDK's transport keeps the session ID to itself; the watch reads its header.
        self._watches.append(watch)
        try:
            async with open_watched_session(
                self._url,
                watch,
                lambda read, write: ClientSession(read, write, read_timeout_seconds=seconds),
                headers=self._headers,
                call_timeout=seconds,
                auth=self._auth,
            ) as session:
                yield session
        finally:
            # A session that closes takes only its own ID away, not a newer session's.
            self._watches.remove(watch)


def create_mcp_client(
    transport: Literal["stdio", "sse", "streamable-http"],
    url: str | None = None,
    command: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    tool_call_timeout: timedelta = timedelta(seconds=60),
    auth: httpx2.Auth | None = None,
    signin: Any = None,
) -> MCPBaseClient:
    """Create an MCP client based on the transport type and configuration.

    Args:
        transport: Transport type - "stdio", "sse", or "streamable-http"
        url: The URL of the MCP server (required for sse and streamable-http transports)
        command: Command to run the server (required for stdio transport)
        args: Command arguments (optional, for stdio transport)
        env: Environment variables for the server process (optional, for stdio transport)
        headers: Optional custom HTTP headers to include in requests (for HTTP transports)
        tool_call_timeout: How long one tool call may take before it fails
        auth: An ``httpx2.Auth`` for the HTTP transports' requests, such as the MCP SDK's
            OAuth provider (``nooa.mcp.auth.oauth_provider``): it answers a 401 (refresh or
            sign-in) within the request.
        signin: The provider's sign-in handlers (``nooa.mcp.auth.PastedSignIn``): with
            them the client is an ``AuthorizedHTTPClient``, whose response timeouts stop
            while a person signs in.

    Returns:
        An MCPBaseClient instance configured for the specified transport

    Raises:
        ValueError: If required parameters are missing for the specified transport,
            or if both url and command are None, or if transport is unsupported
    """
    if url is None and command is None:
        raise ValueError("Either url or command must be provided")
    if transport not in ("stdio", "sse", "streamable-http"):
        raise ValueError(
            f"Unsupported transport type: {transport}. Use 'stdio', 'sse', or 'streamable-http'"
        )
    if (auth is not None or signin is not None) and transport == "stdio":
        raise ValueError("auth applies to the HTTP transports only")
    if signin is not None:
        if auth is None or url is None:
            raise ValueError("signin needs auth and a url")
        from .auth import AuthorizedHTTPClient  # it builds on this module

        return AuthorizedHTTPClient(
            url,
            provider=auth,
            signin=signin,
            headers=headers,
            transport=transport,
            tool_call_timeout=tool_call_timeout,
        )

    match transport:
        case "stdio":
            if command is None:
                raise ValueError("command must be provided for stdio transport")
            return MCPStdioClient(
                command=command, args=args, env=env, tool_call_timeout=tool_call_timeout
            )
        case "sse":
            if url is None:
                raise ValueError("url must be provided for sse transport")
            return MCPSSEClient(
                url=url, headers=headers, tool_call_timeout=tool_call_timeout, auth=auth
            )
        case "streamable-http":
            if url is None:
                raise ValueError("url must be provided for streamable-http transport")
            return MCPStreamableHTTPClient(
                url=url, headers=headers, tool_call_timeout=tool_call_timeout, auth=auth
            )
        case _:
            raise ValueError(
                f"Unsupported transport type: {transport}. Use 'stdio', 'sse', or 'streamable-http'"
            )
