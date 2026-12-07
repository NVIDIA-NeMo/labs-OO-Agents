# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from datetime import timedelta
from importlib.metadata import version as distribution_version
from typing import Any, Literal, override

import httpx
from mcp import (
    ClientSession,
    StdioServerParameters,
    stdio_client,
)
from mcp.client.sse import sse_client
from mcp.client.streamable_http import streamable_http_client

# Establishing the connection is not a tool call, so it keeps its own short budget.
# Matches the connect timeout the MCP SDK's own SSE transport defaults to.
CONNECT_TIMEOUT_SECONDS = 5.0

# Closing a streamable-HTTP session sends a DELETE. A server that hangs must not hold the close,
# and with it the caller of ``close_tool``, for a whole tool-call timeout.
TERMINATE_TIMEOUT_SECONDS = 2.0

# MCP 1.x accepts ``timedelta`` while MCP 2.x accepts numeric seconds. Keep
# NOOA's public timeout API stable and adapt only at the SDK boundary.
_MCP_READ_TIMEOUT_USES_FLOAT = int(distribution_version("mcp").split(".", 1)[0]) >= 2


def _session_read_timeout(timeout: timedelta) -> Any:
    """Return the timeout representation expected by the installed MCP SDK."""
    if _MCP_READ_TIMEOUT_USES_FLOAT:
        return timeout.total_seconds()
    return timeout


class RefusedToolCalls:
    """The ``tools/call`` requests a streamable-HTTP server refused with HTTP 404, by tool name.

    A server that no longer knows a session answers its requests with 404, and the MCP SDK
    reports that as an error a server could also send itself after running the tool. Installed
    as an ``httpx`` response hook, this records the refusals the client saw itself, so that a
    caller can tell a request that was provably not run. Each refusal vouches for one call.
    """

    def __init__(self) -> None:
        self._by_tool: Counter[str] = Counter()

    async def note(self, response: httpx.Response) -> None:
        """The ``httpx`` response hook. Only a POST carries a request to the server."""
        request = response.request
        if response.status_code != httpx.codes.NOT_FOUND or request.method != "POST":
            return
        try:
            message = json.loads(request.content)
            name = message["params"]["name"] if message.get("method") == "tools/call" else None
        except Exception:  # a streamed or unexpected body: no proof, so no record
            return
        if isinstance(name, str):
            self._by_tool[name] += 1

    def take(self, tool_name: str) -> bool:
        """Use up one recorded refusal of ``tool_name``; False when there is none."""
        if self._by_tool[tool_name] <= 0:
            return False
        self._by_tool[tool_name] -= 1
        return True


def _json_rpc_request(request: httpx.Request) -> bool:
    """Whether ``request`` carries a JSON-RPC request (it has a method and an id)."""
    try:
        message = json.loads(request.content)
    except Exception:  # a streamed or unexpected body
        return False
    return isinstance(message, dict) and "method" in message and "id" in message


class _WatchedBody(httpx.AsyncByteStream):
    """A POST's response body that reports a failure while it is read, and when it ends.

    The MCP SDK drops such a failure: an SSE reply that breaks off without an event id is not
    resumed and reported to nobody, and a JSON reply's error goes to the session, which ignores
    it. A call would wait for its read timeout. A body that sent a complete event with an id is
    left alone: the SDK resumes that stream with the id.
    """

    def __init__(
        self,
        inner: Any,
        on_failure: Callable[[BaseException], None],
        on_end: Callable[[], None] = lambda: None,
    ) -> None:
        self._inner = inner
        self._on_failure = on_failure
        self._on_end = on_end
        self._resumable = False
        self._line = b""
        # An ``id:`` field of the event being read; it counts once the event is complete.
        self._pending_id = False

    def _scan(self, chunk: bytes) -> None:
        """Look for a complete SSE event with an ``id:`` field: the SDK resumes from its id.

        The SDK takes an event's id only when the event is dispatched, at the blank line that
        ends it. An event that breaks off before it leaves nothing to resume from.
        """
        if self._resumable:
            return
        *lines, self._line = (self._line + chunk).split(b"\n")
        for raw in lines:
            line = raw.rstrip(b"\r")
            if not line:
                if self._pending_id:
                    self._resumable = True
                    return
            elif line.startswith(b"id:") and line[3:].strip():
                self._pending_id = True

    async def __aiter__(self) -> AsyncIterator[bytes]:
        try:
            async for chunk in self._inner:
                self._scan(chunk)
                yield chunk
        except httpx.TimeoutException:
            raise  # the session's own read timeout reports a reply that is late
        except Exception as exc:
            if not self._resumable:
                self._on_failure(exc)
            raise
        finally:
            self._on_end()

    async def aclose(self) -> None:
        try:
            await self._inner.aclose()
        finally:
            self._on_end()


class SessionOpenFailed(ConnectionError):
    """The session failed while it opened, before any tool call was sent on it.

    Raised when the client saw a reply break off (see ``SessionWatch``) during ``initialize``
    or the listing of tools at open. No call was sent, so one may be sent on a new session.
    """


# A JSON-RPC request's POST may wait for its reply this much longer than the call itself. A
# call that timed out leaves its POST waiting; a sibling that was already in flight then may
# still take a whole timeout of its own. httpx giving up on that POST would end the transport,
# and every sibling with it, so httpx waits more than two timeouts: the SDK's fires first.
_POST_READ_MARGIN_SECONDS = 5.0


def post_read_timeout(tool_call_seconds: float) -> float:
    """The httpx read timeout of a JSON-RPC request's POST, for a call timeout of this many seconds."""
    return 2 * tool_call_seconds + _POST_READ_MARGIN_SECONDS


class SessionWatch:
    """Watches the HTTP traffic of one streamable-HTTP session for failures the SDK drops.

    Its ``event_hooks`` go on the session's ``httpx.AsyncClient``; ``attach`` puts on the SDK
    session what ``MCPTool`` reads: ``nooa_take_refused_call`` (see ``RefusedToolCalls``) and
    ``nooa_failed``, a future whose result is the error that ended the session. It is set when
    a reply body breaks off (the server went away mid reply), or when the server answers a
    message that is not a request (the client's reply to a server's request, or a
    notification) with HTTP 404: it no longer knows the session, and the SDK only drops such a
    message. The session's DELETE at close gets a short timeout.

    ``nooa_requests_in_flight()`` counts the JSON-RPC requests whose POST has not ended: a call
    its caller cancelled stays in flight on the server until then. A POST that fails before its
    response arrives is never uncounted, which errs on the side of "a call may have run".

    With ``tool_call_seconds``, a request's POST waits for its reply longer than the call does
    (``post_read_timeout``), so that the SDK's timeout of one call fires first and leaves the
    transport, and the other calls in flight on it, alone.
    """

    def __init__(self, tool_call_seconds: float | None = None) -> None:
        self.refused = RefusedToolCalls()
        self.failed: asyncio.Future[BaseException] = asyncio.get_running_loop().create_future()
        self._post_read = (
            None if tool_call_seconds is None else post_read_timeout(tool_call_seconds)
        )
        self._in_flight: set[httpx.Request] = set()

    def fail(self, exc: BaseException) -> None:
        """Report that the session ended with ``exc``; the first report counts."""
        if not self.failed.done():
            self.failed.set_result(exc)

    async def guard(self, operation: Awaitable[Any]) -> Any:
        """Await ``operation`` of a session that opens; a failure the watch sees ends it at once.

        Raises ``SessionOpenFailed`` then, instead of waiting for the read timeout.
        """
        task = asyncio.ensure_future(operation)
        try:
            await asyncio.wait({task, self.failed}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            task.cancel()
            raise
        if task.done():
            return task.result()
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        failure = self.failed.result()
        raise SessionOpenFailed(
            f"the MCP session failed while it opened: {type(failure).__name__}: {failure}"
        ) from failure

    def requests_in_flight(self) -> int:
        """How many JSON-RPC requests have a POST that has not ended."""
        return len(self._in_flight)

    @property
    def event_hooks(self) -> dict[str, list[Callable[..., Any]]]:
        return {"request": [self._request], "response": [self.refused.note, self._response]}

    def attach(self, session: Any) -> None:
        session.nooa_take_refused_call = self.refused.take
        session.nooa_failed = self.failed
        session.nooa_requests_in_flight = self.requests_in_flight

    async def _request(self, request: httpx.Request) -> None:
        if request.method == "DELETE":
            request.extensions["timeout"] = httpx.Timeout(TERMINATE_TIMEOUT_SECONDS).as_dict()
        elif request.method == "POST" and _json_rpc_request(request):
            self._in_flight.add(request)
            if self._post_read is not None:
                timeout = dict(request.extensions.get("timeout") or {})
                timeout["read"] = self._post_read
                request.extensions["timeout"] = timeout

    async def _response(self, response: httpx.Response) -> None:
        request = response.request
        if request.method != "POST":
            return
        if not response.is_success:
            self._in_flight.discard(request)  # answered: whatever ran, the request is over
        if response.status_code == httpx.codes.NOT_FOUND:
            if not _json_rpc_request(request):
                # A request refused with 404 gets the SDK's "Session terminated" error itself.
                self.fail(
                    ConnectionError(
                        "the MCP server no longer knows the session: it answered a message "
                        "the client sent with HTTP 404; a call in flight may have run"
                    )
                )
            return
        if response.is_success:
            response.stream = _WatchedBody(
                response.stream, self.fail, lambda: self._in_flight.discard(request)
            )


class MCPBaseClient(ABC):
    """Base client for creating an MCP transport session and connecting to an MCP server.

    Args:
        tool_call_timeout: Timeout for tool calls
    """

    # Whether an MCPTool may keep one session from ``connect_to_server`` open for all its calls.
    # A client that owns the lifetime of its sessions sets this to False and gets one per call.
    reuse_session: bool = True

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

    # The SDK's SSE transport does not report a refused request (for example an HTTP 401) to
    # anyone: it only closes its write stream. A call on a kept session would then wait for its
    # read timeout, so SSE tools open a session per call.
    reuse_session = False

    def __init__(
        self,
        url: str,
        tool_call_timeout: timedelta = timedelta(seconds=60),
        headers: dict[str, str] | None = None,
    ):
        super().__init__(tool_call_timeout=tool_call_timeout)
        self._url = url
        self._headers = headers or {}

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
            httpx.ConnectError: If connection to server fails (network error, DNS failure)
            httpx.TimeoutException: If connection times out
            httpx.HTTPStatusError: If server returns HTTP error (e.g., 401, 500)
            RuntimeError: If session initialization fails (MCP protocol error)
        """
        async with (
            sse_client(
                url=self._url,
                headers=self._headers if self._headers else None,
            ) as (read, write),
            ClientSession(
                read,
                write,
                read_timeout_seconds=_session_read_timeout(self._tool_call_timeout),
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
                read_timeout_seconds=_session_read_timeout(self._tool_call_timeout),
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
    ):
        super().__init__(tool_call_timeout=tool_call_timeout)
        self._url = url
        self._headers = headers or {}
        # Callback to retrieve MCP session ID from the transport layer
        self._get_mcp_session_id: Callable[[], str | None] | None = None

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
            The MCP session ID string, or None if not connected or not available.
        """
        if self._get_mcp_session_id is not None:
            return self._get_mcp_session_id()
        return None

    @asynccontextmanager
    @override
    async def connect_to_server(self):
        """Establish a session with an MCP server via streamable-http within an async context.

        Raises:
            httpx.ConnectError: If connection to server fails (network error, DNS failure)
            httpx.TimeoutException: If connection times out
            httpx.HTTPStatusError: If server returns HTTP error (e.g., 401 Unauthorized, 500)
            RuntimeError: If session initialization fails (MCP protocol error)
        """
        # Create httpx client with custom headers.
        # streamable_http_client expects a pre-configured httpx.AsyncClient, so this
        # client's timeouts are the only ones that apply: the transport has no timeout
        # arguments of its own to fall back on. Reading the response has to be allowed
        # to take as long as a tool call may take, or a slow tool's reply arrives on a
        # stream httpx already abandoned and the caller waits forever.
        # A server that no longer knows the session answers 404, which the SDK turns into an
        # error that a server could also send itself. Seeing the 404 here tells the two apart.
        # The SDK also drops a reply that breaks off and a 404 to the client's own reply: the
        # watch reports both, so that a call does not wait for its read timeout.
        watch = SessionWatch(self._tool_call_timeout.total_seconds())

        http_client = httpx.AsyncClient(
            headers=self._headers if self._headers else None,
            timeout=httpx.Timeout(
                self._tool_call_timeout.total_seconds(),
                connect=CONNECT_TIMEOUT_SECONDS,
            ),
            event_hooks=watch.event_hooks,
        )

        try:
            async with (
                http_client,
                streamable_http_client(url=self._url, http_client=http_client) as transport_streams,
            ):
                read, write = transport_streams[:2]
                get_session_id = transport_streams[2] if len(transport_streams) > 2 else None
                # Store the session ID callback for later retrieval
                self._get_mcp_session_id = get_session_id
                async with ClientSession(
                    read,
                    write,
                    read_timeout_seconds=_session_read_timeout(self._tool_call_timeout),
                ) as session:
                    # A reply that breaks off fails the opening at once, not after the timeout.
                    await watch.guard(session.initialize())
                    # Read by MCPTool: refused calls, and the failures the SDK drops.
                    watch.attach(session)
                    yield session
        finally:
            # Clear the session ID callback when disconnected
            self._get_mcp_session_id = None


def create_mcp_client(
    transport: Literal["stdio", "sse", "streamable-http"],
    url: str | None = None,
    command: str | None = None,
    args: list[str] | None = None,
    env: dict[str, str] | None = None,
    headers: dict[str, str] | None = None,
    tool_call_timeout: timedelta = timedelta(seconds=60),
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

    Returns:
        An MCPBaseClient instance configured for the specified transport

    Raises:
        ValueError: If required parameters are missing for the specified transport,
            or if both url and command are None, or if transport is unsupported
    """
    if url is None and command is None:
        raise ValueError("Either url or command must be provided")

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
            return MCPSSEClient(url=url, headers=headers, tool_call_timeout=tool_call_timeout)
        case "streamable-http":
            if url is None:
                raise ValueError("url must be provided for streamable-http transport")
            return MCPStreamableHTTPClient(
                url=url, headers=headers, tool_call_timeout=tool_call_timeout
            )
        case _:
            raise ValueError(
                f"Unsupported transport type: {transport}. Use 'stdio', 'sse', or 'streamable-http'"
            )
