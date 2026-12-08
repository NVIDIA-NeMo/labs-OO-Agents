# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable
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
from mcp.types import (
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    ErrorData,
    JSONRPCError,
    jsonrpc_message_adapter,
)
from pydantic import ValidationError

logger = logging.getLogger(__name__)

# Establishing the connection is not a tool call, so it keeps its own short budget.
# Matches the connect timeout the MCP SDK's own SSE transport defaults to.
CONNECT_TIMEOUT_SECONDS = 5.0

# Closing a streamable-HTTP session sends a DELETE. A server that hangs must not hold the close,
# and with it the caller of ``close_tool``, for a whole tool-call timeout.
TERMINATE_TIMEOUT_SECONDS = 2.0


def _json_rpc_message(request: httpx2.Request) -> dict[str, Any] | None:
    """The JSON-RPC message ``request`` carries, or None for a streamed or unexpected body."""
    try:
        message = json.loads(request.content)
    except Exception:  # a streamed or unexpected body
        return None
    return message if isinstance(message, dict) else None


def _json_rpc_request(request: httpx2.Request) -> bool:
    """Whether ``request`` carries a JSON-RPC request (it has a method and an id)."""
    message = _json_rpc_message(request)
    return message is not None and "method" in message and "id" in message


def _initialized_notification(request: httpx2.Request) -> bool:
    """Whether ``request`` carries the client's ``notifications/initialized``."""
    message = _json_rpc_message(request)
    return message is not None and message.get("method") == "notifications/initialized"


def _json_rpc_notification(request: httpx2.Request) -> bool:
    """Whether ``request`` carries a JSON-RPC notification (a method and no id): nothing waits on it."""
    message = _json_rpc_message(request)
    return message is not None and "method" in message and "id" not in message


async def _json_rpc_error(response: httpx2.Response) -> ErrorData | None:
    """The JSON-RPC error an HTTP error's body holds (the SDK passes it on to the caller), or None.

    The body must pass the check the SDK's streamable-HTTP transport makes before it passes the
    error on (a ``JSONRPCError`` of ``jsonrpc_message_adapter``); the SDK reports any other body
    as "Server returned an error response". The body is read here; httpx2 keeps it for the SDK.
    """
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return None
    try:
        message = jsonrpc_message_adapter.validate_json(await response.aread(), by_name=False)
    except (httpx2.StreamError, ValidationError):  # the body broke off, or the SDK rejects it
        return None
    return message.error if isinstance(message, JSONRPCError) else None


async def _server_words(response: httpx2.Response) -> str | None:
    """The message of a JSON-RPC-like error in a body the SDK does not pass on, if it has one."""
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return None
    try:
        message = json.loads(await response.aread())
    except Exception:  # not JSON, or the body broke off
        return None
    error = message.get("error") if isinstance(message, dict) else None
    words = error.get("message") if isinstance(error, dict) else None
    if not isinstance(words, str) or not words.strip():
        return None
    return words.strip()[:500]


# HTTP errors that say the server did not process the request: the call did not run. Any other
# status (a 500, or a gateway's 502 or 504) may come after the call ran. A 503 is not one: a proxy
# (Envoy, Istio: "upstream connect error or disconnect/reset before headers") sends it also after
# the upstream server ran the request.
_NOT_PROCESSED = frozenset({400, 403, 405, 406, 408, 413, 414, 415, 429, 431})


def _refusal_answer(response: httpx2.Response, words: str | None = None) -> httpx2.Response:
    """A JSON-RPC error answer to the request ``response`` answered with an HTTP error.

    Given to the SDK in place of the HTTP error, which it would report as "Server returned an
    error response", without the status, and which ``MCPTool`` could not tell apart from a lost
    reply. It says "refused" only for a status that means the request was not processed
    (``_NOT_PROCESSED``); after any other the call may have run. ``words``: the server's message.
    """
    request = response.request
    request_id = json.loads(request.content)["id"]
    status = f"HTTP {response.status_code} {response.reason_phrase}".rstrip()
    if response.status_code in _NOT_PROCESSED:
        message = f"the MCP server refused the request with {status}"
    else:
        message = f"the MCP server answered the request with {status}; the call may have run"
    if words:
        message += f": {words}"
    answer = {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": INTERNAL_ERROR,
            "message": message,
            "data": {"http_status": response.status_code},
        },
    }
    return httpx2.Response(
        response.status_code,
        headers={"content-type": "application/json"},
        content=json.dumps(answer).encode(),
        request=request,
    )


class SessionOpenFailed(ConnectionError):
    """The session failed while it opened, before any tool call was sent on it.

    Raised when the client saw the session end (see ``SessionWatch``) during ``initialize``.
    No call was sent, so one may be sent on a new session.
    """


class SessionOpenRefused(httpx2.HTTPStatusError):
    """The server refused the opening of a session (not with a 401): no call was sent on it.

    Not resent: the server answered, and would most likely refuse a new opening the same way.
    """


# A JSON-RPC request's POST may wait for its reply this much longer than the call itself. A
# call that timed out leaves its POST waiting; a sibling that was already in flight then may
# still take a whole timeout of its own. httpx2 giving up on that POST raises outside the SDK's
# catch and ends the transport, and every sibling with it, so httpx2 waits more than two
# timeouts: the SDK's per-request clock fires first.
_POST_READ_MARGIN_SECONDS = 5.0


def post_read_timeout(tool_call_seconds: float) -> float:
    """The httpx2 read timeout of a JSON-RPC request's POST, for a call timeout of this many seconds."""
    return 2 * tool_call_seconds + _POST_READ_MARGIN_SECONDS


class SessionWatch:
    """Watches the HTTP traffic of one streamable-HTTP session for what the SDK drops or hides.

    ``watch(client)`` makes the session's ``httpx2.AsyncClient`` show the watch each final
    answer (after any ``httpx2.Auth`` flow), and its ``event_hooks`` set the timeouts of each
    request. ``attach`` puts on the SDK session what ``MCPTool`` reads: ``nooa_failed``, a future
    whose result is the error that ended the session. It is set when the server answers a POST
    of an open session with:

    - HTTP 404: it no longer knows the session. The SDK drops a 404 to a message that is not a
      request (the client's reply to a server's request, or a notification), so a call in flight
      would wait for its timeout, and passes on a 404 to a request as whatever error the body
      holds ("Session not found"), which does not say that the session is gone. Only a 404 whose
      body is a JSON-RPC METHOD_NOT_FOUND error answers that request alone.
    - HTTP 401 to any POST, whatever its body: the token is no longer good. It is reported as the
      ``httpx2.HTTPStatusError`` it is; a caller needs a 401 to refresh its token.
    - Any other HTTP error to the client's reply to a server's request (a JSON-RPC response or
      error, such as the answer to a ping or a sampling request during a call): the SDK drops it,
      so the reply is lost and the call that waits on the server would wait for its timeout.

    Any other HTTP error to a notification (such as ``notifications/cancelled`` after a call
    timed out or was cancelled, or ``notifications/initialized``) is logged and ignored: nothing
    waits on a notification, and the session and the calls in flight on it go on.

    Any other HTTP error to a request without a JSON-RPC error in its body that the SDK accepts
    (``_json_rpc_error``), such as a 429 or a 504, answers that request alone: the SDK would
    report it as "Server returned an error response", without the status, so the watch gives the
    SDK a JSON-RPC error answer in its place that says the status, and whether the call may have
    run (``_refusal_answer``), and the session goes on. While the session opens, ``guard`` raises
    the ``httpx2.HTTPStatusError`` of any such refusal (and of a 401) in place of the SDK's error;
    for a refusal it says that the session could not open and the call was not sent.

    The session's DELETE at close gets a short timeout. ``session_id`` is the server's
    ``mcp-session-id``, which the SDK's transport no longer hands out.

    With ``tool_call_seconds``, a request's POST waits for its reply longer than the call does
    (``post_read_timeout``), so that the SDK's timeout of one call fires first and leaves the
    transport, and the other calls in flight on it, alone.
    """

    def __init__(self, tool_call_seconds: float | None = None) -> None:
        self.failed: asyncio.Future[BaseException] = asyncio.get_running_loop().create_future()
        self.session_id: str | None = None
        # The HTTP error a request was refused with while the session opened.
        self._refused: httpx2.HTTPStatusError | None = None
        self._open = False
        # Set once the POST of ``notifications/initialized`` has its answer (or failed): the SDK
        # sends it in the background after ``initialize`` returned, and its 404 or 401 ends the
        # session before any call may be sent on it.
        self._initialized = asyncio.Event()
        # Set once that POST has started.
        self._initialized_sent = False
        self._post_read = (
            None if tool_call_seconds is None else post_read_timeout(tool_call_seconds)
        )
        # How long the opening waits for the answer to a ``notifications/initialized`` it sent:
        # the SDK's writer sends a call only after that answer, so the call would wait anyway.
        self._initialized_seconds = max(CONNECT_TIMEOUT_SECONDS, tool_call_seconds or 0.0)

    def fail(self, exc: BaseException) -> None:
        """Report that the session ended with ``exc``; the first report counts."""
        if not self.failed.done():
            self.failed.set_result(exc)

    async def guard(self, operation: Awaitable[Any]) -> Any:
        """Await ``operation`` of a session that opens; a failure the watch sees ends it at once.

        Raises ``SessionOpenFailed`` then, instead of waiting for the read timeout. An opening
        the server refused with an HTTP error raises that ``httpx2.HTTPStatusError``. The opening
        lasts until the answer to ``notifications/initialized``, which the SDK sends after
        ``initialize`` returned (at most ``CONNECT_TIMEOUT_SECONDS`` for it to leave). Once it
        left, the opening fails (``SessionOpenFailed``) if it is not answered within the call
        timeout: the SDK's writer sends a call only after that answer, so the call would wait
        behind it and could land on a session that answer ended.
        """
        task = asyncio.ensure_future(operation)
        try:
            await asyncio.wait({task, self.failed}, return_when=asyncio.FIRST_COMPLETED)
        except BaseException:
            task.cancel()
            raise
        if task.done():
            if self._refused is not None and not task.cancelled() and task.exception():
                raise self._refused from task.exception()
            result = task.result()
            if not self.failed.done():
                # The opening ends with the answer to ``notifications/initialized``: a session it
                # ends takes no call (bounded: a server that holds that answer delays the opening).
                answered = asyncio.ensure_future(self._initialized.wait())
                try:
                    await asyncio.wait(
                        {answered, self.failed},
                        timeout=CONNECT_TIMEOUT_SECONDS,
                        return_when=asyncio.FIRST_COMPLETED,
                    )
                    if not answered.done() and self._initialized_sent:
                        await asyncio.wait(
                            {answered, self.failed},
                            timeout=self._initialized_seconds - CONNECT_TIMEOUT_SECONDS,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                finally:
                    answered.cancel()
                unanswered = self._initialized_sent and not self._initialized.is_set()
                if unanswered and not self.failed.done():
                    raise SessionOpenFailed(
                        "the MCP session failed while it opened: the server did not answer "
                        f"notifications/initialized within {self._initialized_seconds:g} seconds; "
                        "the call was not sent"
                    )
            if not self.failed.done():
                return result
        else:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        failure = self.failed.result()
        if failure is self._refused:
            raise failure  # an HTTP 401 while the session opened
        raise SessionOpenFailed(
            f"the MCP session failed while it opened: {type(failure).__name__}: {failure}; "
            "the call was not sent"
        ) from failure

    @property
    def event_hooks(self) -> dict[str, list[Callable[..., Any]]]:
        return {"request": [self._request]}

    def watch(self, client: httpx2.AsyncClient) -> httpx2.AsyncClient:
        """Show the watch each final answer ``client`` gets (the SDK sends through ``send``)."""
        send = client.send

        async def watched(request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
            if request.method == "POST" and _initialized_notification(request):
                self._initialized_sent = True
            try:
                response = await send(request, **kwargs)
                return await self._response(response)
            finally:
                if request.method == "POST" and _initialized_notification(request):
                    self._initialized.set()

        client.send = watched  # type: ignore[method-assign]
        return client

    def attach(self, session: Any) -> None:
        session.nooa_failed = self.failed
        self._open = True

    async def _request(self, request: httpx2.Request) -> None:
        if request.method == "DELETE":
            request.extensions["timeout"] = httpx2.Timeout(TERMINATE_TIMEOUT_SECONDS).as_dict()
        elif request.method == "GET" and "text/event-stream" in request.headers.get("accept", ""):
            # The server-to-client stream may stay silent for as long as the session is idle;
            # the SDK gives it up after two read timeouts, and with it the server's messages.
            timeout = dict(request.extensions.get("timeout") or {})
            timeout["read"] = None
            request.extensions["timeout"] = timeout
        elif (
            request.method == "POST" and self._post_read is not None and _json_rpc_request(request)
        ):
            timeout = dict(request.extensions.get("timeout") or {})
            timeout["read"] = self._post_read
            request.extensions["timeout"] = timeout

    async def _response(self, response: httpx2.Response) -> httpx2.Response:
        """See the answer to a POST; returns the response the SDK gets (``_refusal_answer``)."""
        request = response.request
        if request.method != "POST":
            return response
        if response.is_success:
            session_id = response.headers.get(MCP_SESSION_ID)
            if session_id:
                self.session_id = session_id
            return response
        if response.is_redirect:
            return response  # the SDK follows it, or reports one it does not follow
        is_request = _json_rpc_request(request)
        unauthorized = response.status_code == httpx2.codes.UNAUTHORIZED
        refused = httpx2.HTTPStatusError(
            f"HTTP {response.status_code} {response.reason_phrase} from {request.url}",
            request=request,
            response=response,
        )
        if unauthorized:
            # Whatever the POST carried: the token is no longer good. While the session opens,
            # ``guard`` raises the 401 in place of the SDK's error (or of the failure).
            if not self._open:
                self._refused = refused
            if self._open or not is_request:
                self.fail(refused)
            return response
        if response.status_code == httpx2.codes.NOT_FOUND and (self._open or not is_request):
            error = await _json_rpc_error(response) if is_request else None
            if error is not None and error.code == METHOD_NOT_FOUND:
                return (
                    response  # the server's answer to this request alone, which the SDK passes on
                )
            self.fail(
                ConnectionError(
                    "the MCP server no longer knows the session: it answered a message "
                    "the client sent with HTTP 404"
                    + ("; a call in flight may have run" if self._open else " while it opened")
                )
            )
            return response
        if _json_rpc_notification(request):
            # Nothing waits on a notification: the session and the calls in flight go on.
            message = _json_rpc_message(request) or {}
            logger.warning(
                "MCP server answered the notification %r with HTTP %s %s; ignored",
                message.get("method"),
                response.status_code,
                response.reason_phrase,
            )
            return response
        if not is_request:
            # The client's reply to a server's request is lost: the SDK drops the error, and the
            # call that waits on the server's answer would wait for its timeout.
            self.fail(
                ConnectionError(
                    "the MCP server answered the client's reply to a server's request with HTTP "
                    f"{response.status_code} {response.reason_phrase}, so the reply was lost; "
                    "a call in flight may have run"
                )
            )
            return response
        if await _json_rpc_error(response) is not None:
            return response  # the server's JSON-RPC error, which the SDK passes on
        if not self._open:
            # The opening was refused: no call was sent on this session.
            self._refused = SessionOpenRefused(
                f"the MCP session could not open: the server answered with HTTP "
                f"{response.status_code} {response.reason_phrase} from {request.url}; "
                "the call was not sent",
                request=request,
                response=response,
            )
            return response
        # This request's answer alone; the session and the calls in flight on it go on.
        words = await _server_words(response)
        await response.aclose()
        return _refusal_answer(response, words)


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
            httpx2.ConnectError: If connection to server fails (network error, DNS failure)
            httpx2.TimeoutException: If connection times out
            httpx2.HTTPStatusError: If server returns HTTP error (e.g., 401, 500)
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
    ):
        super().__init__(tool_call_timeout=tool_call_timeout)
        self._url = url
        self._headers = headers or {}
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

    @asynccontextmanager
    @override
    async def connect_to_server(self):
        """Establish a session with an MCP server via streamable-http within an async context.

        Raises:
            httpx2.ConnectError: If connection to server fails (network error, DNS failure)
            httpx2.TimeoutException: If connection times out
            httpx2.HTTPStatusError: If server returns HTTP error (e.g., 401 Unauthorized, 500)
            RuntimeError: If session initialization fails (MCP protocol error)
        """
        # streamable_http_client expects a pre-configured httpx2.AsyncClient, so this
        # client's timeouts are the only ones that apply: the transport has no timeout
        # arguments of its own to fall back on. Reading the response has to be allowed
        # to take as long as a tool call may take (``SessionWatch`` gives a request's POST
        # more), or a slow tool's reply arrives on a stream httpx2 already abandoned.
        # The SDK drops a 404 to the client's own reply and hides the status of an HTTP error:
        # the watch reports both, so that a call does not wait for its read timeout.
        watch = SessionWatch(self._tool_call_timeout.total_seconds())

        http_client = watch.watch(
            httpx2.AsyncClient(
                headers=self._headers if self._headers else None,
                timeout=httpx2.Timeout(
                    self._tool_call_timeout.total_seconds(),
                    connect=CONNECT_TIMEOUT_SECONDS,
                ),
                event_hooks=watch.event_hooks,
            )
        )

        try:
            async with (
                http_client,
                streamable_http_client(url=self._url, http_client=http_client) as (read, write),
            ):
                # The SDK's transport keeps the session ID to itself; the watch reads its header.
                self._watches.append(watch)
                async with ClientSession(
                    read,
                    write,
                    read_timeout_seconds=self._tool_call_timeout.total_seconds(),
                ) as session:
                    # A failure the watch sees fails the opening at once, not after the timeout.
                    await watch.guard(session.initialize())
                    # Read by MCPTool: the failures the SDK drops.
                    watch.attach(session)
                    yield session
        finally:
            # A session that closes takes only its own ID away, not a newer session's.
            if watch in self._watches:
                self._watches.remove(watch)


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
