# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import copy
import json
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from typing import Any, Literal, override

import anyio
import httpx2
from mcp import (
    ClientSession,
    StdioServerParameters,
    stdio_client,
)
from mcp.client.sse import sse_client
from mcp.client.streamable_http import MCP_SESSION_ID, streamable_http_client
from mcp.shared.exceptions import MCPError
from mcp.types import (
    CONNECTION_CLOSED,
    INTERNAL_ERROR,
    METHOD_NOT_FOUND,
    ErrorData,
    JSONRPCError,
    jsonrpc_message_adapter,
)
from pydantic import ValidationError

from nooa.config import TruncationConfig, effective
from nooa.snapshot import cut, render_output

logger = logging.getLogger(__name__)

# Establishing the connection is not a tool call, so it keeps its own short budget.
# Matches the connect timeout the MCP SDK's own SSE transport defaults to.
CONNECT_TIMEOUT_SECONDS = 5.0

# How long the event stream's GET waits for its answer's headers. An established stream may then
# stay idle (no read timeout). An ``httpx2.Auth`` such as the SDK's ``OAuthClientProvider`` holds
# its lock until those headers arrive, and every POST of the session waits for that lock.
EVENT_STREAM_HEADERS_SECONDS = CONNECT_TIMEOUT_SECONDS

# Closing a streamable-HTTP session sends a DELETE. A server that hangs must not hold the close,
# and with it the caller of ``close_tool``, for a whole tool-call timeout.
TERMINATE_TIMEOUT_SECONDS = 2.0

# How long the POST of a notification (other than ``notifications/initialized``), or of the
# client's reply to a server's request, waits for its answer, at most. The SDK's writer sends
# them inline, so a slow answer holds up every other message of the session, such as a sibling
# call's ``notifications/cancelled``.
NOTIFICATION_TIMEOUT_SECONDS = 1.0


@dataclass(frozen=True)
class _Sent:
    """What a POST carries, parsed once: a JSON-RPC request (a method and an id), a notification
    (a method, no id), the client's reply to a server's request (an id and a result or an
    error), or anything else (a streamed body)."""

    method: str | None = None
    id: Any = None
    is_request: bool = False
    is_notification: bool = False
    is_reply: bool = False


def _is_event_stream(request: httpx2.Request) -> bool:
    """Whether ``request`` is the GET of a streamable-HTTP session's server-to-client stream."""
    return request.method == "GET" and "text/event-stream" in request.headers.get("accept", "")


def _describe_failure(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__


def _sent(request: httpx2.Request) -> _Sent:
    try:
        message = json.loads(request.content)
    except Exception:  # a streamed or unexpected body
        return _Sent()
    if not isinstance(message, dict):
        return _Sent()
    if "method" not in message:
        is_reply = "id" in message and ("result" in message or "error" in message)
        return _Sent(id=message.get("id"), is_reply=is_reply)
    method = message.get("method")
    if "id" in message:
        return _Sent(method, message["id"], is_request=True)
    return _Sent(method, is_notification=True)


async def _error_body(response: httpx2.Response) -> tuple[ErrorData | None, str | None]:
    """The JSON-RPC error an HTTP error's body holds (the SDK passes it on), else the message of a
    JSON-RPC-like error in it that the SDK does not pass on; each None when there is none.

    The body must pass the check the SDK's streamable-HTTP transport makes before it passes the
    error on (a ``JSONRPCError`` of ``jsonrpc_message_adapter``); the SDK reports any other body
    as "Server returned an error response". The body is read here; httpx2 keeps it for the SDK.
    """
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return None, None
    try:
        body = await response.aread()
    except (httpx2.RequestError, httpx2.StreamError):  # the body broke off: the status stands
        return None, None
    try:
        message = jsonrpc_message_adapter.validate_json(body, by_name=False)
    except ValidationError:  # the SDK rejects it
        message = None
    if isinstance(message, JSONRPCError):
        return message.error, None
    try:
        message = json.loads(body)
    except ValueError:
        return None, None
    error = message.get("error") if isinstance(message, dict) else None
    words = error.get("message") if isinstance(error, dict) else None
    if not isinstance(words, str) or not words.strip():
        return None, None
    return None, _bounded_words(words.strip())


def _bounded_words(text: str) -> str:
    """A server's error message cut to ``effective(TruncationConfig).event_format.max_string``.

    It goes into the error the caller (a model) reads; a cut one says so.
    """
    limit = effective(TruncationConfig).event_format.max_string
    if limit is None:
        return text
    return render_output(cut(text, head=limit - limit // 2, tail=limit // 2))


# HTTP errors that say the server did not process the request: the call did not run. Any other
# status (a 500, or a gateway's 502 or 504) may come after the call ran. A 503 is not one: a proxy
# (Envoy, Istio: "upstream connect error or disconnect/reset before headers") sends it also after
# the upstream server ran the request.
_NOT_PROCESSED = frozenset({400, 403, 405, 406, 408, 413, 414, 415, 429, 431})


def refused_by_server(exc: BaseException) -> bool:
    """Whether ``exc`` is ``SessionWatch``'s answer to a request the server refused with a status
    that says it did not process it (``_NOT_PROCESSED``, ``_refusal_answer``)."""
    data = getattr(getattr(exc, "error", None), "data", None)
    status = data.get("http_status") if isinstance(data, dict) else None
    return isinstance(status, int) and status in _NOT_PROCESSED


def _unreachable_answer(
    request: httpx2.Request, request_id: Any, exc: BaseException
) -> httpx2.Response:
    """The SDK's answer to a request of an open session that could not connect.

    In place of the transport error, which would end the session's writer and every call on it.
    """
    answer = {
        "jsonrpc": "2.0",
        "id": request_id,
        "error": {
            "code": INTERNAL_ERROR,
            "message": f"the MCP server could not be reached ({_describe_failure(exc)})",
        },
    }
    return httpx2.Response(
        httpx2.codes.OK,
        headers={"content-type": "application/json"},
        content=json.dumps(answer).encode(),
        request=request,
    )


def _refusal_answer(
    response: httpx2.Response, request_id: Any, words: str | None = None
) -> httpx2.Response:
    """A JSON-RPC error answer to the request ``response`` answered with an HTTP error.

    Given to the SDK in place of the HTTP error, which it would report as "Server returned an
    error response", without the status, and which ``MCPTool`` could not tell apart from a lost
    reply. It says "refused" only for a status that means the request was not processed
    (``_NOT_PROCESSED``); after any other the call may have run. ``words``: the server's message.
    """
    request = response.request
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


class SessionExpired(ConnectionError):
    """The server no longer knows a stateful session: it answered a POST that carried its
    ``Mcp-Session-Id`` with HTTP 404 (``SessionWatch``)."""


class SessionOpenFailed(ConnectionError):
    """The session failed while it opened, before any tool call was sent on it.

    Raised when the client saw the session end (see ``SessionWatch``) during ``initialize``.
    No call was sent on it (``nooa.mcp.tool.MCPCallNotSent``).
    """


async def _initialize_or_open_failed(session: ClientSession) -> None:
    """``initialize`` a stdio session; a server whose connection ends meanwhile fails the opening.

    The SDK reports that as "Connection closed", the same error as a reply lost during a call;
    here nothing was sent yet, so it is ``SessionOpenFailed`` (``guard`` does the same for HTTP).
    """
    try:
        await session.initialize()
    except (
        MCPError,
        anyio.ClosedResourceError,
        anyio.BrokenResourceError,
        anyio.EndOfStream,
    ) as exc:
        if isinstance(exc, MCPError) and (exc.error.code, exc.error.message) != (
            CONNECTION_CLOSED,
            "Connection closed",
        ):
            # The server's answer (even with the code -32000 the SDK uses), or a timeout: not a
            # connection that ended. Passed on as it is, not resent.
            raise
        raise SessionOpenFailed(
            f"the MCP session failed while it opened: {_describe_failure(exc)}"
        ) from exc


class SessionOpenRefused(httpx2.HTTPStatusError):
    """The server refused the opening of a session (not with a 401): no call was sent on it.

    A failed call reports it as not sent (``nooa.mcp.tool.MCPCallNotSent``).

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
    answer (after any ``httpx2.Auth`` flow), and sets the timeouts of each request. ``attach``
    puts on the SDK session what ``MCPTool`` reads: ``nooa_failed``, a future whose result is
    the error that ended the session. It is set when the server answers a POST
    of an open session with:

    - HTTP 404 to a POST that carries the server's ``Mcp-Session-Id``: it no longer knows the
      session (a stateless server, which issued none, answers that request alone). The SDK
      drops a 404 to a message that is not a request (the client's reply to a server's request,
      or a notification), so a call in flight would wait for its timeout, and passes on a 404 to
      a request as whatever error the body holds ("Session not found"), which does not say that
      the session is gone. Only a 404 whose body is a JSON-RPC METHOD_NOT_FOUND error answers
      that request alone.
    - HTTP 401 to any POST, whatever its body: the token is no longer good. It is reported as the
      ``httpx2.HTTPStatusError`` it is; a caller needs a 401 to refresh its token.
    - Any other HTTP error to the client's reply to a server's request (a JSON-RPC response or
      error, such as the answer to a ping or a sampling request during a call): the SDK drops it,
      so the reply is lost and the call that waits on the server would wait for its timeout.

    Any other HTTP error to a notification (such as ``notifications/cancelled`` after a call
    timed out or was cancelled, or ``notifications/initialized``) is logged and ignored: nothing
    waits on a notification, and the session and the calls in flight on it go on. So is a
    notification's POST that gets no answer (it waits ``NOTIFICATION_TIMEOUT_SECONDS`` at most)
    or fails in transit, which would otherwise end the SDK's writer and the session with it;
    only ``notifications/initialized`` that fails so fails the opening (``guard``).

    The event stream's GET answered with any HTTP error (a 404 or 405 from a server without a
    GET route, or a 401) is logged and does not end the session: the calls go on, without the
    server's messages. Only the answer to a POST proves the session or its token gone.

    Any other HTTP error to a request without a JSON-RPC error in its body that the SDK accepts
    (``_error_body``), such as a 429 or a 504, answers that request alone: the SDK would
    report it as "Server returned an error response", without the status, so the watch gives the
    SDK a JSON-RPC error answer in its place that says the status, and whether the call may have
    run (``_refusal_answer``), and the session goes on. While the session opens, ``guard`` raises
    the ``httpx2.HTTPStatusError`` of any such refusal (and of a 401) in place of the SDK's error;
    for a refusal it says that the session could not open and the call was not sent.

    The event stream's GET waits ``EVENT_STREAM_HEADERS_SECONDS`` for its headers (an OAuth
    provider holds its lock until then), then its body has no read timeout: it may stay idle.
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
        # How long the opening waits for the answer to ``notifications/initialized`` after
        # ``initialize`` returned: the SDK's writer sends a call only after that answer, so the
        # call would wait anyway.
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
        ``initialize`` returned. Once it left (within ``CONNECT_TIMEOUT_SECONDS``), the opening
        fails (``SessionOpenFailed``) if it is not answered ``max(CONNECT_TIMEOUT_SECONDS, call
        timeout)`` after ``initialize`` returned: the SDK's writer sends a call only after that
        answer, so the call would wait behind it and could land on a session that answer ended.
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
                        f"notifications/initialized within {self._initialized_seconds:g} seconds "
                        "of initialize"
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
            f"the MCP session failed while it opened: {type(failure).__name__}: {failure}"
        ) from failure

    def watch(self, client: httpx2.AsyncClient) -> httpx2.AsyncClient:
        """Show the watch each final answer ``client`` gets (the SDK sends through ``send``)."""
        send = client.send

        async def watched(request: httpx2.Request, **kwargs: Any) -> httpx2.Response:
            sent = self._set_timeouts(request)
            initialized = sent.method == "notifications/initialized"
            self._initialized_sent = self._initialized_sent or initialized
            try:
                response = await send(request, **kwargs)
                return await self._response(response, sent)
            except Exception as exc:
                if initialized:
                    # Not answered: the opening fails (``guard``), not hands out a session whose
                    # writer this error ends.
                    self.fail(
                        ConnectionError(
                            "the POST of notifications/initialized failed: "
                            + _describe_failure(exc)
                        )
                    )
                elif (sent.is_notification or sent.is_reply) and isinstance(
                    exc, httpx2.TransportError
                ):
                    # Not answered in time (or broke off): the SDK's writer goes on. A reply that
                    # did not arrive leaves the call that waits on the server to its own timeout.
                    logger.warning(
                        "MCP server did not answer the %s (%s); ignored",
                        f"notification {sent.method!r}"
                        if sent.is_notification
                        else "client's reply",
                        _describe_failure(exc),
                    )
                    return httpx2.Response(httpx2.codes.ACCEPTED, request=request)
                elif self._open and sent.is_request and isinstance(exc, httpx2.ConnectError):
                    # No connection to the server: this request alone fails (``nooa.mcp.tool``
                    # reports a sent call's failure as "outcome unknown"); the session goes on.
                    return _unreachable_answer(request, sent.id, exc)
                raise
            finally:
                if initialized:
                    self._initialized.set()

        async def headers_arrived(response: httpx2.Response) -> None:
            # Called once a response's headers are in, before its body is read: a successful
            # event stream's body may then stay silent as long as the session is idle. An error's
            # or a redirect's body keeps its bound: httpx2 drains it before an auth flow goes on.
            timeout = response.request.extensions.get("timeout")
            if (
                response.is_success
                and _is_event_stream(response.request)
                and isinstance(timeout, dict)
            ):
                timeout["read"] = None

        client.send = watched  # type: ignore[method-assign]
        client.event_hooks["response"].append(headers_arrived)
        return client

    def attach(self, session: Any) -> None:
        session.nooa_failed = self.failed
        self._open = True

    def _set_timeouts(self, request: httpx2.Request) -> _Sent:
        """Set the timeouts of ``request`` before it is sent; return what a POST carries."""
        sent = _sent(request) if request.method == "POST" else _Sent()
        read: float | None
        if request.method == "DELETE":
            request.extensions["timeout"] = httpx2.Timeout(TERMINATE_TIMEOUT_SECONDS).as_dict()
            return sent
        if _is_event_stream(request):
            # The server-to-client stream may stay silent for as long as the session is idle
            # (the SDK gives it up after two read timeouts, and with it the server's messages):
            # its headers have a bound, its body none (``watch``).
            read = EVENT_STREAM_HEADERS_SECONDS
        elif sent.method == "notifications/initialized":
            # Longer than ``guard`` waits for it, so that the guard decides.
            read = self._initialized_seconds + 1.0
        elif sent.is_notification or sent.is_reply:
            read = NOTIFICATION_TIMEOUT_SECONDS
        elif sent.is_request and self._post_read is not None:
            read = self._post_read
        else:
            return sent
        request.extensions["timeout"] = {**(request.extensions.get("timeout") or {}), "read": read}
        return sent

    async def _response(self, response: httpx2.Response, sent: _Sent) -> httpx2.Response:
        """See the answer to a POST (carrying ``sent``) or to the event stream's GET; returns the
        response the SDK gets."""
        request = response.request
        stream = request.method == "GET"  # the event stream: server-to-client messages
        if request.method != "POST" and not stream:
            return response
        if response.is_success:
            session_id = response.headers.get(MCP_SESSION_ID)
            if session_id:
                self.session_id = session_id
            return response
        if response.is_redirect:
            return response  # the SDK follows it, or reports one it does not follow
        if stream:
            # The event stream alone, whatever the status (a server without a GET route answers
            # 404 or 405): the SDK tries it again a few times, then goes on without it, and the
            # server's messages with it. A POST's 401 or 404 still proves the session gone.
            logger.log(
                logging.DEBUG if response.status_code == 405 else logging.WARNING,
                "MCP server refused the event stream's GET with HTTP %s %s; the session goes on "
                "without server-to-client messages",
                response.status_code,
                response.reason_phrase,
            )
            return response
        is_request = sent.is_request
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
        # Only a server that issued an ``Mcp-Session-Id`` (the request carries it) can lose a
        # session: a stateless server's 404 answers that request alone, as any other refusal.
        stateful = bool(request.headers.get(MCP_SESSION_ID))
        if (
            response.status_code == httpx2.codes.NOT_FOUND
            and stateful
            and (self._open or not is_request)
        ):
            error = (await _error_body(response))[0] if is_request else None
            if error is not None and error.code == METHOD_NOT_FOUND:
                return (
                    response  # the server's answer to this request alone, which the SDK passes on
                )
            self.fail(
                SessionExpired(
                    "the MCP server no longer knows the session: it answered a message the client "
                    "sent with HTTP 404"
                    + ("; a call in flight may have run" if self._open else " while it opened")
                )
            )
            return response
        if sent.is_notification:
            # Nothing waits on a notification: the session and the calls in flight go on.
            logger.warning(
                "MCP server answered the notification %r with HTTP %s %s; ignored",
                sent.method,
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
        error, words = await _error_body(response)
        if error is not None:
            return response  # the server's JSON-RPC error, which the SDK passes on
        if not self._open:
            # The opening was refused: no call was sent on this session.
            self._refused = SessionOpenRefused(str(refused), request=request, response=response)
            return response
        # This request's answer alone; the session and the calls in flight on it go on.
        await response.aclose()
        return _refusal_answer(response, sent.id, words)


@asynccontextmanager
async def open_watched_session(
    url: str,
    watch: SessionWatch,
    make_session: Callable[[Any, Any], ClientSession],
    *,
    headers: dict[str, str] | None,
    seconds: float,
    auth: httpx2.Auth | None = None,
) -> AsyncGenerator[ClientSession, None]:
    """Open a streamable-HTTP session that ``watch`` watches; yield the SDK's session once open.

    ``make_session(read, write)`` makes the SDK's session over the transport's streams. The
    transport has no timeouts of its own: its httpx2 client's apply, so a reply may take as
    long as a call (``seconds``; ``SessionWatch`` gives a request's POST more), and the
    connection ``CONNECT_TIMEOUT_SECONDS``. A failure the watch sees fails the opening at once
    (``SessionWatch.guard``); the session carries what ``MCPTool`` reads (``attach``).
    """
    http_client = watch.watch(
        httpx2.AsyncClient(
            headers=headers or None,
            timeout=httpx2.Timeout(seconds, connect=CONNECT_TIMEOUT_SECONDS),
            auth=auth,
        )
    )
    async with (
        http_client,
        streamable_http_client(url=url, http_client=http_client) as (read, write),
        make_session(read, write) as session,
    ):
        await watch.guard(session.initialize())
        watch.attach(session)
        yield session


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
            MCPError: If the server answers ``initialize`` with an error, or it times out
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
            SessionOpenFailed: If the server's connection ends while the session opens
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
            await _initialize_or_open_failed(session)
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
            SessionOpenRefused: If it refuses the opening with another HTTP error
            SessionOpenFailed: If the session fails while it opens (``SessionWatch.guard``)
            MCPError: If the server answers ``initialize`` with an error, or it times out
        """
        seconds = self._tool_call_timeout.total_seconds()
        watch = SessionWatch(seconds)
        # The SDK's transport keeps the session ID to itself; the watch reads its header.
        self._watches.append(watch)
        try:
            async with open_watched_session(
                self._url,
                watch,
                lambda read, write: ClientSession(read, write, read_timeout_seconds=seconds),
                headers=self._headers,
                seconds=seconds,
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
