# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Parent-owned admission broker for local multiprocess applications.

The broker coordinates asynchronous provider attempts from child processes on
one host. Each granted slot is tied to a TCP connection, so the operating
system closes the lease and returns capacity if a child exits abruptly.

This is application-level backpressure, not a replacement for gateway-side
capacity enforcement or a multi-host distributed rate limiter.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import ipaddress
import json
import math
import secrets
import socket
import threading
import time
import uuid
from collections import deque
from concurrent.futures import Future as ThreadFuture
from dataclasses import dataclass, field
from typing import Any, Literal

from nooa.unifiedllm.admission import (
    AdmissionCallCapError,
    AdmissionObserver,
    AdmissionOutcome,
    AdmissionQueueFullError,
    AdmissionTimeoutError,
    AdmissionUnavailableError,
    _named_group_identity,
    _validated_limit,
    _validated_max_pending,
    _validated_positive_option,
    _validated_timeout,
)

# Queue-full is a terminal wire outcome. Upgrade owner and workers together so
# an older owner cannot silently ignore the pending bound expected by a client.
_PROTOCOL_VERSION = 4
_MAX_MESSAGE_BYTES = 16 * 1024
_IDLE_CONNECTION_SECONDS = 1.0
_WRITER_CLOSE_TIMEOUT_SECONDS = 0.5
_FEEDBACK_TIMEOUT_SECONDS = 1.0


def _validated_loopback_host(host: str) -> str:
    """Return a numeric loopback host or reject cleartext off-host transport."""
    if not isinstance(host, str):
        raise ValueError("host must be a numeric loopback IP address")
    try:
        address = ipaddress.ip_address(host)
    except ValueError as error:
        raise ValueError("host must be a numeric loopback IP address") from error
    if not address.is_loopback:
        raise ValueError("host must be a numeric loopback IP address")
    return host


def _socket_family(host: str) -> socket.AddressFamily:
    """Return the socket family for a validated numeric IP address."""
    return socket.AF_INET6 if ipaddress.ip_address(host).version == 6 else socket.AF_INET


@dataclass(frozen=True, slots=True)
class BrokerAdmissionConfig:
    """Serializable connection settings passed from a parent to its children."""

    host: str
    port: int
    auth_token: str = field(repr=False)
    group: str
    max_in_flight: int
    max_calls: int | None
    queue_timeout: float | None
    requests_per_second: float | None = None
    max_cooldown: float | None = None
    max_pending: int | None = None

    def __post_init__(self) -> None:
        """Validate the loopback destination and shared scheduling settings."""
        _validated_loopback_host(self.host)
        _validated_max_pending(self.max_pending)
        rate = _validated_positive_option(self.requests_per_second, "requests_per_second")
        if rate is not None and not math.isfinite(1 / rate):
            raise ValueError("requests_per_second must have a finite admission interval")
        _validated_positive_option(self.max_cooldown, "max_cooldown")

    def controller(self) -> BrokerAdmissionController:
        """Create an independent controller client for the current process."""
        return BrokerAdmissionController(self)


@dataclass(frozen=True, slots=True)
class BrokerAdmissionSnapshot:
    """Current broker counters for diagnostics and comparison runs."""

    active: int
    peak_active: int
    queued: int
    admitted_calls: int
    max_in_flight: int
    max_calls: int | None
    max_pending: int | None = None


@dataclass(slots=True)
class _BrokerWaiter:
    ticket: str
    queued_at: float
    queue_depth: int
    queued: bool
    future: asyncio.Future[dict[str, Any]]
    state: Literal["queued", "offered", "leased", "cancelled", "terminal"] = "queued"


class _BrokerState:
    def __init__(
        self,
        *,
        group: str,
        max_in_flight: int,
        max_calls: int | None,
        requests_per_second: float | None = None,
        max_cooldown: float | None = None,
        max_pending: int | None = None,
    ):
        """Own shared queue, concurrency, pacing, and call-budget accounting."""
        self.group = group
        self.max_in_flight = max_in_flight
        self.max_calls = max_calls
        self.max_pending = max_pending
        self.active = 0
        self.peak_active = 0
        self.admitted_calls = 0
        self.reserved_calls = 0
        self.waiters: deque[_BrokerWaiter] = deque()
        self._interval = 1 / requests_per_second if requests_per_second is not None else 0.0
        self._max_cooldown = max_cooldown
        self._not_before = 0.0
        self._wake: asyncio.TimerHandle | None = None
        self._closed = False

    def enqueue(self, ticket: str) -> _BrokerWaiter:
        """Append one FIFO waiter and offer any currently available capacity."""
        loop = asyncio.get_running_loop()
        self._offer_available()
        queued = (
            bool(self.waiters)
            or self.active >= self.max_in_flight
            or loop.time() < self._not_before
            or bool(self._interval and self.reserved_calls)
            or (
                self.max_calls is not None
                and self.admitted_calls + self.reserved_calls >= self.max_calls
            )
        )
        waiter = _BrokerWaiter(
            ticket=ticket,
            queued_at=time.perf_counter(),
            queue_depth=len(self.waiters) + 1,
            queued=queued,
            future=loop.create_future(),
        )
        # Committed call-cap exhaustion is permanent and takes precedence over
        # transient queue pressure. An unconfirmed reservation is not exhaustion.
        capped = self.max_calls is not None and self.admitted_calls >= self.max_calls
        if (
            not capped
            and queued
            and self.max_pending is not None
            and len(self.waiters) >= self.max_pending
        ):
            waiter.state = "terminal"
            waiter.future.set_result(
                {
                    "status": "queue_full",
                    "queued": False,
                    "queue_depth": len(self.waiters),
                    "wait_s": 0.0,
                    "admitted_calls": self.admitted_calls,
                }
            )
            return waiter
        self.waiters.append(waiter)
        self._offer_available()
        return waiter

    def disconnect(self, waiter: _BrokerWaiter) -> None:
        """Remove a queued client or return its offered/leased capacity."""
        if waiter.state == "queued":
            waiter.state = "cancelled"
            with contextlib.suppress(ValueError):
                self.waiters.remove(waiter)
            waiter.future.cancel()
        elif waiter.state == "offered":
            waiter.state = "cancelled"
            self._decrement_active(retract_reservation=True)
        elif waiter.state == "leased":
            waiter.state = "terminal"
            self._decrement_active(retract_reservation=False)
        self._offer_available()

    def confirm(self, waiter: _BrokerWaiter) -> dict[str, Any]:
        """Commit an accepted offer after the client acknowledges receipt."""
        if waiter.state != "offered":
            raise RuntimeError(f"Cannot confirm admission waiter in state {waiter.state!r}")
        waiter.state = "leased"
        if self.reserved_calls <= 0:
            raise RuntimeError("Admission broker reservation accounting underflow")
        self.reserved_calls -= 1
        self.admitted_calls += 1
        if self._interval:
            # Space confirmed admissions as well as offers. A slow handshake must not
            # allow later offers to accumulate and dispatch as a burst when it finishes.
            self._not_before = max(
                self._not_before, asyncio.get_running_loop().time() + self._interval
            )
        confirmation = {"status": "confirmed", "admitted_calls": self.admitted_calls}
        self._offer_available()
        return confirmation

    def _decrement_active(self, *, retract_reservation: bool) -> None:
        if self.active <= 0 or (retract_reservation and self.reserved_calls <= 0):
            raise RuntimeError("Admission broker accounting underflow")
        self.active -= 1
        if retract_reservation:
            self.reserved_calls -= 1

    def _offer_available(self) -> None:
        if self._wake is not None:
            self._wake.cancel()
            self._wake = None
        if self._closed:
            return
        while self.waiters:
            waiter = self.waiters[0]
            if self.max_calls is not None and self.admitted_calls >= self.max_calls:
                self.waiters.popleft()
                waiter.state = "terminal"
                waiter.future.set_result(
                    {
                        "status": "call_cap",
                        "queued": waiter.queued,
                        "queue_depth": waiter.queue_depth,
                        "wait_s": time.perf_counter() - waiter.queued_at,
                        "admitted_calls": self.admitted_calls,
                    }
                )
                continue
            if (
                self.max_calls is not None
                and self.admitted_calls + self.reserved_calls >= self.max_calls
            ):
                # An offered client may still disconnect before acknowledging
                # receipt. Keep later waiters queued until that reservation is
                # either committed or returned instead of rejecting them early.
                return
            if self.active >= self.max_in_flight:
                return
            if self._interval and self.reserved_calls:
                return
            loop = asyncio.get_running_loop()
            if loop.time() < self._not_before:
                self._wake = loop.call_at(self._not_before, self._offer_available)
                return

            self.waiters.popleft()
            if waiter.state != "queued":
                continue
            waiter.state = "offered"
            self.active += 1
            self.peak_active = max(self.peak_active, self.active)
            self.reserved_calls += 1
            if self._interval:
                # Offers consume a pacing interval even if the client disappears before
                # acknowledgement. Returning concurrency cannot refund elapsed traffic.
                self._not_before = loop.time() + self._interval
            wait_s = time.perf_counter() - waiter.queued_at
            queued = waiter.queued or wait_s >= 0.001
            waiter.future.set_result(
                {
                    "status": "offered",
                    "queued": queued,
                    "queue_depth": waiter.queue_depth if queued else 0,
                    "wait_s": wait_s,
                    "admitted_calls": self.admitted_calls,
                }
            )

    def cooldown(self, delay_s: float) -> None:
        """Extend the shared admission pause while keeping its duration bounded."""
        delay = _validated_positive_option(delay_s, "delay_s")
        if delay is None:
            raise TypeError("delay_s must be a positive finite number")
        if self._max_cooldown is None:
            return
        self._not_before = max(
            self._not_before,
            asyncio.get_running_loop().time() + min(delay, self._max_cooldown),
        )
        self._offer_available()

    def close(self) -> None:
        """Prevent new offers and cancel the broker's pending pacing wakeup."""
        self._closed = True
        if self._wake is not None:
            self._wake.cancel()
            self._wake = None

    def snapshot(self) -> BrokerAdmissionSnapshot:
        """Expose current capacity and pending bounds without mutating state."""
        return BrokerAdmissionSnapshot(
            active=self.active,
            peak_active=self.peak_active,
            queued=len(self.waiters),
            admitted_calls=self.admitted_calls,
            max_in_flight=self.max_in_flight,
            max_calls=self.max_calls,
            max_pending=self.max_pending,
        )


class _AdmissionBrokerServer:
    """One background event loop serving all active and queued leases."""

    def __init__(
        self,
        address: tuple[str, int],
        *,
        state: _BrokerState,
        auth_token: str,
        handshake_timeout: float | None = None,
    ):
        """Serve one owner policy, with an optional pre-commit handshake deadline."""
        self.host, self.port = address
        self.state = state
        self.auth_token = auth_token
        self._handshake_timeout = handshake_timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._server: asyncio.Server | None = None
        self._thread: threading.Thread | None = None
        self._ready: ThreadFuture[None] = ThreadFuture()
        self._connections: set[asyncio.StreamWriter] = set()
        self._handlers: set[asyncio.Task[None]] = set()

    @property
    def server_address(self) -> tuple[str, int]:
        if self._server is None or not self._server.sockets:
            raise RuntimeError("Admission broker server is not bound")
        host, port = self._server.sockets[0].getsockname()[:2]
        return str(host), int(port)

    def start(self) -> None:
        thread = threading.Thread(
            target=self._run,
            name=f"nooa-admission-{self.state.group}",
            daemon=True,
        )
        self._thread = thread
        thread.start()
        self._ready.result(timeout=5)

    def _run(self) -> None:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        self._loop = loop
        try:
            loop.run_until_complete(self._bind())
        except BaseException as error:
            self._ready.set_exception(error)
            loop.close()
            return
        self._ready.set_result(None)
        loop.run_forever()
        loop.close()

    async def _bind(self) -> None:
        self._server = await asyncio.start_server(
            self._handle,
            self.host,
            self.port,
            family=_socket_family(self.host),
            backlog=2048,
            limit=_MAX_MESSAGE_BYTES + 1,
        )

    async def _handle(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        """Serve reusable leases, bounding only the uncommitted handshake."""
        task = asyncio.current_task()
        assert task is not None
        self._handlers.add(task)
        self._connections.add(writer)
        waiter: _BrokerWaiter | None = None
        try:
            # A controller reuses a small pool of connections. The lease still belongs to this
            # connection, so process exit or a broken socket returns capacity exactly as before;
            # reuse only avoids consuming one ephemeral TCP port per provider attempt.
            while True:
                raw = await reader.readline()
                if not raw or len(raw) > _MAX_MESSAGE_BYTES:
                    return
                request = json.loads(raw)
                if not self._authorized(request):
                    await self._write(writer, {"status": "unauthorized"})
                    return

                ticket = str(request.get("ticket", ""))
                if not ticket:
                    return
                waiter = self.state.enqueue(ticket)
                outcome = await self._wait_for_outcome(reader, waiter)
                if outcome is None:
                    return
                if outcome["status"] in ("call_cap", "queue_full"):
                    await self._write(writer, outcome)
                    return

                # One owner-side window covers the complete uncommitted exchange,
                # not time spent queued. Client timeouts cannot run if a worker's
                # event loop is paused while its socket remains connected.
                async with asyncio.timeout(self._handshake_timeout) as handshake:
                    await self._write(writer, outcome)
                    acknowledgement = await reader.readline()
                    if not acknowledgement or len(acknowledgement) > _MAX_MESSAGE_BYTES:
                        return
                    acceptance = json.loads(acknowledgement)
                    if not isinstance(acceptance, dict) or acceptance.get("status") != "accept":
                        return
                    await self._write(writer, {"status": "ready"})
                    acquired = await reader.readline()
                    if not acquired or len(acquired) > _MAX_MESSAGE_BYTES:
                        return
                    acquisition = json.loads(acquired)
                    if not isinstance(acquisition, dict) or acquisition.get("status") != "acquired":
                        return
                    deadline = handshake.when()
                    if deadline is not None and asyncio.get_running_loop().time() >= deadline:
                        # Buffered reads may complete without yielding to the
                        # timeout callback. Check before committing call budget.
                        raise TimeoutError("Admission broker handshake expired")
                    confirmation = self.state.confirm(waiter)
                # Once committed, do not expire the lease: a confirmed provider
                # attempt may outlive its caller or take arbitrarily long.
                await self._write(writer, confirmation)
                # Explicit release and EOF are equivalent. EOF also covers an abrupt child-process
                # exit and makes the grant a crash-safe lease. A well-formed release keeps the
                # connection alive for the controller's next attempt.
                while True:
                    released = await reader.readline()
                    if not released or len(released) > _MAX_MESSAGE_BYTES:
                        return
                    command = json.loads(released)
                    if not isinstance(command, dict):
                        return
                    if command.get("status") == "cooldown":
                        delay = _validated_positive_option(command.get("delay_s"), "delay_s")
                        if delay is None:
                            raise TypeError("delay_s must be a positive finite number")
                        self.state.cooldown(delay)
                        await self._write(writer, {"status": "cooldown_applied"})
                        continue
                    if command.get("status") != "release":
                        return
                    break
                self.state.disconnect(waiter)
                waiter = None
        except asyncio.CancelledError:
            raise
        except (
            BrokenPipeError,
            ConnectionResetError,
            json.JSONDecodeError,
            OSError,
            TypeError,
            ValueError,
        ):
            pass
        finally:
            if waiter is not None:
                self.state.disconnect(waiter)
            self._handlers.discard(task)
            self._connections.discard(writer)
            writer.close()
            # A peer holding a lease does not read again until release. On some transports,
            # wait_closed() can consequently outlive broker shutdown even after close() has been
            # requested. Broker ownership must remain bounded: the socket is already closing and
            # the handler has returned its lease, so do not let transport teardown hold the
            # server's shutdown gather indefinitely.
            with contextlib.suppress(Exception, asyncio.CancelledError):
                await asyncio.wait_for(writer.wait_closed(), timeout=_WRITER_CLOSE_TIMEOUT_SECONDS)

    async def _wait_for_outcome(
        self,
        reader: asyncio.StreamReader,
        waiter: _BrokerWaiter,
    ) -> dict[str, Any] | None:
        disconnected = asyncio.create_task(reader.read(1))
        try:
            done, _ = await asyncio.wait(
                (waiter.future, disconnected),
                return_when=asyncio.FIRST_COMPLETED,
            )
            if disconnected in done:
                self.state.disconnect(waiter)
                return None
            return waiter.future.result()
        finally:
            if not disconnected.done():
                disconnected.cancel()
            await asyncio.gather(disconnected, return_exceptions=True)

    def _authorized(self, request: Any) -> bool:
        if not isinstance(request, dict):
            return False
        token = request.get("auth_token")
        return (
            request.get("version") == _PROTOCOL_VERSION
            and request.get("group") == self.state.group
            and isinstance(token, str)
            and hmac.compare_digest(token, self.auth_token)
        )

    @staticmethod
    async def _write(writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        writer.write(json.dumps(payload).encode() + b"\n")
        await writer.drain()

    def snapshot(self) -> BrokerAdmissionSnapshot:
        if self._loop is None:
            raise RuntimeError("Admission broker server is not running")

        async def capture() -> BrokerAdmissionSnapshot:
            return self.state.snapshot()

        return asyncio.run_coroutine_threadsafe(capture(), self._loop).result(timeout=5)

    def close(self) -> None:
        loop, thread = self._loop, self._thread
        if loop is None:
            return
        asyncio.run_coroutine_threadsafe(self._shutdown(), loop).result(timeout=5)
        loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5)
        self._loop = None
        self._thread = None

    async def _shutdown(self) -> None:
        self.state.close()
        server = self._server
        self._server = None
        if server is not None:
            # Stop accepting first, then close established connections before waiting for the
            # listening server to finish. Some asyncio transports include live client handlers
            # in wait_closed(), so waiting before closing those clients can deadlock shutdown.
            server.close()
        for writer in tuple(self._connections):
            writer.close()
        for task in tuple(self._handlers):
            task.cancel()
        if server is not None:
            await server.wait_closed()
        if self._handlers:
            await asyncio.gather(*self._handlers, return_exceptions=True)


class _BrokerAdmissionPermit:
    __slots__ = (
        "_controller",
        "_feedback_in_progress",
        "_feedback_lock",
        "_loop",
        "_reader",
        "_release_lock",
        "_released",
        "_writer",
    )

    def __init__(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        controller: BrokerAdmissionController,
        loop: asyncio.AbstractEventLoop,
    ):
        self._reader = reader
        self._writer = writer
        self._controller = controller
        self._loop = loop
        self._released = False
        self._release_lock = threading.Lock()
        self._feedback_lock = asyncio.Lock()
        self._feedback_in_progress = False

    def release(self) -> None:
        with self._release_lock:
            if self._released:
                return
            self._released = True
            if self._feedback_in_progress:
                # Feedback owns the reader until its acknowledgement. A concurrent
                # release cannot reuse this socket with an unread protocol response.
                self._controller._close_connection_on_owner_loop(
                    _IdleBrokerConnection(self._loop, self._reader, self._writer)
                )
                return
        self._controller._release_connection(self._reader, self._writer, self._loop)

    async def cooldown(self, delay_s: float) -> None:
        """Report a bounded shared cooldown before returning this lease."""
        with self._release_lock:
            if self._released:
                return
        delay = _validated_positive_option(delay_s, "delay_s")
        if delay is None:
            raise TypeError("delay_s must be a positive finite number")
        if self._controller.max_cooldown is None:
            return
        if asyncio.get_running_loop() is not self._loop:
            raise AdmissionUnavailableError(
                "Admission cooldown must run on the permit's event loop"
            )
        async with self._feedback_lock:
            with self._release_lock:
                if self._released:
                    return
                self._feedback_in_progress = True
            try:
                async with asyncio.timeout(_FEEDBACK_TIMEOUT_SECONDS):
                    self._writer.write(
                        json.dumps(
                            {
                                "status": "cooldown",
                                "delay_s": min(delay, self._controller.max_cooldown),
                            }
                        ).encode()
                        + b"\n"
                    )
                    await self._writer.drain()
                    raw = await self._reader.readline()
                    if not raw or len(raw) > _MAX_MESSAGE_BYTES:
                        raise AdmissionUnavailableError(
                            "Admission broker closed before confirming cooldown"
                        )
                    response = json.loads(raw)
                    if (
                        not isinstance(response, dict)
                        or response.get("status") != "cooldown_applied"
                    ):
                        raise AdmissionUnavailableError("Admission broker did not confirm cooldown")
            except BaseException as error:
                with self._release_lock:
                    self._released = True
                self._controller._close_connection_on_owner_loop(
                    _IdleBrokerConnection(self._loop, self._reader, self._writer)
                )
                if isinstance(error, (OSError, TimeoutError, ValueError)):
                    raise AdmissionUnavailableError("Admission cooldown feedback failed") from error
                raise
            finally:
                with self._release_lock:
                    self._feedback_in_progress = False


@dataclass(slots=True)
class _IdleBrokerConnection:
    loop: asyncio.AbstractEventLoop
    reader: asyncio.StreamReader
    writer: asyncio.StreamWriter
    expiry: asyncio.TimerHandle | None = None


class BrokerAdmissionController:
    """Admission-controller client connected to a parent-owned broker."""

    def __init__(self, config: BrokerAdmissionConfig):
        self.config = config
        self.queue_timeout = _validated_timeout(config.queue_timeout)
        self.max_cooldown = _validated_positive_option(config.max_cooldown, "max_cooldown")
        self._idle: deque[_IdleBrokerConnection] = deque()
        self._idle_lock = threading.Lock()
        self._closed = False

    async def acquire(self, observer: AdmissionObserver) -> _BrokerAdmissionPermit:
        """Acquire a lease or report a terminal rejection before provider dispatch."""
        started = time.perf_counter()
        loop = asyncio.get_running_loop()
        writer: asyncio.StreamWriter | None = None
        leased = False
        response: dict[str, Any] = {}
        try:
            try:
                pooled = self._take_idle_connection(loop)
                if pooled is None:
                    remaining = self._remaining_timeout(started)
                    connection = asyncio.open_connection(
                        self.config.host,
                        self.config.port,
                        family=_socket_family(self.config.host),
                    )
                    if remaining is None:
                        reader, writer = await connection
                    else:
                        reader, writer = await asyncio.wait_for(connection, remaining)
                else:
                    reader, writer = pooled.reader, pooled.writer
                request = {
                    "version": _PROTOCOL_VERSION,
                    "auth_token": self.config.auth_token,
                    "group": self.config.group,
                    "ticket": uuid.uuid4().hex,
                }
                writer.write(json.dumps(request).encode() + b"\n")
                await self._drain(writer, started)
                first = await self._readline(reader, started)
                if not first:
                    raise AdmissionUnavailableError(
                        "Admission broker closed before granting a lease"
                    )
                response = json.loads(first)
                status = response.get("status")
                if status == "queue_full":
                    raise AdmissionQueueFullError(
                        f"LLM admission queue full for group {self.config.group!r} "
                        f"(max_pending={self.config.max_pending})"
                    )
                if status == "call_cap":
                    raise AdmissionCallCapError(
                        f"LLM admission call cap reached for group {self.config.group!r} "
                        f"(max_calls={self.config.max_calls})"
                    )
                if status == "unauthorized":
                    raise AdmissionUnavailableError(
                        "Admission broker rejected the client credentials"
                    )
                if status != "offered":
                    raise AdmissionUnavailableError(
                        f"Unexpected admission broker response: {status!r}"
                    )

                writer.write(b'{"status":"accept"}\n')
                await self._drain(writer, started)
                second = await self._readline(reader, started)
                if not second or json.loads(second).get("status") != "ready":
                    raise AdmissionUnavailableError("Admission broker did not confirm the lease")

                # Acknowledging ``ready`` proves that the offer reached this
                # client. The broker commits the total-call budget only after
                # this message, then confirms that commitment before provider
                # work may start.
                writer.write(b'{"status":"acquired"}\n')
                await self._drain(writer, started)
                third = await self._readline(reader, started)
                confirmation = json.loads(third) if third else {}
                if confirmation.get("status") != "confirmed":
                    raise AdmissionUnavailableError("Admission broker did not commit the lease")
                response.update(confirmation)

                outcome: Literal["immediate", "admitted_after_wait"] = (
                    "admitted_after_wait" if response.get("queued") else "immediate"
                )
            except TimeoutError as error:
                self._observe_terminal(observer, "timeout", {}, started)
                timeout_label = (
                    f"{self.queue_timeout:g}s"
                    if self.queue_timeout is not None
                    else "the admission deadline"
                )
                raise AdmissionTimeoutError(
                    f"Timed out after {timeout_label} waiting for LLM admission "
                    f"group {self.config.group!r} "
                    f"(max_in_flight={self.config.max_in_flight})"
                ) from error
            except asyncio.CancelledError:
                self._observe_terminal(observer, "cancelled", {}, started)
                raise
            except AdmissionCallCapError:
                self._observe(observer, "call_cap", response, started)
                raise
            except AdmissionQueueFullError:
                self._observe_terminal(observer, "queue_full", response, started)
                raise
            except AdmissionUnavailableError:
                self._observe(observer, "unavailable", {}, started)
                raise
            except (OSError, json.JSONDecodeError, UnicodeDecodeError) as error:
                self._observe(observer, "unavailable", {}, started)
                raise AdmissionUnavailableError(
                    f"Admission broker unavailable at {self.config.host}:{self.config.port}"
                ) from error

            # Keep observer code outside the protocol exception handlers. User-supplied
            # observers must propagate their own exception unchanged and still trigger
            # the unleased-writer cleanup below.
            self._observe(observer, outcome, response, started)
            leased = True
            return _BrokerAdmissionPermit(reader, writer, self, loop)
        finally:
            if writer is not None and not leased:
                await self._close_writer(writer)

    async def _readline(self, reader: asyncio.StreamReader, started: float) -> bytes:
        remaining = self._remaining_timeout(started)
        if remaining is None:
            return await reader.readline()
        return await asyncio.wait_for(reader.readline(), remaining)

    async def _drain(self, writer: asyncio.StreamWriter, started: float) -> None:
        remaining = self._remaining_timeout(started)
        if remaining is None:
            await writer.drain()
        else:
            await asyncio.wait_for(writer.drain(), remaining)

    def _remaining_timeout(self, started: float) -> float | None:
        """Return the queue deadline remainder or raise when it has elapsed."""
        if self.queue_timeout is None:
            return None
        remaining = self.queue_timeout - (time.perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError
        return remaining

    def _observe(
        self,
        observer: AdmissionObserver,
        outcome: AdmissionOutcome,
        response: dict[str, Any],
        started: float,
    ) -> None:
        """Report one acquisition outcome with the owner's configured limits."""
        queued = bool(response.get("queued", outcome in ("timeout", "cancelled")))
        detail = {
            "group": self.config.group,
            "outcome": outcome,
            "queued": queued,
            "wait_s": round(time.perf_counter() - started, 6),
            "queue_depth": int(response.get("queue_depth", 0)),
            "max_in_flight": self.config.max_in_flight,
            "max_calls": self.config.max_calls,
            "admitted_calls": int(response.get("admitted_calls", 0)),
            "backend": "parent_broker",
        }
        if self.config.max_pending is not None:
            detail["max_pending"] = self.config.max_pending
        observer(detail)

    def _observe_terminal(
        self,
        observer: AdmissionObserver,
        outcome: Literal["timeout", "cancelled", "queue_full"],
        response: dict[str, Any],
        started: float,
    ) -> None:
        """Report a terminal outcome without replacing its exception."""
        try:
            self._observe(observer, outcome, response, started)
        except BaseException:
            pass

    @staticmethod
    async def _close_writer(writer: asyncio.StreamWriter) -> None:
        writer.close()
        with contextlib.suppress(Exception, asyncio.CancelledError):
            await asyncio.wait_for(writer.wait_closed(), timeout=_WRITER_CLOSE_TIMEOUT_SECONDS)

    def close(self) -> None:
        """Close this controller's idle connections; active permits close when released."""
        with self._idle_lock:
            if self._closed:
                return
            self._closed = True
            idle = tuple(self._idle)
            self._idle.clear()
        for connection in idle:
            if connection.expiry is not None:
                connection.expiry.cancel()
            self._close_connection_on_owner_loop(connection)

    def _take_idle_connection(
        self, loop: asyncio.AbstractEventLoop
    ) -> _IdleBrokerConnection | None:
        stale: list[_IdleBrokerConnection] = []
        selected: _IdleBrokerConnection | None = None
        with self._idle_lock:
            if self._closed:
                raise AdmissionUnavailableError("Admission controller is closed")
            while self._idle:
                candidate = self._idle.pop()
                if candidate.expiry is not None:
                    candidate.expiry.cancel()
                if (
                    candidate.loop is loop
                    and not candidate.writer.is_closing()
                    and not candidate.reader.at_eof()
                ):
                    selected = candidate
                    break
                stale.append(candidate)
        for connection in stale:
            self._close_connection_on_owner_loop(connection)
        return selected

    def _release_connection(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        loop: asyncio.AbstractEventLoop,
    ) -> None:
        def release_and_pool() -> None:
            if writer.is_closing():
                return
            try:
                writer.write(b'{"status":"release"}\n')
            except Exception:
                writer.close()
                return

            connection = _IdleBrokerConnection(loop, reader, writer)
            connection.expiry = loop.call_later(
                _IDLE_CONNECTION_SECONDS,
                self._expire_idle_connection,
                connection,
            )
            with self._idle_lock:
                keep = not self._closed and len(self._idle) < self.config.max_in_flight
                if keep:
                    self._idle.append(connection)
            if not keep:
                assert connection.expiry is not None
                connection.expiry.cancel()
                writer.close()

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            release_and_pool()
        elif not loop.is_closed():
            loop.call_soon_threadsafe(release_and_pool)
        else:
            with contextlib.suppress(Exception):
                writer.close()

    def _expire_idle_connection(self, connection: _IdleBrokerConnection) -> None:
        with self._idle_lock:
            with contextlib.suppress(ValueError):
                self._idle.remove(connection)
        connection.writer.close()

    @staticmethod
    def _close_connection_on_owner_loop(connection: _IdleBrokerConnection) -> None:
        def close() -> None:
            connection.writer.close()

        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is connection.loop:
            close()
        elif not connection.loop.is_closed():
            connection.loop.call_soon_threadsafe(close)
        else:
            with contextlib.suppress(Exception):
                connection.writer.close()


class AdmissionBroker:
    """Lifecycle owner for one host-local, application-scoped admission group.

    ``max_pending`` bounds waiting acquisitions across connected workers. The
    default ``None`` leaves waiting unbounded; ``0`` disallows waiting. Broker
    offers already own active capacity and do not consume pending positions.
    This does not bound upstream task creation or open socket connections.

    ``handshake_timeout`` optionally bounds the complete offer/acknowledgement
    exchange before commitment. It excludes queue waits and confirmed leases;
    ``None`` preserves unbounded handshakes. The application owns this setting,
    independently of each controller's acquisition deadline.
    """

    def __init__(
        self,
        *,
        max_in_flight: int,
        max_calls: int | None = None,
        group: str = "application",
        host: str = "127.0.0.1",
        port: int = 0,
        requests_per_second: float | None = None,
        max_cooldown: float | None = None,
        max_pending: int | None = None,
        handshake_timeout: float | None = None,
    ):
        """Validate policy settings without opening sockets or starting threads."""
        limit = _validated_limit(max_in_flight)
        assert limit is not None
        if isinstance(max_calls, bool) or (
            max_calls is not None and (not isinstance(max_calls, int) or max_calls <= 0)
        ):
            raise ValueError("max_calls must be a positive integer or None")
        _, validated_group = _named_group_identity(group)
        if not isinstance(port, int) or isinstance(port, bool) or not 0 <= port <= 65535:
            raise ValueError("port must be an integer between 0 and 65535")

        self.max_in_flight = limit
        self.max_calls = max_calls
        self.max_pending = _validated_max_pending(max_pending)
        self.requests_per_second = _validated_positive_option(
            requests_per_second, "requests_per_second"
        )
        if self.requests_per_second is not None and not math.isfinite(1 / self.requests_per_second):
            raise ValueError("requests_per_second must have a finite admission interval")
        self.max_cooldown = _validated_positive_option(max_cooldown, "max_cooldown")
        self.handshake_timeout = _validated_positive_option(handshake_timeout, "handshake_timeout")
        self.group = validated_group
        self.host = _validated_loopback_host(host)
        self.port = port
        self._auth_token: str | None = None
        self._server: _AdmissionBrokerServer | None = None

    def start(self) -> AdmissionBroker:
        """Bind the broker and start its background server thread."""
        if self._server is not None:
            return self
        auth_token = secrets.token_urlsafe(32)
        server = _AdmissionBrokerServer(
            (self.host, self.port),
            state=_BrokerState(
                group=self.group,
                max_in_flight=self.max_in_flight,
                max_calls=self.max_calls,
                requests_per_second=self.requests_per_second,
                max_cooldown=self.max_cooldown,
                max_pending=self.max_pending,
            ),
            auth_token=auth_token,
            handshake_timeout=self.handshake_timeout,
        )
        server.start()
        self._auth_token = auth_token
        self._server = server
        return self

    def controller_config(self, *, queue_timeout: float | None = None) -> BrokerAdmissionConfig:
        """Return serializable settings for child-process controllers."""
        auth_token = self._auth_token
        if self._server is None or auth_token is None:
            raise RuntimeError("AdmissionBroker.start() must be called first")
        host = str(self._server.server_address[0])
        port = int(self._server.server_address[1])
        return BrokerAdmissionConfig(
            host=host,
            port=port,
            auth_token=auth_token,
            group=self.group,
            max_in_flight=self.max_in_flight,
            max_calls=self.max_calls,
            queue_timeout=_validated_timeout(queue_timeout),
            requests_per_second=self.requests_per_second,
            max_cooldown=self.max_cooldown,
            max_pending=self.max_pending,
        )

    def controller(self, *, queue_timeout: float | None = None) -> BrokerAdmissionController:
        """Create a controller client for the current or a child process."""
        return self.controller_config(queue_timeout=queue_timeout).controller()

    def snapshot(self) -> BrokerAdmissionSnapshot:
        """Return active, queued, and run-call counters."""
        if self._server is None:
            raise RuntimeError("AdmissionBroker.start() must be called first")
        return self._server.snapshot()

    def close(self) -> None:
        """Stop the broker after its application run has finished."""
        server = self._server
        if server is None:
            return
        server.close()
        self._server = None
        self._auth_token = None

    def __enter__(self) -> AdmissionBroker:
        return self.start()

    def __exit__(self, *_exc_info: Any) -> None:
        self.close()


__all__ = [
    "AdmissionBroker",
    "BrokerAdmissionConfig",
    "BrokerAdmissionController",
    "BrokerAdmissionSnapshot",
]
