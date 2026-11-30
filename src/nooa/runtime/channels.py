# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Channel + QueueManager — unified producer side for agent input.

Replaces ``InputQueue`` / ``OutputQueue`` / ``wait_for_any`` with one
class plus a registry. Two modes:

- **queue**: deque-backed, races for delivery, agent can drain mid-turn.
- **event**: fire-and-forget into the agent's event log; no buffer,
  no get(). Renders inline in the next turn's prompt.

``QueueManager`` owns the channel registry, the composite ``status()``
block, and the ``race()`` primitive. Channels still live as direct
agent attributes for producer/consumer code; the manager is for
registration + aggregation.

"""

import asyncio
import inspect
import itertools
import logging
import threading
from collections import deque
from collections.abc import AsyncGenerator, Callable, Coroutine, Mapping, Sequence
from dataclasses import dataclass
from functools import wraps
from typing import Annotated, Any, ClassVar, Literal

from pydantic import Field

from nooa.agentdoc import spec
from nooa.context_blocks import EventBase
from nooa.context_blocks.roles import Role

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# QueueOutput — event fired by event-mode channels into event_manager.
# Lives here (not in events.py) so the channel package stays additive.
# ---------------------------------------------------------------------------


class QueueOutput(EventBase):
    """Event emitted by an event-mode channel's ``put()``.

    Renders via ``pformat(event)`` per the existing event pipeline:
    ``source`` and ``value_type`` and ``value_preview`` go into the
    prompt; ``value`` is hidden via ``repr=False`` but accessible to
    non-LLM code via ``event_manager.get(tag).value``.
    """

    source: str
    value_type: str
    value_preview: str
    value: Annotated[Any, Field(repr=False)] = None


class ChannelItemConsumed(EventBase):
    """Published when a queue-mode channel hands an item to a consumer.

    ``get()``, ``drain()`` and ``QueueManager.race()`` publish it through the
    channel's ``event_manager``, once per item. A runtime event: subscribers
    (``event_manager.on("ChannelItemConsumed", ...)``) receive it, but it is
    never recorded and never shown to the model.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    channel: str
    item: Annotated[Any, Field(repr=False)] = None
    batch: bool = False


class ChannelItemsDiscarded(EventBase):
    """Published when pending items leave a queue-mode channel unconsumed.

    ``flush()``, ``clear()`` and ``QueueManager.remove_channel()`` publish it
    once per call with the items they dropped, head to tail, never with an
    empty list. ``remove()`` does not: a withdraw is the caller's own
    decision.
    A runtime event, like ``ChannelItemConsumed``.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    channel: str
    items: Annotated[list[Any], Field(repr=False)] = Field(default_factory=list)


class QueueReadTimeoutError(TimeoutError):
    """Raised when an LLM-facing queue reader times out waiting for an item."""


class JobError(EventBase):
    """Emitted to the agent's event channel when a spawned job fails."""

    channel_name: str
    error_type: str
    error_message: str


# ---------------------------------------------------------------------------
# JobHandle
# ---------------------------------------------------------------------------

JobState = Literal["running", "done", "cancelled", "failed"]


class JobHandle:
    """Handle returned by ``QueueManager.spawn()``.

    Tracks the lifecycle of one spawned coroutine or async generator.
    ``cancel()`` requests cancellation and awaits cleanup so generator
    ``finally`` blocks run before the call returns.

    If ``buffer`` was passed to ``spawn()``, yielded values accumulate
    in ``self.values``:
    - ``buffer=False`` (default): no accumulation, ``.values`` is empty.
    - ``buffer=True``: unbounded list of all yielded values.
    - ``buffer=N`` (int): ring buffer keeping the last N values.
    """

    def __init__(
        self, name: str, task: asyncio.Task[Any], buffer: bool | int = False, label: str = ""
    ) -> None:
        self.name = name
        self.label = label or name
        self.state: JobState = "running"
        # Optional one-line summary for ``QueueManager.status()``, set by the
        # model-facing API that owns the job; called at render time.
        self.describe: Callable[[], str] | None = None
        self._task = task
        if buffer is True:
            self._values: list[Any] | deque[Any] = []
        elif isinstance(buffer, int) and buffer > 0:
            self._values = deque(maxlen=buffer)
        else:
            self._values = None  # type: ignore[assignment]

    @property
    def values(self) -> list[Any]:
        """All buffered values (or last N if ring buffer). Empty if buffer=False."""
        if self._values is None:
            return []
        return list(self._values)

    def done(self) -> bool:
        """True once the job's task has finished (done, failed or cancelled)."""
        return self._task.done()

    def add_done_callback(self, fn: Callable[["JobHandle"], object]) -> None:
        """Call ``fn(handle)`` once the job's task has finished, however it ended.

        Runs from the event loop like ``asyncio.Task.add_done_callback``
        (right away, soon, if the task has already finished). ``state`` is
        final by then: a task cancelled before it started reads
        ``"cancelled"`` too.
        """

        def _call(task: asyncio.Task[Any]) -> None:
            if task.cancelled() and self.state == "running":
                self.state = "cancelled"
            fn(self)

        self._task.add_done_callback(_call)

    def cancel_nowait(self) -> bool:
        """Request cancellation without waiting; True if the job was still running.

        Sets ``state`` to ``"cancelled"`` at once. The task unwinds (its
        ``finally`` blocks run) on a later loop iteration; ``await cancel()``
        waits for that instead.
        """
        if self._task.done():
            return False
        self._task.cancel()
        if self.state == "running":
            self.state = "cancelled"
        return True

    async def cancel(self) -> None:
        """Cancel the underlying task and await its unwinding."""
        if self._task.done():
            return
        self._task.cancel()
        # Collect the job's cancellation as a result, while cancellation of
        # this await still propagates to our caller.
        await asyncio.gather(self._task, return_exceptions=True)
        if self.state == "running":
            self.state = "cancelled"

    def __repr__(self) -> str:
        return f"JobHandle(name={self.name!r}, label={self.label!r}, state={self.state!r})"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


ChannelMode = Literal["queue", "event"]


def _item_source(item: Any) -> str | None:
    """Who sent ``item``: its ``status_source()`` (a name or path) on one line, else ``None``.

    Only the sender, never the content: the status block says that
    something is waiting and from where, not what it says.
    """
    source = getattr(item, "status_source", None)
    if isinstance(item, str) or not callable(source):
        return None
    return " ".join(str(source() or "").split()) or None


def _count_line(
    name: str, items: Sequence[Any], *, max_items: int, max_chars: int, unit: str = ""
) -> str:
    """``<name>: 3 (from /root/a, /root/b)``: the count and distinct senders, no content.

    At most ``max_items`` senders are named, then ``+N more``; each is cut at
    ``max_chars``. Items without a ``status_source()`` add to the count only.
    """
    sources = list(dict.fromkeys(s for s in map(_item_source, items) if s))
    line = f"{name}: {len(items)}{unit}"
    if sources:
        shown = ", ".join(
            s if len(s) <= max_chars else s[: max_chars - 1] + "…" for s in sources[:max_items]
        )
        extra = len(sources) - max_items
        line += f" (from {shown}{f', +{extra} more' if extra > 0 else ''})"
    return line


def _default_event_preview(value: Any) -> str:
    """Default ``value_preview`` for event-mode puts.

    Strings under 200 chars pass through; everything else is
    ``pformat``-rendered with bounded budgets.
    """
    from nooa.agentdoc import pformat

    if isinstance(value, str):
        return value if len(value) <= 200 else value[:199] + "…"
    return pformat(value, max_length=10, max_string=200, max_depth=3)


# ---------------------------------------------------------------------------
# Channel
# ---------------------------------------------------------------------------


def _channel_locked(method):
    @wraps(method)
    def locked(self, *args, **kwargs):
        with self._lock:
            if self._claiming and method.__name__ != "snapshot":
                raise RuntimeError("channel mutation during batch recording")
            return method(self, *args, **kwargs)

    return locked


# Arrival order of ``notify`` items across all channels of a process.
_notify_order = itertools.count(1)


@dataclass(frozen=True)
class NotifyItem:
    """A queued ``notify`` item that the next model call should be shown.

    ``name`` is the variable the runtime's prefill cell binds it to
    (``user_message_12 = await self.user_messages.get()``); ``order`` is
    its arrival order across channels.
    """

    channel: str
    name: str
    order: int


class Channel[T]:
    """A named channel for agent input.

    Construct via ``QueueManager.queue(...)`` or ``QueueManager.event(...)``.
    Two modes:

    queue mode
        Deque-backed. ``put()`` enqueues; ``get()`` blocks until an
        item arrives. The dispatcher races multiple queue-mode
        channels via ``QueueManager.race()``. Agent code can drain
        mid-turn via ``await self.<channel>.get()``. The ``on_get``
        hook fires once per item at the queued → consumed transition,
        regardless of whether the dispatcher or agent code is the
        consumer.

    event mode
        Fire-and-forget. ``put()`` adds a ``QueueOutput`` event to
        the agent's ``event_manager``; the value renders inline in
        the next turn's prompt. No buffer, no ``get()``. Use for
        notifications and one-shot status the agent should notice
        without actively pulling.
    """

    def __init__(
        self,
        name: str,
        mode: ChannelMode,
        *,
        event_manager: Any = None,
        on_get: Callable[[T], None] | None = None,
        on_put: Callable[[], None] | None = None,
        preview: Callable[[T], str] | None = None,
    ) -> None:
        if mode not in ("queue", "event"):
            raise ValueError(
                f"Channel mode must be 'queue' or 'event', got {mode!r}. "
                "Use QueueManager.queue() / QueueManager.event() factories "
                "rather than constructing Channel directly."
            )
        self._lock = threading.RLock()
        self._claiming = False
        self.name = name
        self.mode: ChannelMode = mode
        self._event_manager = event_manager
        self._items: deque[T] = deque()
        # The ``notify`` items still queued, as (item, variable name, order).
        # They sit at the front of ``_items``, in arrival order, and are
        # matched by identity, as ``remove`` matches.
        self._notify: list[tuple[T, str, int]] = []
        self._waiters: deque[asyncio.Future[Any]] = deque()
        # Fired once per item at the queued → consumed transition. Both
        # the dispatcher (race winner) and agent mid-turn ``get()`` go
        # through the same firing path so callers can rely on symmetric
        # observation.
        self._on_get: Callable[[T], None] | None = on_get
        # Fired on every put() — used by QueueManager to set its
        # _notify event so race() can wake on event-mode puts.
        self._on_put: Callable[[], None] | None = on_put
        self._preview: Callable[[T], str] = preview or _default_event_preview

    # ---- producer side ---------------------------------------------------

    @_channel_locked
    def put(self, item: T, *, notify: str | None = None) -> None:
        """Push *item* through the channel.

        ``notify`` (queue mode only) marks a ``notify`` item: before the
        running turn's next model call, the runtime takes it with a prefill
        cell that binds it to the variable ``notify`` names (see
        ``QueueManager.notify_pending``). It goes behind the ``notify``
        items already queued and ahead of the other items, so ``get()``
        returns it first. Without ``notify`` the item waits at the back.

        queue mode
            Append to the backing deque, then wake one waiter. Consumers pop
            only after their task resumes, matching ``asyncio.Queue``
            cancellation semantics: a cancelled waiter cannot strand a
            delivered-but-unclaimed item in its Future.

        event mode
            Build a ``QueueOutput`` and add it to ``event_manager``.
            No buffer; the value lands in the prompt for the next
            agent turn.

        Both modes fire the ``_on_put`` callback (when set) so the
        owning ``QueueManager`` can wake ``race()`` on event-mode puts
        and on queue-mode buffered puts alike.
        """
        if notify is not None and (self.mode != "queue" or not notify.isidentifier()):
            raise ValueError(
                f"notify needs a queue-mode channel and a variable name, got {notify!r} "
                f"on {self.mode}-mode channel {self.name!r}"
            )
        if self.mode == "event":
            if self._event_manager is None:
                raise RuntimeError(f"event-mode channel {self.name!r} has no event_manager")
            self._event_manager.add(
                QueueOutput(
                    source=self.name,
                    value_type=type(item).__name__,
                    value_preview=self._preview(item),
                    value=item,
                )
            )
            if self._on_put is not None:
                self._on_put()
            return

        if notify is None:
            self._items.append(item)
        else:
            self._items.insert(self._leading_notify(), item)
            self._notify.append((item, notify, next(_notify_order)))
        self._wake_next_waiter()
        if self._on_put is not None:
            self._on_put()

    def _leading_notify(self) -> int:
        """How many items at the front of the queue are ``notify`` items."""
        marked = [entry[0] for entry in self._notify]
        count = 0
        for queued in self._items:
            index = next((i for i, obj in enumerate(marked) if obj is queued), None)
            if index is None:
                break
            del marked[index]
            count += 1
        return count

    def _unmark(self, item: T) -> None:
        """*item* left the queue: it is no longer a ``notify`` item to show."""
        index = next((i for i, entry in enumerate(self._notify) if entry[0] is item), None)
        if index is not None:
            del self._notify[index]

    @_channel_locked
    def notify_pending(self) -> list[NotifyItem]:
        """The ``notify`` items still queued, in arrival order (the order ``get()`` returns them)."""
        return [NotifyItem(self.name, name, order) for _, name, order in self._notify]

    def _wake_next_waiter(self) -> None:
        """Wake one live waiter, if any, without transferring an item."""
        while self._waiters:
            waiter = self._waiters.popleft()
            if waiter.done():
                continue
            waiter_loop = waiter.get_loop()
            try:
                running = asyncio.get_running_loop()
            except RuntimeError:
                running = None
            if running is waiter_loop:
                if not waiter.done():
                    waiter.set_result(None)
            else:

                def _safe_wake(w=waiter) -> None:
                    if not w.done():
                        w.set_result(None)

                try:
                    waiter_loop.call_soon_threadsafe(_safe_wake)
                except RuntimeError:
                    continue
            return

    @_channel_locked
    def _restore_front(self, item: T) -> None:
        """Restore *item* at the head and wake a waiter to claim it."""
        self._items.appendleft(item)
        self._wake_next_waiter()
        if self._on_put is not None:
            self._on_put()

    # ---- consumer side ---------------------------------------------------

    async def _drain_one(self) -> T:
        """Block until an item arrives; return WITHOUT firing ``on_get``.

        Internal: ``QueueManager.race()`` calls this directly so it can
        fire ``on_get`` exactly once for the race winner even when
        multiple racing tasks complete in the same loop tick. The
        public ``get()`` always fires the hook.

        Cancellation-safe: a cancelled drain removes its waiter from
        the queue without consuming any item. Items stay in ``_items``
        until the consumer task resumes and pops them, so cancellation
        cannot leave a result stranded in a cancelled Future.
        """
        if self.mode != "queue":
            raise NotImplementedError(
                f"_drain_one is queue-mode only; channel {self.name!r} is {self.mode}"
            )
        while True:
            with self._lock:
                if self._claiming:
                    raise RuntimeError("channel consumption during batch recording")
                if self._items:
                    return self._items.popleft()
                loop = asyncio.get_running_loop()
                waiter: asyncio.Future[Any] = loop.create_future()
                self._waiters.append(waiter)
            try:
                await waiter
            except asyncio.CancelledError:
                try:
                    self._waiters.remove(waiter)
                except ValueError:
                    pass
                if self._items:
                    self._wake_next_waiter()
                raise

    async def get(self) -> T:
        """Block until an item arrives, then return it.

        Fires ``on_get(item)`` exactly once per returned item, on the
        caller's event loop thread.

        Raises ``NotImplementedError`` for event-mode channels — they
        don't buffer, so there's nothing to ``get()``. Use the agent's
        event log to observe event-channel output.
        """
        if self.mode != "queue":
            raise NotImplementedError(
                f"get() is not valid on {self.mode}-mode channel {self.name!r}; "
                "event channels render values directly into the event log"
            )
        item = await self._drain_one()
        self._fire_on_get(item)
        return item

    def _fire_on_get(self, item: T, *, batch: bool = False) -> None:
        """Fire ``on_get`` for *item*, swallowing any exception.

        Catches ``BaseException`` deliberately. ``get()`` has already
        popped the item from the deque by the time this is called; if
        the hook raises out, the caller's ``await`` never binds and
        the item is lost. The hook is fire-and-forget UI bookkeeping
        and must never affect item delivery.
        """
        with self._lock:
            self._unmark(item)
        if self._on_get is not None:
            try:
                self._on_get(item)
            except BaseException:
                logger.exception("Channel(%s).on_get raised", self.name)
        self._publish(ChannelItemConsumed(channel=self.name, item=item, batch=batch))

    def _publish(self, event: EventBase) -> None:
        """Deliver a runtime event to the ``event_manager``'s subscribers, if any.

        Never raises: the item has already left the deque, so a failure here
        must not affect delivery.
        """
        if self._event_manager is None:
            return
        try:
            self._event_manager.add(event, record=False)
        except BaseException:
            logger.exception("Channel(%s) could not publish %s", self.name, event.event_type)

    @_channel_locked
    def drain(self) -> list[T]:
        """Pop every buffered item now, firing ``on_get`` for each.

        Non-blocking, queue-mode only. Pops items head-to-tail (FIFO),
        firing ``on_get(item)`` once per item at the queued → consumed
        transition — the same firing path as ``get()`` and the race
        winner — then returns them in dequeue order. Returns an empty
        list for event-mode channels (they don't buffer) and for a
        drained queue.

        Encapsulates the ``popleft`` + ``_fire_on_get`` loop a host's
        dispatcher runs to flush items already buffered when a turn
        wakes, so callers no longer reimplement channel-drain semantics.
        """
        if self.mode != "queue":
            return []
        drained: list[T] = []
        while self._items:
            item = self._items.popleft()
            self._fire_on_get(item)
            drained.append(item)
        return drained

    def _fire_on_discard(self, items: list[T]) -> None:
        if items:
            self._publish(ChannelItemsDiscarded(channel=self.name, items=list(items)))

    # ---- introspection ---------------------------------------------------

    def qsize(self) -> int:
        """Number of pending items. Always ``0`` for event mode."""
        return len(self._items)

    def is_empty(self) -> bool:
        return not self._items

    def has_waiters(self) -> bool:
        """True if a consumer is currently blocked on ``get()`` (queue mode)."""
        return any(not w.done() for w in self._waiters)

    @_channel_locked
    def snapshot(self) -> list[T]:
        """Return a copy of pending items (head to tail). Non-consuming."""
        return list(self._items)

    @_channel_locked
    def remove(self, item: T) -> bool:
        """Withdraw one pending item, matched by identity (``is``), not equality.

        Removes the occurrence nearest the head when the same object is
        queued more than once. Returns ``True`` if an item was removed,
        ``False`` if ``item`` is not pending (always ``False`` in event
        mode).

        Nothing fires or is published: the item was not consumed, so
        ``on_get`` and ``ChannelItemConsumed`` do not apply, and a withdraw
        is the caller's own decision rather than a drop it needs to be told
        about, so ``ChannelItemsDiscarded`` is not published either. A caller
        tracking queued items updates its own record.
        """
        for position, queued in enumerate(self._items):
            if queued is item:
                del self._items[position]
                self._unmark(item)
                return True
        return False

    @_channel_locked
    def clear(self) -> None:
        dropped = list(self._items)
        self._items.clear()
        self._notify.clear()
        self._fire_on_discard(dropped)

    @_channel_locked
    def flush(self) -> int:
        """Discard all pending items and cancel waiting consumers.

        Returns the number of buffered items that were discarded.
        Pending ``get()`` waiters are cancelled so they raise
        ``asyncio.CancelledError`` rather than hanging forever on a
        channel that has been flushed.
        """
        dropped = list(self._items)
        self._items.clear()
        self._notify.clear()
        while self._waiters:
            waiter = self._waiters.popleft()
            if not waiter.done():
                waiter.cancel()
        self._fire_on_discard(dropped)
        return len(dropped)

    def status(self, *, max_items: int = 3, max_chars: int = 80) -> str:
        """How many items wait unread, and from whom: ``delegates: 2 unread (from /root/a)``.

        Never shows item content (read it with ``get()``). Senders come from
        each item's ``status_source()``; at most ``max_items`` are named, each
        cut at ``max_chars``. Returns an empty string when the channel is
        event-mode (no buffer) or drained, so ``QueueManager.status()`` can
        skip it.
        """
        if self.mode != "queue":
            return ""
        # Copy under the lock (cross-thread puts hold it), then format
        # outside it: ``status_source()`` is item code and may be slow.
        items = self.snapshot()
        if not items:
            return ""
        return _count_line(
            self.name, items, max_items=max_items, max_chars=max_chars, unit=" unread"
        )

    # ---- lifecycle -------------------------------------------------------

    def __repr__(self) -> str:
        if self.mode == "queue":
            return f"Channel(name={self.name!r}, mode='queue', pending={len(self._items)})"
        return f"Channel(name={self.name!r}, mode='event')"

    @property
    def reader(self) -> "ChannelReader[T]":
        """Read-only facade for LLM exposure.

        Use when attaching to an agent: keep the underlying ``Channel``
        on a ``hidden`` attribute (it has ``put``, ``snapshot``,
        ``remove``, etc. — full producer/dispatcher access) and
        expose ``.reader`` as the public attribute the LLM sees in
        ``doc(self)``.

        Cached, so repeated ``self.user_messages`` accesses return the
        same facade.
        """
        cached = getattr(self, "_reader_cache", None)
        if cached is None:
            cached = ChannelReader(self)
            self._reader_cache = cached
        return cached


class ChannelReader[T]:
    """LLM-facing read facade for a queue-mode ``Channel``.

    Exposes ``get()`` / ``qsize()`` / ``status()`` / ``name``. ``get()``
    has a short default timeout so generated code cannot accidentally
    block a turn forever while waiting on an empty queue.
    """

    def __init__(self, source: Channel[T]) -> None:
        self._source = source
        # Owner-set sentence appended to a timeout error (e.g. what a child
        # waiting on its parent should do instead); ``get()`` is unchanged.
        self.timeout_hint: str | None = None

    @property
    def name(self) -> str:
        return self._source.name

    async def get(self, timeout: float | None = 5.0) -> T:
        """Return the next item, timing out by default for LLM-facing reads.

        Pass ``timeout=None`` only when an indefinite mid-turn wait is
        intentional. Framework/dispatcher code should use ``Channel.get()``
        directly when it owns the wait lifecycle.
        """
        if timeout is None:
            return await self._source.get()
        try:
            async with asyncio.timeout(timeout):
                return await self._source.get()
        except TimeoutError as exc:
            from nooa.runtime.harness_metrics import get_harness_metrics

            get_harness_metrics().queue_read_timeout(self.name)
            hint = f" {self.timeout_hint}" if self.timeout_hint else ""
            raise QueueReadTimeoutError(
                f"Timed out after {timeout}s waiting for queue {self.name!r}.{hint} "
                "Use status() or qsize() to inspect queued items, or return "
                "Waiting/NeedInput instead of blocking mid-cell. Pass "
                "timeout=None only when an indefinite wait is intentional."
            ) from exc

    def qsize(self) -> int:
        """Return the number of currently buffered items."""
        return self._source.qsize()

    def status(self, *, max_items: int = 3, max_chars: int = 80) -> str:
        """Delegate to the underlying ``Channel.status()``.

        Exposed so the LLM can see mid-turn how many items wait and from
        whom (``self.user_messages.status()``), without their content and
        without reaching into the producer-side handle.
        """
        return self._source.status(max_items=max_items, max_chars=max_chars)

    def flush(self) -> int:
        """Discard all pending items and cancel waiting consumers.

        Delegates to ``Channel.flush()``. Returns the number of
        buffered items that were discarded.
        """
        return self._source.flush()

    def __repr__(self) -> str:
        return f"ChannelReader(name={self.name!r})"


# ---------------------------------------------------------------------------
# QueueManager
# ---------------------------------------------------------------------------


# The owner's timeout sentence is plumbing, not part of the reader's API.
spec(ChannelReader, "timeout_hint", hidden=True)


class QueueManager:
    """Owns the channel registry for one agent.

    Peer of ``EventManager`` / ``ContextManager``. Hidden from the
    LLM by default (subclasses opt in via ``spec(self, "queue_manager",
    hidden=False)``).

    Construct channels via the factories::

        qm = QueueManager(event_manager=self.event_manager)
        self.user_messages_in = qm.queue("user_messages")
        self.user_messages = self.user_messages_in.reader
        self.completions = qm.event("completions")

    Then race them per turn::

        items = await qm.race()   # list[(name, item)] — winner first
    """

    def __init__(self, *, event_manager: Any = None) -> None:
        self._event_manager = event_manager
        self._batch_lock = threading.RLock()
        self._event_wakes = 0
        # Insertion order matters — race() picks the winner by this
        # order, matching the FIFO-by-position contract the fast path
        # documents.
        self._channels: dict[str, Channel[Any]] = {}
        self._handles: list[JobHandle] = []
        # Wakeup signal: set by any Channel.put() (event-mode or
        # queue-mode buffer) so race() can wake on puts that don't
        # have a direct _drain_one waiter.  Created lazily on first
        # race() call to avoid requiring a running event loop at
        # construction time. Stored as a (event, loop) tuple for
        # atomic publication to _set_notify from other threads.
        self._notify_pair: tuple[asyncio.Event, asyncio.AbstractEventLoop] | None = None
        # Thread-safe flag: set by _set_notify when it can't deliver a wake
        # (stale/closed loop). race() checks this after recreating the pair.
        self._notify_pending = False
        # Optional host-supplied hook fired after every channel put(), in
        # addition to the internal race() wakeup. Lets a host (e.g. an
        # interactive host) react to puts — such as (re)starting its dispatcher — via a
        # supported API instead of monkey-patching _set_notify.
        self._notify_callback: Callable[[], None] | None = None
        # channel name -> one status() line saying how to cancel its jobs.
        self._cancel_hints: dict[str, str] = {}
        # Line for a running job that has neither a ``describe`` nor a cancel
        # hint; ``{channel}`` is filled in. None shows nothing (an agent whose
        # model does not see ``queue_manager``, e.g. Atom, turns it off).
        self._default_cancel_hint: str | None = "Stop: await self.queue_manager.cancel('{channel}')"

    def set_cancel_hint(self, channel: str, hint: str) -> None:
        """Show ``hint`` once, after the status sections, while jobs on ``channel`` run.

        One plain line naming the call with a placeholder, e.g.
        ``"Stop a monitor: await self.ci.stop('<label>')"``; the labels
        are already in the list above it.

        For channels owned by a model-facing API: ``status()``
        then names that API instead of the hidden ``queue_manager`` and does
        not offer the channel for removal.
        """
        self._cancel_hints[channel] = hint

    def set_default_cancel_hint(self, template: str | None) -> None:
        """Set the line ``status()`` shows for a running job nobody described.

        Applies to spawned jobs with no ``describe`` and no ``set_cancel_hint``
        for their channel; ``{channel}`` is replaced by the channel name. The
        default names ``await self.queue_manager.cancel('<channel>')``; pass
        ``None`` when the model cannot see ``queue_manager``.
        """
        self._default_cancel_hint = template

    def set_notify_callback(self, callback: Callable[[], None] | None) -> None:
        """Register an extra callback fired after each channel ``put()``.

        The callback runs *after* the internal ``race()`` wakeup on every
        put (both queue- and event-mode), including the first put before
        ``race()`` has run (when the internal wakeup is a no-op). It fires
        on whichever thread called ``put()``, so cross-thread hosts must
        marshal back to their own loop themselves. Pass ``None`` to clear.

        Replaces the previous pattern of monkey-patching ``_set_notify``.
        """
        self._notify_callback = callback

    def _set_notify(self) -> None:
        """Callback passed to channels; wakes ``race()`` on every put.

        Fires the internal loop-safe wakeup, then any host callback
        registered via ``set_notify_callback`` — even when the internal
        wakeup no-ops because ``race()`` has not created its notify pair
        yet (e.g. the very first put before the dispatcher starts).
        """
        self._signal_notify()
        if self._notify_callback is not None:
            self._notify_callback()

    def _signal_notify(self) -> None:
        """Set the ``_notify`` event so ``race()`` wakes on a put.

        Channels can be produced from a host's UI thread while ``race()`` is
        waiting on the agent-loop thread, so wake the event via its owning
        loop instead of mutating it cross-thread. Reads the (event, loop)
        tuple atomically to avoid init races.
        """
        pair = self._notify_pair
        if pair is None:
            return
        event, loop = pair
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        if running is loop:
            event.set()
        else:
            try:
                loop.call_soon_threadsafe(event.set)
            except (RuntimeError, AttributeError):
                self._notify_pending = True  # race() will consume on next call

    # ---- factories -------------------------------------------------------

    def queue[T](
        self,
        name: str,
        *,
        on_get: Callable[[T], None] | None = None,
        replace: bool = False,
    ) -> Channel[T]:
        """Register a queue-mode channel.

        The agent's producer side keeps the returned ``Channel``; the
        LLM-facing read facade is ``channel.reader``.

        If *replace* is ``True`` and a channel with *name* already
        exists, it is removed (via ``remove_channel``) before the new
        one is created. Otherwise a duplicate name raises
        ``ValueError``.
        """
        if any(ch._claiming for ch in self._channels.values()):
            raise RuntimeError("registry mutation during batch recording")
        if name in self._channels:
            if not replace:
                raise ValueError(f"channel {name!r} already registered")
            self.remove_channel(name)
        ch: Channel[T] = Channel(
            name,
            "queue",
            event_manager=self._event_manager,
            on_get=on_get,
            on_put=self._set_notify,
        )
        ch._lock = self._batch_lock
        self._channels[name] = ch
        self._signal_notify()
        return ch

    def event[T](
        self,
        name: str,
        *,
        preview: Callable[[T], str] | None = None,
        replace: bool = False,
    ) -> Channel[T]:
        """Register an event-mode channel.

        Requires ``event_manager`` on the manager. ``put()`` on the
        returned channel emits a ``QueueOutput`` event.

        If *replace* is ``True`` and a channel with *name* already
        exists, it is removed (via ``remove_channel``) before the new
        one is created. Otherwise a duplicate name raises
        ``ValueError``.
        """
        if self._event_manager is None:
            raise RuntimeError("QueueManager has no event_manager; event-mode channels require one")
        if any(ch._claiming for ch in self._channels.values()):
            raise RuntimeError("registry mutation during batch recording")
        if name in self._channels:
            if not replace:
                raise ValueError(f"channel {name!r} already registered")
            self.remove_channel(name)
        ch: Channel[T] = Channel(
            name,
            "event",
            event_manager=self._event_manager,
            on_put=self._event_notify,
            preview=preview,
        )
        ch._lock = self._batch_lock
        self._channels[name] = ch
        self._signal_notify()
        return ch

    # ---- registry --------------------------------------------------------

    def get_channel(self, name: str) -> Channel[Any]:
        return self._channels[name]

    def channels(self) -> dict[str, Channel[Any]]:
        """Return a snapshot of the channel registry (name → Channel).

        A shallow copy in registration order, so host code can enumerate
        or look up channels without reaching into ``_channels`` or
        mutating the live registry.
        """
        return dict(self._channels)

    def names(self) -> list[str]:
        return list(self._channels.keys())

    def notify_pending(self) -> list[NotifyItem]:
        """The ``notify`` items queued on any channel, in arrival order.

        A prefill cell shows them before the next model call: for each, in
        this order, ``<name> = await self.<channel>.get()``. Each channel
        returns its ``notify`` items first and in arrival order, so the
        cell's ``get()`` calls take exactly these items. An item agent code
        has already taken is not listed.
        """
        with self._batch_lock:
            pending = [
                entry
                for ch in self._channels.values()
                if ch.mode == "queue"
                for entry in ch.notify_pending()
            ]
        return sorted(pending, key=lambda entry: entry.order)

    def running_handles(self) -> list[JobHandle]:
        """Return handles for spawned jobs currently in the ``running`` state.

        Public accessor for the subset of ``spawn()`` handles a host
        (e.g. an interactive host) shows as active background work, replacing reads of
        the private ``_handles`` list.
        """
        return [h for h in self._handles if h.state == "running"]

    def remove_channel(self, name: str) -> None:
        """Remove a channel by name.

        Clears pending items, cancels any spawned jobs feeding the
        channel (via ``task.cancel()``), and removes it from the
        registry.

        Raises ``KeyError`` if *name* is not registered.
        """
        if any(ch._claiming for ch in self._channels.values()):
            raise RuntimeError("registry mutation during batch recording")
        ch = self._channels.pop(name)  # KeyError if not found
        ch.flush()
        self._signal_notify()
        # Cancel handles targeting this channel. task.cancel() is sync
        # (it requests cancellation); the task will finish on its own.
        remaining: list[JobHandle] = []
        for h in self._handles:
            if h.name == name:
                h._task.cancel()
                if h.state == "running":
                    h.state = "cancelled"
            else:
                remaining.append(h)
        self._handles = remaining

    # ---- composite status block -----------------------------------------

    def status(
        self,
        *,
        max_items: int = 3,
        max_chars: int = 80,
        more_work: Sequence[str] = (),
        more_unread: Sequence[str] = (),
        idle: Sequence[str] = (),
        read_hints: Mapping[str, str] | None = None,
    ) -> str:
        """Composite ``status`` block: "Unread:", "Read now:", "Running:", "Idle:", then cancel hints.

        Wired into a dynamic context block (``queues``) so the LLM sees,
        every turn, what arrived and was not read yet and what is still
        working. Each heading starts at the left edge with one ``  • `` line
        per entry; an empty section is left out.

        - ``Unread:`` one line per queue-mode channel with buffered items, in
          channel order: ``<channel>: <count>``, plus ``(from a, b)`` naming
          the distinct senders (each item's ``status_source()``; at most
          ``max_items``, each cut at ``max_chars``). Never any item content:
          a preview reads as if the item had been read. The host's own
          ``more_unread`` lines follow.
        - ``Read now:`` the ``read_hints`` entries (channel name -> how to
          read it) of the channels listed under "Unread:", joined by `` · ``.
        - ``Running:`` running spawned jobs (their ``describe()``, else
          ``<label> → <channel>``), then the host's ``more_work`` lines.
        - ``Idle:`` the host's ``idle`` lines (work with nothing to do).
        - Then one line per channel with running jobs: its ``set_cancel_hint``,
          else (if no job there is described) the default hint
          (``set_default_cancel_hint``).

        Returns ``"(nothing queued)"`` when there is nothing to show.
        """
        # Copy every queue's items under the shared batch lock (an RLock that
        # cross-thread puts also take), then format outside it: the senders
        # come from item code (``status_source()``) that must not run locked.
        with self._batch_lock:
            pending = [
                (ch, list(ch._items))
                for ch in list(self._channels.values())
                if ch.mode == "queue" and ch._items
            ]
        waiting = [ch for ch, _ in pending]
        unread = [
            _count_line(ch.name, items, max_items=max_items, max_chars=max_chars)
            for ch, items in pending
        ]
        unread += [line for line in more_unread if line]
        hints = [read_hints[ch.name] for ch in waiting if read_hints and ch.name in read_hints]

        # Active spawns tell the LLM monitors are running even when no
        # items are pending (items were already delivered).
        active_spawns = [h for h in self._handles if h.state == "running"]
        work = [
            (h.describe() if h.describe is not None else None) or f"{h.label} → {h.name}"
            for h in active_spawns
        ]
        work += [line for line in more_work if line]

        lines: list[str] = []
        for heading, entries in (
            ("Unread:", unread),
            ("Running:", work),
            ("Idle:", [line for line in idle if line]),
        ):
            if entries:
                lines += [heading, *(f"  • {entry}" for entry in entries)]
            if heading == "Unread:" and hints:
                lines.append("Read now: " + " · ".join(dict.fromkeys(hints)))

        # A channel's owner (``set_cancel_hint``) says how to cancel its jobs;
        # a job its owner describes needs no line. Any other running job gets
        # the default line naming its channel. Each line shows once.
        owned = self._cancel_hints
        default = self._default_cancel_hint
        lines += dict.fromkeys(
            owned[h.name] if h.name in owned else default.format(channel=h.name)
            for h in active_spawns
            if h.name in owned or (default is not None and h.describe is None)
        )

        return "\n".join(lines) or "(nothing queued)"

    def _event_notify(self) -> None:
        with self._batch_lock:
            self._event_wakes += 1
        self._set_notify()

    def ready(self) -> bool:
        """Non-consuming readiness, including unclaimed event-mode wakes."""
        with self._batch_lock:
            return bool(
                self._channels
                and (self._event_wakes or any(ch.qsize() for ch in self._channels.values()))
            )

    async def wait_ready(self, *, changed: bool = False) -> None:
        """Wait without taking ownership. Registry changes also wake this wait.

        ``changed=True`` first waits for the next put or registry change even
        when ``ready()`` already holds: a caller that just found nothing to
        claim despite ``ready()`` must not poll it again at once.
        """
        loop = asyncio.get_running_loop()
        if self._notify_pair is None or self._notify_pair[1] is not loop:
            self._notify_pair = (asyncio.Event(), loop)
        event = self._notify_pair[0]
        if changed:
            event.clear()
            await event.wait()
        while True:
            event.clear()
            if not self._channels:
                raise ValueError("QueueManager.wait_ready() requires at least one channel")
            if self.ready():
                return
            await event.wait()

    def claim_batch(
        self, recorder: Callable[[dict[str, list[Any]]], None] | None = None
    ) -> dict[str, list[Any]] | None:
        """Select, record, then dequeue synchronously; no await or observers in recorder.

        Failure leaves inputs untouched. All queue ownership transfers before
        consumption observers run. Cross-thread puts serialize on the shared
        lock and append for the next batch. All reentrant channel mutations
        during recording are rejected. Registry mutation is loop-owned.
        None means readiness disappeared; {} is a real event-only wake.
        """
        with self._batch_lock:
            channels = list(self._channels.values())
            if not channels:
                return None  # A stale event wake cannot dispatch after final removal.
            notification = {ch.name: list(ch._items) for ch in channels if ch._items}
            wakes = self._event_wakes
            if not notification and not wakes:
                return None
            for ch in channels:
                if ch._claiming:
                    raise RuntimeError("reentrant batch claim")
                ch._claiming = True
            try:
                if recorder is not None:
                    result = recorder({name: list(items) for name, items in notification.items()})
                    if inspect.isawaitable(result):
                        if inspect.iscoroutine(result):
                            result.close()
                        raise TypeError("batch recorder must be synchronous")
                for ch in channels:
                    for _ in notification.get(ch.name, []):
                        ch._items.popleft()
                self._event_wakes -= wakes
            finally:
                for ch in channels:
                    ch._claiming = False
        for ch in channels:
            for item in notification.get(ch.name, []):
                ch._fire_on_get(item, batch=True)
        return notification

    # ---- race ------------------------------------------------------------

    async def race(self) -> list[tuple[str, Any]]:
        """Wait for the first channel to produce an item.

        Returns ``[(name, item)]`` — a length-1 list — for a queue-mode
        winner. Returns ``[]`` for an event-triggered wake (the events
        are already rendered into the prompt by the time ``handle()``
        runs). The list shape is the contract; future ``deliver=``
        modes return more items per call without changing it.

        Race-completion semantics: ``asyncio.wait(FIRST_COMPLETED)``
        may return more than one done task when multiple ``put`` calls
        land on adjacent loop ticks. The first task in queue-list
        order wins; the others are restored to the head of their
        source channels so no item is silently dropped. ``on_get``
        fires only for the winner — that's why this races on the
        internal ``_drain_one`` (which does not fire ``on_get``)
        rather than on ``get()``.

        Wakeup contract: both queue-mode and event-mode puts wake
        ``race()``. Event-mode channels fire ``_on_put`` which sets
        the manager's ``_notify`` event; ``race()`` includes that
        event in its wait and returns ``[]`` so the caller knows no
        queue items were consumed but new events appeared.

        Exception contract:
        - Raises ``ValueError`` if no channels at all (queue or event)
          are registered. Callers (the dispatcher) handle this as
          "exit cleanly".
        - Propagates outer cancellation (``CancelledError``) after
          cancelling and awaiting all in-flight drain tasks.
        - Propagates any non-CancelledError raised by ``_drain_one``
          (currently impossible — ``_drain_one`` only raises
          ``CancelledError``). Future ``_drain_one`` failure modes
          will surface to the caller; loser items will still be
          restored. See ``test_race_propagates_drain_one_failure_*``.
        """
        queue_channels = [ch for ch in self._channels.values() if ch.mode == "queue"]
        if not queue_channels and not self._channels:
            raise ValueError("QueueManager.race() requires at least one channel")

        # Lazy-init: avoid requiring a running loop at construction time.
        # Published as an atomic tuple so _set_notify never sees a
        # half-initialized state from another thread.
        # Recreate if the loop changed (gl-212: a host restarted the agent loop).
        current_loop = asyncio.get_running_loop()
        if self._notify_pair is None or self._notify_pair[1] is not current_loop:
            self._notify_pair = (asyncio.Event(), current_loop)

        notify_event = self._notify_pair[0]

        # Clear before checking fast path — any put() that arrives
        # between here and the await will re-set it.
        notify_event.clear()

        # Consume pending wake that _set_notify couldn't deliver (gl-212).
        # Must come AFTER clear() so the event stays set for the slow path.
        if self._notify_pending:
            self._notify_pending = False
            notify_event.set()

        # Fast path: any queue channel already has an item — return
        # without creating tasks. Preserves FIFO by registration order.
        for ch in queue_channels:
            if not ch.is_empty():
                item = await ch.get()
                return [(ch.name, item)]

        # Slow path: race the internal drain tasks (one per queue
        # channel) plus the _notify event (fires on any event-mode
        # put or on a queue-mode buffered put without a waiter).

        async def _wait_notify() -> None:
            """Await the _notify event; used as a sentinel task."""
            await notify_event.wait()

        notify_task = asyncio.create_task(_wait_notify(), name="qm.race[_notify]")

        tasks: dict[asyncio.Task[Any], Channel[Any] | None] = {
            notify_task: None,  # sentinel — no channel
        }
        for ch in queue_channels:
            t = asyncio.create_task(ch._drain_one(), name=f"qm.race[{ch.name}]")
            tasks[t] = ch

        try:
            done, pending = await asyncio.wait(tasks.keys(), return_when=asyncio.FIRST_COMPLETED)
            for t in pending:
                t.cancel()
            # A loser's cancellation is a result; our caller's cancellation
            # must reach the outer handler that restores consumed items.
            await asyncio.gather(*pending, return_exceptions=True)

            # Check if a queue-channel drain won (not the notify sentinel).
            drain_done = [t for t in done if tasks[t] is not None]

            if not drain_done:
                # Only _notify fired — event-mode wakeup.
                notify_event.clear()
                return []

            # Pick winner by registration order (= dict insertion order).
            winner_task = next(t for t in tasks if t in drain_done)
            winner_ch = tasks[winner_task]
            assert winner_ch is not None  # mypy: drain_done excludes None
            winner_item = winner_task.result()
            for t in drain_done:
                if t is winner_task:
                    continue
                ch = tasks[t]
                assert ch is not None
                try:
                    lost_item = t.result()
                except BaseException:
                    continue
                ch._restore_front(lost_item)
            winner_ch._fire_on_get(winner_item)
            notify_event.clear()
            return [(winner_ch.name, winner_item)]
        except BaseException:
            # Outer cancellation: cancel any tasks still in flight,
            # await all of them so each _drain_one's CancelledError
            # handler can restore late-set results, then explicitly
            # restore the result of any task that completed before
            # cancellation propagated.
            for t in tasks:
                if not t.done():
                    t.cancel()
            for t, ch in tasks.items():
                if ch is None:
                    continue  # skip notify sentinel
                try:
                    await t
                except BaseException:
                    pass
                if t.done() and not t.cancelled():
                    try:
                        ch._restore_front(t.result())
                    except BaseException:
                        pass
            raise

    # ---- spawn -----------------------------------------------------------

    def spawn(
        self,
        job: Coroutine[Any, Any, Any] | AsyncGenerator[Any, None],
        *,
        channel: str,
        buffer: bool | int = False,
        label: str = "",
    ) -> JobHandle:
        """Run *job* in the background, routing output to *channel*.

        Coroutine input
            ``await`` once; ``put(result)`` to the named channel on
            completion.

        Async generator input
            Iterate; ``put(value)`` per yield until exhaustion or
            cancellation; close the generator at the end.

        Errors mid-job emit ``JobError`` on both the event channel
        (for context rendering) and the data channel (so race() wakes
        the agent). The handle's state transitions to ``"failed"``.

        Returns a ``JobHandle`` with ``name``, ``state``, ``cancel()``,
        and ``values`` (buffered items if ``buffer`` is set).

        ``buffer`` controls value accumulation on the handle:
        - ``False`` (default): no buffering.
        - ``True``: unbounded list of all yielded values.
        - ``int > 0``: ring buffer keeping the last N values.
        """
        if channel not in self._channels:
            raise ValueError(
                f"channel {channel!r} not registered; known channels: {list(self._channels)}"
            )
        data_ch = self._channels[channel]

        is_agen = inspect.isasyncgen(job)

        async def _run() -> None:
            handle = _handles_by_task[asyncio.current_task()]  # type: ignore[arg-type]
            try:
                if is_agen:
                    async for value in job:  # type: ignore[union-attr]
                        if handle._values is not None:
                            handle._values.append(value)
                        data_ch.put(value)
                else:
                    result = await job  # type: ignore[misc]
                    if handle._values is not None:
                        handle._values.append(result)
                    data_ch.put(result)
                handle.state = "done"
            except asyncio.CancelledError:
                handle.state = "cancelled"
                raise
            except Exception as exc:
                handle.state = "failed"
                error = JobError(
                    channel_name=channel,
                    error_type=type(exc).__name__,
                    error_message=str(exc),
                )
                if self._event_manager is not None:
                    self._event_manager.add(error)
                # Also put on data channel so race() wakes the agent
                data_ch.put(error)
                logger.exception("spawn(%s) failed", channel)
            finally:
                if is_agen:
                    await job.aclose()  # type: ignore[union-attr]

        # Dict created before create_task so the closure can find the
        # handle even if the task runs immediately (single-threaded
        # guarantee, but clearer ordering).
        _handles_by_task: dict[asyncio.Task[Any], JobHandle] = {}
        task = asyncio.create_task(_run(), name=f"spawn[{channel}]")
        handle = JobHandle(name=channel, task=task, buffer=buffer, label=label)
        _handles_by_task[task] = handle
        self._handles.append(handle)
        return handle

    # ---- shutdown --------------------------------------------------------

    async def shutdown(self) -> None:
        """Cancel and await all outstanding spawned jobs.

        Cancel all jobs concurrently. Completed handles are removed; any
        unfinished handles remain tracked if shutdown is interrupted.
        Safe to call multiple times.
        """
        handles = list(self._handles)
        try:
            await asyncio.gather(*(h.cancel() for h in handles), return_exceptions=True)
        finally:
            self._handles[:] = [h for h in self._handles if h not in handles or not h._task.done()]

    # ---- job registry ----------------------------------------------------

    def jobs(self) -> dict[str, JobState]:
        """Return channel_name -> state for the most recent handle per channel."""
        return {h.name: h.state for h in self._handles}

    def job(self, name: str) -> JobHandle | None:
        """Look up the most recent handle for a channel name."""
        for h in reversed(self._handles):
            if h.name == name:
                return h
        return None

    async def cancel(self, channel: str) -> bool:
        """Cancel the job on the named channel and flush pending items."""
        h = self.job(channel)
        if h is None:
            return False
        await h.cancel()
        # Flush pending items and cancel waiting consumers.
        ch = self._channels.get(channel)
        if ch is not None:
            ch.flush()
        return True
