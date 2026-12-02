# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Host-neutral channel dispatch: wait → prepare → gated commit → run.

Readiness never consumes. Preparation is cancellable while inputs stay queued;
commit records an opaque batch synchronously before ownership transfer. Events
observe outcomes and isolate ordinary observer failures, including CancelledError.
See runtime/README.md for recovery, cancellation and concurrency contracts.
"""

import asyncio
import contextvars
import logging
from collections.abc import Awaitable, Callable
from contextlib import suppress
from typing import Annotated, Any, ClassVar, Literal, get_args

from pydantic import Field

from nooa.context_blocks import EventBase
from nooa.context_blocks.roles import Role
from nooa.runtime.call_stop import request_stop, withdraw_stop

logger = logging.getLogger(__name__)

PrepareTurn = Callable[[], Awaitable[None]]
CommitTurn = Callable[[dict[str, list[Any]]], None]

# How a turn result settles the turn. A result class names its kind in a
# ``_turn_kind`` class variable, as events name their role in ``_role``.
ResultKind = Literal["done", "need_input", "waiting"]
TurnKind = Literal[ResultKind, "cancelled", "returned_early", "error"]


class TurnCancelled(EventBase):
    """A person, a parent or the host stopped the turn before it finished.

    Appended to the agent's events when a cancel takes effect, after the
    interrupted cell's output, so the model sees at its next turn that it
    was stopped rather than that a cell failed. ``by`` says who stopped it
    (``"user"``, ``"parent:<name>"``, ``"host"``); ``interrupted`` is the
    tag of the interrupted cell's ``PythonOutput``, or ``None`` when the
    turn was stopped between cells (for example during a model call).

    ``soft`` marks a turn that ``TurnLoop.return_soon`` ended at a cell
    boundary because new input arrived: no cell was cut, and ``note``
    tells the model so in one line.
    """

    _role: ClassVar[Role] = Role.USER

    by: str
    interrupted: str | None = None
    soft: bool = False
    note: str | None = None


SOFT_RETURN_NOTE = (
    "This turn was ended early, between cells, because new input arrived; "
    "continue any unfinished work now."
)
"""``TurnCancelled.note`` of a soft return: what the model reads at its next turn."""


class TurnBegan(EventBase):
    """Published right before the loop calls the turn method.

    ``notification`` is what the turn receives (channel name → items).
    Every item in it has already been published as ``ChannelItemConsumed``.
    A runtime event: never recorded, never shown to the model.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    notification: Annotated[dict[str, list[Any]], Field(repr=False)] = Field(default_factory=dict)


class TurnSettled(EventBase):
    """Published once a turn has finished, however it finished.

    - ``done`` / ``need_input`` / ``waiting``: ``result`` is the turn's
      ``Done`` / ``NeedInput`` / ``Waiting``, or any result whose class sets
      ``_turn_kind`` to that kind (a host's own result type).
    - ``cancelled``: ``cancel(by=...)`` stopped it. ``cancelled_by`` names
      who; ``interrupted`` is the tag of the interrupted cell's output (or
      ``None``). ``TurnCancelled`` is already in the agent's events, unless
      ``ran`` is ``False`` (cancelled during preparation).
    - ``returned_early``: ``return_soon(by=...)`` ended it at a cell
      boundary because new input is queued. ``cancelled_by`` names who
      asked; no cell was cut. ``TurnCancelled(soft=True)`` is already in
      the agent's events. Not a stop: a host keeps the turn's open requests
      for the next turn, which takes the new input.
    - ``error``: ``message`` says what went wrong and ``error`` is the
      exception (``None`` for a turn that returned something other than a
      turn result).

    ``ran`` is ``False`` when the turn method was never called (preparation
    raised, or a cancel came during it).

    ``committed=False`` means inputs never left their channels and no durable
    turn started. Preparation failure/cancellation pauses dispatch for recovery.
    A runtime event: never recorded, never shown to the model.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    kind: TurnKind
    result: Annotated[Any, Field(repr=False)] = None
    error: Annotated[Any, Field(repr=False)] = None
    message: str = ""
    cancelled_by: str | None = None
    interrupted: str | None = None
    ran: bool = True
    committed: bool = True


class TurnLoopEnded(EventBase):
    """Published when the loop stops because it can no longer wait for input.

    ``QueueManager.wait_ready()`` raised (no channel left to wait on); ``error``
    is that exception. Not published when ``stop()`` ends the loop.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    error: Annotated[Any, Field(repr=False)] = None
    message: str = ""


def _settled_from(result: Any) -> TurnSettled:
    """Map a turn method's return value to a ``TurnSettled`` by its ``_turn_kind``."""
    kind = getattr(type(result), "_turn_kind", None)
    if kind in get_args(ResultKind):
        return TurnSettled(kind=kind, result=result)
    return TurnSettled(
        kind="error", message=f"turn returned {type(result).__name__}, not a turn result"
    )


class TurnLoop:
    """Serial wait → cancellable preparation → gated commit → invocation.

    ``pause`` gates new dispatch, not an already committed invocation.
    Preparation/commit failure blocks dispatch until explicit ``resume``;
    untouched input is never retried in a busy loop. Cancelling preparation
    also pauses, leaving its input queued. Events are observers, not recorders.
    """

    def __init__(self, agent: Any) -> None:
        self._agent = agent
        self._turn_method = "handle"
        self._prepare: PrepareTurn | None = None
        self._commit: CommitTurn | None = None
        self._after_settle: Callable[[TurnSettled], Awaitable[None]] | None = None
        self._maintenance: asyncio.Task[None] | None = None
        self._task: asyncio.Task[None] | None = None
        self._turn: asyncio.Task[Any] | None = None
        self._paused = False
        self._stopping = False
        self._gate = asyncio.Event()
        self._gate.set()
        self._cancel_by: str | None = None
        # return_soon: who asked (None: no request), whether the turn method
        # is running (requests count only then) and whether the pending
        # cancel is a soft return.
        self._return_by: str | None = None
        self._invoking = False
        self._soft = False
        self._turn_generation: str | None = None
        self._unsubscribe_before: Any = None
        self._interrupted: Any = None
        self._settled = asyncio.Event()
        self._settled.set()
        self._unsubscribe: Any = None
        self._unsubscribe_close: Any = agent.event_manager.on_close(self.stop)
        self.dispatch_error: BaseException | None = None

    @property
    def started(self) -> bool:
        return self._task is not None and not self._task.done()

    @property
    def running(self) -> bool:
        """Includes preparation and settlement, not merely agent execution."""
        return not self._settled.is_set()

    @property
    def in_turn(self) -> bool:
        """Whether the caller is the turn task (self-close would deadlock)."""
        return asyncio.current_task() in (self._turn, self._maintenance)

    @property
    def paused(self) -> bool:
        return self._paused

    def start(
        self,
        *,
        turn_method: str = "handle",
        context: contextvars.Context | None = None,
        prepare: PrepareTurn | None = None,
        commit: CommitTurn | None = None,
        after_settle: Callable[[TurnSettled], Awaitable[None]] | None = None,
    ) -> None:
        """Start in a fresh context; each turn receives its own context copy.

        ``prepare()`` may await; no channel items have been consumed yet.
        ``commit(batch)`` must be synchronous and failure-propagating, with
        no observer callbacks or channel mutation. It records the selected
        batch before ownership transfer. These replace unpublished before_turn.
        Stopped/ended loops may be restarted, without duplicate subscriptions.
        """
        if self.started:
            return
        self._turn_method, self._prepare, self._commit = turn_method, prepare, commit
        self._after_settle = after_settle
        self._stopping = False
        self._paused = False
        self.dispatch_error = None
        self._gate = asyncio.Event()
        self._gate.set()
        self._settled = asyncio.Event()
        self._settled.set()
        if self._unsubscribe_close is None:
            self._unsubscribe_close = self._agent.event_manager.on_close(self.stop)
        self._unsubscribe = self._agent.event_manager.on("PythonOutput", self._on_output)
        self._unsubscribe_before = self._agent.event_manager.on("BeforeTurn", self._on_before_turn)
        self._task = asyncio.get_running_loop().create_task(
            self._run(),
            name=f"turn-loop:{type(self._agent).__name__}",
            context=context if context is not None else contextvars.Context(),
        )

    def pause(self) -> None:
        """Gate new dispatch. A committed turn keeps running."""
        self._paused = True
        self._gate.clear()

    def resume(self) -> None:
        """Explicitly retry queued input after pause/dispatch failure."""
        if self._stopping:
            return
        self.dispatch_error = None
        self._paused = False
        self._gate.set()

    def stop_starting(self) -> None:
        """Compatibility alias for pause; use stop to terminate."""
        self.pause()

    def return_soon(self, *, by: str = "user") -> bool:
        """Ask the running turn to end at its next cell boundary; return at once.

        The turn ends right before its top-level call's next model call
        (``BeforeTurn``), so a running cell finishes and its output is
        recorded; nested method calls run on. A turn makes one model call
        and runs its cell first: the first boundary does not count. It
        settles as ``returned_early``; queued input then starts the next turn. The
        request lapses when no input is queued at the boundary (agent code
        took it, or it was withdrawn), and a turn that returns before the
        boundary just settles as usual.
        Returns whether a turn method is running to take the request
        (``False`` when idle, preparing or settling: nothing is recorded).
        A later ``cancel`` wins over a pending or taken request.
        """
        if not self._invoking or self._settled.is_set():
            return False
        if self._return_by is None:
            self._return_by = by
        return True

    def _on_before_turn(self, event: Any) -> None:
        """``BeforeTurn``: take a pending ``return_soon`` at the turn's own boundary."""
        if (
            self._invoking
            and self._turn_generation is None
            and event.parent_generation_id is None
            and event.method_name == self._turn_method
        ):
            self._turn_generation = event.generation_id
        if self._return_by is None or self._cancel_by is not None or not self._invoking:
            return
        turn = self._turn
        # Only the turn method's own loop: its first top-level BeforeTurn names
        # its generation. Nested methods have a parent generation; other agents
        # and the summary step publish on their own event managers. (The agent
        # runs the method in its own task, so the turn task cannot tell.)
        if turn is None or event.generation_id != self._turn_generation:
            return
        # A turn makes progress first: a request from before its first model
        # call waits for the next boundary, so a stream of steers cannot give
        # turns that never call the model.
        if event.turn_number <= 1:
            return
        by, self._return_by = self._return_by, None
        # Only when a next turn will start: agent code may have taken the input.
        if not self._agent.queue_manager.ready():
            return
        self._cancel_by, self._soft = by, True
        # The strategy checks its call right after this event and raises
        # CancelledError before the model call starts; it unwinds to the turn
        # task like a hard cancel. (Cancelling the turn task here would land
        # too late: the agent runs the method in a task of its own.)
        request_stop(event.generation_id)

    async def cancel(self, *, by: str = "user") -> bool:
        if self._settled.is_set():
            return False
        self._cancel_by = by
        self._soft = False  # a hard cancel wins over a soft return
        if self._turn_generation is not None:
            withdraw_stop(self._turn_generation)
        turn = self._turn or self._maintenance
        if turn is not None and not turn.done():
            turn.cancel()
        # Reentrant close from the turn cannot await its own settlement.
        if asyncio.current_task() in (self._turn, self._maintenance, self._task):
            return True
        await self._settled.wait()
        return True

    async def stop(self, *, by: str = "host") -> None:
        if self.in_turn:
            raise RuntimeError("an executing turn cannot stop its own loop")
        self.pause()
        self._stopping = True
        await self.cancel(by=by)
        task = self._task
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task
        self._cleanup()

    def _cleanup(self) -> None:
        for name in ("_unsubscribe", "_unsubscribe_before", "_unsubscribe_close"):
            unsubscribe = getattr(self, name)
            if unsubscribe is not None:
                unsubscribe()
                setattr(self, name, None)

    def _publish(self, event: EventBase) -> None:
        try:
            self._agent.event_manager.add(event)
        except (Exception, asyncio.CancelledError):
            logger.exception("TurnLoop: could not publish %s", event.event_type)

    def _on_output(self, event: Any) -> None:
        from nooa.events import ResultStatus

        if (
            event.execution_status is ResultStatus.CANCELLED
            and self.running
            and self._interrupted is None
        ):
            self._interrupted = event

    async def _run(self) -> None:
        queues = self._agent.queue_manager
        # A turn that found nothing to claim while ready() still held (they
        # disagree, e.g. a registry whose ready() counts what claim does not
        # take): wait for a change instead of spinning on ready().
        idle_while_ready = False
        try:
            while not self._stopping:
                await self._gate.wait()
                if self._stopping:
                    return
                try:
                    await queues.wait_ready(changed=idle_while_ready)
                except Exception as exc:
                    self._publish(TurnLoopEnded(error=exc, message=f"{type(exc).__name__}: {exc}"))
                    return
                if self._paused or self._stopping or not queues.ready():
                    continue
                self._settled.clear()
                self._cancel_by = None
                self._return_by, self._soft = None, False
                self._turn_generation = None
                self._interrupted = None
                settled = None
                try:
                    self._turn = asyncio.create_task(self._turn_outcome(), name="turn")
                    try:
                        settled = await self._turn
                    except asyncio.CancelledError:
                        if asyncio.current_task().cancelling():
                            raise
                        # Cancellation before the new task executes its first line.
                        self.pause()
                        settled = TurnSettled(
                            kind="cancelled",
                            cancelled_by=self._cancel_by or "host",
                            ran=False,
                            committed=False,
                        )
                finally:
                    self._turn = None
                    self._invoking = False
                    idle_while_ready = settled is None and queues.ready()
                    try:
                        if settled is not None:
                            self._publish(settled)
                            # Receipt publication is synchronous and already complete.
                            # Maintenance cannot replace it or publish another settlement.
                            if self._after_settle is not None and not self._stopping:
                                self._maintenance = asyncio.create_task(
                                    self._after_settle(settled), name="turn-maintenance"
                                )
                                try:
                                    await self._maintenance
                                except asyncio.CancelledError:
                                    if asyncio.current_task().cancelling():
                                        raise
                                except Exception:
                                    logger.exception("Post-settlement maintenance failed")
                                finally:
                                    self._maintenance = None
                    finally:
                        self._interrupted = None
                        self._settled.set()
        finally:
            self._cleanup()
            self._settled.set()

    async def _turn_outcome(self) -> TurnSettled | None:
        committed = ran = False
        try:
            if self._prepare is not None:
                await self._prepare()
            # Cancellation intent survives a prepare hook swallowing CancelledError.
            # Never claim its still-queued inputs after a logical cancel.
            if self._cancel_by is not None:
                self.pause()
                return TurnSettled(
                    kind="cancelled", cancelled_by=self._cancel_by, ran=False, committed=False
                )
            if self._paused or self._stopping or not self._agent.queue_manager.ready():
                return None
            notification = self._agent.queue_manager.claim_batch(self._commit)
            if notification is None:
                return None
            committed = True
            self._publish(TurnBegan(notification=notification))
            method = getattr(self._agent, self._turn_method)
            # Lookup/call and invalid return types are inside the outcome handler.
            self._invoking = True
            result = method(notification)
            ran = True
            try:
                return _settled_from(await result)
            finally:
                self._invoking = False
        except asyncio.CancelledError as exc:
            if self._task is not None and self._task.cancelling():
                raise  # Raw loop teardown is not a logical turn settlement.
            if not committed:
                self.pause()
            if self._cancel_by is not None:
                if ran:
                    return self._cancelled()
                return TurnSettled(
                    kind="cancelled", cancelled_by=self._cancel_by, ran=False, committed=committed
                )
            if not committed:
                self.dispatch_error = exc
            return TurnSettled(
                kind="error",
                error=exc,
                message="turn was cancelled from inside",
                ran=ran,
                committed=committed,
            )
        except Exception as exc:
            logger.exception("TurnLoop: turn failed")
            if not committed:
                self.dispatch_error = exc
                self.pause()
            return TurnSettled(
                kind="error",
                error=exc,
                message=f"{type(exc).__name__}: {exc}",
                ran=ran,
                committed=committed,
            )

    def _cancelled(self) -> TurnSettled:
        by = self._cancel_by or "host"
        interrupted = self._interrupted.tag if self._interrupted is not None else None
        soft = self._soft and interrupted is None
        event = (
            TurnCancelled(by=by, soft=True, note=SOFT_RETURN_NOTE)
            if soft
            else TurnCancelled(by=by, interrupted=interrupted)
        )
        try:
            self._agent.event_manager.add(event)
        except (Exception, asyncio.CancelledError) as exc:
            return TurnSettled(
                kind="error",
                error=exc,
                message=f"the turn was cancelled but recording it failed: {type(exc).__name__}: {exc}",
            )
        if soft:
            return TurnSettled(kind="returned_early", cancelled_by=by)
        return TurnSettled(kind="cancelled", cancelled_by=by, interrupted=interrupted)
