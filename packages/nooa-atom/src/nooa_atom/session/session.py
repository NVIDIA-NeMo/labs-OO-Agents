# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Durable admission, prompt outcomes and resource ownership around core TurnLoop.

The cancellable prepare hook applies model changes while inputs remain queued.
The synchronous commit hook records ItemConsumed + TurnStarted atomically before
ownership transfer. Channel events account for mid-turn get/drain separately.
See the package README for failure recovery and crash replay limitations.
"""

import asyncio
import contextvars
import hashlib
import inspect
import json
import logging
import time
import uuid
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import suppress
from typing import Any, Literal

from pydantic import BaseModel

from nooa.config import effective
from nooa.context_blocks.roles import Role
from nooa.events import Notification
from nooa.interactive import (
    AgentMessage,
    Done,
    InteractiveAgent,
    NeedInput,
    Waiting,
    apply_model_limits,
)
from nooa.llm_types import LLMResponse
from nooa.media import Media
from nooa.runtime.turn_loop import TurnLoopEnded, TurnSettled
from nooa.storage.json_snapshot import snapshot_to_json
from nooa_atom.agent.reflection_gate import _ReflectionGate
from nooa_atom.benchmark_policy import POLICY, BenchmarkPolicyViolation
from nooa_atom.limits import AtomLimits
from nooa_atom.session.events import (
    ItemAdmitted,
    ItemConsumed,
    ItemDiscarded,
    ItemRequeued,
    ItemWithdrawn,
    TurnEnded,
    TurnStarted,
    UsageAttributed,
)
from nooa_atom.session.items import (
    USAGE_FIELDS,
    AgentEventUpdate,
    CancelledUpdate,
    ClosedUpdate,
    CommandConfirm,
    CommandInfo,
    CommandResult,
    CommandsChangedUpdate,
    ItemAdmittedUpdate,
    ItemConsumedUpdate,
    ModeChangedUpdate,
    ModelChangedUpdate,
    ModelInfo,
    PlanEntry,
    ReasoningChangedUpdate,
    Receipt,
    SessionEvent,
    SessionInfo,
    TitleChangedUpdate,
    TranscriptEntry,
    TurnCancelledOutcome,
    TurnEndedUpdate,
    TurnStartedUpdate,
    Usage,
    UsageChangedUpdate,
    add_usage,
    question_id,
)
from nooa_atom.session.media_items import (
    MEDIA_MESSAGE_TYPE,
    copy_parts,
    has_media_parts,
    media_from_record,
    media_marker,
    media_to_record,
    parts_to_record,
)
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.store import SessionHandle
from nooa_atom.skills.reflection import Reflection

logger = logging.getLogger(__name__)

Outcome = Done | NeedInput | Waiting | TurnCancelledOutcome
"""What ``prompt()`` returns."""

_FINISHED_KEPT = 256
"""How many finished items' outcomes ``outcome()`` still answers."""

PASTED_SIGN_IN_MEDIA_NOTE = (
    "The attachments sent with the sign-in address were not sent on; send them again."
)
"""Added to a pasted sign-in's outcome when the prompt also had attachments."""

OutcomeKind = Literal["done", "need_input", "waiting", "cancelled", "error"]
_MODES = ("auto", "ask")


class TurnFailedError(RuntimeError):
    """The turn that consumed a prompted item failed with an error.

    ``error`` is the original exception (also chained as ``__cause__``),
    or ``None`` when there was none (a turn that returned no turn result).
    """

    def __init__(self, message: str, error: BaseException | None = None) -> None:
        super().__init__(message)
        self.error = error
        self.__cause__ = error


class ItemWithdrawnError(RuntimeError):
    """The prompted item was withdrawn before any turn consumed it."""


class ItemDiscardedError(RuntimeError):
    """The item left its channel before any turn consumed it, without a withdraw.

    Agent or host code flushed, cleared or removed the channel.
    """


class SessionClosedError(RuntimeError):
    """The session is closed."""


class ModelSelectionRequiredError(ValueError):
    """The saved model did not load: the user must choose a model before any new turn.

    The message names the saved alias (``Session.model_notice``).
    """


def type_name(value: Any) -> str:
    """``module:qualname`` of a value's class, as recorded for typed re-loading.

    A message with media (a tuple that holds a ``nooa.media`` object) has a type name of its
    own, so its record is never confused with an ordinary tuple of JSON data.
    """
    if has_media_parts(value):
        return MEDIA_MESSAGE_TYPE
    cls = type(value)
    return f"{cls.__module__}:{cls.__qualname__}"


def item_to_json(item: Any) -> str:
    """Serialise an item for the durable record: JSON data, a pydantic model, or media.

    A ``nooa.media`` object (a picture) is recorded as its media type and data. A message with
    media, a tuple of text and ``nooa.media`` objects, is recorded as the list of its parts.
    Both come back as they were sent when the record is loaded.
    """
    if isinstance(item, BaseModel):
        return item.model_dump_json()
    if isinstance(item, Media):
        return json.dumps(media_to_record(item))
    if has_media_parts(item):
        return json.dumps(parts_to_record(item))
    try:
        return json.dumps(item)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Session items must be JSON data, pydantic models or nooa.media objects, "
            f"got {type(item).__name__}"
        ) from exc


def as_data(item: Any) -> Any:
    """A copy of ``item`` that shares nothing with the sender: data only crosses sessions.

    A pydantic model is rebuilt as the same class from its JSON dump, and a
    ``nooa.media`` object or a message with media from its record; anything else
    must be JSON data and is copied through JSON.
    """
    if isinstance(item, BaseModel):
        return type(item).model_validate(item.model_dump(mode="json"))
    if isinstance(item, Media):
        # The same class, rebuilt from its record: the receiver gets a picture, not a dict of its data.
        return media_from_record(type(item), json.loads(item_to_json(item)))
    if has_media_parts(item):
        return copy_parts(item)
    return json.loads(item_to_json(item))


def _agent_llm(agent: Any) -> Any:
    """The agent's LLM, or None while it has none (``agent.llm`` raises then)."""
    try:
        return agent.llm
    except RuntimeError:
        return None


def _capabilities(llm: Any) -> Any:
    """What ``llm`` supports (``LLM.capabilities``), or None without a model."""
    if llm is None:
        return None
    # TODO(remove-unifiedllm): an agent may still carry an old client; legacy_llm describes it.
    from nooa.runtime._legacy_llm import legacy_llm

    return legacy_llm(llm).capabilities


def _preview(value: Any, limit: int = 120) -> str:
    # A medium is previewed by its kind and type, never by its data.
    text = value if isinstance(value, str) else (media_marker(value) or repr(value))
    return text if len(text) <= limit else text[: limit - 1] + "…"


_closing_sessions: contextvars.ContextVar[tuple[str, ...]] = contextvars.ContextVar(
    "closing_sessions", default=()
)


class _CleanupErrors:
    """One Session's bounded, sticky close-error evidence; never exception messages."""

    __slots__ = ("count", "samples", "overflow")
    LIMIT = 8
    COUNT_LIMIT = 65535
    OPERATIONS = frozenset(
        {
            "closing its children",
            "stopping the turn loop",
            "waiting for the checkpoint",
            "unsubscribing from agent events",
            "unsubscribing the steer flush",
            "stopping the agent's jobs",
            "closing the agent",
            "unsubscribing from its queues",
            "closing its record",
            "other",
        }
    )

    def __init__(self) -> None:
        self.count = 0
        self.samples: tuple[tuple[str, str], ...] = ()
        self.overflow = False

    def record(self, operation: str, error: BaseException) -> None:
        # Corrupt evidence stays invalid, never reset to a clean default. Even
        # that fault must not prevent later best-effort cleanup/lock release.
        if self.report() is None:
            return
        label = operation if type(operation) is str and operation in self.OPERATIONS else "other"
        # Use type's own descriptor, not a custom metaclass property. Limit
        # work as well as retained bytes; never inspect the exception message.
        name = type.__dict__["__name__"].__get__(type(error))
        if type(name) is not str:
            name = "UnknownError"
        else:
            name = name[:64]
            if not name.isascii() or not name.isidentifier():
                name = "UnknownError"
        self.count = min(self.count + 1, self.COUNT_LIMIT)
        if len(self.samples) < self.LIMIT:
            self.samples = (*self.samples, (label, name))
        else:
            self.overflow = True

    def report(self) -> dict[str, Any] | None:
        count = getattr(self, "count", None)
        samples = getattr(self, "samples", None)
        overflow = getattr(self, "overflow", None)
        if (
            type(count) is not int
            or not 0 <= count <= self.COUNT_LIMIT
            or type(samples) is not tuple
            or len(samples) != min(count, self.LIMIT)
            or type(overflow) is not bool
            or overflow != (count > self.LIMIT)
        ):
            return None
        for sample in samples:
            if type(sample) is not tuple or len(sample) != 2:
                return None
            operation, name = sample
            if (
                type(operation) is not str
                or operation not in self.OPERATIONS
                or type(name) is not str
                or not 1 <= len(name) <= 64
                or not name.isascii()
                or not name.isidentifier()
            ):
                return None
        return {
            "error_count": count,
            "errors": [{"operation": op, "exception_type": name} for op, name in samples],
            "overflow": overflow,
        }


class Session:
    """One agent, its turn loop and its durable record.

    Built by the registry, which calls :meth:`start` after publishing it.
    Nobody else holds the agent: it is private (``_agent``), read only by
    the registry in this package. Hosts use the methods and the update
    stream (``subscribe``), which carries the agent's events as
    ``AgentEventUpdate``.
    """

    def __init__(
        self,
        *,
        options: SessionOptions,
        agent: InteractiveAgent,
        handle: SessionHandle,
        loaded_llm: Any = None,
        llm_factory: Callable[..., Any] | None = None,
        before_close: Callable[[], Awaitable[None]] | None = None,
        model_error: str | None = None,
    ) -> None:
        info = handle.info
        self.id: str = info.id
        self.parent_id: str | None = info.parent_id
        self.depth: int = info.depth
        self.name: str | None = info.name
        self.options = options
        self._agent = agent
        self._benchmark_policy_required = options.benchmark_policy == POLICY
        self._benchmark_guard = None  # installed by the artifact's HookedRegistry, not model code
        self._foreground_method: str | None = None
        self._maintenance_ready: tuple[TurnSettled, int, _ReflectionGate] | None = None
        gate = getattr(agent, "_reflection_gate", None)
        if isinstance(gate, _ReflectionGate):
            gate.start_session()  # creation/load anchor, not time spent constructing the agent
        self.handle = handle
        # A deep copy: the Session owns its usage totals and pushes them to
        # the handle, whose metadata other threads read under its lock.
        self.info: SessionInfo = info.model_copy(
            update={"status": "idle", "mode": options.permission_mode}, deep=True
        )
        # The LLM this session loaded with its llm_factory (None when the host
        # gave one): only such a model is reloaded for the reflection.
        self._loaded_llm = loaded_llm
        # The reasoning level ``_loaded_llm`` was loaded with (None: its default).
        self._loaded_level: str | None = None
        # Why the saved model did not load when the session opened (None: it
        # did); the session then has no model until set_model picks one, and
        # no turn runs (check_model_selection).
        self._model_error = model_error
        # A host pause (pause_dispatch) that a model selection must not lift.
        self._dispatch_paused = False
        # Set when the saved reasoning level no longer loads and the model's
        # default is used instead; cleared by the next set_model/set_reasoning.
        self._reasoning_notice: str | None = None
        # When the current (or last) turn was claimed (time.monotonic()); None
        # before the first. The parent's status block shows a running child's age.
        self.turn_started_at: float | None = None
        self._llm_factory = llm_factory
        # (alias, reasoning level, loaded LLM) a set_model/set_reasoning left
        # for the next turn.
        self._pending_model: tuple[str, str | None, Any] | None = None
        # Questions commands asked the person (CommandResult.confirm), by id,
        # until the host answers them with answer_command().
        self._command_confirms: dict[str, Any] = {}
        self._listeners: list[Callable[[SessionEvent], None]] = []
        # Per channel, (item, item_id) in put order: channels hold raw
        # objects, so this is how an item keeps its identity until consumed.
        self._ids: dict[str, deque[tuple[Any, str]]] = {}
        # Consumed raw inputs whose ledger write failed: not queued identities.
        # Retain ownership/error details for diagnosis and never-consumed crash replay.
        self._orphans: dict[str, tuple[str, Any, BaseException]] = {}
        self._futures: dict[str, asyncio.Future[Outcome]] = {}
        self._finished: OrderedDict[str, Any] = OrderedDict()
        self._consumed: list[str] = []  # consumed since the last turn settled
        self._waiting: list[str] = []  # items whose prompt stays open over a Waiting
        # True: a Waiting outcome resolves the items its turn consumed, as Done
        # does, so nothing stays in _waiting (ACP's default; --keep-prompt-open-on-waiting turns it off).
        self.waiting_ends_outcome = False
        self._recording_error: BaseException | None = None
        self._started = False
        # This turn's own usage, summed from zero over its model calls.
        self._turn_usage: Usage = Usage.zero()
        self._turn_messages: set[str] = set()
        # For the Done fallback (_send_result_message): the open items a person
        # sent (user_messages or steers), and whether any agent message went out
        # since the oldest of them was consumed.
        self._user_items: set[str] = set()
        # Person-sent items a Waiting resolved (waiting_ends_outcome) before
        # any reply: their prompt is settled, but a later Done still answers them.
        self._unanswered: set[str] = set()
        self._replied: bool = False
        # How the last turn ended ("waiting" shows a child as "working").
        self.last_outcome_kind: str | None = None
        self._close_task: asyncio.Task[None] | None = None
        self._cleanup_errors = _CleanupErrors()
        self._closing = False
        self._closed = False
        self._before_close = before_close
        self._loop_context_hooks: list[Callable[[], object]] = []
        self._pending_steers: list[tuple[str, str, str]] = []  # (item_id, text, source)
        self._snapshot_digest: str | None = None
        self._checkpoint_task: asyncio.Task[None] | None = None
        self._unsubscribe_agent = agent.event_manager.on("*", self._on_agent_event)
        self._unsubscribe_steers = agent.event_manager.on("BeforeTurn", self._flush_steers)
        # The agent's queue channels publish every item they hand to a consumer
        # (the loop's race and drain, agent get()) and every item they drop
        # unconsumed (flush, clear, channel removed).
        # The agent's TurnLoop publishes each turn's start and end, and its own end.
        events = agent.event_manager
        self._unsubscribe_items = (
            events.on(
                "ChannelItemConsumed",
                lambda e: None if e.batch else self._on_consumed(e.channel, e.item),
            ),
            events.on("ChannelItemsDiscarded", lambda e: self._on_discarded(e.channel, e.items)),
            events.on("TurnBegan", self._on_turn_began),
            events.on("TurnSettled", self._on_turn_settled),
            events.on("TurnLoopEnded", self._on_loop_ended),
        )
        # The one listener of the agent's command registry: hosts see
        # changes as CommandsChangedUpdate.
        set_on_change = getattr(getattr(agent, "slash_commands", None), "set_on_change", None)
        if callable(set_on_change):
            set_on_change(self._on_commands_changed)

    # ---- lifecycle ---------------------------------------------------

    def add_loop_context_hook(self, hook: Callable[[], object]) -> None:
        """Run ``hook`` once in the loop's own context before the loop starts.

        Context variables set there are seen by every turn (each turn task
        copies the loop's context), e.g. the port ``ChildRef`` resolves.
        """
        self._loop_context_hooks.append(hook)

    def start(self) -> None:
        """Start the agent's turn loop with the options' turn method.

        An agent class with one turn method names it in ``turn_entry`` (the
        Atom agent: ``handle``); the options' ``turn_method`` then selects
        its role instead (``nooa_atom.agent.roles``), not the method.

        The loop runs in a fresh ``contextvars.Context`` (a session created
        from inside another agent's cell must not inherit that agent's call
        stack, generation state or scoped blocks), after the loop context
        hooks have run in it.
        """
        if self._started:
            return
        self._ensure_open()
        if self._benchmark_policy_required:
            if self._benchmark_guard is None:
                raise BenchmarkPolicyViolation("benchmark owner guard missing before start")
            self._benchmark_guard.check_session(self, require_ready=False)
        self._started = True
        context = contextvars.Context()
        for hook in self._loop_context_hooks:
            context.run(hook)
        self._foreground_method = turn_method_of(self._agent, self.options.turn_method)
        self._agent.turns.start(
            turn_method=self._foreground_method,
            context=context,
            prepare=self._prepare_turn,
            commit=self._commit_turn,
            after_settle=self._after_turn_settled
            if self.options.experimental_done_reflection
            else None,
        )
        if self.model_selection_required or self._dispatch_paused:
            # Queued and replayed input waits for a model (or the host's resume).
            self._agent.turns.pause()

    async def _after_turn_settled(self, event: TurnSettled) -> None:
        # _settle set this only after successful delivery and durable settlement.
        # Clear before awaiting; failure/timeout cannot recursively retry cleanup.
        pending = self._maintenance_ready
        if pending is None or pending[0] is not event or self.closing:
            return
        self._maintenance_ready = None
        _, sequence, gate = pending
        hook = getattr(self._agent, "_reflect_accepted_done", None)
        if hook is None or not gate.admit(sequence):
            return
        # Admission consumed the window synchronously, before any prediction
        # await. Failure/timeout/no-op/close cannot turn this into a hot retry.
        try:
            await hook(event.result)
        finally:
            # Reflection LLMResponse events go through ordinary usage accounting;
            # their distinct method identifies this maintenance cost. Context
            # edits need a new checkpoint; the namespace remains nosnapshot.
            if not self.closing:
                self._checkpoint()

    @property
    def closing(self) -> bool:
        """Closing or closed: new external admissions are forbidden."""
        return self._closing or self._closed

    async def close(self) -> None:
        """Stop the loop and release everything the session owns. Idempotent.

        Order: children first (the registry's hook), cancel a running turn,
        stop the loop, shut down the agent's background jobs, close the
        agent, close the store handle. Models are not closed: their
        connections are shared, and the host closes them once at shutdown
        (``nooa.llm.close_llm_connections``).
        """
        if self.id in _closing_sessions.get():
            return
        if self._agent.turns.in_turn:
            raise RuntimeError("an executing turn cannot close its own session")
        if self._closed:
            return
        if self._close_task is None:
            self._closing = True
            self._command_confirms.clear()
            self._agent.turns.pause()
            self._close_task = asyncio.ensure_future(self._close())
        await asyncio.shield(self._close_task)

    async def _close(self) -> None:
        token = _closing_sessions.set((*_closing_sessions.get(), self.id))
        try:
            await self._close_body()
        finally:
            _closing_sessions.reset(token)

    async def _close_body(self) -> None:
        # Every step has its own guard: a failure (or a CancelledError out
        # of a step) is logged and the close goes on, so the file lock is
        # released and ClosedUpdate emitted whatever failed before.
        self._closing = True
        # No new turn from here on (a running one goes on while children
        # close): an item a doomed turn took would be recorded as consumed
        # and never come back on load.
        self._agent.turns.stop_starting()
        await self._close_step("closing its children", self._before_close)
        await self._close_step("stopping the turn loop", self._agent.turns.stop)
        self._resolve_all(TurnCancelledOutcome(by="host"))
        self._pending_model = None
        await self._close_step("waiting for the checkpoint", self.wait_for_checkpoint)
        await self._close_step("unsubscribing from agent events", self._unsubscribe_agent)
        await self._close_step("unsubscribing the steer flush", self._unsubscribe_steers)
        await self._close_step("stopping the agent's jobs", self._agent.queue_manager.shutdown)
        await self._close_step("closing the agent", self._agent.aclose)
        for unsubscribe in self._unsubscribe_items:
            await self._close_step("unsubscribing from its queues", unsubscribe)
        await self._close_step("closing its record", self.handle.close)
        self._closed = True
        self.info.status = "closed"
        self._emit(ClosedUpdate(session_id=self.id))

    async def _close_step(self, what: str, step: Callable[[], object] | None) -> None:
        """Run one close step (sync or async); log a failure instead of raising it."""
        if step is None:
            return
        try:
            result = step()
            if inspect.isawaitable(result):
                await result
        except (Exception, asyncio.CancelledError) as error:
            evidence = getattr(self, "_cleanup_errors", None)
            if type(evidence) is _CleanupErrors:
                evidence.record(what, error)
            logger.exception("Session %s: %s failed", self.id, what)

    async def cancel(self, *, by: str = "user") -> bool:
        """Stop the running turn; return whether one was running.

        Returns only after the turn has settled: the interrupted cell's
        cancelled output and a ``TurnCancelled`` event are in the agent's
        events, so the model sees at its next turn that it was stopped.
        Queued items are kept and the loop goes on. With no turn running,
        prompts left open by a ``Waiting`` are closed with
        ``TurnCancelledOutcome`` and no event is written.
        """
        if await self._agent.turns.cancel(by=by):
            return True
        waiting, self._waiting = self._waiting, []
        for item_id in waiting:
            self._resolve(item_id, TurnCancelledOutcome(by=by))
        return False

    def _ensure_open(self) -> None:
        if self._closed or self._closing:
            raise SessionClosedError(f"Session {self.id!r} is closed")

    # ---- input -------------------------------------------------------

    def admit(self, item: Any, *, channel: str = "user_messages", source: str = "user") -> Receipt:
        """Synchronous record-before-queue admission for internal event delivery."""
        self._ensure_open()
        return self._admit(item, channel=channel, source=source)

    def _ensure_external_admission(self) -> None:
        """Reject new external work while allowing durable internal deliveries."""
        self._ensure_open()
        self.check_model_selection()
        if self._agent.turns.dispatch_error is not None:
            raise TurnFailedError(
                "dispatch is blocked; repair and resume_dispatch()",
                self._agent.turns.dispatch_error,
            )

    def requeue(self, item: Any, *, channel: str, source: str, item_id: str) -> Receipt:
        """Own the replay record and synchronous queue admission together."""
        self._ensure_open()
        target = self._agent.queue_manager.channels().get(channel)
        if target is None or target.mode != "queue":
            raise ValueError(f"no queue channel {channel!r}")
        self.handle.events.add(ItemRequeued(item_id=item_id))
        return self._admit(item, channel=channel, source=source, item_id=item_id, record=False)

    def pause_dispatch(self) -> None:
        """Gate new turns; a committed turn keeps running and queued input stays queued.

        Synchronous, so a caller can fence several sessions before its first await;
        ``resume_dispatch`` lifts the gate, ``close`` makes it permanent.
        """
        self._dispatch_paused = True
        self._agent.turns.pause()

    def resume_dispatch(self) -> None:
        """Explicit retry after fixing a preparation/ledger failure; inputs stayed queued.

        Previously failed prompt outcomes remain failed; use a new prompt or
        observe updates for retries. Crash replay remains never-consumed only.
        While the session waits for a model selection this raises
        ``ModelSelectionRequiredError`` and nothing resumes.
        """
        self._ensure_open()
        self.check_model_selection()
        self._admit_leftover_steers()  # repaired ledger: explicit buffered-steer retry
        self._recording_error = None
        self._dispatch_paused = False
        self._agent.turns.resume()

    async def submit(
        self, item: Any, *, channel: str = "user_messages", source: str = "user"
    ) -> Receipt:
        """Admit ``item`` on ``channel``: recorded first, then queued for a turn."""
        self._ensure_external_admission()
        return self.admit(item, channel=channel, source=source)

    async def steer(self, text: str, *, source: str = "user") -> Receipt:
        """Give the running turn extra text; while idle this is ``submit(text)``.

        During a turn the text waits in a buffer that is flushed into a
        ``Notification`` right before the turn's next model call, so the
        model reads it in order with its own cell output. The event has the
        shape of a turn's input: its ``value`` is ``{"user_messages":
        [text]}``, its ``source`` names the channel and the sender, and its
        ``description`` says how to reach the items. If no model call comes (the turn was already
        finishing), the text is admitted on ``user_messages`` when the turn
        settles, with the same ``item_id``, and the next turn handles it.
        A steer is never lost.
        """
        self._ensure_external_admission()
        if not self._agent.turns.running or self.info.status != "running":
            return self.admit(text, channel="user_messages", source=source)
        event = ItemAdmitted(
            channel="steer", item_json=item_to_json(text), item_type=type_name(text), source=source
        )
        event.item_id = str(event.id)
        self.handle.events.add(event)
        self._pending_steers.append((event.item_id, text, source))
        self._emit(
            ItemAdmittedUpdate(
                session_id=self.id,
                channel="steer",
                item_id=event.item_id,
                source=source,
                preview=_preview(text),
                text=text,
            )
        )
        return Receipt(
            session_id=self.id, channel="steer", item_id=event.item_id, delivered="steered"
        )

    def _flush_steers(self, _event: Any) -> None:
        """``BeforeTurn`` handler: hand buffered steers to the coming model call."""
        if not self._pending_steers or not self._agent.turns.running:
            return
        while self._pending_steers:
            item_id, text, source = self._pending_steers[0]
            try:
                # Ordinary event add may fail before storage/delivery. Retain
                # the admission until it succeeds; failure after observer delivery
                # is ambiguous and can replay, not silently lose the instruction.
                self._agent.event_manager.add(
                    Notification(
                        source=_steer_source(source),
                        description=_STEER_HINT,
                        value={"user_messages": [text]},
                    )
                )
                self.handle.events.add(ItemConsumed(item_id=item_id))
                self._consumed.append(item_id)
                self._user_items.add(item_id)
                self._pending_steers.pop(0)
                self._emit(ItemConsumedUpdate(session_id=self.id, channel="steer", item_id=item_id))
            except (Exception, asyncio.CancelledError) as exc:
                self._record_failure(exc, [item_id])
                return

    def _admit_leftover_steers(self) -> None:
        """Transfer one at a time; a write failure retains remaining ownership."""
        while self._pending_steers:
            item_id, text, source = self._pending_steers[0]
            self._admit(
                text, channel="user_messages", source=source, item_id=item_id, internal=True
            )
            self._pending_steers.pop(0)

    def has_queued_input(self) -> bool:
        """Whether an item waits on one of the agent's queue channels or as a steer."""
        if self._pending_steers:
            return True
        return any(
            channel.mode == "queue" and channel.qsize() > 0
            for channel in self._agent.queue_manager.channels().values()
        )

    def withdraw(self, receipt: Receipt) -> bool:
        """Take back an item nothing has consumed yet; return whether it was withdrawn.

        Works for queued items and for steers still in the buffer. Writes
        ``ItemWithdrawn`` so a later load does not re-queue it; a
        ``prompt()`` waiting on it raises ``ItemWithdrawnError``.
        """
        if self._closed:
            return False
        item_id = receipt.item_id
        steer = next((s for s in self._pending_steers if s[0] == item_id), None)
        # A steer no model call saw was admitted again on user_messages
        # with the same id: look for it there too.
        channels = [receipt.channel] + (["user_messages"] if receipt.channel == "steer" else [])
        held = next(
            (
                name
                for name in channels
                if any(known == item_id for _, known in self._ids.get(name, ()))
            ),
            None,
        )
        if steer is None and held is None:
            return False
        # Recorded before the item is taken out, so a failed write leaves it where it was and
        # the same receipt can be used again.
        self.handle.events.add(ItemWithdrawn(item_id=item_id))
        if steer is not None:
            self._pending_steers.remove(steer)
        elif held is not None:
            self._remove_queued(held, item_id)
        self._resolve(item_id, ItemWithdrawnError(f"Item {item_id!r} was withdrawn"))
        return True

    def _remove_queued(self, channel_name: str, item_id: str) -> bool:
        entries = self._ids.get(channel_name)
        channel = self._agent.queue_manager.channels().get(channel_name)
        if not entries or channel is None:
            return False
        index = next((i for i, (_, known) in enumerate(entries) if known == item_id), None)
        if index is None:
            return False
        # Channels match by identity; equal-identity entries are interchangeable
        # in the channel, so removing the first one keeps both sides in step.
        if not channel.remove(entries[index][0]):
            return False
        del entries[index]
        return True

    async def prompt(
        self, text: str, *, media: Sequence[Media] | None = None, source: str = "user"
    ) -> Outcome:
        """Submit ``text`` and wait for the outcome of the turn that consumes it.

        ``media`` are ``nooa.media`` objects (pictures) that belong to the text. The message
        is admitted on ``user_messages`` as one item, the tuple ``(text, *media)``, and the
        first cell of the turn that takes it shows the pictures with the text.

        A ``Waiting`` outcome keeps the wait open; the next turn's outcome
        resolves it. A cancelled turn resolves it with
        ``TurnCancelledOutcome``; a failed turn raises ``TurnFailedError``.
        """
        signed_in = await self.take_pasted_sign_in(text)
        if signed_in is not None:
            if media:
                signed_in += f"\n\n{PASTED_SIGN_IN_MEDIA_NOTE}"
            return Done(explanation="MCP sign-in finished from a pasted address", message=signed_in)
        receipt = self.send_message(text, media=media, source=source)
        return await self.outcome(receipt.item_id)

    def send_message(
        self, text: str, *, media: Sequence[Media] | None = None, source: str = "user"
    ) -> Receipt:
        """Admit a user's message on ``user_messages`` as one item and return its receipt.

        Text alone is admitted as the string. Text with media is the tuple ``(text, *media)``.
        Media without text is the medium itself, or the tuple of them when there are several.
        One item means one record, one receipt and one withdrawal for the whole message.
        """
        self._ensure_external_admission()
        if not media and not text:
            raise ValueError("a message needs text or media")
        if not media:
            return self.admit(text, channel="user_messages", source=source)
        parts: tuple[Any, ...] = (*((text,) if text else ()), *media)
        # Admitted as a copy: the session keeps nothing that the sender can still change. A
        # medium over the size bound is refused here, before anything is recorded or queued.
        item = as_data(parts[0] if len(parts) == 1 else parts)
        return self.admit(item, channel="user_messages", source=source)

    async def take_pasted_sign_in(self, text: str) -> str | None:
        """Finish a waiting MCP sign-in when ``text`` is just its redirect address.

        Hosts call this on a person's prompt before admitting it (``prompt``
        does). ``text`` must be only a URL with a ``code`` and the ``state``
        of a waiting sign-in (``MCPServers.pasted_sign_in``); then the
        sign-in is finished and the outcome text returned for the host to
        show. The text is not admitted, recorded or logged: its code is a
        credential, so it never reaches the model or the transcript.
        ``None``: not such an address (or no sign-in waits); admit it as usual.
        ``SessionClosedError`` once the session is closing.
        """
        self._ensure_open()
        servers = self.mcp_servers()
        take = getattr(servers, "pasted_sign_in", None)
        if not callable(take):
            return None
        return await take(text)

    def outcome(self, item_id: str) -> Awaitable[Outcome]:
        """Wait for the outcome of the turn that consumes an admitted item.

        Works for items from ``submit()`` and for steers: a steer a model
        call saw resolves with that turn; one admitted again as a message
        resolves with the turn that consumed it. ``Waiting`` outcomes keep
        it open (with ``waiting_ends_outcome`` they resolve it); a cancelled turn resolves it with ``TurnCancelledOutcome``;
        a failed turn raises ``TurnFailedError``. The outcomes of the last
        256 finished items are kept, so a recently finished item still
        answers; ``KeyError`` for an unknown item or an older one.
        """
        future = self._futures.get(item_id)
        if future is None:
            if item_id in self._finished:
                done: asyncio.Future[Outcome] = asyncio.get_running_loop().create_future()
                finished = self._finished[item_id]
                if isinstance(finished, BaseException):
                    done.set_exception(finished)
                else:
                    done.set_result(finished)
                return done
            if not self._is_pending(item_id):
                raise KeyError(item_id)
            future = asyncio.get_running_loop().create_future()
            self._futures[item_id] = future
        return asyncio.shield(future)

    def _is_pending(self, item_id: str) -> bool:
        return (
            item_id in self._consumed
            or item_id in self._waiting
            or any(known == item_id for known, _, _ in self._pending_steers)
            or any(known == item_id for entries in self._ids.values() for _, known in entries)
        )

    def _admit(
        self,
        item: Any,
        *,
        channel: str,
        source: str,
        item_id: str | None = None,
        internal: bool = False,
        record: bool = True,
    ) -> Receipt:
        """Record the item, then put it. Synchronous so sync listeners can admit.

        ``internal`` admissions (steer leftovers) are allowed while the
        session is closing, so they are recorded and re-queued on a later load.
        ``record=False`` puts an item that is already recorded (a re-queue).
        """
        if self._closed or (self._closing and not internal):
            raise SessionClosedError(f"Session {self.id!r} is closed")
        target = self._agent.queue_manager.channels().get(channel)
        if target is None or target.mode != "queue":
            raise ValueError(f"Session {self.id!r} has no queue channel {channel!r}")
        event = ItemAdmitted(
            channel=channel,
            item_json=item_to_json(item),
            item_type=type_name(item),
            source=source,
        )
        event.item_id = item_id or str(event.id)
        if record:
            self.handle.events.add(event)
            if channel == "user_messages":
                self.info.turn_count += 1  # as the store counts it
        self._ids.setdefault(channel, deque()).append((item, event.item_id))
        target.put(item)
        self._emit(
            ItemAdmittedUpdate(
                session_id=self.id,
                channel=channel,
                item_id=event.item_id,
                source=source,
                preview=_preview(item),
                text=item if isinstance(item, str) else (media_marker(item) or event.item_json),
            )
        )
        return Receipt(
            session_id=self.id, channel=channel, item_id=event.item_id, delivered="queued"
        )

    def _record_failure(self, exc: BaseException, item_ids: list[str]) -> None:
        self._recording_error = exc
        self._agent.turns.dispatch_error = exc
        self._agent.turns.pause()
        error = TurnFailedError(f"consumption recording failed: {type(exc).__name__}: {exc}", exc)
        for item_id in [*item_ids, *(identity for identity, _, _ in self._pending_steers)]:
            self._resolve(item_id, error)

    def _on_consumed(self, channel: str, item: Any) -> None:
        entries = self._ids.get(channel)
        if not entries:
            return
        index = next((i for i, (obj, _) in enumerate(entries) if obj is item), None)
        if index is None:
            return
        item_id = entries[index][1]
        try:
            if self.handle.closed:
                raise SessionClosedError("consumption on a closed handle")
            self.handle.events.add(ItemConsumed(item_id=item_id))
        except (Exception, asyncio.CancelledError) as exc:
            # get() already transferred the raw object. It no longer owns a
            # queue slot, even if the same object is submitted again on resume.
            del entries[index]
            self._orphans[item_id] = (channel, item, exc)
            self._record_failure(exc, [item_id])
            return
        del entries[index]
        self._consumed.append(item_id)
        if channel == "user_messages":
            self._user_items.add(item_id)
        self._emit(ItemConsumedUpdate(session_id=self.id, channel=channel, item_id=item_id))

    def _on_discarded(self, channel: str, items: list[Any]) -> None:
        """Items left ``channel`` unconsumed: record it and fail their outcomes."""
        entries = self._ids.get(channel)
        for item in items:
            if not entries:
                return
            index = next((i for i, (obj, _) in enumerate(entries) if obj is item), None)
            if index is None:
                continue  # an item another producer put; it has no identity here
            item_id = entries[index][1]
            del entries[index]
            if not self.handle.closed:
                self.handle.events.add(ItemDiscarded(item_id=item_id))
            self._resolve(
                item_id,
                ItemDiscardedError(
                    f"Item {item_id!r} was dropped from channel {channel!r} before any turn "
                    "consumed it"
                ),
            )

    # ---- turns: the agent's TurnLoop runs them, the Session records them ----

    async def _prepare_turn(self) -> None:
        self._turn_usage = Usage.zero()
        await self._apply_pending_model()

    def _check_reflection(self, kind: str) -> None:
        """After a root session's turn: the reflection skill posts a due message."""
        reflection = getattr(self._agent, "reflection", None)
        if self.parent_id is None and not self.closing and isinstance(reflection, Reflection):
            reflection.after_turn(
                kind,
                waiting=bool(self._waiting),
                post=lambda text: self._admit(text, channel="system_messages", source="reflection"),
            )

    def _commit_turn(self, notification: dict[str, list[Any]]) -> None:
        """No await/observers: atomic ledger first, identity ownership second."""
        self._ensure_open()
        if self.handle.closed:
            raise SessionClosedError("turn commit on a closed handle")
        selected: list[tuple[str, Any, str]] = []
        for channel, items in notification.items():
            entries = list(self._ids.get(channel, []))
            for item in items:
                index = next((i for i, (obj, _) in enumerate(entries) if obj is item), None)
                if index is not None:
                    obj, item_id = entries.pop(index)
                    selected.append((channel, obj, item_id))
        item_ids = [item_id for _, _, item_id in selected]
        self.handle.events.record_batch(
            [
                *(ItemConsumed(item_id=item_id) for item_id in item_ids),
                TurnStarted(item_ids=item_ids, item_preview=_preview(notification)),
            ]
        )
        for channel, obj, item_id in selected:
            entries = self._ids[channel]
            index = next(
                i
                for i, (known, identity) in enumerate(entries)
                if known is obj and identity == item_id
            )
            del entries[index]
        self._batch_consumed = [(channel, item_id) for channel, _, item_id in selected]
        self._consumed.extend(item_ids)
        self._user_items.update(
            item_id for channel, _, item_id in selected if channel == "user_messages"
        )
        self.turn_started_at = time.monotonic()
        self.info.status = "running"

    def _on_turn_began(self, _event: Any) -> None:
        self._turn_messages.clear()
        for channel, item_id in self._batch_consumed:
            self._emit(ItemConsumedUpdate(session_id=self.id, channel=channel, item_id=item_id))
        self._emit(TurnStartedUpdate(session_id=self.id, item_ids=list(self._consumed)))

    def _on_turn_settled(self, event: TurnSettled) -> None:
        """``TurnSettled``: record the outcome; if recording fails, fail the turn's prompts."""
        if not event.committed:
            if event.kind in ("error", "cancelled"):
                error = (
                    TurnFailedError(event.message, event.error)
                    if event.kind == "error"
                    else TurnCancelledOutcome(by=event.cancelled_by or "host")
                )
                self._resolve_all(error)  # includes late queries for Waiting/steers/queued input
            return  # No durable turn began; queued input retains replay eligibility.
        if self._recording_error is not None:
            event = TurnSettled(
                kind="error",
                error=self._recording_error,
                message=f"consumption recording failed: {self._recording_error}",
            )
        try:
            self._settle(event)
        except (Exception, asyncio.CancelledError) as exc:
            logger.exception("Session %s: turn bookkeeping failed", self.id)
            self._fail_turn(exc)

    def _on_loop_ended(self, event: TurnLoopEnded) -> None:
        """The loop cannot wait for input: fail every open outcome and close the session."""
        error = TurnFailedError(f"The session's turn loop stopped: {event.message}", event.error)
        self._resolve_all(error)
        if self._close_task is None:
            self._close_task = asyncio.get_running_loop().create_task(
                self._close(), name=f"session-close:{self.id}"
            )

    def _fail_turn(self, exc: BaseException) -> None:
        """Settle a turn whose own settling failed: its prompts get ``TurnFailedError``."""
        owed = self._waiting + self._consumed + [item_id for item_id, _, _ in self._pending_steers]
        self._waiting, self._consumed = [], []
        self._user_items.clear()
        self._unanswered.clear()
        self._replied = False
        if self._pending_steers:
            self._record_failure(exc, owed)
        error = TurnFailedError(f"{type(exc).__name__}: {exc}", exc)
        for item_id in owed:
            self._resolve(item_id, error)
        self.last_outcome_kind = "error"
        self.info.status = "idle"
        with suppress(Exception):
            self._emit(
                TurnEndedUpdate(
                    session_id=self.id, outcome_kind="error", outcome={"error": str(error)}
                )
            )

    def _send_result_message(self, outcome: Any) -> bool:
        """Show a ``Done``/``Waiting`` message as an agent message, inside the turn.

        It goes through ``agent.message()`` like any reply, before the turn
        is recorded as ended; text the turn already sent is not sent again.
        A root session's ``Done`` without a message that answers a person's
        input, when no agent message went out since that input, sends its
        ``explanation`` as the reply instead, so the person never gets an
        empty reply (children, ``Waiting`` and ``NeedInput`` never do).
        Returns whether it sent one.
        """
        text = getattr(outcome, "message", None) if isinstance(outcome, Done | Waiting) else None
        if not text and isinstance(outcome, Done) and self._explanation_is_the_reply():
            text = outcome.explanation
        if not text or text in self._turn_messages:
            return False
        # A Done's message is marked on the event itself: a parent gets it
        # in the ChildResult, so the registry must not also send it as a
        # ChildMessage, however late the event is handled.
        is_result_text = isinstance(outcome, Done)
        send = getattr(self._agent, "_send_message", None)
        if callable(send):
            send(text, is_result_text=is_result_text)
        else:
            self._agent.event_manager.add(AgentMessage(content=text, is_result_text=is_result_text))
        return True

    def _explanation_is_the_reply(self) -> bool:
        """Whether a message-less ``Done`` must reply with its explanation.

        Only for a root session (a child's ``Done`` goes to its parent in the
        ``ChildResult``) whose ``Done`` answers input a person sent
        (``user_messages`` or a steer) and that has sent no agent message
        since that input arrived.
        """
        if self.parent_id is not None or self._replied:
            return False
        return bool(self._unanswered) or any(
            item_id in self._user_items for item_id in self._waiting + self._consumed
        )

    def _settle(self, event: TurnSettled) -> None:
        # Items stay in self._consumed / self._waiting until the end, so a
        # failure part way leaves them for _fail_turn to resolve.
        kind: OutcomeKind = event.kind
        outcome: Any
        if kind == "cancelled":
            outcome = TurnCancelledOutcome(by=event.cancelled_by or "host")
            self._emit(
                CancelledUpdate(session_id=self.id, by=outcome.by, interrupted=event.interrupted)
            )
        elif kind == "error":
            outcome = TurnFailedError(event.message, event.error)
        else:
            outcome = event.result
        self._send_result_message(outcome)
        consumed = list(self._consumed)
        if self._recording_error is None:
            self._admit_leftover_steers()
        # A failed steer delivery retains its buffer/ledger ownership for recovery.
        usage = self._turn_usage.model_copy()
        data, result_type = _outcome_data(outcome, kind)
        if kind == "need_input":
            # Recorded, so the question keeps its id after a reload.
            data["question_id"] = question_id(self.id, self.info.reply_count + 1)
        explanation = _explanation(outcome, kind)
        self.handle.events.add(
            TurnEnded(
                outcome_kind=kind,
                explanation=explanation,
                result_json=json.dumps(data),
                usage=usage,
            )
        )
        self.info.reply_count += 1  # as the store counts it, with each agent message
        waiting = self._waiting + consumed
        if kind != "waiting" or self.waiting_ends_outcome:
            for item_id in waiting:
                self._resolve(item_id, outcome)
                if kind == "waiting" and not self._replied and item_id in self._user_items:
                    self._unanswered.add(item_id)  # settled, but not yet answered
                self._user_items.discard(item_id)
            waiting = []
            # A message-less Waiting still owes the reply, as with the Waiting
            # kept open; once answered, the next person input starts afresh.
            if kind != "waiting" or self._replied:
                self._replied = False
                self._unanswered.clear()
        self._waiting = waiting
        self._consumed = [i for i in self._consumed if i not in consumed]
        if kind != "cancelled":
            self._checkpoint()
        self.last_outcome_kind = kind
        self.info.status = "idle"
        self._emit(
            TurnEndedUpdate(
                session_id=self.id,
                outcome_kind=kind,
                outcome=data,
                result_type=result_type,
                usage=usage,
            )
        )
        self._check_reflection(kind)

        self._maintenance_ready = None
        gate = getattr(self._agent, "_reflection_gate", None)
        if (
            self.options.experimental_done_reflection
            and getattr(self._agent, "_done_reflection", False)
            and isinstance(gate, _ReflectionGate)
        ):
            # reply_count is this owner's increasing durable settlement ordinal,
            # not a Python-cell/generation count. History before restart supplies
            # only an ordinal; the fresh gate never credits its old turns/time.
            if gate.settled(
                self.info.reply_count,
                kind=kind,
                method=self._foreground_method,
                committed=event.committed,
                ran=event.ran,
            ):
                self._maintenance_ready = (event, self.info.reply_count, gate)

    def _checkpoint(self) -> None:
        """Save the agent's state if it changed since the last checkpoint.

        The snapshot is serialised and hashed here, on the loop, where the
        agent is not changing; only the write happens in a thread. Writes
        run one after another. A failure is logged and the turn is not
        affected; the next settled turn tries again.
        """
        try:
            blob = json.dumps(snapshot_to_json(self._agent), sort_keys=True)
        except Exception:
            logger.warning(
                "Session %s: checkpoint could not serialise the agent", self.id, exc_info=True
            )
            return
        digest = hashlib.sha256(blob.encode()).hexdigest()
        if digest == self._snapshot_digest:
            return
        self._snapshot_digest = digest
        previous = self._checkpoint_task
        storage = self.handle.storage

        async def write() -> None:
            if previous is not None:
                with suppress(Exception):
                    await previous
            try:
                # Takes the storage manager's lock, like every event write.
                await asyncio.to_thread(storage.save_snapshot_json, blob)
            except Exception:
                self._snapshot_digest = None
                logger.warning("Session %s: checkpoint write failed", self.id, exc_info=True)

        self._checkpoint_task = asyncio.get_running_loop().create_task(
            write(), name=f"session-checkpoint:{self.id}"
        )

    async def wait_for_checkpoint(self) -> None:
        """Wait until the checkpoint writes started so far have finished."""
        task = self._checkpoint_task
        if task is not None:
            await asyncio.shield(task)

    def _record_finished(self, item_id: str, outcome: Any) -> None:
        """Keep a recent item's outcome so ``outcome()`` can still answer it."""
        if item_id in self._finished:
            return  # A retry must not rewrite an already reported terminal outcome.
        self._finished[item_id] = outcome
        self._finished.move_to_end(item_id)
        while len(self._finished) > _FINISHED_KEPT:
            self._finished.popitem(last=False)

    def _resolve(self, item_id: str, outcome: Any) -> None:
        self._record_finished(item_id, outcome)
        future = self._futures.pop(item_id, None)
        if future is None or future.done():
            return
        if isinstance(outcome, BaseException):
            future.set_exception(outcome)
        else:
            future.set_result(outcome)

    def _resolve_all(self, outcome: Outcome) -> None:
        pending = set(self._futures) | set(self._waiting) | set(self._consumed)
        pending.update(item_id for entries in self._ids.values() for _, item_id in entries)
        pending.update(item_id for item_id, _, _ in self._pending_steers)
        self._waiting = []
        for item_id in pending:
            self._resolve(item_id, outcome)

    # ---- tools -------------------------------------------------------

    async def prepare_tools(self) -> list[str]:
        """Run the agent's own tool set-up; return warnings for the user.

        Awaits the agent's ``prepare_tools()`` hook if it has one (the
        Atom agent connects the MCP servers its workspace remembers).
        A host calls this once, in the registry's ``prepare`` step, before
        the first turn.
        """
        hook = getattr(self._agent, "prepare_tools", None)
        if not callable(hook):
            return []
        return [str(warning) for warning in await hook()]

    def mcp_servers(self) -> Any:
        """The agent's configured MCP servers (``skills.mcp``), or ``None``.

        A host uses it to install host-side hooks such as
        ``MCPServers.set_url_sign_in``.
        """
        return getattr(getattr(self._agent, "skills", None), "mcp", None)

    async def inherit_tools(self, parent: "Session") -> list[str]:
        """Share ``parent``'s connected tools with this child; return warnings.

        Calls the agent's ``inherit_tools(parent_agent)`` hook if it has one
        (the Atom agent shares the MCP servers its parent has connected,
        client-provided and workspace-configured, as the same objects: no
        new connection, and closing this child does not close them). The
        registry calls it for a child before its first turn.
        """
        hook = getattr(self._agent, "inherit_tools", None)
        if not callable(hook):
            return []
        return [str(warning) for warning in hook(parent._agent) or ()]

    async def register_tools(self, tools: Mapping[str, Any]) -> dict[str, str]:
        """Register and activate each tool as an agent skill under its name.

        Returns the tools that were not registered, name to reason (the
        agent has no skills, or the name collides with one the agent
        already provides); the others are registered. Call before the
        first turn (the registry's ``prepare`` step).
        """
        skills = getattr(self._agent, "skills", None)
        failed: dict[str, str] = {}
        for name, tool in tools.items():
            if skills is None:
                failed[name] = "the agent has no skills"
                continue
            try:
                skills.register(name, tool)
                # An Atom agent's SkillManager activates asynchronously.
                activated = skills.activate([name])
                if inspect.isawaitable(activated):
                    await activated
            except ValueError as exc:
                failed[name] = str(exc)
        return failed

    # ---- slash commands ----------------------------------------------

    def _on_commands_changed(self, _commands: object) -> None:
        self._emit(CommandsChangedUpdate(session_id=self.id, commands=self.commands()))

    def commands(self) -> list[CommandInfo]:
        """Slash commands of the agent's ``slash_commands`` registry, if it has one.

        The registry has the Atom agent's shape (``SlashCommandRegistry``):
        ``commands()`` returns objects with ``name``, ``description`` and
        ``argument_hint``, and ``invoke(name, raw_args)`` runs one.
        """
        registry = getattr(self._agent, "slash_commands", None)
        if registry is None:
            return []
        return [
            CommandInfo(
                name=str(command.name),
                description=str(command.description or ""),
                input_hint=command.argument_hint,
            )
            for command in registry.commands()
        ]

    def workspace_untrusted_notice(self) -> str | None:
        """The message for the user when the workspace is untrusted and its skills or model settings are off.

        ``nooa_atom.workspace.settings.untrusted_workspace_notice``; None otherwise.
        """
        from nooa_atom.workspace.settings import untrusted_workspace_notice

        return untrusted_workspace_notice(self.options.workspace)

    async def invoke_command(self, name: str, raw_args: str) -> CommandResult:
        """Run a slash command through the agent's registry; ``KeyError`` if unknown."""
        registry = getattr(self._agent, "slash_commands", None)
        if registry is None:
            raise KeyError(name)
        result = await registry.invoke(name, raw_args)
        value = getattr(result, "value", None)
        if isinstance(value, BaseModel):
            data: dict[str, Any] | None = value.model_dump(mode="json")
        elif isinstance(value, dict):
            data = json.loads(item_to_json(value))
        else:
            data = None
        text = getattr(result, "text", None)
        return CommandResult(
            text=str(text) if text is not None else str(result),
            output_to_agent=bool(getattr(result, "output_to_agent", False)),
            data=data,
            confirm=self._command_confirm(value),
        )

    def _command_confirm(self, value: Any) -> CommandConfirm | None:
        """Keep a control's yes/no question here and hand the host its data."""
        from nooa_atom.workspace.controls import ControlResult

        confirm = value.confirm if isinstance(value, ControlResult) else None
        # A closing session dropped its questions (close): no new one to answer.
        if confirm is None or self.closing:
            return None
        confirm_id = uuid.uuid4().hex
        self._command_confirms[confirm_id] = confirm
        return CommandConfirm(
            id=confirm_id, title=confirm.title, question=confirm.question, review=confirm.review
        )

    async def answer_command(self, confirm_id: str, yes: bool) -> CommandResult:
        """Answer a command's question (``CommandResult.confirm``); each is answered once.

        Only hosts call this, for the person: the agent never sees the
        question. ``KeyError`` if the id is unknown or already answered;
        ``SessionClosedError`` once the session is closing (``close`` drops
        the questions). ``failed``: the action ran and failed.
        """
        from nooa_atom.workspace.controls import ControlResult

        self._ensure_open()
        confirm = self._command_confirms.pop(confirm_id)
        result = await confirm.answer(yes)
        return CommandResult(
            text=str(result),
            confirm=self._command_confirm(result),
            failed=isinstance(result, ControlResult) and not result.success,
        )

    # ---- title, mode, usage -----------------------------------------

    async def set_title(self, title: str, *, user_set: bool = False) -> None:
        """Set the title. Benchmark owners reject every attempt, even no-ops."""
        if self._benchmark_policy_required or self._benchmark_guard is not None:
            if self._benchmark_guard is None:
                raise BenchmarkPolicyViolation("benchmark title guard missing")
            self._benchmark_guard.title_attempt(self)
        if not user_set and self.info.title_is_user_set:
            return
        self.handle.set_title(title, user_set=user_set)
        self.info.title = title
        self.info.title_is_user_set = self.info.title_is_user_set or user_set
        self._emit(TitleChangedUpdate(session_id=self.id, title=title, user_set=user_set))

    async def set_model(self, alias: str) -> None:
        """Switch the model from the next turn on.

        The model is loaded now with the registry's ``llm_factory``
        (``nooa.llm.load_llm`` for Atom's hosts), so a bad alias fails here.
        The loop swaps it in right before the next turn; a running turn
        keeps its model. A second call before that turn replaces the first
        pending model. The alias is recorded at once (``info.model``, and the
        store, so a load resumes on it) and a ``ModelChangedUpdate`` is
        emitted. The new model starts from its default reasoning level.
        A model that lacks what the agent requires (its ``require=``) is
        refused here with a ``ConfigError``, before anything is recorded.

        This is also how a session whose saved model did not load gets a
        model again: once the choice is recorded, prompts are accepted and
        turns resume, unless something else holds them (a host's
        ``pause_dispatch``, a recording or dispatch failure, or close). A
        failed choice leaves the session waiting for one.

        An empty ``alias`` is a ``ValueError``, raised before anything is
        loaded or recorded: only a new session starts on the default model.
        """
        if not isinstance(alias, str) or not alias.strip():
            raise ValueError("set_model() needs a model alias")
        if self._llm_factory is None:
            raise RuntimeError("set_model() needs the registry's llm_factory to load models")
        self._ensure_open()
        waiting = self.model_selection_required
        llm = self._llm_factory(alias, self.options.workspace)
        self._check_requirements(llm)
        # Recorded now: a load before the next turn resumes on this model.
        self.handle.set_model(alias)
        self.info.model = alias
        self.info.reasoning = None
        self._pending_model = (alias, None, llm)
        self._reasoning_notice = None
        self._emit(ModelChangedUpdate(session_id=self.id, model=alias))
        if (
            waiting
            and self._started
            and not self.closing
            and not self._dispatch_paused
            and self._recording_error is None
            and self._agent.turns.dispatch_error is None
        ):
            self._agent.turns.resume()

    async def _apply_pending_model(self) -> None:
        pending, self._pending_model = self._pending_model, None
        if pending is None:
            return
        alias, level, llm = pending
        old_agent_llm = _agent_llm(self._agent)
        try:
            self._agent.set_llm(llm)
            apply_model_limits(self._agent)
        except BaseException:
            # Attempted once: the session keeps its previous model.
            if old_agent_llm is not None:
                self._agent.set_llm(old_agent_llm)
            raise
        self._loaded_llm = llm
        self._loaded_level = level
        self._model_error = None
        # New same-model children share the new model.
        self.options = self.options.model_copy(update={"model": alias, "llm": llm})
        self.info.model = alias
        self._offer_reflection_model(alias, level)

    def _check_requirements(self, llm: Any) -> None:
        """Raise ``ConfigError`` if ``llm`` lacks what the agent requires (``require=``)."""
        from nooa.method_llm import check_llm

        require = getattr(self._agent, "llm_requirements", None)
        check_llm(llm, require, subject=f"agent {type(self._agent).__name__}")

    def channels(self) -> list[str]:
        """Names of the agent's queue channels: where ``submit`` can put an item."""
        return list(self._agent.queue_manager.channels())

    def _next_llm(self) -> Any:
        """The LLM the next model call uses: one a ``set_model`` left pending, else the agent's."""
        if self._pending_model is not None:
            return self._pending_model[2]
        return _agent_llm(self._agent)

    def _offer_reflection_model(self, alias: str | None, level: str | None) -> None:
        """Give the agent a way to load its own model again with other load settings.

        An agent with ``set_model_loader`` (the Atom agent, whose reflection
        loads its model with a lower reply ceiling) gets
        ``load(**settings)``: the session's alias and reasoning level loaded
        with the registry's ``llm_factory`` plus ``settings``. Only for a
        model this session loaded; with a model the host gave it gets
        ``None``.
        """
        offer = getattr(self._agent, "set_model_loader", None)
        if not callable(offer):
            return
        factory, workspace = self._llm_factory, self.options.workspace
        if factory is None or not alias or self._loaded_llm is None:
            offer(None)
            return
        fixed: dict[str, Any] = {} if level is None else {"reasoning_level": level}

        def load(**settings: Any) -> Any:
            return factory(alias, workspace, **fixed, **settings)

        offer(load)

    @property
    def model_selection_required(self) -> bool:
        """Whether the saved model did not load and no model was chosen since.

        No new prompt is accepted then (``check_model_selection``) and no
        turn runs; the history, commands that do not start a turn and
        ``set_model`` still work.
        """
        return self._model_error is not None and self._pending_model is None

    def check_model_selection(self) -> None:
        """Raise ``ModelSelectionRequiredError`` while the session waits for a model choice.

        Its message names the saved alias and asks the user to choose a
        model (``model_notice``). Nothing is recorded or queued.
        """
        if self.model_selection_required:
            raise ModelSelectionRequiredError(self.model_notice())

    def model_notice(self) -> str | None:
        """The message for the user when the saved model did not load; None otherwise.

        The session then has no model until the user picks one
        (``set_model``: the client's model selector); until then prompts
        are refused with this message (``check_model_selection``).
        """
        if self._pending_model is not None:
            return None
        if self._model_error is None:
            return self._reasoning_notice
        alias = self.info.model or "the default model"
        return (
            f"This session's model {alias!r} could not be loaded ({self._model_error}). "
            "Choose a model for this session to continue."
        )

    def limits(self) -> AtomLimits:
        """The ``AtomLimits`` in force for this session's agent (``effective(AtomLimits, agent)``)."""
        return effective(AtomLimits, self._agent)

    def model_info(self) -> ModelInfo:
        """The model the next call uses, as data: alias, context window, reasoning levels.

        After a ``set_model`` or ``set_reasoning`` whose model is not
        swapped in yet, this describes that model: it is the one the next
        turn uses. Without a model (the saved one did not load) only the
        alias is set. A model the host gave as a loaded ``LLM``, with no
        alias and ``llm_factory`` to load it again, reports no reasoning
        levels: its level can't be changed (``set_reasoning``).
        """
        capabilities = _capabilities(self._next_llm())
        levels = getattr(capabilities, "reasoning_levels", None) if self._can_reload() else None
        return ModelInfo(
            alias=self.info.model,
            context_window=getattr(capabilities, "context_window", None),
            reasoning_level=self.info.reasoning,
            reasoning_levels=list(levels or ()),
        )

    def _can_reload(self) -> bool:
        """Whether the session can load its model again (an alias and ``llm_factory``)."""
        return self._llm_factory is not None and bool(self.info.model)

    async def set_reasoning(self, level: str | None) -> None:
        """Choose a reasoning level the model offers; it applies from the next model call.

        The session's alias is loaded again with that level (the registry's
        ``llm_factory``) and swapped in before the next turn, as with
        ``set_model``. The level is recorded (``info.reasoning``, and the
        store, so a load restores it, saved with the alias it was chosen
        for) and announced with a ``ReasoningChangedUpdate``. A later ``set_model`` resets it: the new
        model starts from its default. ``None`` goes back to the model's
        default. A same-model child keeps the model it shares until it
        switches itself.

        Raises:
            ModelSelectionRequiredError: While the saved model did not load
                and no model was chosen since (``check_model_selection``).
            ValueError: If the model does not offer ``level``.
            RuntimeError: Without a model alias and an ``llm_factory`` to load
                it again (a model the host gave as a loaded ``LLM``).
            ConfigError: If the model loaded with ``level`` lacks what the
                agent requires; nothing is recorded then.
        """
        self._ensure_open()
        self.check_model_selection()
        if not self._can_reload():
            raise RuntimeError(
                "This session's reasoning level can't be changed: its model was given by "
                "the host as a loaded LLM, with no model alias and llm_factory to load it "
                "again with another level"
            )
        capabilities = _capabilities(self._next_llm())
        levels = tuple(getattr(capabilities, "reasoning_levels", None) or ())
        if level is not None and level not in levels:
            allowed = ", ".join(levels) if levels else "none for this model"
            raise ValueError(f"Unknown reasoning level {level!r}; allowed: {allowed}")
        alias = self.info.model
        assert self._llm_factory is not None  # _can_reload
        settings = {} if level is None else {"reasoning_level": level}
        llm = self._llm_factory(alias, self.options.workspace, **settings)
        self._check_requirements(llm)
        # Saved first (as in set_model): a failed write leaves no reload pending.
        if self.handle.info.model != alias:
            # A session on the host's default model has no saved alias: the
            # level is saved with the model it was chosen for, in one record.
            self.handle.set_model(alias, reasoning=level)
        else:
            self.handle.set_reasoning(level)
        self._pending_model = (alias, level, llm)
        self._reasoning_notice = None
        self.info.reasoning = level
        self._emit(ReasoningChangedUpdate(session_id=self.id, level=level))

    async def set_mode(self, mode: str) -> None:
        """Record the permission mode (``auto`` or ``ask``); nothing enforces it yet.

        It is persisted, so a load restores it, and children created after
        this call inherit it.
        """
        if mode not in _MODES:
            raise ValueError(f"Unknown permission mode {mode!r}; expected one of {_MODES}")
        self.handle.set_mode(mode)
        self.info.mode = mode
        # Children created from now on inherit it.
        self.options = self.options.model_copy(update={"permission_mode": mode})
        self._emit(ModeChangedUpdate(session_id=self.id, mode=mode))

    def add_attributed_usage(self, usage: Usage, *, child_id: str = "") -> None:
        """Add a child's own usage to this session's attributed totals, and tell listeners.

        The addition is recorded (``UsageAttributed``) so a load rebuilds it.
        """
        own = usage.own()
        if not own.has_any():
            return
        totals = self.info.usage
        for name in USAGE_FIELDS:
            attributed = f"attributed_{name}"
            setattr(
                totals, attributed, add_usage(name, getattr(totals, attributed), getattr(own, name))
            )
        try:
            self.handle.events.add(UsageAttributed(child_id=child_id, usage=own))
        except Exception:
            # A closed handle must not break the child's delivery.
            logger.warning("Session %s: could not record a child's usage", self.id, exc_info=True)
        self.handle.update_usage(totals)
        self._emit(UsageChangedUpdate(session_id=self.id, usage=totals.model_copy()))

    def _count_usage(self, response: LLMResponse) -> None:
        usage = response.usage
        if usage is None:
            return
        totals, turn = self.info.usage, self._turn_usage
        # A count the call did not report (None) makes the total unknown.
        for name in USAGE_FIELDS:
            value = getattr(usage, name, None)
            setattr(totals, name, add_usage(name, getattr(totals, name), value))
            setattr(turn, name, add_usage(name, getattr(turn, name), value))
        totals.last_input_tokens = usage.input_tokens
        self.handle.update_usage(totals)
        self._emit(UsageChangedUpdate(session_id=self.id, usage=totals.model_copy()))

    # ---- output ------------------------------------------------------

    def subscribe(self, listener: Callable[[SessionEvent], None]) -> Callable[[], None]:
        """Receive session updates (data only); returns an unsubscribe function."""
        self._listeners.append(listener)

        def unsubscribe() -> None:
            with suppress(ValueError):
                self._listeners.remove(listener)

        return unsubscribe

    def _emit(self, update: SessionEvent) -> None:
        for listener in list(self._listeners):
            try:
                listener(update)
            except (Exception, asyncio.CancelledError):
                logger.warning("Session listener %r raised", listener, exc_info=True)

    def _on_agent_event(self, event: Any) -> None:
        # First, so listeners see the event before anything it causes here
        # (the usage update of a model response).
        if self._listeners:
            self._emit(AgentEventUpdate(session_id=self.id, event=event))
        if event.event_role is Role.RUNTIME_EVENT:
            return
        if isinstance(event, LLMResponse):
            self._count_usage(event)
        if isinstance(event, AgentMessage):
            # Each recorded message counts as a reply, as the store seeds it
            # on load, so live and reloaded counts (and question ids) agree.
            self.info.reply_count += 1
        if isinstance(event, AgentMessage) and self.info.status == "running":
            self._turn_messages.add(event.content)
            self._replied = True

    def plan(self) -> list[PlanEntry]:
        """The agent's plan for a host to show, as ACP plan entries; empty if it has none.

        An agent offers it with a ``plan()`` method returning ``PlanEntry``
        values or dicts with their fields (the Atom agent derives them
        from its todos). A failure is logged and reads as no plan.
        """
        hook = getattr(self._agent, "plan", None)
        if not callable(hook):
            return []
        try:
            return [PlanEntry.model_validate(entry) for entry in hook()]
        except Exception:
            logger.warning("Session %s: could not read the agent's plan", self.id, exc_info=True)
            return []

    def transcript(self, *, limit: int | None = None) -> list[TranscriptEntry]:
        """The session's transcript as a person would see it; the last ``limit`` entries."""
        entries = self.handle.transcript()
        return entries if limit is None else entries[-limit:]


_STEER_HINT = (
    "Sent during this turn. The value has the form of the notification argument of "
    'handle(); reach it as self.events["N"].value, where N is the tag of this event.'
)
"""The ``Notification.description`` of a steer: when it came and how to reach it."""

_PERSON_SOURCES = ("user", "acp")
"""Item sources that are the person: ``acp`` is a person typing in an ACP client."""


def _steer_source(source: str) -> str:
    """The ``Notification.source`` sentence for a steer: its channel and who sent it."""
    if source in _PERSON_SOURCES:
        sender = "the user"
    elif source.startswith("parent:"):
        sender = "your parent agent " + source.removeprefix("parent:")
    else:
        sender = source
    return f"New message on user_messages from {sender} while you were working."


def _outcome_data(outcome: Any, kind: OutcomeKind) -> tuple[dict[str, Any], str | None]:
    """The outcome as JSON data, and the type of a pydantic ``Done.result``."""
    if kind == "done":
        result = outcome.result
        result_type = type_name(result) if isinstance(result, BaseModel) else None
        try:
            return outcome.model_dump(mode="json"), result_type
        except Exception:  # a result that is not data
            return {"explanation": outcome.explanation, "result": repr(result)}, None
    if kind == "need_input":
        data = {"question": outcome.question, "reason": outcome.reason}
        if outcome.explanation:
            data["explanation"] = outcome.explanation
        return data, None
    if kind == "waiting":
        return outcome.model_dump(mode="json"), None
    if kind == "cancelled":
        return {"by": outcome.by}, None
    return {"error": str(outcome)}, None


def _explanation(outcome: Any, kind: OutcomeKind) -> str:
    if kind in ("done", "waiting"):
        return outcome.explanation
    if kind == "need_input":
        return outcome.question
    if kind == "cancelled":
        return f"cancelled by {outcome.by}"
    return str(outcome)


def turn_method_of(agent: Any, turn_method: str) -> str:
    """The method a session runs its turns with: the agent's ``turn_entry``, else ``turn_method``."""
    cls = agent if isinstance(agent, type) else type(agent)
    entry = getattr(cls, "turn_entry", None)
    return entry if isinstance(entry, str) and entry else turn_method
