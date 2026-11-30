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
from collections import OrderedDict, deque
from collections.abc import Awaitable, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Any, Literal

from pydantic import BaseModel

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
from nooa.runtime.model_binding import ModelBinding, _cleanup_result, public_base
from nooa.runtime.turn_loop import TurnLoopEnded, TurnSettled
from nooa.storage.json_snapshot import snapshot_to_json
from nooa.unifiedllm.adapters._view_limits import _loaded_runtime_metadata
from nooa_atom.agent.reflection_gate import _ReflectionGate
from nooa_atom.benchmark_policy import POLICY, BenchmarkPolicyViolation
from nooa_atom.session.events import (
    ItemAdmitted,
    ItemConsumed,
    ItemDiscarded,
    ItemRequeued,
    ItemWithdrawn,
    MaintenanceUsageAttributed,
    MaintenanceUsageRecorded,
    TurnEnded,
    TurnStarted,
    UsageAttributed,
)
from nooa_atom.session.items import (
    USAGE_FIELDS,
    AgentEventUpdate,
    CancelledUpdate,
    ClosedUpdate,
    CommandInfo,
    CommandResult,
    CommandsChangedUpdate,
    ItemAdmittedUpdate,
    ItemConsumedUpdate,
    MaintenanceUsage,
    MaintenanceUsageUpdate,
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
    question_id,
)
from nooa_atom.session.options import SessionOptions
from nooa_atom.session.store import (
    SessionHandle,
    _maintenance_key,
    _maintenance_owners,
    _record_maintenance_usage,
    _record_model_changes,
)
from nooa_atom.skills.reflection import Reflection

logger = logging.getLogger(__name__)

Outcome = Done | NeedInput | Waiting | TurnCancelledOutcome
"""What ``prompt()`` returns."""

_FINISHED_KEPT = 256
"""How many finished items' outcomes ``outcome()`` still answers."""

OutcomeKind = Literal["done", "need_input", "waiting", "cancelled", "error"]
_MODES = ("auto", "ask")


@dataclass(slots=True)
class _MaintenanceFailure:
    error: BaseException
    traceback: TracebackType | None

    def raise_error(self) -> None:
        raise self.error.with_traceback(self.traceback)


@dataclass(slots=True)
class _MaintenancePass:
    ancestor_ids: tuple[str, ...]
    snapshots: tuple[Any, ...]
    records: tuple[MaintenanceUsageRecorded, ...]
    charged: frozenset[str] = frozenset()
    response: LLMResponse | None = None
    capture_failure: _MaintenanceFailure | None = None
    # Pass-only strong response identity and supplied values, never native receipts.
    legacy_responses: tuple[tuple[LLMResponse, tuple[tuple[str, Any], ...]], ...] = ()


class _MaintenanceOwner:
    """One actual writer and its active/failed maintenance obligations.

    Strong outside registry publication, but pruned after successful live
    persistence. An escaping delegated release remains terminal, not a retry
    of the inherited closed-flag/no-op storage protocol.
    """

    def __init__(self, session: "Session") -> None:
        self.session = session
        self.handle = session.handle
        self.passes: list[_MaintenancePass] = []
        self.ancestor_ids: frozenset[str] = frozenset()
        self.active: _MaintenancePass | None = None
        self.task: asyncio.Task[_MaintenanceFailure | None] | None = None
        self.failure: _MaintenanceFailure | None = None
        self.release_failure: _MaintenanceFailure | None = None
        self.release_started = False
        self.released = False
        self.seen = False
        self.prepared_publications: tuple = ()

    def retain(self) -> None:
        key = _maintenance_key(self.handle)
        existing = _maintenance_owners.get(key)
        if existing is not None and existing is not self:
            raise RuntimeError(f"Session {self.session.id!r} already has a maintenance writer")
        _maintenance_owners[key] = self

    def begin(self, ancestor_ids: tuple[str, ...]) -> _MaintenancePass:
        pending = _MaintenancePass(ancestor_ids, (), ())
        retained_ancestors = self.ancestor_ids | frozenset(ancestor_ids)
        self.retain()
        self.ancestor_ids = retained_ancestors
        self.passes.append(pending)
        self.active = pending
        return pending

    def capture(self, snapshot) -> None:
        # Receipt delivery is nonthrowing DATA. Retain raw canonical data before
        # validation, allocation of summaries or any observer/storage work.
        pending = self.active
        if pending is None:
            return
        try:
            pending.snapshots = (*pending.snapshots, snapshot)
            self.seen = True
            self._materialize(pending)
        except BaseException as error:
            if pending.capture_failure is None:
                pending.capture_failure = _MaintenanceFailure(error, error.__traceback__)

    def capture_legacy(self, response: LLMResponse) -> None:
        """Legacy LIVE compatibility only; never manufacture canonical receipt data."""
        pending = self.active
        if pending is None:
            return
        if any(previous is response for previous, _ in pending.legacy_responses):
            return
        try:
            supplied = response.usage.model_copy(deep=True) if response.usage is not None else None
            values = tuple(
                (name, getattr(supplied, name))
                for name in USAGE_FIELDS
                if supplied is not None
                and name in supplied.model_fields_set
                and getattr(supplied, name) is not None
            )
            totals = self.session.info.usage.model_copy(deep=True)
            for name, value in values:
                setattr(totals, name, getattr(totals, name) + value)
            if (
                supplied is not None
                and "input_tokens" in supplied.model_fields_set
                and supplied.input_tokens is not None
            ):
                totals.last_input_tokens = supplied.input_tokens
            update = UsageChangedUpdate(session_id=self.session.id, usage=totals.model_copy())
            retained = (*pending.legacy_responses, (response, values))
            publications = (
                lambda: self.handle.update_usage(totals),
                *(
                    lambda listener=listener: listener(update)
                    for listener in tuple(self.session._listeners)
                ),
            )
            # Allocation and validation precede assignment-only once charge.
            pending.legacy_responses = retained
            self.session.info.usage = totals
        except BaseException as error:
            self.failure = self.failure or _MaintenanceFailure(error, error.__traceback__)
            return
        # Independent existing live publication boundaries; no durable OWN row.
        for publish in publications:
            try:
                publish()
            except BaseException as error:
                self.failure = self.failure or _MaintenanceFailure(error, error.__traceback__)

    def _materialize(self, pending: _MaintenancePass) -> None:
        """Retry summary preparation, not prediction or already charged receipts."""
        for snapshot in pending.snapshots:
            if snapshot.logical_id in pending.charged:
                continue
            values = {name: snapshot.subtotal(name).known for name in USAGE_FIELDS}
            usage = MaintenanceUsage(
                **values,
                complete_fields=tuple(
                    name for name in USAGE_FIELDS if snapshot.subtotal(name).complete
                ),
            )
            event = MaintenanceUsageRecorded(
                source_session_id=self.session.id,
                logical_call_id=snapshot.logical_id,
                ancestor_ids=pending.ancestor_ids,
                outcome=snapshot.outcome,
                failure_kind=snapshot.failure_kind,
                attempt_count=snapshot.attempt_count,
                dropped_attempts=snapshot.dropped_attempts,
                usage=usage,
            )
            totals = self.session.info.usage.model_copy(deep=True)
            for name in USAGE_FIELDS:
                setattr(totals, name, getattr(totals, name) + (values[name] or 0))
            info = self.handle._info.model_copy(update={"usage": totals.model_copy()}, deep=True)
            records = (*pending.records, event)
            charged = pending.charged | {snapshot.logical_id}
            # All possibly fallible allocation precedes assignment-only charge.
            pending.records = records
            pending.charged = charged
            self.session.info.usage = totals
            self.handle._info = info
        pending.capture_failure = None

    def end(self, pending: _MaintenancePass) -> None:
        if self.active is pending:
            self.active = None
        # Only the final canonical delivered response may replace last input.
        response = pending.response
        if response is not None and response.usage is not None:
            value = response.usage.input_tokens
            if value is not None:
                self.session.info.usage.last_input_tokens = value
                self.handle._info.usage.last_input_tokens = value

    def prune(self) -> None:
        if not self.passes and self.active is None and self.release_failure is None:
            key = _maintenance_key(self.handle)
            if _maintenance_owners.get(key) is self:
                del _maintenance_owners[key]

    def prepare_publications(self, publications) -> None:
        # Invoked inside the existing transaction seam BEFORE durable append.
        prepared = []
        for handle, info, event, inserted in publications:
            if not inserted:
                continue
            target = (
                self.session if handle is self.handle else self.session._maintenance_live(handle.id)
            )
            if target is None:
                continue
            usage = info.usage.model_copy(deep=True)
            update = MaintenanceUsageUpdate(
                session_id=target.id,
                source_session_id=event.source_session_id,
                logical_call_id=event.logical_call_id,
                maintenance_usage=event.usage,
                attributed=isinstance(event, MaintenanceUsageAttributed),
                usage=usage.model_copy(deep=True),
            )
            prepared.append((target, usage, update, tuple(target._listeners)))
        self.prepared_publications = tuple(prepared)

    def publish(self) -> _MaintenanceFailure | None:
        # Assignment-only publication after commit, before independent callbacks.
        prepared, self.prepared_publications = self.prepared_publications, ()
        for target, usage, _, _ in prepared:
            target.info.usage = usage
        failure = None
        for _, _, update, listeners in prepared:
            for listener in listeners:
                try:
                    listener(update)
                except BaseException as error:
                    if failure is None:
                        failure = _MaintenanceFailure(error, error.__traceback__)
                    self.failure = self.failure or failure
        return failure

    async def _finish(self, release: bool) -> _MaintenanceFailure | None:
        try:
            for pending in tuple(self.passes):
                if pending is self.active:
                    raise RuntimeError("maintenance prediction has not joined")
                self._materialize(pending)
                changes = []
                for record in pending.records:
                    changes.append((self.handle, record))
                    for ancestor_id in record.ancestor_ids:
                        ancestor = self.session._maintenance_live(ancestor_id)
                        if ancestor is not None and not ancestor.handle.closed:
                            changes.append(
                                (
                                    ancestor.handle,
                                    MaintenanceUsageAttributed(
                                        source_session_id=record.source_session_id,
                                        logical_call_id=record.logical_call_id,
                                        usage=record.usage,
                                    ),
                                )
                            )
                _record_maintenance_usage(
                    tuple(changes), prepare_publications=self.prepare_publications
                )
                # Commit receipt before any callback. Retrying never predicts,
                # never charges OWN again, and never repeats a committed row.
                self.passes.remove(pending)
                self.publish()
            if release and not self.released:
                self.retain()
                if self.release_failure is not None:
                    return self.release_failure
                # Lookup/setup are still retryable; invocation is the boundary.
                close = self.handle.close
                self.release_started = True
                try:
                    close()
                except BaseException as error:
                    self.release_failure = _MaintenanceFailure(error, error.__traceback__)
                    return self.release_failure
                self.released = True
            self.prune()
            return self.failure
        except BaseException as error:
            return _MaintenanceFailure(error, error.__traceback__)

    async def finish(self, *, release: bool = False) -> None:
        # A failed persistence/setup task is retryable; a delegated release is
        # terminal and must never be invoked again. Always join outstanding work.
        if self.task is None or self.task.done():
            if self.task is not None:
                previous = self.task.result()
                if previous is None and not self.passes and (not release or self.released):
                    if self.failure is not None:
                        self.failure.raise_error()
                    return
            if self.release_failure is not None:
                self.release_failure.raise_error()
            operation = self._finish(release)

            async def capture() -> _MaintenanceFailure | None:
                try:
                    return await operation
                except BaseException as error:
                    return _MaintenanceFailure(error, error.__traceback__)

            worker = capture()
            try:
                self.task = asyncio.create_task(worker)
            except BaseException as error:
                worker.close()
                operation.close()
                self.failure = self.failure or _MaintenanceFailure(error, error.__traceback__)
                raise
        interrupted = None
        while True:
            try:
                failure = await asyncio.shield(self.task)
                break
            except asyncio.CancelledError as error:
                # A caller may cancel repeatedly. The DATA worker retains the
                # writer until the actual operation exits, not until its waiter
                # first receives cancellation.
                if interrupted is None:
                    interrupted = _MaintenanceFailure(error, error.__traceback__)
        if failure is None:
            failure = interrupted
        if failure is not None:
            self.failure = self.failure or failure
            failure.raise_error()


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


def type_name(value: Any) -> str:
    """``module:qualname`` of a value's class, as recorded for typed re-loading."""
    cls = type(value)
    return f"{cls.__module__}:{cls.__qualname__}"


def item_to_json(item: Any) -> str:
    """Serialise an item for the durable record; items must be JSON data or pydantic."""
    if isinstance(item, BaseModel):
        return item.model_dump_json()
    try:
        return json.dumps(item)
    except (TypeError, ValueError) as exc:
        raise TypeError(
            f"Session items must be JSON data or pydantic models, got {type(item).__name__}"
        ) from exc


def as_data(item: Any) -> Any:
    """A copy of ``item`` that shares nothing with the sender: data only crosses sessions.

    A pydantic model is rebuilt as the same class from its JSON dump;
    anything else must be JSON data and is copied through JSON.
    """
    if isinstance(item, BaseModel):
        return type(item).model_validate(item.model_dump(mode="json"))
    return json.loads(item_to_json(item))


async def _aclose(client: Any) -> None:
    """Close a model client if it has ``aclose()``."""
    aclose = getattr(client, "aclose", None)
    if aclose is not None:
        await aclose()


def _preview(value: Any, limit: int = 120) -> str:
    text = value if isinstance(value, str) else repr(value)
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
            "pausing the turn loop",
            "stopping new turns",
            "resolving pending outcomes",
            "emitting the closed update",
            "stopping the turn loop",
            "closing the pending model client",
            "waiting for the checkpoint",
            "unsubscribing from agent events",
            "unsubscribing the steer flush",
            "stopping the agent's jobs",
            "closing the agent",
            "unsubscribing from its queues",
            "closing its model client",
            "closing a model client",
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


@dataclass(eq=False, slots=True)
class _RetiredLLM:
    """Strong ownership until the single DATA worker settles successfully."""

    owner: Any
    task: asyncio.Task[BaseException | None] | None = None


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
        owned_llm: Any = None,
        llm_factory: Callable[[str | None, Path], Any] | None = None,
        before_close: Callable[[], Awaitable[None]] | None = None,
        llm_in_use: Callable[[Any], bool] | None = None,
        _replay_reasoning: bool = True,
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
        self._cancelling_maintenance = False
        gate = getattr(agent, "_reflection_gate", None)
        if isinstance(gate, _ReflectionGate):
            gate.start_session()  # creation/load anchor, not time spent constructing the agent
        self.handle = handle
        self._maintenance = _MaintenanceOwner(self)
        self._maintenance_ancestors: Callable[[], tuple[str, ...]] = lambda: ()
        self._maintenance_live: Callable[[str], Session | None] = lambda _id: None
        # A deep copy: the Session owns its usage totals and pushes them to
        # the handle, whose metadata other threads read under its lock.
        self.info: SessionInfo = info.model_copy(
            update={"status": "idle", "mode": options.permission_mode}, deep=True
        )
        self._owned_llm = owned_llm
        self._model_binding = options.model_binding or agent.llms["main"]
        self._model_binding._sessions.add(self)
        # When the current (or last) turn was claimed (time.monotonic()); None
        # before the first. The parent's status block shows a running child's age.
        self.turn_started_at: float | None = None
        # Clients this session built and swapped out while another live
        # session (a child) still used them; closed when this one closes.
        self._retired_llms: list[_RetiredLLM] = []
        # Whether another live session uses a client; the registry sets it.
        self.llm_in_use: Callable[[Any], bool] = llm_in_use or (lambda _llm: False)
        self._llm_factory = llm_factory
        self._pending_model: tuple[str, Any] | None = None  # (alias, built client)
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
        self._recording_error: BaseException | None = None
        self._started = False
        self._usage_before: Usage = self.info.usage.model_copy()
        self._turn_messages: set[str] = set()
        # For the Done fallback (_send_result_message): the open items a person
        # sent (user_messages or steers), and whether any agent message went out
        # since the oldest of them was consumed.
        self._user_items: set[str] = set()
        self._replied: bool = False
        # How the last turn ended ("waiting" shows a child as "working").
        self.last_outcome_kind: str | None = None
        self._close_task: asyncio.Task[BaseException | None] | None = None
        self._close_control: BaseException | None = None
        self._cleanup_errors = _CleanupErrors()
        self._closing = False
        self._closed = False
        self._before_close = before_close
        from nooa.unifiedllm._accounting import _bind_terminal_receiver

        self._loop_context_hooks: list[Callable[[], object]] = [
            lambda: _bind_terminal_receiver(self._count_terminal_usage)
        ]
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
        if _replay_reasoning and (self.info.reasoning_selected or self.info.reasoning is not None):
            self._restore_reasoning(self.info.reasoning)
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

    async def _after_turn_settled(self, event: TurnSettled) -> None:
        # The TurnLoop hook is an internal worker, not a public raise boundary.
        # Keep controls as DATA on the typed owner; foreground delivery is done.
        try:
            await self._run_maintenance(event)
        except BaseException as error:
            self._maintenance.failure = self._maintenance.failure or _MaintenanceFailure(
                error, error.__traceback__
            )

    async def _run_maintenance(self, event: TurnSettled) -> None:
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
        from nooa.unifiedllm._accounting import _receiver, _session_receiver

        owner = self._maintenance
        pending = owner.begin(self._maintenance_ancestors())
        primary = fallback = None
        original = None
        try:
            primary = _receiver.set(owner.capture)
            fallback = _session_receiver.set(owner.capture)
            await hook(event.result)
        except BaseException as error:
            # Closing/cancelling our reflection pass is a normal outcome. Keep
            # captured usage and still report any independent cleanup failure.
            if not (
                isinstance(error, asyncio.CancelledError)
                and (self.closing or self._cancelling_maintenance)
            ):
                original = _MaintenanceFailure(error, error.__traceback__)
        finally:
            for reset in (
                lambda: _session_receiver.reset(fallback) if fallback is not None else None,
                lambda: _receiver.reset(primary) if primary is not None else None,
                lambda: owner.end(pending),
            ):
                try:
                    reset()
                except BaseException as error:
                    if original is None:
                        original = _MaintenanceFailure(error, error.__traceback__)
            try:
                await owner.finish()
            except BaseException as error:
                if original is None:
                    original = _MaintenanceFailure(error, error.__traceback__)
            if not self.closing:
                try:
                    self._checkpoint()
                except BaseException as error:
                    if original is None:
                        original = _MaintenanceFailure(error, error.__traceback__)
        if original is not None:
            original.raise_error()

    @property
    def closing(self) -> bool:
        """Closing or closed: new external admissions are forbidden."""
        return self._closing or self._closed

    async def close(self) -> None:
        """Stop the loop and release everything the session owns. Idempotent.

        Order: children first (the registry's hook), cancel a running turn,
        stop the loop, shut down the agent's background jobs, close the
        agent, close a model client the session created, close the store
        handle.
        """
        self._agent.event_manager._check_close_dependencies()
        if self.id in _closing_sessions.get():
            return
        if self._agent.turns.in_turn:
            raise RuntimeError("an executing turn cannot close its own session")
        if self._close_task is None:
            if self._closed:
                return
            self._closing = True
            try:
                self._agent.turns.pause()
            except BaseException as error:
                self._record_close_failure("pausing the turn loop", error)
            operation = (
                self._close_maintenance_capture()
                if self._maintenance.seen
                or self._maintenance.active is not None
                or self._maintenance.failure is not None
                else self._close()
            )
            try:
                self._close_task = asyncio.ensure_future(operation)
            except BaseException:
                operation.close()
                raise
        repeated = self._close_task.done()
        interrupted = None
        if (
            self._maintenance.seen
            or self._maintenance.active is not None
            or self._maintenance.failure is not None
        ):
            while True:
                try:
                    control = await asyncio.shield(self._close_task)
                    break
                except asyncio.CancelledError as error:
                    if self._close_task.cancelled():
                        raise
                    if interrupted is None:
                        interrupted = _MaintenanceFailure(error, error.__traceback__)
        else:
            control = await asyncio.shield(self._close_task)
        if self._maintenance.seen or self._maintenance.failure is not None:
            if repeated:
                await self._maintenance.finish(release=True)
            elif self._maintenance.task is not None:
                failure = await asyncio.shield(self._maintenance.task)
                if failure is not None:
                    failure.raise_error()
        if control is not None:
            raise control
        if interrupted is not None:
            interrupted.raise_error()

    async def _close_maintenance_capture(self) -> BaseException | None:
        # Only maintenance-bound close owns this DATA worker/join policy.
        try:
            return await self._close()
        except BaseException as error:
            return error

    async def _close(self) -> BaseException | None:
        token = _closing_sessions.set((*_closing_sessions.get(), self.id))
        try:
            return await self._close_body()
        finally:
            _closing_sessions.reset(token)

    async def _close_body(self) -> BaseException | None:
        # Every step has its own guard: a failure (or a CancelledError out
        # of a step) is logged and the close goes on, so the model client is
        # closed, the file lock released and ClosedUpdate emitted whatever
        # failed before.
        self._closing = True
        # No new turn from here on (a running one goes on while children
        # close): an item a doomed turn took would be recorded as consumed
        # and never come back on load.
        await self._close_step("stopping new turns", self._agent.turns.stop_starting)
        await self._close_step("closing its children", self._before_close)
        await self._close_step("stopping the turn loop", self._agent.turns.stop)
        await self._close_step(
            "resolving pending outcomes", lambda: self._resolve_all(TurnCancelledOutcome(by="host"))
        )
        pending, self._pending_model = self._pending_model, None
        if pending is not None:
            retirement = self._retain_retirement(pending[1])
            await self._close_step(
                "closing the pending model client", lambda: self._join_retirement(retirement)
            )
        await self._close_step("waiting for the checkpoint", self.wait_for_checkpoint)
        await self._close_step("unsubscribing from agent events", self._unsubscribe_agent)
        await self._close_step("unsubscribing the steer flush", self._unsubscribe_steers)
        await self._close_step("stopping the agent's jobs", self._agent.queue_manager.shutdown)
        await self._close_step("closing the agent", self._agent.aclose)
        for unsubscribe in self._unsubscribe_items:
            await self._close_step("unsubscribing from its queues", unsubscribe)
        await self._close_step("closing its model client", self._close_owned_llm)
        if self._maintenance.seen or self._maintenance.failure is not None:
            # Pending OWN keeps the actual writer, but cannot skip other cleanup.
            await self._close_step(
                "finalizing maintenance and its record",
                lambda: self._maintenance.finish(release=True),
            )
        else:
            await self._close_step("closing its record", self.handle.close)
        self._closed = True
        self.info.status = "closed"
        await self._close_step(
            "emitting the closed update", lambda: self._emit(ClosedUpdate(session_id=self.id))
        )
        return self._close_control

    def _record_close_failure(self, what: str, error: BaseException) -> None:
        if (
            not isinstance(error, (Exception, asyncio.CancelledError))
            and self._close_control is None
        ):
            self._close_control = error
        evidence = getattr(self, "_cleanup_errors", None)
        if type(evidence) is _CleanupErrors:
            try:
                evidence.record(what, error)
            except BaseException as diagnostic:
                if self._close_control is None:
                    self._close_control = diagnostic
        try:
            logger.exception("Session %s: %s failed", self.id, what)
        except BaseException as diagnostic:
            if self._close_control is None:
                self._close_control = diagnostic

    async def _close_step(self, what: str, step: Callable[[], object] | None) -> None:
        """Run one close step (sync or async); log a failure instead of raising it."""
        if step is None:
            return
        try:
            result = step()
            if inspect.isawaitable(result):
                await result
        except BaseException as error:
            self._record_close_failure(what, error)

    async def cancel(self, *, by: str = "user") -> bool:
        """Stop the running turn; return whether one was running.

        Returns only after the turn has settled: the interrupted cell's
        cancelled output and a ``TurnCancelled`` event are in the agent's
        events, so the model sees at its next turn that it was stopped.
        Queued items are kept and the loop goes on. With no turn running,
        prompts left open by a ``Waiting`` are closed with
        ``TurnCancelledOutcome`` and no event is written.
        """
        self._cancelling_maintenance = True
        try:
            if await self._agent.turns.cancel(by=by):
                return True
        finally:
            self._cancelling_maintenance = False
        waiting, self._waiting = self._waiting, []
        for item_id in waiting:
            self._resolve(item_id, TurnCancelledOutcome(by=by))
        return False

    async def _close_owned_llm(self) -> None:
        llm, self._owned_llm = self._owned_llm, None
        if llm is not None:
            self._retain_retirement(llm)
        for retirement in tuple(self._retired_llms):
            if not isinstance(retirement, _RetiredLLM):
                retirement = self._retain_retirement(retirement)
            await self._close_step(
                "closing a model client", lambda r=retirement: self._join_retirement(r)
            )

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
        self._agent.turns.pause()

    def resume_dispatch(self) -> None:
        """Explicit retry after fixing a preparation/ledger failure; inputs stayed queued.

        Previously failed prompt outcomes remain failed; use a new prompt or
        observe updates for retries. Crash replay remains never-consumed only.
        """
        self._ensure_open()
        self._admit_leftover_steers()  # repaired ledger: explicit buffered-steer retry
        self._recording_error = None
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
        if steer is not None:
            self._pending_steers.remove(steer)
        elif not any(self._remove_queued(name, item_id) for name in channels):
            return False
        self.handle.events.add(ItemWithdrawn(item_id=item_id))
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

    async def prompt(self, text: str, *, source: str = "user") -> Outcome:
        """Submit ``text`` and wait for the outcome of the turn that consumes it.

        A ``Waiting`` outcome keeps the wait open; the next turn's outcome
        resolves it. A cancelled turn resolves it with
        ``TurnCancelledOutcome``; a failed turn raises ``TurnFailedError``.
        """
        receipt = await self.submit(text, channel="user_messages", source=source)
        return await self.outcome(receipt.item_id)

    def outcome(self, item_id: str) -> Awaitable[Outcome]:
        """Wait for the outcome of the turn that consumes an admitted item.

        Works for items from ``submit()`` and for steers: a steer a model
        call saw resolves with that turn; one admitted again as a message
        resolves with the turn that consumed it. ``Waiting`` outcomes keep
        it open; a cancelled turn resolves it with ``TurnCancelledOutcome``;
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
                text=item if isinstance(item, str) else event.item_json,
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
        if self._maintenance.passes:
            await self._maintenance.finish()
        self._usage_before = self.info.usage.model_copy()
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
        try:
            self._resolve_all(error)
        except BaseException as failure:
            self._record_close_failure("resolving pending outcomes", failure)
        finally:
            if self._close_task is None:
                self._closing = True
                self._close_task = asyncio.get_running_loop().create_task(
                    self._close(), name=f"session-close:{self.id}"
                )

    def _fail_turn(self, exc: BaseException) -> None:
        """Settle a turn whose own settling failed: its prompts get ``TurnFailedError``."""
        owed = self._waiting + self._consumed + [item_id for item_id, _, _ in self._pending_steers]
        self._waiting, self._consumed = [], []
        self._user_items.clear()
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
        return any(item_id in self._user_items for item_id in self._waiting + self._consumed)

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
        usage = _usage_delta(self._usage_before, self.info.usage)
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
        if kind != "waiting":
            for item_id in waiting:
                self._resolve(item_id, outcome)
                self._user_items.discard(item_id)
            waiting = []
            self._replied = False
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

    def _retain_retirement(self, owner) -> _RetiredLLM:
        for index, retirement in enumerate(self._retired_llms):
            if retirement is owner:
                retirement = _RetiredLLM(owner)
                self._retired_llms[index] = retirement
                return retirement
            if isinstance(retirement, _RetiredLLM) and retirement.owner is owner:
                return retirement
        retirement = _RetiredLLM(owner)
        self._retired_llms.append(retirement)
        return retirement

    @staticmethod
    def _start_retirement(retirement: _RetiredLLM) -> None:
        if retirement.task is not None:
            return
        coroutine = _cleanup_result(lambda: _aclose(retirement.owner))
        try:
            retirement.task = asyncio.ensure_future(coroutine)
        except BaseException:
            # Scheduling did not transfer ownership. Keep the owner and empty
            # slot for close to retry, without masking the scheduling control.
            try:
                coroutine.close()
            except BaseException:
                pass
            raise

    async def _join_retirement(self, retirement: _RetiredLLM) -> None:
        self._start_retirement(retirement)
        error = await asyncio.shield(retirement.task)
        if error is not None:
            raise error
        # Identity-only removal; failures and unfinished workers remain owned.
        if retirement in self._retired_llms:
            self._retired_llms.remove(retirement)

    async def _dispose_rejected(self, owner) -> None:
        retirement = self._retain_retirement(owner)
        try:
            await self._join_retirement(retirement)
        except BaseException:
            # Retain the DATA worker/owner; cleanup cannot replace the original
            # operation error or reinterpret a successful durable selection.
            return

    async def set_model(self, alias: str) -> None:
        """Prepare, atomically record, then publish the next selected binding."""
        if self._llm_factory is None:
            raise RuntimeError("set_model() needs the registry's llm_factory")
        self._ensure_open()
        client = self._llm_factory(alias, self.options.workspace)
        if (
            not callable(getattr(client, "acall", None))
            and public_base(client) is None
            and public_base(getattr(client, "base_llm", None)) is None
            and not isinstance(client, ModelBinding)
        ):
            # Legacy factories may supply a raw pending owner, validated only
            # at activation. Own it before the historical metadata-write hook;
            # a failed write leaves both it and the prior selection untouched.
            self._retired_llms.append(client)
            self.handle.set_model(alias)
            self.info.model = alias
            self.info.reasoning = None
            self.info.reasoning_selected = False
            previous, self._pending_model = self._pending_model, (alias, client)
            self._retired_llms.remove(client)
            if previous is not None:
                self._retired_llms.append(previous[1])
                await _aclose(previous[1])
                self._retired_llms.remove(previous[1])
            self._emit(ModelChangedUpdate(session_id=self.id, model=alias))
            return
        candidate = ModelBinding(
            client, owned=True, lazy=True, require=self._agent._llm_requirements["main"]
        )
        try:
            client = candidate.client
            from nooa.interactive import _prepare_model_limits
            from nooa.runtime.llm_call import context_limits

            context_limits(client, fallback_reserve=self._agent._truncation.response_reserve_tokens)
            _prepare_model_limits(self._agent, client)
            self._metadata(candidate)
            info = self.info.model_copy(
                update={
                    "model": alias,
                    "reasoning": None,
                    "reasoning_selected": False,
                },
                deep=True,
            )
            options = self.options.model_copy(
                update={
                    "model": alias,
                    "llm": client,
                    "model_binding": candidate,
                }
            )
            pending = (alias, candidate)
            # Preallocate listener payload as well as all publication values.
            update = ModelChangedUpdate(session_id=self.id, model=alias)
            candidate._sessions.add(self)
            previous = self._pending_model
            retirement = None
            retired = self._retired_llms
            if previous is not None:
                retirement = next((r for r in retired if r.owner is previous[1]), None)
                if retirement is None:
                    retirement = _RetiredLLM(previous[1])
                    retired = [*retired, retirement]
            _record_model_changes(((self.handle, "model", alias),))
        except BaseException:
            await self._dispose_rejected(candidate)
            raise
        self._retired_llms = retired
        self._pending_model = pending
        self.info = info
        self.options = options
        # B is coherent before scheduling or callbacks. A is already owned even
        # if either fails; neither can retroactively roll back durable success.
        if retirement is not None:
            self._start_retirement(retirement)
        self._emit(update)
        if previous is not None:
            await self._dispose_rejected(previous[1])

    async def _apply_pending_client(self, alias: str, client: Any) -> None:
        """Attempt legacy raw-client selections once, retaining cancelled cleanup."""
        self._pending_model = None
        previous = self._agent.llms["main"].retain()
        try:
            self._agent.set_llm(client)
            apply_model_limits(self._agent)
        except BaseException:
            self._retired_llms.append(client)
            self._agent.set_llm(previous)
            raise
        finally:
            previous._drop_reference()
        old, self._owned_llm = self._owned_llm, client
        self._model_binding = self._agent.llms["main"]
        self._model_binding._sessions.add(self)
        self.options = self.options.model_copy(
            update={"model": alias, "llm": client, "model_binding": self._model_binding}
        )
        self.info.model = alias
        if old is not None:
            self._retired_llms.append(old)
            if not self.llm_in_use(old):
                await _aclose(old)
                self._retired_llms.remove(old)

    async def _apply_pending_model(self) -> None:
        pending = self._pending_model
        if pending is None:
            return
        alias, binding = pending
        if not isinstance(binding, ModelBinding):
            await self._apply_pending_client(alias, binding)
            return
        from nooa.interactive import _prepare_model_limits
        from nooa.unifiedllm.requirements import _validate_requirements

        client = binding.client
        base = public_base(client)
        _validate_requirements(
            base.capabilities if base else getattr(client, "capabilities", None),
            self._agent._llm_requirements["main"],
        )
        summaries = _prepare_model_limits(self._agent, client)
        # set_llm is a synchronous validated publication. Keep the valid pending
        # selection until it succeeds, and do not mutate budgets beforehand.
        previous = self._agent.llms["main"].retain()
        try:
            self._agent.set_llm(binding)
        except BaseException:
            # Framework rollback bypasses a failing user override, retains the
            # original exception/control object, and leaves pending untouched.
            from nooa.agent import Agent

            Agent.set_llm(self._agent, previous)
            previous._drop_reference()
            await self._dispose_rejected(previous)
            raise
        previous._drop_reference()
        for summarizer, config in summaries:
            summarizer.config = config
        old = self._owned_llm
        self._owned_llm = binding
        self._model_binding = binding
        self._pending_model = None
        # Cleanup follows the assignment-only publication, never splitting it.
        try:
            await previous._join_cleanup()
        except BaseException:
            self._retain_retirement(previous)
        if old is not None:
            await self._dispose_rejected(old)

    def channels(self) -> list[str]:
        """Names of the agent's queue channels."""
        return list(self._agent.queue_manager.channels())

    def _selected_binding(self) -> ModelBinding:
        return self._pending_model[1] if self._pending_model is not None else self._model_binding

    def _next_llm(self) -> Any:
        return self._selected_binding().client

    @staticmethod
    def _metadata(binding):
        client = binding.client
        base = public_base(client)
        if base is not None and base._lease is not None:
            return _loaded_runtime_metadata(base)
        return {
            "context_window": getattr(client, "context_window", None),
            "reasoning_level": getattr(client, "reasoning_level", None),
            "reasoning_levels": tuple(getattr(client, "reasoning_levels", None) or ()),
            "reasoning_default": getattr(client, "reasoning_default", None),
        }

    def model_info(self) -> ModelInfo:
        metadata = self._metadata(self._selected_binding())
        return ModelInfo(
            alias=self.info.model,
            **{
                name: metadata[name]
                for name in (
                    "context_window",
                    "reasoning_level",
                    "reasoning_levels",
                    "reasoning_default",
                )
            },
        )

    async def set_reasoning(self, level: str | None) -> None:
        """Atomically persist attached sharers, then publish one immutable view."""
        self._ensure_open()
        binding = self._selected_binding()
        metadata = self._metadata(binding)
        if level is not None and level not in metadata["reasoning_levels"]:
            if public_base(binding.client) is None:
                offered = ", ".join(metadata["reasoning_levels"]) or "none for this model"
                raise ValueError(f"Unknown reasoning level; allowed: {offered}")
            raise ValueError("Unknown reasoning level")
        if public_base(binding.client) is None:
            # Explicit legacy injected fake seam, not proof of public adoption.
            self.handle.set_reasoning(level)
            binding.client.reasoning_level = level
            self.info.reasoning = level
            self.info.reasoning_selected = True
            self._emit(ReasoningChangedUpdate(session_id=self.id, level=level))
            return
        candidate = binding.prepare(reasoning_level=level)
        owner = ModelBinding(candidate, owned=True, lazy=True)
        try:
            from nooa.runtime.llm_call import context_limits

            context_limits(
                candidate, fallback_reserve=self._agent._truncation.response_reserve_tokens
            )
            publication = binding._prepare_publication(candidate)
            sessions = tuple(
                sorted(
                    (
                        session
                        for session in binding._sessions
                        if not session._closed and session._selected_binding() is binding
                    ),
                    key=lambda session: str(session.handle.storage._canonical_path),
                )
            )
            prepared = tuple(
                (
                    session,
                    session.info.model_copy(
                        update={"reasoning": level, "reasoning_selected": True}, deep=True
                    ),
                    session.options.model_copy(update={"llm": candidate, "model_binding": binding}),
                    ReasoningChangedUpdate(session_id=session.id, level=level),
                )
                for session in sessions
            )
            changes = tuple((session.handle, "reasoning", level) for session in sessions)
            _record_model_changes(changes)
        except BaseException:
            await self._dispose_rejected(owner)
            raise
        # Transfer ownership from the temporary holder without closing the view.
        owner._owned = {}
        binding._publish_prepared(publication)
        for session, info, options, _ in prepared:
            session.info, session.options = info, options
        for session, _, _, update in prepared:
            session._emit(update)
        # Disposal is a distinct post-commit lifecycle stage, not part of the
        # assignment-only publication. Retain close tasks on the binding.
        with binding._lock:
            binding._collect()

    def _restore_reasoning(self, level: str | None) -> None:
        binding = self._model_binding
        metadata = self._metadata(binding)
        if level is not None and level not in metadata["reasoning_levels"]:
            logger.info("Recorded reasoning selection is unavailable; using model default")
            return
        if public_base(binding.client) is not None:
            view = binding.prepare(reasoning_level=level)
            options = self.options.model_copy(update={"llm": view, "model_binding": binding})
            binding.publish(view)
            self.options = options
        else:
            binding.client.reasoning_level = level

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
        if not any(getattr(own, name) for name in USAGE_FIELDS):
            return
        totals = self.info.usage
        for name in USAGE_FIELDS:
            attributed = f"attributed_{name}"
            setattr(totals, attributed, getattr(totals, attributed) + getattr(own, name))
        try:
            self.handle.events.add(UsageAttributed(child_id=child_id, usage=own))
        except Exception:
            # A closed handle must not break the child's delivery.
            logger.warning("Session %s: could not record a child's usage", self.id, exc_info=True)
        self.handle.update_usage(totals)
        self._emit(UsageChangedUpdate(session_id=self.id, usage=totals.model_copy()))

    def _count_terminal_usage(self, snapshot) -> None:
        # Caller-terminal settlement only. Shielded late provider results never
        # invoke this hook or correct a closed turn.
        if self._closed:
            return
        totals = self.info.usage
        for name in USAGE_FIELDS:
            setattr(totals, name, getattr(totals, name) + (snapshot.subtotal(name).known or 0))
        self.handle.update_usage(totals)
        self._emit(UsageChangedUpdate(session_id=self.id, usage=totals.model_copy()))

    def _count_usage(self, response: LLMResponse) -> None:
        owner = getattr(self, "_maintenance", None)
        if owner is not None and owner.active is not None:
            from nooa.unifiedllm._accounting import _owns_delivered_response

            if _owns_delivered_response(response):
                owner.active.response = response
            else:
                owner.capture_legacy(response)
            return
        usage = response.usage
        if usage is None:
            return
        from nooa.unifiedllm._accounting import _owns_delivered_response

        totals = self.info.usage
        if not _owns_delivered_response(response):
            for name in USAGE_FIELDS:
                setattr(totals, name, getattr(totals, name) + (getattr(usage, name, 0) or 0))
        totals.last_input_tokens = usage.input_tokens or 0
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
        pending = self._maintenance.active
        if pending is not None:
            # Capture canonical delivery before fallible presentation observers.
            if isinstance(event, LLMResponse):
                self._count_usage(event)
            if self._listeners:
                try:
                    self._emit(AgentEventUpdate(session_id=self.id, event=event))
                except BaseException as error:
                    if self._maintenance.failure is None:
                        self._maintenance.failure = _MaintenanceFailure(error, error.__traceback__)
            return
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


def _usage_delta(before: Usage, after: Usage) -> Usage:
    return Usage(**{name: getattr(after, name) - getattr(before, name) for name in USAGE_FIELDS})


def turn_method_of(agent: Any, turn_method: str) -> str:
    """The method a session runs its turns with: the agent's ``turn_entry``, else ``turn_method``."""
    cls = agent if isinstance(agent, type) else type(agent)
    entry = getattr(cls, "turn_entry", None)
    return entry if isinstance(entry, str) and entry else turn_method
