# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Event types for the event pipeline.

Events flow through EventManager.add() for:
- Recording events (if record=True)
- Notifying subscribers via on()
- Telemetry (future: hooks)

Design: phase-2-strategy-middleware.md

NVIDIA OO Agents events extend context-blocks EventBase and add specialized types
for the code generation pipeline (task, error, feedback).

Rendering: Events are rendered using pformat(event). Fields with repr=False
are excluded. Private fields (_field with PrivateAttr) are also excluded.

Type names follow "Type Names are Prompts" - no redundant "Event" suffix.
"""

from collections.abc import Callable
from typing import Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, Field, field_serializer
from pydantic_core import PydanticSerializationError, to_json

from nooa._immutable_json import NativeJSON
from nooa.agentdoc import spec
from nooa.context_blocks import EventBase as EventBase
from nooa.context_blocks import ResultStatus as ResultStatus
from nooa.context_blocks.models import Role
from nooa.llm_types import LLMResponse as LLMResponse
from nooa.llm_types import LLMUsage as LLMUsage

# Sentinel value to distinguish "no return" from "return None"
_NO_RETURN = object()


# === Execution Signals ===


class ExecutionSignal(BaseException):
    """Base class for control flow signals (not errors).

    Signals are used for non-error control flow like return_result().
    They should NOT be recorded as errors in traces.

    Inherits from BaseException (not Exception) so signals are not caught
    by 'except Exception:' blocks in LLM-generated code. This follows
    Python's convention for control flow exceptions like KeyboardInterrupt,
    SystemExit, and GeneratorExit.

    Subclasses can carry additional data (e.g., the result value).
    """

    pass


# === NVIDIA OO Agents-specific events ===


class Task(EventBase):  # type: ignore[misc]
    """Task prompt event - added at start of generation."""

    _role: ClassVar[Role] = Role.USER

    prompt: Annotated[
        str, spec(max_string=None), Field(description="Task prompt describing what to do")
    ]
    images: list[dict[str, Any]] = Field(
        default_factory=list,
        repr=False,
        description="Multimodal content blocks (images, audio, files) attached to this task",
    )


class Message(EventBase):  # type: ignore[misc]
    """User-facing message from generated code via message()."""

    _role: ClassVar[Role] = Role.ASSISTANT

    content: Annotated[str, Field(description="User-facing message content")]


class Reasoning(EventBase):  # type: ignore[misc]
    """Chain-of-thought from generated code via the removed reasoning() builtin.

    Legacy: nothing emits this event anymore. The class is kept so stored
    traces from before the builtin's removal still deserialize and render.
    """

    _role: ClassVar[Role] = Role.ASSISTANT

    content: Annotated[str, Field(description="Chain-of-thought reasoning content")]


def _bound_trace_text(text: str) -> str:
    """Shorten ``text`` for a trace span event to ``TruncationConfig.trace_event_text_chars``."""
    from nooa._bounded_text import cut_text
    from nooa.config import TruncationConfig, effective

    limit = effective(TruncationConfig).trace_event_text_chars
    return text if limit is None else cut_text(text, limit)


def _trace_content(name: str, content: str) -> tuple[str, dict[str, Any]]:
    """Return a trace event of ``name`` with a bounded ``content`` attribute."""
    return name, {
        "nooa.event.content": _bound_trace_text(content),
        "nooa.event.content_chars": len(content),
    }


class Error(EventBase):  # type: ignore[misc]
    """Error for LLM retry."""

    _role: ClassVar[Role] = Role.USER

    content: Annotated[str, Field(description="Error message for LLM retry")]

    def _trace_event(self) -> tuple[str, dict[str, Any]] | None:
        return _trace_content("nooa.error", self.content)


class DebugTrace(EventBase):  # type: ignore[misc]
    """Debug info stored in traces but never shown to the LLM.

    Use for capturing raw LLM responses, internal state, or diagnostics
    that are useful for post-hoc debugging but should not influence generation.
    """

    _role: ClassVar[Role] = Role.METADATA

    content: Annotated[str, Field(description="Debug information for trace inspection")]

    def _trace_event(self) -> tuple[str, dict[str, Any]] | None:
        return _trace_content("nooa.debug", self.content)


class Feedback(EventBase):  # type: ignore[misc]
    """Execution feedback when target method not yet defined."""

    _role: ClassVar[Role] = Role.USER

    content: Annotated[str, Field(description="Execution feedback content")]

    def _trace_event(self) -> tuple[str, dict[str, Any]] | None:
        return _trace_content("nooa.feedback", self.content)


class TextOnlyReply(EventBase):  # type: ignore[misc]
    """A turn where the LLM replied with plain text instead of a tool call.

    Recorded (so it lands in the events table and is queryable / replayable)
    but ``Role.METADATA`` — never rendered to the model, so capturing a
    text-only reply does not change generation. This is the durable, structured record that
    powers ``/bug`` capture and time-travel replay; the model-visible
    recovery action is recorded separately and may be supplied by the host.
    """

    _role: ClassVar[Role] = Role.METADATA

    content: Annotated[
        str, spec(max_string=None), Field(description="Verbatim text the model emitted")
    ] = ""
    finish_reason: Annotated[
        str, Field(description="LLM finish_reason for the text-only turn (e.g. 'stop')")
    ] = ""
    handler: Annotated[
        str,
        Field(description="Qualified name of the text-only response handler"),
    ] = ""
    action: Annotated[
        str,
        Field(description="Handler action: 'return_result', 'retry', or 'tool_calls'"),
    ] = ""
    consecutive_text_only: Annotated[
        int, Field(description="Count of consecutive text-only turns including this one")
    ] = 0


class LoopGuardTriggered(EventBase):  # type: ignore[misc]
    """The CodeAct loop guard detected a repeated tool call.

    ``content`` is the fixed-template message shown to the model. The other
    fields are structured trace data and are not rendered.
    """

    _role: ClassVar[Role] = Role.USER

    content: Annotated[str, Field(description="Loop-guard message shown to the model")]
    action: Annotated[
        str,
        Field(description="'blocked', 'nudged' or 'stopped'", repr=False),
    ] = ""
    tool_name: Annotated[str, Field(description="Repeated tool name", repr=False)] = ""
    tool_call_id: Annotated[str, Field(description="Triggering tool call id", repr=False)] = ""
    repeats: Annotated[
        int, Field(description="Identical calls in the window, including this one", repr=False)
    ] = 0
    window: Annotated[int, Field(description="Tool calls compared", repr=False)] = 0
    fingerprint: Annotated[str, Field(description="Hash of the normalized action", repr=False)] = ""


_PLAIN_JSON_SCALARS = (int, float, bool)
_PLAIN_JSON_MAX_DEPTH = 32
_PLAIN_JSON_MAX_ITEMS = 10_000


def _is_utf8_str(value: Any) -> bool:
    """True if ``value`` is an exact ``str`` that UTF-8 can encode (no lone surrogates)."""
    if type(value) is not str:
        return False
    if value.isascii():
        return True
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_plain_json(value: Any) -> bool:
    """True if ``value`` is built only from plain JSON types, checked within fixed bounds.

    Exact types only (a ``str`` subclass or enum still takes the probe), dict
    keys must be ``str``, strings must be UTF-8 encodable (pydantic-core refuses
    lone surrogates, as ``os.listdir`` returns for non-UTF-8 filenames), and the
    walk gives up (returns False) past
    ``_PLAIN_JSON_MAX_DEPTH`` levels or ``_PLAIN_JSON_MAX_ITEMS`` values.
    """
    budget = _PLAIN_JSON_MAX_ITEMS
    stack: list[tuple[Any, int]] = [(value, 0)]
    while stack:
        item, depth = stack.pop()
        budget -= 1
        if budget < 0 or depth > _PLAIN_JSON_MAX_DEPTH:
            return False
        kind = type(item)
        if item is None or kind in _PLAIN_JSON_SCALARS:
            continue
        if kind is str:
            if not _is_utf8_str(item):
                return False
            continue
        if kind is not dict and kind is not list and kind is not tuple:
            return False
        # Refuse before queueing, so a huge container costs nothing to reject.
        if len(stack) + len(item) > budget:
            return False
        if kind is dict:
            if not all(_is_utf8_str(key) for key in item):
                return False
            stack.extend((child, depth + 1) for child in item.values())
        else:
            stack.extend((child, depth + 1) for child in item)
    return True


def _json_safe(value: Any) -> Any:
    """Return ``value`` if pydantic-core can JSON-encode it, else a bounded ``pformat`` string.

    Used by ``Any``-typed event fields (``PythonOutput.value``,
    ``Notification.value``) so ``model_dump_json()`` (the SQLite event store)
    never raises ``PydanticSerializationError`` on an arbitrary object such as a
    coroutine, a lock or a user class. ``to_json`` is probed first so
    pydantic-native types (datetime, UUID, Decimal, set, ...) still round-trip
    structurally; only genuinely un-encodable objects fall back to ``pformat``,
    bounded by ``FormatConfig`` defaults since this hook cannot reach the live
    ``TruncationConfig``. Plain JSON values skip the probe, so the common case
    is not dumped twice.
    """
    if _is_plain_json(value):
        return value
    try:
        to_json(value)
    except (PydanticSerializationError, TypeError, ValueError):
        from nooa.agentdoc import pformat
        from nooa.config.truncation_config import FormatConfig

        return pformat(value, **FormatConfig().model_dump())
    return value


class PythonOutput(EventBase):  # type: ignore[misc]
    """Output from execute_python - appears as user message in events.

    This event captures the actual output from code execution, separate from
    the tool result status. It allows nested agent calls without breaking
    message ordering requirements (tool results must immediately follow tool calls).
    """

    _role: ClassVar[Role] = Role.USER

    tool_call_id: Annotated[str, Field(description="ID of the tool call that produced this output")]
    execution_status: Annotated[
        ResultStatus,
        Field(description="Execution status (ResultStatus.COMPLETE, ERROR or CANCELLED)"),
    ]
    execution_count: Annotated[
        int,
        Field(
            repr=False, description="Jupyter-style execution count (1, 2, 3, ...) for Out[n] access"
        ),
    ]
    stdout: Annotated[str, spec(max_string=None)] = Field(
        default="", description="Captured stdout from execution"
    )
    stderr: Annotated[str, spec(max_string=None)] = Field(
        default="", description="Captured stderr from execution"
    )
    error: str = Field(default="", description="Formatted error message if execution failed")
    value: Any = Field(default=None, description="Python object returned (for Out[n] access)")
    explicit_return: bool = Field(
        default=False,
        repr=False,
        description="True if value from explicit `return x`, False if implicit",
    )
    images: list[dict[str, Any]] = Field(
        default_factory=list,
        repr=False,
        description="Image content blocks captured via show() during execution",
    )

    model_config = {"arbitrary_types_allowed": True}

    @field_serializer("value")
    def _serialize_value(self, value: Any, _info: Any) -> Any:
        """See :func:`_json_safe`."""
        return _json_safe(value)


class BeforeTurn(EventBase):  # type: ignore[misc]
    """Event emitted before each LLM generation turn.

    This event is emitted before every call to runtime.generate(), which happens
    in strategy loops (e.g., CodeAct's multi-turn loop). It's used to trigger
    event management policies before each generation turn.

    Uses Role.RUNTIME_EVENT to indicate it's never recorded in conversation events.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: Annotated[str, Field(description="Name of the method being generated")]
    strategy: Annotated[str, Field(description="Strategy name")]
    generation_id: Annotated[str, Field(description="Generation session ID")]
    parent_generation_id: str | None = Field(
        default=None, description="Parent generation ID if nested"
    )
    turn_number: Annotated[
        int, Field(description="Turn number within this generation session (1, 2, 3, ...)")
    ]


class AfterTurn(EventBase):  # type: ignore[misc]
    """Event emitted after each LLM generation turn.

    Symmetric with BeforeTurn. Emitted after every generation turn completes.
    When is_final=True, this is the last turn and the method has completed.

    Uses Role.RUNTIME_EVENT to indicate it's never recorded in conversation events.
    Use this for per-turn cleanup, event management, or post-generation analysis.

    Turn numbering:
    - turn_number=1, is_final=False: First turn completed, more turns expected
    - turn_number=N, is_final=True: Final turn, method complete
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: Annotated[str, Field(description="Name of the method being generated")]
    strategy: Annotated[str, Field(description="Strategy name")]
    generation_id: Annotated[str, Field(description="Generation session ID")]
    parent_generation_id: str | None = Field(
        default=None, description="Parent generation ID if nested"
    )
    turn_number: Annotated[
        int, Field(description="Turn number within this generation session (1, 2, 3, ...)")
    ]
    is_final: Annotated[bool, Field(description="True if this is the final turn (method complete)")]
    success: bool | None = Field(
        default=None,
        description="True if method completed successfully (only set when is_final=True)",
    )
    exception_type: str | None = Field(
        default=None, description="Exception type if failed (only set when is_final=True)"
    )


class BeforeAgentCall(EventBase):  # type: ignore[misc]
    """Emitted when any agent method invocation begins (generation, pure-Python,
    or sync). Pub-sub complement to the ``agent_call`` middleware, symmetric with
    :class:`BeforeTurn`. ``Role.RUNTIME_EVENT`` so it is never recorded.

    ``is_top_level`` is the agent-instance nesting axis (no agent active before
    this call) — subscribers wanting "outermost run" filter on it, not
    ``parent_call_id`` (the call stack is also pushed for sync/``@no_trace``).
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: Annotated[str, Field(description="Name of the agent method being invoked")]
    parent_call_id: str | None = Field(
        default=None, description="Nearest traced ancestor call ID, or None at the top level"
    )
    is_top_level: Annotated[
        bool,
        Field(description="True iff no agent was active (_parent_agent_var) before this call"),
    ]
    needs_generation: bool = Field(
        default=False, description="True for ellipsis (LLM) methods; False for pure-Python/sync"
    )


class AfterAgentCall(EventBase):  # type: ignore[misc]
    """Completion of an agent method (success or exception), symmetric with
    :class:`BeforeAgentCall`. ``Role.RUNTIME_EVENT`` (never recorded)."""

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: Annotated[str, Field(description="Name of the agent method that was invoked")]
    parent_call_id: str | None = Field(
        default=None, description="Nearest traced ancestor call ID, or None at the top level"
    )
    is_top_level: Annotated[
        bool,
        Field(description="True iff no agent was active (_parent_agent_var) before this call"),
    ]
    needs_generation: bool = Field(
        default=False, description="True for ellipsis (LLM) methods; False for pure-Python/sync"
    )
    success: Annotated[bool, Field(description="True if the method returned normally")] = True
    exception_type: str | None = Field(
        default=None, description="Exception type name if the method raised"
    )


class SessionResumed(EventBase):  # type: ignore[misc]
    """Emitted once after a host starts or resumes an agent's session.

    The host fires it after restoring the latest snapshot, before the first
    turn runs, so the agent's snapshot-backed state (``self.v``, ...) is
    already in place. Skills can subscribe via
    ``event_manager.on("SessionResumed", handler)`` to run post-restore setup
    (e.g. reconnect and reclaim a handle).

    Always emitted on session startup/resume; ``restored`` distinguishes an
    actual snapshot restore (True) from a fresh session with nothing to restore
    (False), so handlers can no-op when there's nothing to reconstitute.

    Uses Role.RUNTIME_EVENT — never recorded in conversation events, never in
    LLM context.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    session_id: Annotated[str, Field(description="The resumed/started session id")]
    restored: Annotated[
        bool,
        Field(description="True if a snapshot was actually restored into the agent"),
    ]


class SessionCleared(EventBase):  # type: ignore[misc]
    """Emitted once after a host resets an agent's working state for a fresh session.

    The host fires it once the reset is done (vars, user context blocks and
    tools reset), with the agent in its clean post-clear state. The
    counterpart to ``SessionResumed``: skills subscribe via
    ``event_manager.on("SessionCleared", handler)`` to re-initialize
    session-scoped state (caches, connections, ...) for the fresh session.

    Uses Role.RUNTIME_EVENT — never recorded in conversation events, never in
    LLM context.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    session_id: Annotated[
        str | None,
        Field(default=None, description="The new (post-clear) session id, if known"),
    ]


class LLMCallStart(EventBase):  # type: ignore[misc]
    """Emitted immediately before the LLM round-trip (``acall()``) in
    ``runtime.generate()``.

    Observable via ``event_manager.on("LLMCallStart", fn)`` — fire-and-forget,
    for telemetry / activity surfacing (e.g. a host's status line showing
    "waiting on model"). Pairs 1:1 with a later ``LLMCallEnd`` carrying the
    same ``generation_id`` + ``turn_number``.

    Uses Role.RUNTIME_EVENT — never recorded in conversation events, never
    shown to the model.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: Annotated[str, Field(description="Name of the method being generated")]
    strategy: Annotated[str, Field(description="Strategy name")]
    generation_id: Annotated[str, Field(description="Generation session ID")]
    turn_number: Annotated[
        int, Field(description="Turn number within this generation session (1, 2, 3, ...)")
    ]


class LLMCallEnd(EventBase):  # type: ignore[misc]
    """Emitted immediately after the LLM round-trip returns (or fails) in
    ``runtime.generate()``. Symmetric with ``LLMCallStart``.

    Observable via ``event_manager.on("LLMCallEnd", fn)``. ``success`` is
    False (and ``exception_type`` set) when ``acall()`` raised — the event
    still fires so observers can clear their "waiting on model" state.

    Uses Role.RUNTIME_EVENT — never recorded in conversation events.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: Annotated[str, Field(description="Name of the method being generated")]
    strategy: Annotated[str, Field(description="Strategy name")]
    generation_id: Annotated[str, Field(description="Generation session ID")]
    turn_number: Annotated[
        int, Field(description="Turn number within this generation session (1, 2, 3, ...)")
    ]
    success: Annotated[bool, Field(description="True if the LLM call returned normally")] = True
    exception_type: str | None = Field(
        default=None, description="Exception type name if the call raised"
    )


class DecisionCallStart(EventBase):  # type: ignore[misc]
    """Emitted immediately before a decision-client round-trip."""

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: str
    generation_id: str
    question_count: int
    model: str


class DecisionCallEnd(EventBase):  # type: ignore[misc]
    """Emitted after a decision-client round-trip succeeds or fails."""

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    method_name: str
    generation_id: str
    question_count: int
    model: str
    success: bool = True
    exception_type: str | None = None


class DecisionRecord(EventBase):  # type: ignore[misc]
    """Durable record of one logical decision-model call.

    Unlike the transient decision lifecycle events, this metadata event is
    persisted for inspection and replay but never rendered into a later model
    prompt.
    """

    _role: ClassVar[Role] = Role.METADATA

    decision_call_id: str
    method_name: str
    generation_id: str
    state: Any
    questions: dict[str, Any]
    answers: dict[str, Any] | None = None
    decision_source: Literal["native", "llm"] = "native"
    question_digest: str | None = None
    requested_model: str
    resolved_model: str | None = None
    response_id: str | None = None
    usage: LLMUsage | None = None
    raw_response: NativeJSON | None = Field(default=None, repr=False)
    success: bool = False
    exception_type: str | None = None


class Notification(EventBase):  # type: ignore[misc]
    """Generic "something happened" signal rendered into the LLM context.

    Not tied to any specific producer. The core runtime never emits this
    event itself — input channels emit :class:`QueueOutput` on ``put()``
    (see ``runtime/channels.py``). ``Notification`` is a user-emitted
    signal you can ``event_manager.add(...)`` yourself for long-running
    job completions, timer ticks, external webhook deliveries, or any
    other asynchronous signal the agent should know about.

    - ``source`` identifies the producer — convention is a short
      namespaced string like ``"queue:user_messages"``, ``"job:12345"``,
      ``"timer:daily-cron"``. The outer dispatcher keys off this to
      decide which handler to run next.
    - ``description`` is a free-form string for the LLM; include enough
      to make the notification self-describing in the event stream. It
      renders up to 20,000 chars uncut — well above the default event
      render limit (10,000) so a typical steering message is never cut,
      but still bounded against an unbounded forwarded payload.

    - ``value`` is an optional data payload for when the signal carries an
      object the agent will act on, not just text about it. It renders
      through the default event renderer under its normal limits, and the
      full object stays reachable as ``event_manager.get(tag).value``.

    Session hosts use this event for steering: a message a person or
    parent sends while a turn is running is appended as a ``Notification``
    whose ``source`` says in plain words who sent it (for example "New
    message from the user while you were working."), with the text as
    ``description`` and, when the sender passed an object rather than
    text, that object as ``value``, so the model sees it at its next call.
    The model reads ``source``, so it is a sentence, not an identifier.
    """

    _role: ClassVar[Role] = Role.USER

    source: Annotated[
        str, Field(description="Origin of the notification (e.g. 'queue:user_messages')")
    ]
    description: Annotated[
        str,
        spec(max_string=20_000),
        Field(description="Human-readable description"),
    ] = ""
    value: Annotated[
        Any,
        Field(description="Optional data payload; full object via event_manager.get(tag).value"),
    ] = None

    model_config = {"arbitrary_types_allowed": True}

    @field_serializer("value")
    def _serialize_value(self, value: Any, _info: Any) -> Any:
        """See :func:`_json_safe`: persist an arbitrary payload without raising."""
        return _json_safe(value)


class Summary(EventBase):  # type: ignore[misc]
    """Collapsed events - with optional summary text.

    Represents a range of events that have been archived and optionally summarized.
    Supports tree traversal for progressive disclosure via EventManager methods.

    - summary_text="..." → LLM-generated summary of collapsed events
    - summary_text=None  → events collapsed without summary (truncation)

    The children_tags field is hidden from rendering (repr=False) to save tokens.
    Agents can access collapsed events via events[summary.children_tags].

    String tags:
    - Individual events: "1", "2", "3", etc.
    - Summary events: "2..40" (range that was collapsed)
    - events["5"] always works, even after event is archived
    """

    _role: ClassVar[Role] = Role.ASSISTANT  # LLM's own recap of past actions

    source_call_ids: list[str] = Field(
        repr=False, description="Sorted call IDs covered by this summary"
    )

    @property
    def related_call_ids(self) -> frozenset[str]:
        """Union of calls represented by the collapsed source events."""
        return frozenset(self.source_call_ids)

    # The tag for this summary event (e.g., "2..40") - REQUIRED
    summary_tag: Annotated[
        str,
        Field(description="String tag for this summary (e.g., '2..40')"),
    ]
    # Original range for view ordering (still int-based internally)
    replaced_range: Annotated[
        tuple[int, int],
        Field(description="(start_seq, end_seq) for view ordering"),
    ]
    children_tags: list[str] = Field(
        default_factory=list, repr=False, description="Tags of directly replaced events"
    )
    summary_text: Annotated[str | None, spec(max_string=None)] = Field(
        default=None, description="LLM-generated summary, or None for truncation"
    )
    doc: str = Field(default="", description="Usage hint for accessing collapsed events")
    reason: str | None = Field(
        default=None,
        repr=False,
        description=(
            "Why the runtime collapsed this range on its own: 'context_guard' (the request "
            "would not fit the context window, archived before sending) or 'context_error' "
            "(the provider rejected the request as too long). None for summaries and for "
            "collapses an agent or summarizer made."
        ),
    )

    def _trace_event(self) -> tuple[str, dict[str, Any]] | None:
        attrs: dict[str, Any] = {
            "nooa.compaction.summary_tag": self.summary_tag,
            "nooa.compaction.collapsed_count": len(self.children_tags),
            "nooa.compaction.has_summary": self.summary_text is not None,
            "nooa.compaction.summary_chars": len(self.summary_text or ""),
        }
        if self.reason is not None:
            # A runtime fallback: its marker text carries the sizing that triggered it.
            attrs["nooa.compaction.reason"] = self.reason
            attrs["nooa.compaction.message"] = _bound_trace_text(self.summary_text or "")
        return "nooa.compaction.applied", attrs


class SummaryFailed(EventBase):  # type: ignore[misc]
    """Durable record of one failed automatic summary attempt.

    Recorded in the summarized agent's history by ``TokenBudgetSummarizer``
    whenever a summary attempt leaves history unchanged, so the reason
    survives in snapshots, session storage and traces. ``Role.METADATA``: it
    is stored but never rendered into a model prompt.

    ``reason`` is one of ``length`` (the reply hit its token limit:
    ``nooa.llm.OutputLimit``), ``refused`` (the provider declined:
    ``nooa.llm.Refused``), ``exception`` (the
    request or its processing raised), ``tool_call`` (the reply only called
    tools), ``empty`` (no usable text), ``stale`` (the source events changed
    before the summary could be applied) or ``other``.
    """

    _role: ClassVar[Role] = Role.METADATA

    start_tag: Annotated[str, Field(description="First tag of the range to summarize")] = ""
    end_tag: Annotated[str, Field(description="Last tag of the range to summarize")] = ""
    path: Annotated[
        str,
        Field(description="'cached' (reused the parent request) or 'state' (dedicated request)"),
    ] = ""
    reason: Annotated[
        str,
        Field(description="length | refused | exception | tool_call | empty | stale | other"),
    ] = "other"
    message: Annotated[str, Field(description="Human-readable failure message")] = ""
    finish_reason: Annotated[
        str | None,
        Field(
            description=(
                "Why the reply stopped early, if it did: 'length' (OutputLimit) or "
                "'refused' (Refused)"
            )
        ),
    ] = None
    input_tokens: Annotated[
        int | None, Field(description="Input tokens of the last summary response, if known")
    ] = None
    output_tokens: Annotated[
        int | None, Field(description="Output tokens of the last summary response, if known")
    ] = None
    content_chars: Annotated[
        int | None, Field(description="Length of the last response's text content, if any")
    ] = None
    tool_calls: list[dict[str, str]] = Field(
        default_factory=list,
        description=(
            "Tool calls of the last response (of the first answer when the tools-off "
            "retry made none): name and code/arguments bounded by "
            "TruncationConfig.summary_failure_argument_chars"
        ),
    )
    retried: Annotated[bool, Field(description="Whether the tool_use='must_not' retry ran")] = False
    first_reason: Annotated[
        str | None, Field(description="Why the first answer was unusable, when the retry ran")
    ] = None
    retry_outcome: Annotated[
        str | None, Field(description="The retry's outcome (a reason, or 'ok'), when it ran")
    ] = None
    consecutive_failures: Annotated[
        int, Field(description="Consecutive failed summaries, including this one")
    ] = 0
    pause_calls: Annotated[
        int, Field(description="Eligible calls summarization now skips (0: no pause)")
    ] = 0
    exception_type: Annotated[
        str | None, Field(description="Qualified type of the underlying exception, if any")
    ] = None
    exception_message: Annotated[
        str | None,
        Field(
            description=(
                "Message of the underlying exception, bounded by "
                "TruncationConfig.summary_failure_message_chars"
            )
        ),
    ] = None

    def _trace_event(self) -> tuple[str, dict[str, Any]] | None:
        prefix = "nooa.compaction."
        fields = self.model_dump(
            mode="json", exclude={"id", "tag", "timestamp", "status", "metadata", "event_type"}
        )
        calls = fields.pop("tool_calls", None) or []
        attrs = {prefix + key: value for key, value in fields.items() if value is not None}
        attrs[prefix + "tool_calls.names"] = [str(call.get("name", "")) for call in calls]
        attrs[prefix + "message"] = _bound_trace_text(self.message)
        attrs[prefix + "message_chars"] = len(self.message)
        if isinstance(self.exception_message, str):
            attrs[prefix + "exception_message"] = _bound_trace_text(self.exception_message)
            attrs[prefix + "exception_message_chars"] = len(self.exception_message)
        return "nooa.compaction.failed", attrs

    def _trace_event(self) -> tuple[str, dict[str, Any]] | None:
        return "nooa.compaction.applied", {
            "nooa.compaction.summary_tag": self.summary_tag,
            "nooa.compaction.collapsed_count": len(self.children_tags),
            "nooa.compaction.has_summary": self.summary_text is not None,
            "nooa.compaction.summary_chars": len(self.summary_text or ""),
        }


class SummaryFailed(EventBase):  # type: ignore[misc]
    """Durable record of one failed automatic summary attempt.

    Recorded in the summarized agent's history by ``TokenBudgetSummarizer``
    whenever a summary attempt leaves history unchanged, so the reason
    survives in snapshots, session storage and traces. ``Role.METADATA``: it
    is stored but never rendered into a model prompt.

    ``reason`` is one of ``length`` (the reply hit its token limit:
    ``nooa.llm.OutputLimit``), ``refused`` (the provider declined:
    ``nooa.llm.Refused``), ``exception`` (the
    request or its processing raised), ``tool_call`` (the reply only called
    tools), ``empty`` (no usable text), ``stale`` (the source events changed
    before the summary could be applied) or ``other``.
    """

    _role: ClassVar[Role] = Role.METADATA

    start_tag: Annotated[str, Field(description="First tag of the range to summarize")] = ""
    end_tag: Annotated[str, Field(description="Last tag of the range to summarize")] = ""
    path: Annotated[
        str,
        Field(description="'cached' (reused the parent request) or 'state' (dedicated request)"),
    ] = ""
    reason: Annotated[
        str,
        Field(description="length | refused | exception | tool_call | empty | stale | other"),
    ] = "other"
    message: Annotated[str, Field(description="Human-readable failure message")] = ""
    finish_reason: Annotated[
        str | None,
        Field(
            description=(
                "Why the reply stopped early, if it did: 'length' (OutputLimit) or "
                "'refused' (Refused)"
            )
        ),
    ] = None
    input_tokens: Annotated[
        int | None, Field(description="Input tokens of the last summary response, if known")
    ] = None
    output_tokens: Annotated[
        int | None, Field(description="Output tokens of the last summary response, if known")
    ] = None
    content_chars: Annotated[
        int | None, Field(description="Length of the last response's text content, if any")
    ] = None
    tool_calls: list[dict[str, str]] = Field(
        default_factory=list,
        description=(
            "Tool calls of the last response (of the first answer when the tools-off "
            "retry made none): name and code/arguments bounded by "
            "TruncationConfig.summary_failure_argument_chars"
        ),
    )
    retried: Annotated[bool, Field(description="Whether the tool_use='must_not' retry ran")] = False
    first_reason: Annotated[
        str | None, Field(description="Why the first answer was unusable, when the retry ran")
    ] = None
    retry_outcome: Annotated[
        str | None, Field(description="The retry's outcome (a reason, or 'ok'), when it ran")
    ] = None
    consecutive_failures: Annotated[
        int, Field(description="Consecutive failed summaries, including this one")
    ] = 0
    pause_calls: Annotated[
        int, Field(description="Eligible calls summarization now skips (0: no pause)")
    ] = 0
    exception_type: Annotated[
        str | None, Field(description="Qualified type of the underlying exception, if any")
    ] = None
    exception_message: Annotated[
        str | None,
        Field(
            description=(
                "Message of the underlying exception, bounded by "
                "TruncationConfig.summary_failure_message_chars"
            )
        ),
    ] = None

    def _trace_event(self) -> tuple[str, dict[str, Any]] | None:
        prefix = "nooa.compaction."
        fields = self.model_dump(
            mode="json", exclude={"id", "tag", "timestamp", "status", "metadata", "event_type"}
        )
        calls = fields.pop("tool_calls", None) or []
        attrs = {prefix + key: value for key, value in fields.items() if value is not None}
        attrs[prefix + "tool_calls.names"] = [str(call.get("name", "")) for call in calls]
        attrs[prefix + "message"] = _bound_trace_text(self.message)
        attrs[prefix + "message_chars"] = len(self.message)
        if isinstance(self.exception_message, str):
            attrs[prefix + "exception_message"] = _bound_trace_text(self.exception_message)
            attrs[prefix + "exception_message_chars"] = len(self.exception_message)
        return "nooa.compaction.failed", attrs


class SystemPrompt(EventBase):  # type: ignore[misc]
    """Snapshot of the static SYSTEM-role content for an LLM call.

    Fired by ``runtime.generate()`` as the request is sent, after the
    ``llm_call`` middleware. Carries the request's leading instructions (the static
    system prompt: strategy prompt + ``doc(self)`` + static context
    blocks). The rendered trailing dynamic-context blocks are captured
    separately on :class:`LLMResponse.dynamic_context`.

    Uses ``Role.RUNTIME_EVENT`` to keep it out of LLM context — this is
    pure observability metadata. ATIF consumers emit a single
    ``source: "system"`` step from the first ``SystemPrompt`` per
    trajectory; subsequent occurrences with different content are
    treated as drift on the relevant agent step.
    """

    _role: ClassVar[Role] = Role.RUNTIME_EVENT

    content: Annotated[
        str,
        spec(max_string=None),
        Field(
            description=(
                "Rendered static system content (``messages[0].content`` "
                "for the LLM call about to happen). Stable across turns "
                "of one generation method when all SYSTEM-role blocks "
                "are marked ``static=True``; drift indicates a mutation "
                "of those blocks mid-run."
            )
        ),
    ] = ""
    generation_id: Annotated[
        str,
        Field(
            description=(
                "Matches the surrounding BeforeTurn/AfterTurn "
                "generation_id; used by consumers to pair the system "
                "snapshot with the right turn under concurrent generation."
            )
        ),
    ] = ""


# === Union of all core event types ===

Event = (
    Task
    | Message
    | Reasoning
    | Error
    | Feedback
    | LLMResponse
    | PythonOutput
    | Notification
    | Summary
    | SummaryFailed
    | BeforeTurn
    | AfterTurn
    | SessionResumed
    | SessionCleared
    | SystemPrompt
    | TextOnlyReply
    | LoopGuardTriggered
)


# === ExecutionResult ===


class ExecutionResult(BaseModel):
    """Result of code execution via RuntimeServices.execute_code()."""

    stdout: str = Field(default="", description="Captured stdout from execution")
    stderr: str = Field(default="", description="Captured stderr from execution")
    error: Exception | None = Field(default=None, description="Exception if execution failed")
    signal: ExecutionSignal | None = Field(
        default=None, description="Control flow signal (not an error), e.g. return_result()"
    )
    defined_methods: dict[str, Callable[..., Any]] = Field(
        default_factory=dict, description="Methods defined during execution", exclude=True
    )
    returned_value: Any = Field(default=_NO_RETURN, description="Value returned by code")
    explicit_return: bool = Field(
        default=False, description="True only for explicit `return x` statements"
    )
    captured_locals: dict[str, Any] = Field(
        default_factory=dict,
        description=(
            "Kept for compatibility, always empty from the runtime: in-process cells bind "
            "into their ExecutionNamespace (read its globals)"
        ),
        exclude=True,
    )
    images: list[dict[str, Any]] = Field(
        default_factory=list,
        repr=False,
        description="Image content blocks captured via show() during execution",
    )
    wrapper_line_offset: int = Field(
        default=0,
        description=(
            "Number of wrapper lines before user code (for traceback adjustment); "
            "0 for the in-process cell engine"
        ),
    )
    cancelled: bool = Field(
        default=False,
        description=(
            "True for the partial result of a cell interrupted by asyncio cancellation. "
            "execute_code() re-raises the CancelledError and appends this result to its "
            "``execution_results`` list (innermost cell first); stdout/stderr hold the "
            "output produced before the cancel"
        ),
    )

    model_config = {"arbitrary_types_allowed": True}

    @property
    def success(self) -> bool:
        """True if execution completed without error and was not cancelled."""
        return self.error is None and not self.cancelled

    @property
    def has_return(self) -> bool:
        """True if code produced a return value (explicit or implicit)."""
        return self.returned_value is not _NO_RETURN

    @field_serializer("returned_value", when_used="json")
    def _serialize_returned_value(self, value: Any) -> Any:
        # The no-return sentinel is a bare object(): dump it as None so a
        # result without a return value serializes (a job's JobEvent.output).
        # Any other value goes through _json_safe, so an object JSON cannot
        # encode (a user class instance) dumps as a bounded pformat string.
        return None if value is _NO_RETURN else _json_safe(value)

    @field_serializer("error", when_used="json")
    def _serialize_error(self, value: Exception | None) -> str | None:
        if value is None:
            return None
        # An exception message can hold a lone surrogate (a surrogateescape
        # filename); escape it as ``\udcff`` so the dump stays valid UTF-8.
        text = f"{type(value).__name__}: {value}"
        return text.encode("utf-8", "backslashreplace").decode("utf-8")

    def has_method(self, name: str) -> bool:
        """Check if a specific method was defined."""
        return name in self.defined_methods

    def format_output(self, *, fenced: bool = False) -> str:
        """Format stdout/stderr for LLM feedback.

        Args:
            fenced: If True, wrap output in markdown code fences (```).
                   If False, use plain text format.

        Returns:
            Formatted string with stdout/stderr sections, or empty string if no output.
        """
        parts = []
        if self.stdout:
            if fenced:
                parts.append(f"Stdout:\n```\n{self.stdout}\n```")
            else:
                parts.append(f"Stdout:\n{self.stdout}")
        if self.stderr:
            if fenced:
                parts.append(f"Stderr:\n```\n{self.stderr}\n```")
            else:
                parts.append(f"Stderr:\n{self.stderr}")
        return "\n\n".join(parts)
