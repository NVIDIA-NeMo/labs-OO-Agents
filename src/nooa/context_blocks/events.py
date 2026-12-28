# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed event models with discriminated unions.

Events represent conversation items: user messages, assistant responses,
tool calls, and tool results.

Rendering: Events are rendered using pformat(event). Fields with repr=False
are excluded from LLM context.

Each event class has:
- event_type: Auto-derived from class name (repr=False, excluded from display)
- id: Unique identifier (repr=False, excluded from display)
- metadata: Arbitrary metadata dict (repr=False, excluded from display)
- _role: ClassVar for provider role (USER/ASSISTANT/TOOL)
- tag: Event position (e.g., '5' or '2..40'), set by EventManager
- timestamp: Creation time
"""

import inspect
import logging
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Any, ClassVar
from uuid import uuid4

from pydantic import BaseModel, Field

from nooa.agentdoc import spec
from nooa.context_blocks.roles import Role

_logger = logging.getLogger(__name__)

# Trace-only marker: no provider-issued tool call exists to replay.
CODEACT_INLINE_RETURN = "codeact_inline_return"


def stored_call_id(event_id: str, index: int | None = None) -> str:
    """The id a tool call stored without one gets when its session is loaded.

    ``call_<first 16 hex digits of event_id>``, with ``_<index>`` for the
    ``index``-th call without an id in an ``LLMResponse`` (counted from 0).
    Only old stored sessions hold such calls (live calls always have ids);
    ``nooa.storage.sqlite.assign_stored_call_ids`` fills them in. The same
    stored event always gets the same id, so a session loaded again pairs its
    calls and results as before.
    """
    base = f"call_{event_id.replace('-', '')[:16]}"
    return base if index is None else f"{base}_{index}"


def reply_tool_calls(row: dict[str, Any]) -> list[dict[str, Any]]:
    """The stored tool calls of a raw reply row, in order: its parts, or a flat row's ``tool_calls``."""
    if "parts" in row:
        items, flat = row["parts"], False
    else:
        items, flat = row.get("tool_calls"), True
    if not isinstance(items, (list, tuple)):
        return []
    return [
        item
        for item in items
        if isinstance(item, dict) and (flat or item.get("kind") == "tool_call")
    ]


def fill_reply_call_ids(row: dict[str, Any], event_id: str) -> int:
    """Give the ``k``-th tool call of a raw reply row, if it has no id, ``stored_call_id(event_id, k)``.

    Changes ``row`` in place and returns how many calls got an id. Only data
    stored by older releases has calls without an id; storage and snapshot
    restore both repair it with this before validating.
    """
    filled = 0
    for index, call in enumerate(reply_tool_calls(row)):
        if not call.get("id"):
            # Numbered by place among all the reply's calls, as executions are.
            call["id"] = stored_call_id(event_id, index)
            filled += 1
    return filled


# === Global Event Registry ===

# Mapping of event_type string -> EventBase subclass.
# Populated automatically by EventBase.__init_subclass__.
# Backends (e.g. SQLiteEventBackend) use this as a fallback for deserialization.
_EVENT_REGISTRY: dict[str, type["EventBase"]] = {}


def _is_empty(value: Any) -> bool:
    """True if ``value`` should be suppressed from LLM-facing serialization.

    ``None`` and any empty string/container are empty. Numeric zero and
    ``False`` are NOT empty — they carry meaning.
    """
    if value is None:
        return True
    if isinstance(value, (bool, int, float)):
        return False
    if isinstance(value, (str, list, dict, tuple, set, frozenset)):
        return len(value) == 0
    return False


# === Enums ===


class EventStatus(StrEnum):
    """Status of an event in the event manager."""

    ACTIVE = "active"
    ARCHIVED = "archived"


class ResultStatus(StrEnum):
    """Status of a tool result."""

    RUNNING = "running"
    COMPLETE = "complete"
    ERROR = "error"
    CANCELLED = "cancelled"  # interrupted by asyncio cancellation (e.g. a user cancel)


# === Base Event ===


# pformat leaves out empty fields (``None``, ``''``, ``[]``...) of every event, as
# ``__instance_values__`` does for doc() and search: nooa.snapshot reads this.
@spec(hide_empty=True)
class EventBase(BaseModel):
    """Durable record with identity, lifecycle, and public searchable fields.

    Events are the public conversation IR, not provider messages. The formatter
    decides how each public event type contributes to model context; specialized
    assistant replay operations belong to LLMResponse, not every event.

    Subclasses define:
    - event_type: Auto-derived from class name (repr=False), or explicit override
    - _role: ClassVar for provider role (read it through ``event_role``)
    - Public fields which are rendered via pformat()

    Auto-registration: When a subclass is defined, ``__init_subclass__``
    automatically derives ``event_type`` from the class name (e.g.
    ``MyCustomEvent`` -> ``"MyCustomEvent"``) if the subclass does not
    explicitly define one.  The class is also added to the global
    ``_EVENT_REGISTRY`` (unless the class name starts with ``_``).
    """

    _role: ClassVar[Role] = Role.USER

    call_id: str | None = Field(
        default=None, repr=False, description="Originating generation-method call ID"
    )

    @property
    def related_call_ids(self) -> frozenset[str]:
        """Calls represented by this event; relevance, not an isolation boundary."""
        return frozenset({self.call_id}) if self.call_id is not None else frozenset()

    @property
    def event_role(self) -> Role:
        """The provider role this event renders as (the ``_role`` class variable)."""
        return type(self)._role

    def _trace_event(self) -> "tuple[str, dict[str, Any]] | None":
        """Return the trace event name and flat attributes this event adds to a trace, or None.

        ``EventManager.add`` passes a non-None value to the ``on_trace_event``
        instrumentation hook (tracing adds it as a span event). Default: None.
        """
        return None

    @property
    def is_empty(self) -> bool:
        """Whether this event has nothing to contribute to model context.

        Events are meaningful by default, including events without text fields.
        Specialized durable records may distinguish observability from replay.
        """
        return False

    def searchable_fields(self) -> dict[str, Any]:
        """Public fields for search/debug export; consumers need not know their layout."""
        # Keep nested objects intact so their display rules still hide private fields.
        return self.__instance_values__()

    # Discriminator field - excluded from repr.
    # Default is "" (empty); model_post_init fills it with cls.__name__ if unset.
    event_type: str = Field(default="", repr=False, description="Event type discriminator")

    def model_post_init(self, __context: Any) -> None:
        """Auto-derive event_type from class name when not explicitly set."""
        super().model_post_init(__context)
        if not self.event_type:
            self.event_type = type(self).__name__

    def __instance_values__(self) -> dict[str, Any]:
        """Return non-empty field values for agentdoc serialization.

        Implements the ``SupportsInstanceValues`` protocol so ``agentdoc.pformat``
        skips fields whose value is ``None`` or an empty container/string.
        Trims noise like ``stderr=''``, ``error=''``, ``value=None`` from
        LLM-visible event serializations. ``0`` and ``False`` are intentionally
        preserved since they are semantically meaningful
        (e.g. ``execution_count=0``, ``success=False``).
        """
        return {
            name: value
            for name in type(self).model_fields
            if not _is_empty(value := getattr(self, name, None))
        }

    @classmethod
    def __pydantic_init_subclass__(cls, **kwargs: Any) -> None:
        """Register subclass in global registry.

        Uses ``__pydantic_init_subclass__`` (not ``__init_subclass__``) because
        Pydantic has fully built the model by this point — each subclass has its
        own ``model_fields`` dict and compiled schema.

        Registration only — ``model_post_init`` handles auto-deriving
        ``event_type`` at instance creation time.
        """
        super().__pydantic_init_subclass__(**kwargs)

        # Determine the registry key.
        # If the subclass explicitly declares event_type with a non-empty
        # default, use that value. Otherwise use the class name.
        own_annotations = inspect.get_annotations(cls)
        has_explicit = "event_type" in own_annotations

        if has_explicit:
            fi = cls.model_fields.get("event_type")
            default = fi.default if fi is not None and isinstance(fi.default, str) else ""
            event_type_str = default if default else cls.__name__
        else:
            event_type_str = cls.__name__

        # Skip registration for private/internal classes (names starting with _)
        if cls.__name__.startswith("_"):
            return

        # Register in global registry with collision warning
        existing = _EVENT_REGISTRY.get(event_type_str)
        if existing is not None and existing is not cls:
            _logger.warning(
                "Event type %r collision: %s overwrites %s in global registry",
                event_type_str,
                cls.__name__,
                existing.__name__,
            )
        _EVENT_REGISTRY[event_type_str] = cls

    # Fields excluded from repr (not shown to LLM)
    id: str = Field(
        default_factory=lambda: str(uuid4()),
        repr=False,
        description="Unique UUID for this event",
    )
    metadata: dict[str, Any] = Field(
        default_factory=dict,
        repr=False,
        description="Optional component-specific annotations",
    )
    status: EventStatus = Field(
        default=EventStatus.ACTIVE, repr=False, description="Active or archived"
    )
    tag: str | None = Field(
        default=None,
        repr=False,
        description="Positional tag assigned by EventManager ('1', '2', '2..40')",
    )
    timestamp: datetime = Field(
        default_factory=datetime.now, repr=False, description="Creation time"
    )


# === Typed Events ===


class UserEvent(EventBase):
    """User message event."""

    _role: ClassVar[Role] = Role.USER

    content: Annotated[str, Field(description="Message content")]


class AssistantEvent(EventBase):
    """Assistant response event."""

    _role: ClassVar[Role] = Role.ASSISTANT

    content: Annotated[str, Field(description="Response content from the assistant")]


class LiveContextSnapshot(EventBase):
    """The live context as the model saw it before a request, under the ``append`` policy.

    Recorded by the runtime right before the request, so it is history like any
    other event: later requests carry it unchanged, events recorded while the
    call was pending follow it, and archiving it makes the next request record a
    fresh one. ``content`` is exactly what the model received (the note and the
    ``<context>...</context>`` envelope); ``comparable`` holds every rendered
    live block by key: a due snapshot is skipped only when no live block changed
    since the last one (blocks that change every turn, such as a context-usage
    counter, therefore make most due snapshots record).
    """

    _role: ClassVar[Role] = Role.USER

    content: str = Field(
        description="The note and the <context>...</context> envelope the model saw"
    )
    comparable: dict[str, str] = Field(
        default_factory=dict,
        repr=False,
        description="Rendered live blocks by key, for change detection",
    )


class ToolResult(BaseModel):
    """Result of a tool call, stored as child of ToolCallEvent.

    This is a nested model (not an event) used for the unified tool call pattern.
    One ToolCallEvent with a nested ToolResult provides both call and result in a
    single event.
    """

    tool_call_id: Annotated[str, Field(description="ID of the tool call this is a result for")]
    content: Annotated[
        str,
        Field(
            description=(
                "Provider-visible result text; immutable after an LLM generation observes it"
            )
        ),
    ]
    result_status: ResultStatus = Field(
        default=ResultStatus.COMPLETE,
        description="Execution lifecycle status; not part of provider-visible result content",
    )


class ToolCallEvent(EventBase):
    """Tool invocation event with optional nested result.

    The nested `result` field enables a unified tool call pattern where one
    event represents both the call and its result.

    Benefits:
    - Structurally impossible to orphan call or result
    - Archive one event = archive the whole interaction
    - Access result via self.events[n].result
    """

    _role: ClassVar[Role] = Role.ASSISTANT

    tool_call_id: Annotated[
        str, Field(min_length=1, description="Unique identifier for this tool call")
    ]
    name: Annotated[str, Field(description="Name of the tool being called")]
    arguments: Annotated[dict[str, Any], Field(description="Arguments passed to the tool")]
    llm_response_id: str | None = Field(
        default=None,
        repr=False,
        description="Canonical LLMResponse event that emitted this tool call",
    )

    # Nested result (filled after execution via EventManager.update())
    result: ToolResult | None = Field(
        default=None, description="Result of the tool call, added after execution"
    )


# === Metadata Extension Point ===


class Metadata(EventBase):
    """Base class for stored metadata events.

    Subclass to attach arbitrary structured data to a session that
    persists to storage but is never included in LLM context.

    The core ``Event`` union does not include ``Metadata`` subtypes.
    Subtypes are **auto-registered** via ``__pydantic_init_subclass__``
    in the global ``_EVENT_REGISTRY``, so backends (e.g. SQLite) can
    deserialize them without manual ``register_event_type()`` calls.

    The ``event_type`` is auto-derived from the class name directly
    (e.g. ``MyMetadata`` -> ``"MyMetadata"``).  Override explicitly if
    you need a custom name.

    Example::

        class HostSessionStart(Metadata):
            model: str = ""
            working_dir: str = ""
            # event_type auto-derived as "HostSessionStart"

        # Or with explicit event_type:
        class HostSessionStart(Metadata):
            event_type: Literal["host_session_start"] = "host_session_start"
            model: str = ""
            working_dir: str = ""
    """

    model_config = {"extra": "allow"}

    event_type: str = Field(default="", repr=False)
    _role: ClassVar[Role] = Role.METADATA


# === Union of context-blocks event types ===

Event = UserEvent | AssistantEvent | ToolCallEvent
