# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agent-facing EventsApi for querying past events.

EventsApi provides a minimal, read-only interface for agents to query
past events. It wraps EventManager and exposes only 3 methods + 2 dunders.

The design follows "Type Names are Prompts" - the LLM sees `EventsApi` as
a database-like interface for querying past interactions.
"""

import re
from collections.abc import Collection
from typing import TYPE_CHECKING, Protocol
from weakref import ref

from nooa.config import TruncationConfig, effective
from nooa.events import EventBase, PythonOutput
from nooa.runtime._context_observation import observe_context
from nooa.skill import Skill

if TYPE_CHECKING:
    from nooa.runtime.event_manager import EventManager

    class _EventOwner(Protocol):
        event_manager: "EventManager"


_TAG_RE = re.compile(r"\d+(?:\.\.\d+)?")
_TAG_HELP = (
    'A tag is the number N from <sys tag="N"> in the transcript, e.g. "22", or a '
    'summary range such as "2..40" (span and call ids are not tags). '
    "List active tags with self.events.keys()."
)


def _normalize_tag(name: str, tag: str) -> str:
    """Return ``tag`` stripped, or raise if it is not a number or ``N..M`` range."""
    text = tag.strip()
    if _TAG_RE.fullmatch(text):
        return text
    raise ValueError(f"Invalid {name} {tag!r}. {_TAG_HELP}")


class EventsApi(Skill):
    """Query past events by type, tag, text, or call ID. Compact context by summarizing or collapsing events.

    Use self.events to search conversation history: tool calls, outputs, tasks, errors.
    All queries return events in chronological order. Tags are stable string labels
    ("1", "2", ...) assigned on insert. Summaries use range tags ("1..22").

    Query:
        events.query(limit=50)                      # recent 50
        events.query(type="Task")                   # all task events
        events.query(type="PythonOutput")           # execution outputs
        events.query(type="PythonOutput", execution_status="error", limit=1)
        events.query(call_id="abc123")              # events for one call
        events.query(query="error")                 # text search
        events.query(query="error.*db", regex=True) # regex search
        events.query(type="Task", call_id="abc")    # combined (AND)

    Access by tag:
        events.get("5")                             # by tag, None if missing
        events["5"]                                 # by tag, KeyError if missing
        events[["2", "3", "4"]]                     # multiple tags
        "5" in events                               # existence check

    Retrieve bounded Python output:
        events.python_output_excerpt("17")          # labeled stdout for PythonOutput tag 17

    Access summary children:
        summary = events["1..22"]
        children = events[summary.children_tags]

    Examples:
        # Find the most recent strategy/retry Error event
        errors = events.query(type="Error", limit=1)

        # Cell failures are PythonOutput events, not standalone Error events
        failed_outputs = events.query(
            type="PythonOutput", execution_status="error", limit=1
        )

        # Get all outputs from current call
        outputs = events.query(type="PythonOutput", call_id=call_id)

        # Check if a specific task was done
        tasks = events.query(type="Task", query="summarise")

    Context compaction:
        Keep context small by collapsing completed work into concise summaries.
        Preserve key findings, decisions, unresolved issues, and references:

        events.query(limit=20)       # inspect what's taking space
        events.collapse("1", "22", "Key findings and remaining work...")
        # Old events are replaced by summary events with range tags like "1..22".
        # After compaction, access originals via summary.children_tags.

    Load this library:
        doc(self.events)
    """

    def __init__(self, agent: "_EventOwner"):
        self._manager = agent.event_manager
        self._owner_ref = ref(agent)

    def query(
        self,
        *,
        type: str | None = None,
        call_id: str | None = None,
        related_call_ids: Collection[str] | None = None,
        execution_status: str | None = None,
        query: str | None = None,
        regex: bool = False,
        limit: int | None = None,
    ) -> list[EventBase]:
        """Query events with AND semantics.

        Multiple filters are ANDed together. Results are returned in
        chronological order, with limit taking the most recent.

        Args:
            type: Event type filter (e.g., "Task", "PythonOutput", "ToolCallEvent")
            call_id: Exact originating call ID.
            related_call_ids: Match any represented call ID, including mixed-call summaries.
                None disables this filter; an empty collection matches nothing.
            execution_status: PythonOutput status filter (e.g. "error" or "complete")
            query: Text search (case-insensitive substring, or regex if regex=True)
            regex: If True, treat query as regex pattern
            limit: Maximum results (most recent first when limit < total)

        Returns:
            List of matching events.

        Examples:
            events.query(limit=50)                      # Recent 50
            events.query(type="Task")                   # All task events
            events.query(type="PythonOutput")           # Execution outputs
            events.query(call_id="abc123")              # Events for call
            events.query(query="error")                 # Text search
            events.query(query="error.*db", regex=True) # Regex search
            events.query(type="Task", call_id="abc")    # Combined (ANDed)
        """
        result = self._manager.filter(
            type=type,
            call_id=call_id,
            related_call_ids=related_call_ids,
            execution_status=execution_status,
            query=query,
            regex=regex,
            limit=limit,
        )
        observe_context(self._manager, "query", events=result)
        return result

    def get(self, key: str | list[str]) -> EventBase | list[EventBase] | None:
        """Get event(s) by tag or uuid.

        Safe access that returns None if not found (for single key)
        or filters out missing events (for list of keys).

        Args:
            key: Single tag/uuid or list of tags/uuids.
                - "5" → single event by tag
                - "abc123-..." → single event by uuid
                - "1..22" → Summary by range tag
                - ["2", "3", "4"] → list of events
                - summary.children_tags → list of child tags

        Returns:
            - Single key: Event | None
            - List of keys: list[Event] (missing events filtered out)

        Examples:
            events.get("5")                    # By tag, None if missing
            events.get("abc123-uuid...")        # By uuid, None if missing
            events.get("1..22")                # Summary event
            events.get(["2", "3", "4"])        # Multiple events
            events.get(summary.children_tags)  # Child events of a summary
        """
        if isinstance(key, list):
            result = []
            for k in key:
                event = self._manager.get(k)
                if event is not None:
                    result.append(event)
            observe_context(self._manager, "get", events=result, requested_count=len(key))
            return result
        event = self._manager.get(key)
        observe_context(
            self._manager, "get", events=() if event is None else (event,), requested_count=1
        )
        return event

    def python_output_excerpt(self, tag: str) -> str:
        """Retrieve one PythonOutput event by tag and return its labeled stdout excerpt.

        The stdout excerpt is bounded by the owning agent's
        ``effective(TruncationConfig).event_format.max_string`` and rendered
        with an excerpt-omission marker when it is longer than that configured
        limit. The saved stdout remains on the event and may itself already be
        limited by output capture. A ``None`` limit returns the complete saved
        stdout. The event is retrieved by tag from the archive without counting
        this text excerpt as a returned event in context diagnostics.

        Args:
            tag: A single numeric event tag, such as ``"17"``. Summary ranges
                and event UUIDs are not accepted.

        Returns:
            A labeled string containing the tag, execution status, and stdout.

        Raises:
            KeyError: If no event exists at ``tag``.
            TypeError: If the event at ``tag`` is not a ``PythonOutput``.
            ValueError: If ``tag`` is not a single numeric tag.

        Example:
            events.python_output_excerpt("17")
            # PythonOutput tag="17" (execution_status=complete)
            # stdout (bounded excerpt):\n...captured output...
        """
        normalized_tag = _normalize_tag("tag", tag)
        if ".." in normalized_tag:
            raise ValueError(f"Expected one numeric event tag, got {tag!r}.")

        event = self._manager.get_by_tag(normalized_tag)
        if event is None:
            raise KeyError(f"No event with tag '{normalized_tag}'")
        if not isinstance(event, PythonOutput):
            raise TypeError(
                f"Event at tag '{normalized_tag}' is {type(event).__name__}, not PythonOutput"
            )

        stdout = event.stdout
        owner = self._owner_ref()
        limit = effective(TruncationConfig, owner).event_format.max_string
        if limit is not None:
            if len(stdout) > limit:
                head_size = limit - limit // 2
                tail_size = limit // 2
                omitted = len(stdout) - limit
                head = stdout[:head_size]
                tail = stdout[-tail_size:] if tail_size else ""
                marker = (
                    f"[... {omitted:,} chars omitted from this excerpt; "
                    "saved stdout remains available on this event]"
                )
                stdout = "\n".join(part for part in (head, marker, tail) if part)
        if not stdout:
            stdout = "(empty)"

        status = getattr(event.execution_status, "value", event.execution_status)
        return (
            f'PythonOutput tag="{normalized_tag}" (execution_status={status})\n'
            f"stdout (bounded excerpt):\n{stdout}"
        )

    def __getitem__(self, key: str | list[str]) -> EventBase | list[EventBase]:
        """Get event(s) by tag or uuid. Raises KeyError if not found.

        Args:
            key: Single tag/uuid or list of tags/uuids.

        Returns:
            Event or list of events.

        Raises:
            KeyError: If single key not found, or if any key in list not found.

        Examples:
            events["5"]                        # By tag
            events["1..22"]                    # Summary
            events[["2", "3", "4"]]            # Multiple tags
            events[summary.children_tags]      # Child events
        """
        if isinstance(key, list):
            result = []
            for k in key:
                event = self._manager.get(k)
                if event is None:
                    observe_context(
                        self._manager, "getitem", status="error", requested_count=len(key)
                    )
                    raise KeyError(f"No event with tag or uuid '{k}'")
                result.append(event)
            observe_context(self._manager, "getitem", events=result, requested_count=len(key))
            return result
        event = self._manager.get(key)
        if event is None:
            observe_context(self._manager, "getitem", status="error", requested_count=1)
            raise KeyError(f"No event with tag or uuid '{key}'")
        observe_context(self._manager, "getitem", events=(event,), requested_count=1)
        return event

    def __contains__(self, key: str) -> bool:
        """Check if tag or uuid exists.

        Args:
            key: Tag or uuid to check.

        Returns:
            True if event exists, False otherwise.

        Example:
            if "5" in events:
                print("Event 5 exists")
        """
        return self._manager.get(key) is not None

    def collapse(
        self, start_tag: str | int, end_tag: str | int, summary_text: str | None = None
    ) -> str:
        """Archive a range of events into one Summary marker. Synchronous: do not await.

        Replaces tags start_tag..end_tag with one summary tag.
        Original events remain accessible by their individual tags.
        A tag is the number N shown as <sys tag="N"> in the transcript (e.g. "22"),
        or a summary range such as "2..10"; span or call ids are not tags.
        Integers are accepted if they identify existing events (including
        archived ones). List the active tags with events.keys().

        Args:
            start_tag: First tag to collapse (inclusive), e.g. "2".
            end_tag: Last tag to collapse (inclusive), e.g. "40".
            summary_text: Optional summary. None = truncation (no text) for a new
                summary. Re-collapsing an active summary's exact range preserves
                its text when omitted or None; a string replaces its text.
                Pass an empty string to clear an active summary's text.

        Returns:
            The summary tag, e.g. "2..40".

        Examples:
            events.collapse("2", "40")                       # truncate
            events.collapse("2", "40", "User discussed X")   # summarize
            summary = events[events.collapse("2", "40")]     # get the Summary event
        """
        tags: list[str] = []
        for name, tag in (("start_tag", start_tag), ("end_tag", end_tag)):
            if type(tag) is int:
                tag = str(tag)
                if self._manager.get(tag) is None:
                    raise ValueError(
                        f"{name} does not identify an existing event: {tag!r}. {_TAG_HELP}"
                    )
            elif isinstance(tag, str):
                tag = _normalize_tag(name, tag)
            else:
                raise TypeError(
                    f"{name} must be a string tag or an integer event tag, got "
                    f"{type(tag).__name__}. {_TAG_HELP}"
                )
            tags.append(tag)

        return self._manager.collapse(tags[0], tags[1], summary_text)

    def keys(self) -> list[str]:
        """Return the list of active event tags in chronological order.

        After a collapse, the range is replaced by a single "start..end" tag.

        Returns:
            List of tag strings, e.g. ["1", "2..40", "41", "42"].

        Examples:
            tags = events.keys()
            first, last = tags[0], tags[-1]
            events.collapse(first, last, "session summary")
        """
        return list(self._manager.keys())

    def __repr__(self) -> str:
        """String representation showing count of active events."""
        count = len(self._manager.keys())
        return f"<EventsApi({count} active)>"
