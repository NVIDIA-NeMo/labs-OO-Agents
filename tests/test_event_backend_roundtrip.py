# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Backend round-trip tests — parametrized over InMemoryBackend and SQLiteEventBackend.

Every event type that can be stored in the event manager must survive a
serialize → deserialize round-trip with:
  - correct Python type (e.g. ToolCallEvent, not Metadata)
  - correct _role ClassVar
  - correct event_type string
  - key field values intact

These tests will FAIL for SQLiteEventBackend until ToolCallEvent (and any other
context_blocks event types) are added to the SQLiteEventBackend type registry
(_CORE_TYPES in storage/sqlite.py).

Why this matters: when a type is missing from the registry, SQLiteEventBackend falls
back to deserializing as Metadata (Role.METADATA). The provider formatter silently
skips Metadata-role blocks, so ToolCallEvents simply vanish from LLM context —
the LLM never sees the code it wrote.
"""

from __future__ import annotations

import os

import pytest
from pydantic_core import PydanticSerializationError, from_json

from nooa.context_blocks import ResultStatus, ToolCallEvent, ToolResult
from nooa.context_blocks.events import AssistantEvent, UserEvent
from nooa.context_blocks.formatter import XMLBlockFormatter
from nooa.context_blocks.models import ResolvedBlock, Role
from nooa.events import (
    AfterTurn,
    BeforeTurn,
    DecisionRecord,
    Error,
    Feedback,
    LLMResponse,
    Message,
    Notification,
    PythonOutput,
    Reasoning,
    Summary,
    Task,
)
from nooa.runtime.channels import QueueOutput
from nooa.runtime.event_backend import InMemoryBackend
from nooa.storage.sqlite import SQLiteEventBackend
from nooa.unifiedllm import AssistantReasoning, AssistantText, ToolCall

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(params=["memory", "sqlite"])
def backend(request, sqlite_conn):
    """Parametrized fixture: yields either InMemoryBackend or SQLiteEventBackend."""
    if request.param == "memory":
        return InMemoryBackend()
    else:
        return SQLiteEventBackend(sqlite_conn)


# ---------------------------------------------------------------------------
# Canonical event instances — one per storable type
# ---------------------------------------------------------------------------

# (tag, event_instance, expected_type, expected_role)
_ALL_EVENTS = [
    # --- context_blocks types ---
    (
        "1",
        UserEvent(content="hello from user"),
        UserEvent,
        Role.USER,
    ),
    (
        "2",
        AssistantEvent(content="hello from assistant"),
        AssistantEvent,
        Role.ASSISTANT,
    ),
    (
        "3",
        ToolCallEvent(
            tool_call_id="tc-001",
            name="execute_python",
            arguments={"code": "x = 42"},
        ),
        ToolCallEvent,
        Role.ASSISTANT,
    ),
    # --- nooa types ---
    (
        "4",
        Task(prompt="Do the thing"),
        Task,
        Role.USER,
    ),
    (
        "5",
        Message(content="Here is the answer"),
        Message,
        Role.ASSISTANT,
    ),
    (
        "6",
        Reasoning(content="Let me think step by step"),
        Reasoning,
        Role.ASSISTANT,
    ),
    (
        "7",
        Error(content="NameError: name 'x' is not defined"),
        Error,
        Role.USER,
    ),
    (
        "8",
        Feedback(content="Code executed successfully"),
        Feedback,
        Role.USER,
    ),
    (
        "9",
        LLMResponse(content="result = compute()"),
        LLMResponse,
        Role.ASSISTANT,
    ),
    (
        "10",
        PythonOutput(
            tool_call_id="tc-001",
            execution_status="complete",
            execution_count=1,
            stdout="42\n",
        ),
        PythonOutput,
        Role.USER,
    ),
    (
        "11",
        Summary(
            summary_tag="2..10",
            replaced_range=(2, 10),
            summary_text="Agent explored the filesystem.",
        ),
        Summary,
        Role.ASSISTANT,
    ),
    (
        "12",
        BeforeTurn(
            method_name="respond",
            strategy="CodeActStrategy",
            generation_id="gen-001",
            turn_number=1,
        ),
        BeforeTurn,
        Role.RUNTIME_EVENT,
    ),
    (
        "13",
        AfterTurn(
            method_name="respond",
            strategy="CodeActStrategy",
            generation_id="gen-001",
            turn_number=1,
            is_final=False,
        ),
        AfterTurn,
        Role.RUNTIME_EVENT,
    ),
    (
        "14",
        DecisionRecord(
            decision_call_id="decision-call-1",
            method_name="urgent",
            generation_id="gen-002",
            state={"inputs": {"message": "Production is down"}},
            questions={"result": {"type": "noul", "instructions": "Is this urgent?"}},
            answers={"result": {"probability_true": 0.9}},
            requested_model="decision-model",
            resolved_model="decision-model-v1",
            response_id="response-1",
            usage={"input_tokens": 10, "output_tokens": 2},
            success=True,
        ),
        DecisionRecord,
        Role.METADATA,
    ),
]


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tag,event,expected_type,expected_role", _ALL_EVENTS, ids=[e[0] for e in _ALL_EVENTS]
)
def test_event_roundtrip_type_preserved(backend, tag, event, expected_type, expected_role):
    """store() then get() returns the correct concrete type, not Metadata."""
    backend.store(tag, event)
    retrieved = backend.get(tag)

    assert retrieved is not None, f"get({tag!r}) returned None"
    assert type(retrieved) is expected_type, (
        f"Expected {expected_type.__name__}, got {type(retrieved).__name__}. "
        f"event_type={event.event_type!r} was not registered in the backend's type registry."
    )


@pytest.mark.parametrize(
    "tag,event,expected_type,expected_role", _ALL_EVENTS, ids=[e[0] for e in _ALL_EVENTS]
)
def test_event_roundtrip_role_preserved(backend, tag, event, expected_type, expected_role):
    """store() then get() returns an event whose _role ClassVar is correct.

    This is critical: if a ToolCallEvent deserializes as Metadata, _role becomes
    Role.METADATA and the formatter silently skips it — the LLM loses the tool call history.
    """
    backend.store(tag, event)
    retrieved = backend.get(tag)

    assert retrieved is not None
    actual_role = getattr(retrieved, "_role", None)
    assert actual_role == expected_role, (
        f"After round-trip, {expected_type.__name__}._role is {actual_role!r}, "
        f"expected {expected_role!r}. "
        f"Type was likely deserialized as {type(retrieved).__name__}."
    )


@pytest.mark.parametrize(
    "tag,event,expected_type,expected_role", _ALL_EVENTS, ids=[e[0] for e in _ALL_EVENTS]
)
def test_event_roundtrip_via_all_events(backend, tag, event, expected_type, expected_role):
    """all_events() (used by EventManager.filter()) also returns correct types.

    This is the actual code path used at context-building time.
    """
    backend.store(tag, event)
    all_ev = list(backend.all_events())

    assert len(all_ev) == 1
    retrieved = all_ev[0]
    assert type(retrieved) is expected_type, (
        f"all_events() returned {type(retrieved).__name__}, expected {expected_type.__name__}. "
        f"event_type={event.event_type!r}"
    )


@pytest.mark.parametrize(
    "event",
    [
        LLMResponse(
            parts=(
                AssistantReasoning(
                    text="Check the inputs before running the tool.",
                    native={"opaque": {"provider": "state"}},
                ),
                AssistantText(text="done"),
                ToolCall(
                    id="call-state",
                    name="execute_python",
                    arguments='{"code":"print(1)"}',
                ),
            ),
            finish_reason="tool_calls",
            usage={
                "input_tokens": 100,
                "output_tokens": 20,
                "cached_input_tokens": 75,
            },
            model_name="provider/model",
            generation_id="generation-1",
        ),
        ToolCallEvent(
            tool_call_id="tc-state",
            name="execute_python",
            arguments={"code": "print(1)"},
            llm_response_id="assistant-turn-id",
        ),
    ],
    ids=["llm-output", "tool-call"],
)
def test_assistant_turn_ir_survives_backend_roundtrip(backend, event):
    """Canonical turns and execution links survive session persistence."""
    backend.store("state", event)

    restored = backend.get("state")

    assert restored is not None
    if isinstance(event, LLMResponse):
        assert restored.tool_calls == event.tool_calls
        assert restored.finish_reason == event.finish_reason
        assert restored.reasoning == event.reasoning
        assert restored.parts == event.parts
        assert restored.usage == event.usage
        assert restored.model_name == event.model_name
        assert restored.generation_id == event.generation_id
    else:
        assert restored.llm_response_id == event.llm_response_id


def test_linked_assistant_turn_renders_after_backend_roundtrip(backend):
    """A persisted canonical turn and its execution retain their relationship."""
    turn = LLMResponse(
        content="I will run it.",
        tool_calls=(
            ToolCall(
                id="call-roundtrip",
                name="execute_python",
                arguments='{"code":"print(1)"}',
            ),
        ),
        finish_reason="tool_calls",
    )
    execution = ToolCallEvent(
        tool_call_id="call-roundtrip",
        name="execute_python",
        arguments={"code": "print(1)"},
        llm_response_id=turn.id,
        result=ToolResult(tool_call_id="call-roundtrip", content="status: complete"),
    )
    backend.store("turn", turn)
    backend.store("execution", execution)

    restored_turn, restored_execution = backend.all_events()
    messages = XMLBlockFormatter().format(
        [
            ResolvedBlock(
                key="turn",
                content=restored_turn.content,
                role=Role.ASSISTANT,
                event=restored_turn,
            ),
            ResolvedBlock(
                key="execution",
                content="",
                role=Role.ASSISTANT,
                event=restored_execution,
            ),
        ]
    )

    assistant = next(message for message in messages if message.role == Role.ASSISTANT)
    assert assistant.content == "I will run it."
    assert [call.id for call in assistant.tool_calls] == ["call-roundtrip"]
    result = next(message for message in messages if message.role == Role.TOOL)
    assert result.tool_call_id == "call-roundtrip"
    assert result.content == "status: complete"


def test_tool_call_event_result_preserved_after_update(backend):
    """ToolCallEvent.result (added via update) survives a round-trip.

    In production, ToolCallEvent is stored first (no result), then updated
    with the execution result. Both the initial store and the update must
    serialize/deserialize correctly.
    """
    event = ToolCallEvent(
        tool_call_id="tc-upd",
        name="execute_python",
        arguments={"code": "x = 1"},
    )
    backend.store("upd", event)

    # Simulate the update that CodeActStrategy does after execution
    result = ToolResult(
        tool_call_id="tc-upd",
        content="",
        result_status=ResultStatus.COMPLETE,
    )
    backend.update("upd", result=result)

    retrieved = backend.get("upd")
    assert type(retrieved) is ToolCallEvent, (
        f"After update, expected ToolCallEvent but got {type(retrieved).__name__}"
    )
    assert retrieved.result is not None, "result should be set after update"
    assert retrieved.result.result_status == ResultStatus.COMPLETE


def test_all_registered_types_have_unique_event_type_keys():
    """Sanity check: no two event types share the same event_type string.

    If two types have the same event_type, only one would be in the registry —
    a silent collision causing wrong-type deserialization.
    """
    event_type_to_cls: dict[str, type] = {}
    for _tag, event, expected_type, _role in _ALL_EVENTS:
        et = event.event_type
        if et in event_type_to_cls:
            existing = event_type_to_cls[et]
            if existing is not expected_type:
                pytest.fail(
                    f"event_type {et!r} is shared by {existing.__name__} and {expected_type.__name__}"
                )
        event_type_to_cls[et] = expected_type


def test_python_output_value_falls_back_to_pformat_when_unserializable(backend):
    """A cell that returns a value pydantic can't JSON-encode must not crash the store.

    Regression: code such as ``await <cancelled_task>`` or
    ``asyncio.gather(..., return_exceptions=True)`` can leave a ``CancelledError``
    (or a coroutine, lock, socket, ...) as the cell's return value. ``PythonOutput.value``
    is ``Any`` with ``arbitrary_types_allowed``, so it is accepted at construction, but
    ``model_dump_json()`` (the SQLite serialize path) would raise
    ``PydanticSerializationError: Unable to serialize unknown type: ...`` and wedge the turn.
    The field serializer falls back to ``pformat(value)``.
    """
    import asyncio

    event = PythonOutput(
        tool_call_id="",
        execution_status="complete",
        execution_count=1,
        value=asyncio.CancelledError(),
    )

    # model_dump_json() is the SQLite serialize path; it must not raise.
    dumped = event.model_dump_json()
    assert "CancelledError" in dumped

    # Must not crash the store on either backend.
    backend.store("nonserial", event)
    retrieved = backend.get("nonserial")
    assert retrieved is not None
    assert type(retrieved) is PythonOutput
    # The SQLite backend serializes via JSON, so it persists the pformat string.
    # The in-memory backend keeps the live object (no serialization round-trip).
    if isinstance(backend, SQLiteEventBackend):
        assert isinstance(retrieved.value, str)
        assert "CancelledError" in retrieved.value
    else:
        assert isinstance(retrieved.value, asyncio.CancelledError)


def test_python_output_jsonable_value_passes_through(backend):
    """JSON-encodable return values are preserved verbatim (no pformat stringification)."""
    event = PythonOutput(
        tool_call_id="",
        execution_status="complete",
        execution_count=1,
        value={"a": [1, 2, 3]},
    )
    backend.store("jsonable", event)
    retrieved = backend.get("jsonable")

    assert retrieved is not None
    assert retrieved.value == {"a": [1, 2, 3]}


def test_python_output_pydantic_native_value_round_trips_structurally(backend):
    """pydantic-native types (datetime, UUID, ...) must serialize structurally, not via pformat.

    ``json.dumps`` rejects these, but pydantic-core ``to_json`` handles them. The
    serializer probes with ``to_json`` so they round-trip to their canonical JSON
    form (ISO string, UUID string) rather than a lossy ``pformat`` rendering.
    """
    import datetime

    dt = datetime.datetime(2020, 1, 2, 3, 4, 5)
    event = PythonOutput(
        tool_call_id="",
        execution_status="complete",
        execution_count=1,
        value=dt,
    )
    dumped = event.model_dump_json()
    # Canonical ISO form, not a pformat repr.
    assert "2020-01-02T03:04:05" in dumped

    backend.store("dtval", event)
    retrieved = backend.get("dtval")
    assert retrieved is not None
    if isinstance(backend, SQLiteEventBackend):
        assert retrieved.value == "2020-01-02T03:04:05"
    else:
        assert retrieved.value == dt


def test_python_output_none_value_is_preserved(backend):
    """value=None (the no-return default) round-trips as None, not the string 'None'."""
    event = PythonOutput(
        tool_call_id="",
        execution_status="complete",
        execution_count=1,
        value=None,
    )
    backend.store("noneval", event)
    retrieved = backend.get("noneval")
    assert retrieved is not None
    assert retrieved.value is None


@pytest.mark.parametrize(
    "value",
    [None, "text", 3, 2.5, True, [1, "a", None], (1, 2), {"a": [1, {"b": False}]}],
)
def test_json_safe_skips_the_probe_for_plain_json_values(monkeypatch, value):
    """Plain JSON values are returned as they are, without a trial ``to_json`` dump."""
    import nooa.events as events

    def fail(*_args, **_kwargs):
        raise AssertionError("to_json should not be called for a plain JSON value")

    monkeypatch.setattr(events, "to_json", fail)
    assert events._json_safe(value) is value


def test_plain_json_walk_refuses_a_large_container_before_queueing_it():
    """A container larger than the remaining budget is refused without queueing its children."""
    import tracemalloc

    import nooa.events as events

    big = list(range(events._PLAIN_JSON_MAX_ITEMS * 100))
    wide = dict.fromkeys(map(str, range(events._PLAIN_JSON_MAX_ITEMS * 10)), 0)
    tracemalloc.start()
    try:
        assert events._is_plain_json(big) is False
        assert events._is_plain_json({"k": big}) is False
        assert events._is_plain_json(wide) is False
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert peak < 1_000_000  # queueing a million children would take tens of megabytes


@pytest.mark.parametrize("value", [["a\udcff"], {"a\udcff": 1}, "a\udcff"])
def test_python_output_with_a_lone_surrogate_string_still_serializes(backend, value):
    """A string with a lone surrogate is not plain JSON, so it takes the fallback.

    ``os.listdir`` on a non-UTF-8 filename returns such strings; pydantic-core
    refuses to encode them, which used to wedge the event store.
    """
    event = PythonOutput(
        tool_call_id="",
        execution_status="complete",
        execution_count=1,
        value=value,
    )
    assert "udcff" in event.model_dump_json()
    backend.store("surrogate", event)
    assert backend.get("surrogate") is not None


# A non-UTF-8 file name as os.listdir or Path.iterdir return it: the byte 0xff is "\udcff".
_NON_UTF8_NAME = os.fsdecode(b"report-\xff.csv")


@pytest.mark.parametrize("field", ["stdout", "stderr", "error"])
def test_python_output_text_with_a_lone_surrogate_still_serializes(backend, field):
    """A cell's output can hold a lone surrogate: a printed non-UTF-8 file name, say.

    pydantic-core refuses to JSON-encode one, so storing the output failed the turn. The
    JSON dump writes it as the text ``\\udcff``, as the context renderer sends it; valid
    non-ASCII text is kept as it is, and so is the live event.
    """
    text = f"naïve 日本 {_NON_UTF8_NAME}\n"
    escaped = "naïve 日本 report-\\udcff.csv\n"
    event = PythonOutput(
        tool_call_id="", execution_status="complete", execution_count=1, **{field: text}
    )

    assert event.model_dump(mode="json")[field] == escaped
    assert event.model_dump()[field] == text

    backend.store("surrogate-text", event)
    retrieved = backend.get("surrogate-text")

    assert isinstance(retrieved, PythonOutput)
    # The SQLite backend stores the JSON dump; the in-memory one keeps the event itself.
    expected = escaped if isinstance(backend, SQLiteEventBackend) else text
    assert getattr(retrieved, field) == expected


@pytest.mark.parametrize(
    ("make_event", "field_of", "expected"),
    [
        pytest.param(
            lambda: ToolCallEvent(
                tool_call_id="c1",
                name="execute_python",
                arguments={"code": f"open('{_NON_UTF8_NAME}')"},
            ),
            lambda data: data["arguments"]["code"],
            "open('report-\\udcff.csv')",
            id="tool-call-arguments",
        ),
        pytest.param(
            lambda: Error(content=f"cannot open {_NON_UTF8_NAME}"),
            lambda data: data["content"],
            "cannot open report-\\udcff.csv",
            id="error",
        ),
        pytest.param(
            lambda: Notification(source="job", description=f"wrote {_NON_UTF8_NAME}"),
            lambda data: data["description"],
            "wrote report-\\udcff.csv",
            id="notification",
        ),
    ],
)
def test_sqlite_stores_an_event_with_a_lone_surrogate_in_any_field(
    sqlite_conn, make_event, field_of, expected
):
    """A lone surrogate in any event is stored as the text ``\\udXXX`` instead of failing.

    Besides a cell's output, one can reach a tool call whose JSON arguments decode to it,
    or an error or notification that names a non-UTF-8 file. The stored JSON stays valid
    UTF-8 that pydantic's parser reads too (it refuses a ``\\udXXX`` JSON escape).
    """
    backend = SQLiteEventBackend(sqlite_conn)
    backend.store("1", make_event())

    (data,) = sqlite_conn.execute("SELECT data FROM events WHERE tag = '1'").fetchone()
    assert field_of(from_json(data)) == expected
    assert field_of(backend.get("1").model_dump()) == expected


def test_sqlite_still_refuses_an_event_json_cannot_encode(sqlite_conn):
    """Only lone surrogates are escaped: any other serialization error still raises."""
    backend = SQLiteEventBackend(sqlite_conn)
    event = QueueOutput(source="job", value_type="object", value_preview="<object>", value=object())

    with pytest.raises(PydanticSerializationError, match="Unable to serialize unknown type"):
        backend.store("1", event)


def test_json_safe_still_probes_other_values(monkeypatch):
    """Anything else is still probed: native types pass, unencodable ones fall back."""
    import asyncio
    import datetime

    import nooa.events as events

    calls: list[object] = []
    real = events.to_json

    def counting(value, *args, **kwargs):
        calls.append(value)
        return real(value, *args, **kwargs)

    monkeypatch.setattr(events, "to_json", counting)
    stamp = datetime.datetime(2020, 1, 2)
    assert events._json_safe(stamp) is stamp
    assert "CancelledError" in events._json_safe([1, asyncio.CancelledError()])
    assert len(calls) == 2


def test_python_output_rich_diagnostic_roundtrip_preserves_every_channel(backend):
    """Source-aware failures must survive the backend used by resumed sessions."""
    diagnostic = (
        "Cell In[75], line 5, in <module>\n"
        "    start = sens.index('missing')\n"
        "            ^^^^^^^^^^^^^^^^^^^^^\n"
        "ValueError: substring not found"
    )
    event = PythonOutput(
        tool_call_id="tc-diagnostic",
        execution_status="error",
        execution_count=75,
        stdout="partial result\n",
        stderr="warning before failure\n",
        error=diagnostic,
    )

    backend.store("diagnostic", event)
    retrieved = backend.get("diagnostic")

    assert isinstance(retrieved, PythonOutput)
    assert retrieved.tool_call_id == "tc-diagnostic"
    assert retrieved.execution_count == 75
    assert retrieved.execution_status == ResultStatus.ERROR
    assert retrieved.stdout == "partial result\n"
    assert retrieved.stderr == "warning before failure\n"
    assert retrieved.error == diagnostic
    assert "start = sens.index('missing')" in retrieved.error
    assert "^^^^^^^^^^^^^^^^^^^^^" in retrieved.error


def test_decision_record_raw_response_round_trips(backend):
    raw = {"model": "loaded-model", "answers": {}, "metadata": {"calibration": "none"}}
    backend.store(
        "decision-raw",
        DecisionRecord(
            decision_call_id="decision-call-2",
            method_name="urgent",
            generation_id="gen-003",
            state="Production is down",
            questions={},
            requested_model="decision-model",
            raw_response=raw,
            success=True,
        ),
    )

    retrieved = backend.get("decision-raw")

    assert isinstance(retrieved, DecisionRecord)
    assert retrieved.model_dump(mode="json")["raw_response"] == raw
