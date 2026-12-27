# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The stored assistant turn holds ``nooa.llm`` parts, and old rows still load."""

from __future__ import annotations

import json
import sqlite3

import pytest
from pydantic import ValidationError

import nooa.llm as llm
from nooa.llm_types import (
    LLMResponse,
    LLMUsage,
    ToolCall,
    lenient_tool_call,
)
from nooa.storage.sqlite import SQLiteEventBackend, _ensure_schema, assign_stored_call_ids

# A row as the previous release stored it: the old part classes put ``native``
# before ``id``, and usage carries ``total_tokens``.
OLD_ROW = {
    "call_id": None,
    "event_type": "LLMResponse",
    "id": "5b0c9c1e-3f7a-4c8e-9d61-0a2b3c4d5e6f",
    "metadata": {"agent": "a"},
    "status": "active",
    "tag": "4",
    "timestamp": "2026-11-02T10:11:12.000001",
    "parts": [
        {"kind": "reasoning", "native": {"type": "reasoning", "id": "rs_1"}, "text": "plan"},
        {"kind": "text", "native": None, "text": "Calling the tool."},
        {
            "kind": "tool_call",
            "native": None,
            "id": "call_1",
            "name": "python_cell",
            "arguments": '{"code": "1"}',
        },
    ],
    "replay_scope": "responses:openai:gpt-5",
    "finish_reason": "tool_calls",
    "usage": {
        "input_tokens": 10,
        "output_tokens": 4,
        "cached_input_tokens": 2,
        "cache_write_input_tokens": 0,
        "reasoning_tokens": 1,
        "total_tokens": 14,
        "cost_usd": 0.5,
    },
    "model_name": "gpt-5",
    "generation_id": "gen-1",
    "dynamic_context": "ctx",
}


def _backend_with_rows(rows: list[tuple[str, dict]]) -> SQLiteEventBackend:
    connection = sqlite3.connect(":memory:")
    _ensure_schema(connection)
    for order, (tag, data) in enumerate(rows):
        connection.execute(
            "INSERT INTO events (tag, event_id, event_type, status, data, insertion_order) "
            "VALUES (?, ?, ?, 'active', ?, ?)",
            (tag, data.get("id", tag), data["event_type"], json.dumps(data), order),
        )
        connection.execute("INSERT INTO active_tags (position, tag) VALUES (?, ?)", (order, tag))
    connection.commit()
    return SQLiteEventBackend(connection)


def test_parts_are_the_nooa_llm_types():
    assert ToolCall is llm.ToolCall


def test_old_row_loads_with_identical_json():
    event = LLMResponse.model_validate(OLD_ROW, context={"archive": True})
    assert [type(part) for part in event.parts] == [llm.Reasoning, llm.Text, llm.ToolCall]
    assert event.content == "Calling the tool."
    assert event.reasoning == "plan"
    assert event.tool_calls[0].id == "call_1"
    assert event.usage is not None and event.usage.total_tokens == 14
    assert event.dynamic_context == "ctx"
    dumped = json.loads(event.model_dump_json())
    # Same keys and values (only the key order of parts differs).
    assert dumped == OLD_ROW


def test_old_row_with_the_provider_stop_reason_loads_and_drops_it():
    # Rows from before refusals became ``nooa.llm.Refused`` carry the provider's stop reason.
    row = {**OLD_ROW, "provider_finish_reason": "content_filter"}
    backend = _backend_with_rows([("1", row)])
    event = backend.get("1")
    assert isinstance(event, LLMResponse)
    assert event.content == "Calling the tool."
    assert json.loads(event.model_dump_json()) == OLD_ROW


def test_old_sqlite_rows_load():
    flat = {
        "event_type": "LLMResponse",
        "id": "flat-1",
        "content": "flat answer",
        "reasoning": "flat thoughts",
        "tool_calls": [{"id": "c9", "name": "run", "arguments": "{}"}],
        "llm_state": {"opaque": True},
        "finish_reason": "tool_calls",
        "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
    }
    old_output = {"event_type": "LLMOutput", "id": "out-1", "content": "older answer"}
    backend = _backend_with_rows([("1", OLD_ROW), ("2", flat), ("3", old_output)])

    current = backend.get("1")
    assert isinstance(current, LLMResponse)
    assert current.output == llm.Output(
        parts=(
            llm.Reasoning(text="plan", native={"type": "reasoning", "id": "rs_1"}),
            llm.Text(text="Calling the tool."),
            llm.ToolCall(id="call_1", name="python_cell", arguments='{"code": "1"}'),
        ),
        replay_scope="responses:openai:gpt-5",
    )

    archived = backend.get("2")
    assert isinstance(archived, LLMResponse)
    assert archived.output.parts == (
        llm.Reasoning(text="flat thoughts"),
        llm.Text(text="flat answer"),
        llm.ToolCall(id="c9", name="run", arguments="{}"),
    )
    assert archived.replay_scope is None
    assert archived.usage is not None and archived.usage.total_tokens == 5

    legacy = backend.get("3")
    assert isinstance(legacy, LLMResponse)
    assert legacy.output.parts == (llm.Text(text="older answer"),)


def test_tool_call_without_id_or_name_still_loads():
    row = {
        **OLD_ROW,
        "id": "0123456789abcdef-rest",
        "parts": [
            {"kind": "tool_call", "native": None, "id": "", "name": "run", "arguments": "{}"},
            {"kind": "tool_call", "native": None, "id": "c2", "name": "", "arguments": "{}"},
        ],
    }
    backend = _backend_with_rows([("1", row)])
    event = backend.get("1")
    assert isinstance(event, LLMResponse)
    # A call without an id gets one from the event id when it is loaded; the name stays.
    assert [(call.id, call.name) for call in event.tool_calls] == [
        ("call_0123456789abcdef_0", "run"),
        ("c2", ""),
    ]
    # Loading the same row again gives the same id, and the id is kept once saved.
    assert backend.get("1").tool_calls[0].id == "call_0123456789abcdef_0"
    assert json.loads(event.model_dump_json())["parts"][0]["id"] == "call_0123456789abcdef_0"
    # The output is valid nooa.llm data: a stand-in for the missing name.
    output = event.output
    assert [(part.id, part.name) for part in output.parts] == [
        ("call_0123456789abcdef_0", "run"),
        ("c2", "unknown_tool"),
    ]
    llm.Output.model_validate(output.model_dump())  # passes the strict checks


def test_an_old_execution_without_an_id_pairs_with_its_call_when_loaded():
    response = {
        **OLD_ROW,
        "id": "0123456789abcdef-rest",
        "parts": [
            {"kind": "tool_call", "native": None, "id": "", "name": "run", "arguments": "{}"}
        ],
    }
    execution = {
        "event_type": "ToolCallEvent",
        "id": "fedcba9876543210-rest",
        "tool_call_id": "",
        "name": "run",
        "arguments": {},
        "llm_response_id": response["id"],
        "result": {"tool_call_id": "", "content": "ok", "result_status": "complete"},
    }
    loose = {**execution, "id": "aaaabbbbccccdddd-rest", "llm_response_id": None}
    backend = _backend_with_rows([("1", response), ("2", execution), ("3", loose)])
    call_id = backend.get("1").tool_calls[0].id
    assert call_id == "call_0123456789abcdef_0"
    assert backend.get("2").tool_call_id == backend.get("2").result.tool_call_id == call_id
    assert backend.get("3").tool_call_id == backend.get("3").result.tool_call_id
    assert backend.get("3").tool_call_id == "call_aaaabbbbccccdddd"


def test_an_old_turn_with_two_calls_without_ids_replays_with_paired_ids():
    from nooa.context_view import replayable

    call = {"kind": "tool_call", "native": None, "id": "", "name": "run", "arguments": "{}"}
    response = {**OLD_ROW, "id": "0123456789abcdef-rest", "parts": [call, call]}
    executions = [
        {
            "event_type": "ToolCallEvent",
            "id": f"fedcba987654321{n}-rest",
            "tool_call_id": "",
            "name": "run",
            "arguments": {},
            "llm_response_id": response["id"],
            "result": {"tool_call_id": "", "content": f"ok {n}", "result_status": "complete"},
        }
        for n in range(2)
    ]
    rows = [("1", response), ("2", executions[0]), ("3", executions[1])]
    backend = _backend_with_rows(rows)
    events = [backend.get(tag) for tag in ("1", "2", "3")]
    ids = ["call_0123456789abcdef_0", "call_0123456789abcdef_1"]
    # The k-th call and the k-th execution of the reply get the same id.
    assert [call.id for call in events[0].tool_calls] == ids
    assert [event.tool_call_id for event in events[1:]] == ids
    assert [event.result.tool_call_id for event in events[1:]] == ids
    # So the turn and both results replay.
    assert replayable(events) == tuple(events)
    # Loading again (other reads, a new backend) gives the same ids.
    assert [event.tool_call_id for event in list(backend.all_events())[1:]] == ids
    again = _backend_with_rows(rows)
    assert [call.id for call in again.get_by_id(response["id"]).tool_calls] == ids
    assert [again.get(tag).tool_call_id for tag in ("2", "3")] == ids


def test_a_row_written_again_keeps_its_ids():
    response = {
        **OLD_ROW,
        "id": "0123456789abcdef-rest",
        "parts": [
            {"kind": "tool_call", "native": None, "id": "", "name": "run", "arguments": "{}"}
        ],
    }
    backend = _backend_with_rows([("1", response)])
    assert backend.update("1", metadata={"seen": True})
    event = backend.get("1")
    assert event.metadata["seen"] is True
    assert event.tool_calls[0].id == "call_0123456789abcdef_0"


def test_assign_stored_call_ids_only_changes_rows_without_ids():
    with_ids = {
        "event_type": "ToolCallEvent",
        "id": "e1",
        "tool_call_id": "c1",
        "result": {"tool_call_id": "c1", "content": "ok"},
    }
    flat = {"event_type": "LLMOutput", "id": "abcd-ef", "tool_calls": [{"id": "", "name": "f"}]}
    assert assign_stored_call_ids([with_ids, flat]) == [flat]
    assert with_ids["tool_call_id"] == "c1"
    assert flat["tool_calls"][0]["id"] == "call_abcdef_0"


def test_live_events_need_tool_call_ids():
    from nooa.context_blocks.events import ToolCallEvent

    with pytest.raises(ValidationError):
        ToolCallEvent(tool_call_id="", name="run", arguments={})
    with pytest.raises(ValidationError):
        LLMResponse(parts=({"kind": "tool_call", "id": "", "name": "run", "arguments": "{}"},))


def test_lenient_tool_call_still_rejects_other_errors():
    with pytest.raises(ValidationError):
        lenient_tool_call({"id": "", "name": "", "arguments": "{}"})
    with pytest.raises(ValidationError):
        lenient_tool_call({"id": "c", "name": "", "arguments": 5})
    with pytest.raises(ValidationError):
        lenient_tool_call({"id": "c", "name": "", "arguments": "{}", "surprise": 1})
    with pytest.raises(ValidationError):
        llm.ToolCall(id="", name="run", arguments="{}")


def test_from_response():
    response = llm.LLMResponse(
        output=llm.Output(
            parts=(
                llm.Reasoning(text="r", native={"sig": "s"}),
                llm.ToolCall(id="c1", name="run", arguments="{}"),
            ),
            replay_scope="scope",
        ),
        parsed={"x": 1},
        usage=llm.LLMUsage(input_tokens=7, output_tokens=3, cost_usd=0.1),
        model_name="m-1",
    )
    event = LLMResponse.from_response(response, generation_id="g", dynamic_context="d")
    assert event.output == response.output
    assert event.parsed == {"x": 1}
    assert event.finish_reason == "tool_calls"
    # Counts the provider did not report stay unknown, also after a reload.
    assert event.usage == LLMUsage(
        input_tokens=7,
        output_tokens=3,
        cached_input_tokens=None,
        cache_write_input_tokens=None,
        reasoning_tokens=None,
        total_tokens=10,
        cost_usd=0.1,
    )
    assert event.model_name == "m-1"
    assert event.generation_id == "g"
    assert event.dynamic_context == "d"
    reloaded = LLMResponse.model_validate_json(event.model_dump_json())
    assert reloaded.output == response.output
    assert reloaded.usage == event.usage


def test_from_response_total_is_unknown_when_a_count_is():
    response = llm.LLMResponse(
        output=llm.Output(parts=(llm.Text(text="hi"),)),
        usage=llm.LLMUsage(output_tokens=1),
        model_name="m-1",
    )
    usage = LLMResponse.from_response(response).usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (None, 1, None)


def test_stored_usage_with_zeros_still_loads_as_zeros():
    usage = LLMUsage.from_provider({"input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0})
    assert usage == LLMUsage(cost_usd=0.0)


def test_from_response_keeps_an_unknown_cost_unknown_and_a_text_reply_stops():
    response = llm.LLMResponse(
        output=llm.Output(parts=(llm.Text(text="hi"),)),
        usage=llm.LLMUsage(input_tokens=2, output_tokens=1),
        model_name="m-1",
    )
    event = LLMResponse.from_response(response)
    assert event.finish_reason == "stop"
    assert event.usage is not None and event.usage.cost_usd is None


def test_an_execution_written_again_keeps_its_place_in_the_batch():
    """Only the second execution still lacks an id: it still pairs with the second call."""
    from nooa.context_view import replayable

    call = {"kind": "tool_call", "native": None, "id": "", "name": "run", "arguments": "{}"}
    response = {**OLD_ROW, "id": "0123456789abcdef-rest", "parts": [call, call]}
    ids = ["call_0123456789abcdef_0", "call_0123456789abcdef_1"]
    executions = [
        {
            "event_type": "ToolCallEvent",
            "id": f"fedcba987654321{n}-rest",
            "tool_call_id": ids[0] if n == 0 else "",  # the first was written again
            "name": "run",
            "arguments": {},
            "llm_response_id": response["id"],
            "result": {
                "tool_call_id": ids[0] if n == 0 else "",
                "content": f"ok {n}",
                "result_status": "complete",
            },
        }
        for n in range(2)
    ]
    backend = _backend_with_rows([("1", response), ("2", executions[0]), ("3", executions[1])])
    events = [backend.get(tag) for tag in ("1", "2", "3")]
    assert [call.id for call in events[0].tool_calls] == ids
    assert [event.tool_call_id for event in events[1:]] == ids
    assert replayable(events) == tuple(events)


def test_an_archived_reply_with_calls_without_ids_restores_from_a_snapshot():
    call = {"kind": "tool_call", "native": None, "id": "", "name": "run", "arguments": "{}"}
    archived = {**OLD_ROW, "id": "0123456789abcdef-rest", "parts": [call, dict(call)]}
    restored = LLMResponse.__restore_snapshot__(archived)
    assert [c.id for c in restored.tool_calls] == [
        "call_0123456789abcdef_0",
        "call_0123456789abcdef_1",
    ]
    assert archived["parts"][0]["id"] == ""  # the archive itself is not changed
