# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CodeActConfig(cell_output_as_tool_result=True)``: a cell's output is its tool result.

The strategy decides when it records the output: it marks the output
(``PythonOutput.result_of``) when the option is on and no model request has
seen the cell's receipt. The formatter follows the mark. Without a mark (the
option off, or a session stored before the option existed) the layout is the
receipt ``status: accepted`` followed by the output as a user message.
"""

import json
import sqlite3
from collections.abc import Mapping
from types import SimpleNamespace

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.context_blocks.events import ToolCallEvent, ToolResult
from nooa.context_blocks.formatter import (
    MarkdownBlockFormatter,
    OpenAIProviderFormatter,
    XMLBlockFormatter,
)
from nooa.context_blocks.models import BlockMetadata, ResolvedBlock, Role
from nooa.context_blocks.renderer import render_context
from nooa.events import DebugTrace, LLMResponse, PythonOutput, ResultStatus, Task
from nooa.llm_types import CacheBoundary
from nooa.runtime.event_manager import EventManager
from nooa.storage import SQLiteStorageManager
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.unifiedllm import FakeLLMClient, ToolCall

RECEIPT = "status: accepted"
IMAGE = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
STRATEGIES = [(CodeActStrategy, "execute_python"), (CodeActV2, "python_cell")]


# -- The formatter follows the mark --------------------------------------------


def _turn(*call_ids: str) -> LLMResponse:
    calls = tuple(ToolCall(id=i, name="python_cell", arguments="{}") for i in call_ids)
    return LLMResponse(content="", tool_calls=calls, finish_reason="tool_calls")


def _call(call_id: str, turn: LLMResponse | None) -> ToolCallEvent:
    return ToolCallEvent(
        tool_call_id=call_id,
        name="python_cell",
        arguments={},
        llm_response_id=turn.id if turn is not None else None,
        result=ToolResult(tool_call_id=call_id, content=RECEIPT),
    )


def _output(call_id: str, *, stdout: str = "42\n", images=()) -> PythonOutput:
    status = ResultStatus.COMPLETE
    return PythonOutput(
        tool_call_id=call_id,
        execution_status=status,
        execution_count=1,
        stdout=stdout,
        images=images,
    )


def _block(event, tag: str, formatter=None) -> ResolvedBlock:
    """A block as ``render_context`` builds it: an output's text is formatted first."""
    text = (formatter or XMLBlockFormatter()).format_event(event)
    content = text if isinstance(event, PythonOutput) else ""
    return ResolvedBlock(
        key=tag,
        content=content,
        role=event.event_role,
        event=event,
        metadata=BlockMetadata(tag=tag),
    )


def _cell(call_id: str, tag: int, *, marked: bool, stdout: str = "42\n", turn=None, formatter=None):
    """Blocks of one model-written cell: its turn, its call and its output."""
    turn = turn if turn is not None else _turn(call_id)
    call = _call(call_id, turn)
    output = _output(call_id, stdout=stdout)
    output.result_of = call.id if marked else None
    blocks = [_block(turn, str(tag)), _block(call, str(tag + 1))]
    return [*blocks, _block(output, str(tag + 2), formatter)]


def _shape(messages) -> list[tuple[Role, str]]:
    return [(m.role, m.content or "") for m in messages]


@pytest.mark.parametrize("formatter_cls", [XMLBlockFormatter, MarkdownBlockFormatter])
def test_marked_output_is_the_tool_result_with_the_text_of_the_user_message(formatter_cls):
    formatter = formatter_cls()
    before = _shape(formatter.format(_cell("c1", 6, marked=False, formatter=formatter)))
    after = _shape(formatter.format(_cell("c1", 6, marked=True, formatter=formatter)))
    assert [role for role, _ in before] == [Role.ASSISTANT, Role.TOOL, Role.USER]
    assert before[1][1] == RECEIPT
    assert after == [before[0], (Role.TOOL, before[2][1])]
    assert "PythonOutput(" in after[1][1] and "result_of" not in after[1][1]


def test_two_cells_of_one_turn_each_get_their_own_output():
    turn = _turn("c1", "c2")
    blocks = _cell("c1", 1, marked=True, stdout="first\n", turn=turn)
    blocks += _cell("c2", 4, marked=True, stdout="second\n", turn=turn)[1:]
    shape = _shape(XMLBlockFormatter().format(blocks))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL, Role.TOOL]
    assert "first" in shape[1][1] and "second" in shape[2][1]


def test_a_reused_tool_call_id_keeps_each_output_with_its_own_call():
    """Providers may reuse tool-call ids; the mark names the call event."""
    first = _cell("c1", 1, marked=True, stdout="first\n")
    blocks = first + _cell("c1", 4, marked=True, stdout="second\n")
    shape = _shape(XMLBlockFormatter().format(blocks))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL] * 2
    assert "first" in shape[1][1] and "second" in shape[3][1]
    assert shape[:2] == _shape(XMLBlockFormatter().format(first))


def test_output_stays_a_message_when_its_call_is_not_rendered():
    """A view that leaves the call out keeps the output; nothing is lost."""
    output_block = _cell("c1", 1, marked=True)[2]
    shape = _shape(XMLBlockFormatter().format([output_block]))
    assert [role for role, _ in shape] == [Role.USER]
    assert "42" in shape[0][1]


def test_a_call_without_a_turn_takes_its_marked_output_too():
    """A legacy or synthetic call (no LLMResponse) renders its result the same way."""
    call = _call("c1", None)
    output = _output("c1")
    output.result_of = call.id
    shape = _shape(XMLBlockFormatter().format([_block(call, "1"), _block(output, "2")]))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL]
    assert "42" in shape[1][1]


def test_a_marked_output_with_images_stays_a_message():
    """A tool message carries text only, so the images are not dropped."""
    blocks = _cell("c1", 1, marked=True)
    blocks[2].event.images = [IMAGE]
    messages = XMLBlockFormatter().format(blocks)
    assert [m.role for m in messages] == [Role.ASSISTANT, Role.TOOL, Role.USER]
    assert messages[1].content == RECEIPT and messages[2].images == [IMAGE]


SPLIT = [Role.ASSISTANT, Role.TOOL, Role.USER]


@pytest.mark.parametrize(("boundary_at", "roles"), [(2, SPLIT), (3, SPLIT[:2])])
def test_a_cache_boundary_between_call_and_output_keeps_the_default_layout(boundary_at, roles):
    """Each side of a view's CacheBoundary is formatted alone; the output is not moved across it."""
    turn = _turn("c1")
    call = _call("c1", turn)
    output = _output("c1")
    output.result_of = call.id
    items = [turn, call, output]
    items.insert(boundary_at, CacheBoundary())
    rendered = render_context(
        items, block_formatter=XMLBlockFormatter(), provider_formatter=OpenAIProviderFormatter()
    )
    shape = [(m.role, m.content or "") for m in rendered.messages if m.role is not Role.METADATA]
    assert [role for role, _ in shape] == roles
    assert (shape[1][1] == RECEIPT) is (roles == SPLIT)
    assert "42" in shape[-1][1]


# -- The strategy sets the mark -------------------------------------------------


def _record(*between, output: PythonOutput | None = None) -> tuple:
    """Record a call, the events ``between``, then its output as the strategy does."""
    manager = EventManager()
    call = _call("c1", None)
    call_tag = manager.add(call)
    for event in between:
        manager.add(event)
    strategy_ = CodeActStrategy(config=CodeActConfig(cell_output_as_tool_result=True))
    strategy_._add_cell_output(
        SimpleNamespace(event_manager=manager), call_tag, output or _output("c1")
    )
    return call, manager.values()[-1]


def test_the_strategy_marks_an_output_that_follows_its_call():
    call, stored = _record()
    assert stored.result_of == call.id


def test_events_hidden_from_the_model_do_not_prevent_the_mark():
    call, stored = _record(DebugTrace(content="recorded while the cell ran"))
    assert stored.result_of == call.id


def test_no_mark_after_an_event_the_model_saw():
    """A nested generation records its task after the call: a request saw the receipt."""
    assert _record(Task(prompt="nested"))[1].result_of is None


def test_no_mark_on_an_output_with_images():
    assert _record(output=_output("c1", images=[IMAGE]))[1].result_of is None


@pytest.mark.parametrize("first_marked", [True, False])
def test_a_later_cell_of_a_turn_is_marked_only_after_marked_outputs(first_marked):
    """A turn's results are shown together; an earlier output that stayed a message stays first."""
    manager = EventManager()
    turn = _turn("c1", "c2")
    first, second = _call("c1", turn), _call("c2", turn)
    first_output = _output("c1")
    first_output.result_of = first.id if first_marked else None
    for event in (turn, first, first_output):
        manager.add(event)
    tag = manager.add(second)
    strategy_ = CodeActStrategy(config=CodeActConfig(cell_output_as_tool_result=True))
    strategy_._add_cell_output(SimpleNamespace(event_manager=manager), tag, _output("c2"))
    assert manager.values()[-1].result_of == (second.id if first_marked else None)


# -- Rendered chat requests -----------------------------------------------------


def _code(code: str, call_id: str, tool: str, *more: tuple[str, str]) -> LLMResponse:
    """A turn that calls the Python tool with ``code``, then with each (code, id) in ``more``."""
    cells = [(code, call_id), *more]
    calls = [ToolCall(id=i, name=tool, arguments=json.dumps({"code": c})) for c, i in cells]
    return LLMResponse(content="", tool_calls=calls, finish_reason="tool_calls")


def _requests(llm: FakeLLMClient) -> list[list[dict]]:
    return [[dict(m) for m in call.messages if isinstance(m, Mapping)] for call in llm.calls]


def _tool_text(request: list[dict], call_id: str) -> str:
    return next(str(m["content"]) for m in request if m.get("tool_call_id") == call_id)


def _user_outputs(request: list[dict]) -> list[str]:
    texts = [str(m["content"]) for m in request if m["role"] == "user"]
    return [text for text in texts if "PythonOutput(" in text]


def _agent(llm, strategy_cls, *, on: bool, **config):
    class CellAgent(Agent, llm=llm):
        @strategy(strategy_cls(config=CodeActConfig(cell_output_as_tool_result=on, **config)))
        async def solve(self, question: str) -> str:
            """Answer the question."""
            ...

    return CellAgent


@pytest.mark.parametrize(("strategy_cls", "tool"), STRATEGIES)
@pytest.mark.parametrize("on", [False, True])
async def test_requests_with_the_option_off_and_on(strategy_cls, tool, on):
    llm = FakeLLMClient(
        [
            _code("print('first cell')", "c1", tool, ("raise ValueError('second')", "c2")),
            _code("", "c3", tool),  # empty code
            _code("print('fourth'); return_result(None)", "c4", tool),  # invalid value
            _code("return 'done'", "c5", tool),  # explicit return completes the call
            _code("return_result('again')", "c6", tool),
        ]
    )
    agent = _agent(llm, strategy_cls, on=on)()
    assert await agent.solve("why?") == "done"
    assert await agent.solve("again?") == "again"  # its request shows the first call's cells

    last = _requests(llm)[-1]
    error = "status: error"
    cells = {  # receipt with the option off, and text the cell's output carries
        "c1": (RECEIPT, ("first cell",)),
        "c2": (RECEIPT, ("ValueError", "second")),
        "c3": (error, ("empty code provided",)),
        "c4": (error, ("fourth", "return_result validation error")),
        "c5": (RECEIPT, ("done",)),
    }
    for call_id, (receipt, payload) in cells.items():
        in_user = [t for t in _user_outputs(last) if f"tool_call_id='{call_id}'" in t]
        if on:
            shown = _tool_text(last, call_id)
            assert f"tool_call_id='{call_id}'" in shown and not in_user
        else:
            assert _tool_text(last, call_id) == receipt and len(in_user) == 1
            shown = in_user[0]
        assert all(text in shown for text in payload), (call_id, shown)
    # Prefill cells are written by the harness and show the inputs: they keep today's layout.
    prefill_ids = [m["tool_call_id"] for m in last if m.get("tool_call_id", "")[:8] == "prefill_"]
    assert len(prefill_ids) == 2
    for prefill_id in prefill_ids:
        assert _tool_text(last, prefill_id) == RECEIPT
        assert any(f"tool_call_id='{prefill_id}'" in text for text in _user_outputs(last))


@pytest.mark.parametrize(("strategy_cls", "tool"), STRATEGIES)
@pytest.mark.parametrize("plain_cell_after", [False, True])
async def test_nested_generation_keeps_the_outer_receipt(strategy_cls, tool, plain_cell_after):
    """The inner method's requests saw the outer receipt, so it stays and requests only grow."""
    plain = [("1", "o1b")] if plain_cell_after else []
    llm = FakeLLMClient(
        [
            _code("v = await self.inner()\nprint('outer saw', v)", "o1", tool, *plain),
            _code("print('inner printed')", "i1", tool),
            _code("return_result('inner value')", "i2", tool),
            _code("print('outer again')", "o2", tool),
            _code("return_result('done')", "o3", tool),
        ]
    )
    config = CodeActConfig(cell_output_as_tool_result=True, prefill=None)

    class NestedAgent(Agent, llm=llm):
        @strategy(strategy_cls(config=config))
        async def outer(self) -> str:
            """Call inner() and finish."""
            ...

        @strategy(strategy_cls(config=config))
        async def inner(self) -> str:
            """Print something and return a value."""
            ...

    assert await NestedAgent().outer() == "done"

    requests = _requests(llm)
    last = requests[-1]
    assert _tool_text(last, "o1") == RECEIPT
    assert "inner printed" in _tool_text(last, "i1")
    assert "outer again" in _tool_text(last, "o2")
    assert not any("inner printed" in t or "outer again" in t for t in _user_outputs(last))
    outer_outputs = [t for t in _user_outputs(last) if "tool_call_id='o1" in t]
    assert "outer saw" in outer_outputs[0]
    if plain_cell_after:
        # A later cell of the same turn keeps its receipt, so its output stays after o1's.
        assert _tool_text(last, "o1b") == RECEIPT
        assert "tool_call_id='o1b'" in outer_outputs[1]
    else:
        # Each request extends the one before (the system prompt names the running method).
        # (A turn whose cells have not all run is left out of the nested requests.)
        for earlier, later in zip(requests, requests[1:], strict=False):
            assert later[1 : len(earlier)] == earlier[1:]


@pytest.mark.parametrize(("strategy_cls", "tool"), STRATEGIES)
async def test_output_with_an_image_keeps_todays_layout(strategy_cls, tool):
    llm = FakeLLMClient(
        [
            _code("show(Image.from_bytes(b'png', media_type='image/png'))", "c1", tool),
            _code("return_result('done')", "c2", tool),
        ],
        media_inputs=["image"],
    )
    assert await _agent(llm, strategy_cls, on=True, prefill=None)().solve("look") == "done"

    last = _requests(llm)[-1]
    assert _tool_text(last, "c1") == RECEIPT
    image_message = next(m for m in last if m["role"] == "user" and isinstance(m["content"], tuple))
    assert any(part["type"] == "image_url" for part in image_message["content"])


@pytest.mark.parametrize(("first_on", "then_on"), [(True, False), (False, True)])
async def test_a_stored_session_renders_as_it_was_recorded(tmp_path, first_on, then_on):
    """The mark is stored with the event: reopening with the other setting changes nothing.

    With the option off first, the stored rows lose the ``result_of`` key, as rows
    written before the field existed.
    """
    llm = FakeLLMClient(
        [
            _code("print('stored cell')", "s1", "execute_python"),
            _code("return_result('first')", "s2", "execute_python"),
            _code("return_result('second')", "s3", "execute_python"),
        ]
    )
    path = tmp_path / "session.db"
    storage = SQLiteStorageManager(path)
    try:
        agent = _agent(llm, CodeActStrategy, on=first_on, prefill=None)(storage=storage)
        assert await agent.solve("first?") == "first"
    finally:
        storage.close()
    if not first_on:
        with sqlite3.connect(path) as conn:
            conn.execute("UPDATE events SET data = json_remove(data, '$.result_of')")
            stored = [row[0] for row in conn.execute("SELECT data FROM events")]
        assert any("stored cell" in data for data in stored)
        assert not any("result_of" in data for data in stored)
    reopened = SQLiteStorageManager(path)
    try:
        agent = _agent(llm, CodeActStrategy, on=then_on, prefill=None)(storage=reopened)
        assert await agent.solve("second?") == "second"
    finally:
        reopened.close()

    during, after = _requests(llm)[1], _requests(llm)[2]
    assert _tool_text(after, "s1") == _tool_text(during, "s1")
    assert ("stored cell" in _tool_text(after, "s1")) is first_on
    assert any("stored cell" in text for text in _user_outputs(after)) is not first_on
