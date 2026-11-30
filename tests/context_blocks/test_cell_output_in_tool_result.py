# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Python cell's output is shown as its tool result when no recursive call ran.

The strategy decides when it records the output (``_add_cell_output``): the
output is marked with ``result_of`` when nothing the model sees was recorded
since the call. A cell that ran a generation method of the same agent has that
method's events after its call, so its output is not marked and it keeps the
receipt. The formatters only follow the mark.
"""

from types import SimpleNamespace

import pytest

from nooa.context_blocks.events import ToolCallEvent, ToolResult
from nooa.context_blocks.formatter import MarkdownBlockFormatter, XMLBlockFormatter
from nooa.context_blocks.models import BlockMetadata, RenderedMessage, ResolvedBlock, Role
from nooa.context_blocks.renderers.cached import CachedBlockFormatter
from nooa.events import DebugTrace, LLMResponse, PythonOutput, ResultStatus
from nooa.runtime.event_manager import EventManager
from nooa.strategies.codeact import CodeActStrategy
from nooa.unifiedllm import ToolCall

RECEIPT = "status: accepted"


def _turn(*call_ids: str) -> LLMResponse:
    return LLMResponse(
        content="",
        tool_calls=tuple(
            ToolCall(id=call_id, name="python_cell", arguments='{"code":"work()"}')
            for call_id in call_ids
        ),
        finish_reason="tool_calls",
    )


def _turn_block(turn: LLMResponse) -> ResolvedBlock:
    return ResolvedBlock(key=f"turn_{turn.id}", content="", role=Role.ASSISTANT, event=turn)


def _call_event(call_id: str, turn: LLMResponse | None = None) -> ToolCallEvent:
    return ToolCallEvent(
        tool_call_id=call_id,
        name="python_cell",
        arguments={"code": "work()"},
        llm_response_id=turn.id if turn is not None else None,
        result=ToolResult(tool_call_id=call_id, content=RECEIPT),
    )


def _call_block(call_id: str, turn: LLMResponse | None) -> ResolvedBlock:
    return ResolvedBlock(
        key=f"call_{call_id}", content="", role=Role.ASSISTANT, event=_call_event(call_id, turn)
    )


def _output(call_id: str, *, stdout: str = "42\n", images=None) -> PythonOutput:
    return PythonOutput(
        tool_call_id=call_id,
        execution_status=ResultStatus.COMPLETE,
        execution_count=1,
        stdout=stdout,
        images=images or [],
    )


def _output_block(
    call: ResolvedBlock, tag: str, *, stdout: str = "42\n", marked: bool = True, formatter=None
) -> ResolvedBlock:
    """The output of *call*; ``marked`` is what the strategy sets when no receipt was seen."""
    event = _output(call.event.tool_call_id, stdout=stdout)
    if marked:
        event.result_of = call.event.id
    # render_context serializes event content with format_event before format().
    content = (formatter or XMLBlockFormatter()).format_event(event)
    return ResolvedBlock(
        key=f"event_{tag}",
        content=content,
        role=Role.USER,
        event=event,
        metadata=BlockMetadata(tag=tag),
    )


def _user_block(text: str, tag: str) -> ResolvedBlock:
    return ResolvedBlock(key=f"event_{tag}", content=text, role=Role.USER)


def _shape(messages: list[RenderedMessage]) -> list[tuple[Role, str]]:
    # CachedBlockFormatter adds an empty METADATA marker; only model turns matter here.
    shown = (Role.ASSISTANT, Role.TOOL, Role.USER)
    return [(m.role, m.content or "") for m in messages if m.role in shown]


def _one_cell(*, marked: bool = True) -> list[ResolvedBlock]:
    turn = _turn("c1")
    call = _call_block("c1", turn)
    return [_turn_block(turn), call, _output_block(call, "7", marked=marked)]


# -- The formatters follow the mark -------------------------------------------


@pytest.mark.parametrize("formatter_cls", [XMLBlockFormatter, MarkdownBlockFormatter])
def test_a_marked_output_becomes_the_tool_result(formatter_cls):
    messages = formatter_cls().format(_one_cell())
    shape = _shape(messages)
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL]
    assert "PythonOutput(" in shape[1][1]
    assert "42" in shape[1][1]
    assert RECEIPT not in shape[1][1]
    assert messages[-1].tool_call_id == "c1"


def test_the_mark_is_not_shown_to_the_model():
    assert "result_of" not in _shape(XMLBlockFormatter().format(_one_cell()))[1][1]


def test_the_event_tag_is_kept_in_xml():
    messages = XMLBlockFormatter().format(_one_cell())
    assert _shape(messages)[1][1].startswith('<sys tag="7">\nPythonOutput(')


def test_cached_formatter_follows_the_mark_too():
    """Atom renders with CachedBlockFormatter, which has its own format()."""
    shape = _shape(CachedBlockFormatter().format(_one_cell()))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL]
    assert shape[1][1].startswith('<sys tag="7">\nPythonOutput(')


@pytest.mark.parametrize("formatter_cls", [XMLBlockFormatter, CachedBlockFormatter])
def test_an_unmarked_output_keeps_the_receipt(formatter_cls):
    """Also how a session recorded before this change is rendered."""
    shape = _shape(formatter_cls().format(_one_cell(marked=False)))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL, Role.USER]
    assert shape[1][1] == RECEIPT
    assert shape[2][1].startswith('<sys tag="7">\nPythonOutput(')


def _nested_blocks() -> list[ResolvedBlock]:
    outer_turn, inner_turn, later_turn = _turn("outer"), _turn("inner"), _turn("later")
    outer = _call_block("outer", outer_turn)
    inner = _call_block("inner", inner_turn)
    later = _call_block("later", later_turn)
    return [
        _turn_block(outer_turn),
        outer,
        # The nested generation method adds its events while the outer cell runs.
        _user_block("Task(prompt='plan')", "9"),
        _turn_block(inner_turn),
        inner,
        _output_block(inner, "12", stdout="inner done\n"),
        # The outer cell finishes last; the strategy does not mark its output.
        _output_block(outer, "13", stdout="outer done\n", marked=False),
        _turn_block(later_turn),
        later,
        _output_block(later, "16", stdout="later done\n"),
    ]


def test_cell_with_a_nested_generation_keeps_the_receipt():
    shape = _shape(XMLBlockFormatter().format(_nested_blocks()[:7]))
    assert [role for role, _ in shape] == [
        Role.ASSISTANT,
        Role.TOOL,  # outer: receipt stays
        Role.USER,  # nested task
        Role.ASSISTANT,
        Role.TOOL,  # inner: output shown as the result
        Role.USER,  # outer output, as its own message
    ]
    assert shape[1][1] == RECEIPT
    assert "inner done" in shape[4][1]
    assert "outer done" in shape[5][1]


@pytest.mark.parametrize("formatter_cls", [XMLBlockFormatter, CachedBlockFormatter])
def test_each_request_extends_the_previous_one(formatter_cls):
    """Rendering a longer event list never rewrites what a shorter one produced."""
    formatter = formatter_cls()
    blocks = _nested_blocks()
    # Points at which a model request is built: during the nested generation (the
    # outer cell is still running), after the nested cell, after the outer cell,
    # and after the next cell.
    previous: list[tuple[Role, str]] = []
    for cut in [3, 6, 7, 10]:
        current = _shape(formatter.format(blocks[:cut]))
        assert current[: len(previous)] == previous
        previous = current


def test_output_is_kept_when_its_call_is_not_rendered():
    """A linked call whose assistant turn is absent is not rendered; its output must stay."""
    call = _call_block("c1", _turn("c1"))  # the turn block is filtered out
    shape = _shape(XMLBlockFormatter().format([call, _output_block(call, "7")]))
    assert [role for role, _ in shape] == [Role.USER]
    assert "42" in shape[0][1]


def test_prefill_cell_without_a_model_turn_gets_its_output():
    """A runtime-written prefill call has no LLMResponse; its output is shown the same way."""
    call = _call_block("prefill_1", None)
    shape = _shape(XMLBlockFormatter().format([call, _output_block(call, "3", stdout="inputs\n")]))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL]
    assert "inputs" in shape[1][1]


def test_two_cells_in_one_turn_each_get_their_own_output():
    turn = _turn("c1", "c2")
    first, second = _call_block("c1", turn), _call_block("c2", turn)
    messages = XMLBlockFormatter().format(
        [
            _turn_block(turn),
            first,
            _output_block(first, "7", stdout="first\n"),
            second,
            _output_block(second, "9", stdout="second\n"),
        ]
    )
    shape = _shape(messages)
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL, Role.TOOL]
    assert "first" in shape[1][1]
    assert "second" in shape[2][1]


def test_a_reused_tool_call_id_keeps_each_output_with_its_own_call():
    """Providers may reuse tool-call ids; the mark names the call event, not the id."""
    first_turn, second_turn = _turn("c1"), _turn("c1")
    first, second = _call_block("c1", first_turn), _call_block("c1", second_turn)
    blocks = [
        _turn_block(first_turn),
        first,
        _output_block(first, "7", stdout="first\n"),
        _turn_block(second_turn),
        second,
        _output_block(second, "9", stdout="second\n"),
    ]
    earlier = _shape(XMLBlockFormatter().format(blocks[:3]))
    shape = _shape(XMLBlockFormatter().format(blocks))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL, Role.ASSISTANT, Role.TOOL]
    assert "first" in shape[1][1]
    assert "second" in shape[3][1]
    assert shape[:2] == earlier


# -- The strategy sets the mark -----------------------------------------------


def _record(call: ToolCallEvent, *after: object, output: PythonOutput) -> PythonOutput:
    """Record *call*, the events *after* it, and its *output* the way the strategy does."""
    manager = EventManager()
    call_tag = manager.add(call)
    for event in after:
        manager.add(event)
    CodeActStrategy._add_cell_output(SimpleNamespace(event_manager=manager), call_tag, output)
    return manager.values()[-1]


def test_the_strategy_marks_an_output_that_directly_follows_its_call():
    call = _call_event("c1")
    assert _record(call, output=_output("c1")).result_of == call.id


def test_events_the_model_never_sees_do_not_prevent_the_mark():
    """An input admitted while the cell ran is recorded as metadata."""
    call = _call_event("c1")
    stored = _record(call, DebugTrace(content="input admitted"), output=_output("c1"))
    assert stored.result_of == call.id


def test_the_strategy_does_not_mark_after_a_nested_generation():
    """The nested method's events follow the call, so a request showed the receipt."""
    call = _call_event("outer")
    stored = _record(call, _turn("inner"), _call_event("inner"), output=_output("outer"))
    assert stored.result_of is None


def test_a_nested_call_that_reuses_the_tool_call_id_is_not_mistaken_for_the_cell():
    """A provider may give a nested call the same id as the enclosing cell's call."""
    call = _call_event("c1")
    stored = _record(call, _turn("c1"), _call_event("c1"), output=_output("c1"))
    assert stored.result_of is None


def test_the_strategy_does_not_mark_an_output_with_images():
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    assert _record(_call_event("c1"), output=_output("c1", images=[image])).result_of is None


# -- Above the formatter: the real event order of a nested generation ---------


async def test_codeact_nested_generation_keeps_the_outer_receipt():
    """A cell that calls a generation method of the same agent keeps its receipt.

    The inner method's events are recorded while the outer cell runs, so the
    outer output follows as a user message, while each inner cell's output is
    its own tool result.
    """
    import json

    from nooa import Agent, strategy
    from nooa.config import CodeActConfig
    from nooa.strategies.codeact_v2 import CodeActV2
    from nooa.unifiedllm import FakeLLMClient

    def cell(code: str, call_id: str) -> LLMResponse:
        return LLMResponse(
            content="",
            tool_calls=(
                ToolCall(id=call_id, name="python_cell", arguments=json.dumps({"code": code})),
            ),
            finish_reason="tool_calls",
        )

    llm = FakeLLMClient(
        scripted_responses=[
            cell("value = await self.inner()\nprint('outer saw', value)", "outer_1"),
            cell("print('inner printed')", "inner_1"),
            cell("return_result('inner value')", "inner_2"),
            cell("print('outer again')", "outer_2"),
            cell("return_result('done')", "outer_3"),
        ]
    )

    class NestedAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def outer(self) -> str:
            """Call inner() and finish."""
            ...

        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def inner(self) -> str:
            """Print something and return a value."""
            ...

    assert await NestedAgent().outer() == "done"

    messages = llm.calls[-1].messages
    tool_results = {m["tool_call_id"]: str(m["content"]) for m in messages if m["role"] == "tool"}
    user_texts = [str(m.get("content", "")) for m in messages if m["role"] == "user"]
    assert tool_results["outer_1"] == RECEIPT
    assert any("outer saw" in text and "PythonOutput(" in text for text in user_texts)
    assert "inner printed" in tool_results["inner_1"]
    assert "outer again" in tool_results["outer_2"]
    assert not any("inner printed" in text or "outer again" in text for text in user_texts)
