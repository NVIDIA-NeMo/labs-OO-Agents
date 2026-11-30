# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Python cell's output is shown as its tool result when no recursive call ran.

The output moves into the tool result of its call when it is the next block
the model sees after the call. A cell that ran a generation method of the same
agent has that method's events between its call and its output, and keeps the
receipt, with the output as its own message.
"""

import pytest

from nooa.context_blocks.events import ToolCallEvent, ToolResult
from nooa.context_blocks.formatter import MarkdownBlockFormatter, XMLBlockFormatter
from nooa.context_blocks.models import BlockMetadata, RenderedMessage, ResolvedBlock, Role
from nooa.context_blocks.renderers.cached import CachedBlockFormatter
from nooa.events import LLMResponse, PythonOutput, ResultStatus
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


def _call_block(call_id: str, turn: LLMResponse | None) -> ResolvedBlock:
    event = ToolCallEvent(
        tool_call_id=call_id,
        name="python_cell",
        arguments={"code": "work()"},
        llm_response_id=turn.id if turn is not None else None,
        result=ToolResult(tool_call_id=call_id, content=RECEIPT),
    )
    return ResolvedBlock(key=f"call_{call_id}", content="", role=Role.ASSISTANT, event=event)


def _output_block(
    call_id: str, tag: str, *, stdout: str = "42\n", value=None, images=None, formatter=None
) -> ResolvedBlock:
    event = PythonOutput(
        tool_call_id=call_id,
        execution_status=ResultStatus.COMPLETE,
        execution_count=1,
        stdout=stdout,
        value=value,
        images=images or [],
    )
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


def _one_cell() -> list[ResolvedBlock]:
    turn = _turn("c1")
    return [_turn_block(turn), _call_block("c1", turn), _output_block("c1", "7")]


@pytest.mark.parametrize("formatter_cls", [XMLBlockFormatter, MarkdownBlockFormatter])
def test_output_directly_after_its_call_becomes_the_tool_result(formatter_cls):
    messages = formatter_cls().format(_one_cell())
    shape = _shape(messages)
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL]
    assert "PythonOutput(" in shape[1][1]
    assert "42" in shape[1][1]
    assert RECEIPT not in shape[1][1]
    assert messages[-1].tool_call_id == "c1"


def test_the_event_tag_is_kept_in_xml():
    messages = XMLBlockFormatter().format(_one_cell())
    assert _shape(messages)[1][1].startswith('<sys tag="7">\nPythonOutput(')


def test_cached_formatter_moves_the_output_too():
    """Atom renders with CachedBlockFormatter, which has its own format()."""
    shape = _shape(CachedBlockFormatter().format(_one_cell()))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL]
    assert shape[1][1].startswith('<sys tag="7">\nPythonOutput(')


def _nested_blocks() -> list[ResolvedBlock]:
    outer = _turn("outer")
    inner = _turn("inner")
    later = _turn("later")
    return [
        _turn_block(outer),
        _call_block("outer", outer),
        # The nested generation method adds its events while the outer cell runs.
        _user_block("Task(prompt='plan')", "9"),
        _turn_block(inner),
        _call_block("inner", inner),
        _output_block("inner", "12", stdout="inner done\n"),
        # The outer cell finishes last.
        _output_block("outer", "13", stdout="outer done\n"),
        _turn_block(later),
        _call_block("later", later),
        _output_block("later", "16", stdout="later done\n"),
    ]


def test_cell_with_a_nested_generation_keeps_the_receipt():
    """Events between a call and its output mean a nested generation saw the receipt."""
    shape = _shape(XMLBlockFormatter().format(_nested_blocks()[:7]))
    assert [role for role, _ in shape] == [
        Role.ASSISTANT,
        Role.TOOL,  # outer: receipt stays
        Role.USER,  # nested task
        Role.ASSISTANT,
        Role.TOOL,  # inner: output moved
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


def test_output_with_images_is_not_moved():
    turn = _turn("c1")
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    messages = XMLBlockFormatter().format(
        [_turn_block(turn), _call_block("c1", turn), _output_block("c1", "7", images=[image])]
    )
    shape = _shape(messages)
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL, Role.USER]
    assert shape[1][1] == RECEIPT


def test_output_is_kept_when_its_call_is_not_rendered():
    """A linked call whose assistant turn is absent is not rendered; its output must stay."""
    turn = _turn("c1")
    messages = XMLBlockFormatter().format(
        [_call_block("c1", turn), _output_block("c1", "7")]  # turn block filtered out
    )
    shape = _shape(messages)
    assert [role for role, _ in shape] == [Role.USER]
    assert "42" in shape[0][1]


def test_prefill_cell_without_a_model_turn_gets_its_output():
    """A runtime-written prefill call has no LLMResponse; its output is moved too."""
    messages = XMLBlockFormatter().format(
        [_call_block("prefill_1", None), _output_block("prefill_1", "3", stdout="inputs\n")]
    )
    shape = _shape(messages)
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL]
    assert "inputs" in shape[1][1]


def test_two_cells_in_one_turn_each_get_their_own_output():
    turn = _turn("c1", "c2")
    messages = XMLBlockFormatter().format(
        [
            _turn_block(turn),
            _call_block("c1", turn),
            _output_block("c1", "7", stdout="first\n"),
            _call_block("c2", turn),
            _output_block("c2", "9", stdout="second\n"),
        ]
    )
    shape = _shape(messages)
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL, Role.TOOL]
    assert "first" in shape[1][1]
    assert "second" in shape[2][1]


@pytest.mark.parametrize("hidden_role", [Role.RUNTIME_EVENT, Role.METADATA])
def test_blocks_the_model_never_sees_do_not_block_the_move(hidden_role):
    """Tool activity, or an input admitted while a cell runs, is never shown to the model."""
    turn = _turn("c1")
    hidden = ResolvedBlock(key="event_8", content="hidden", role=hidden_role)
    messages = XMLBlockFormatter().format(
        [
            _turn_block(turn),
            _call_block("c1", turn),
            hidden,
            hidden.model_copy(update={"key": "event_9"}),
            _output_block("c1", "10", stdout="committed\n"),
        ]
    )
    visible = [m for m in messages if m.role in (Role.ASSISTANT, Role.TOOL, Role.USER)]
    assert [m.role for m in visible] == [Role.ASSISTANT, Role.TOOL]
    assert "committed" in (visible[1].content or "")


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


def test_a_reused_tool_call_id_keeps_each_output_with_its_own_call():
    """Providers may reuse tool-call ids; pairing is by call event, not by id."""
    first, second = _turn("c1"), _turn("c1")
    blocks = [
        _turn_block(first),
        _call_block("c1", first),
        _output_block("c1", "7", stdout="first\n"),
        _turn_block(second),
        _call_block("c1", second),
        _output_block("c1", "9", stdout="second\n"),
    ]
    earlier = _shape(XMLBlockFormatter().format(blocks[:3]))
    shape = _shape(XMLBlockFormatter().format(blocks))
    assert [role for role, _ in shape] == [Role.ASSISTANT, Role.TOOL, Role.ASSISTANT, Role.TOOL]
    assert "first" in shape[1][1]
    assert "second" in shape[3][1]
    assert shape[:2] == earlier
