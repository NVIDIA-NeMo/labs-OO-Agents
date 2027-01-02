# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import AsyncMock, patch

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.agents.summarization import summary_fork_active
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import Message, SummaryFailed
from nooa.llm import (
    CacheBoundary,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Text,
    Tool,
    ToolCall,
)
from nooa.llm.testing import fake_llm
from nooa.runtime.middleware import LLMCallContext


def all_event_ids(agent):
    return frozenset(event.id for event in agent.event_manager.values())


def parent_reply(text="parent"):
    return LLMResponse(
        output=Output(parts=(Text(text=text),)),
        usage=LLMUsage(input_tokens=100, output_tokens=1),
        model_name="fake",
    )


def execute_python(code: str) -> str:
    """Run code."""
    return code


@pytest.mark.parametrize("placement", ["before", "after"])
async def test_summary_middleware_edits_reach_dispatch_without_changing_parent(placement):
    agent = Agent(llm=fake_llm())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    seen = []

    async def middleware(call, nxt):
        turns = call.request.turns
        if summary_fork_active():
            seen.append("summary")
            turns = (*turns, Input(parts=("summary-only",)))
        else:
            seen.append("parent")
            turns = (Instructions(text="policy"), *turns)
        call.request = call.request.model_copy(update={"turns": turns})
        return await nxt(call)

    if placement == "before":
        agent.event_manager.intercept("llm_call", middleware)
    TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1))
    if placement == "after":
        agent.event_manager.intercept("llm_call", middleware)
    llm = fake_llm("summary")
    ctx = LLMCallContext(
        request=LLMRequest(turns=(Input(parts=("facts",)),)),
        client=llm,
        event_ids=all_event_ids(agent),
    )

    async def dispatch(call):
        call.response = parent_reply()
        return call

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        await agent._summarizers[0]._pending_task
        assert seen == ["parent", "summary"]
        (sent,) = llm.requests
        assert sent.turns[-1] == Input(parts=("summary-only",))
        assert sent.turns[0] == Instructions(text="policy")
        assert sum(isinstance(turn, Instructions) for turn in sent.turns) == 1
        # The summary fork's edits never reach the parent's request.
        assert ctx.request.turns == (Instructions(text="policy"), Input(parts=("facts",)))
    finally:
        await agent.aclose()


@pytest.mark.parametrize("mode", ["default", "omits-source", "rewritten"])
async def test_summary_request_mode_preserves_prefix_or_uses_state(mode):
    agent = Agent(llm=fake_llm())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    summarizer.summarize = AsyncMock(return_value="independent")
    llm = fake_llm("cached")
    tools = (Tool.from_callable(execute_python),)
    ctx = LLMCallContext(
        request=LLMRequest(
            turns=(Input(parts=("facts",)), CacheBoundary()), tools=tools, output_type=None
        ),
        client=llm,
        event_ids=frozenset() if mode == "omits-source" else all_event_ids(agent),
    )

    async def dispatch(call):
        if mode == "rewritten":
            # Rewrites keep the source events, as event_ids still claims them.
            call.request = call.request.model_copy(
                update={"turns": (Input(parts=("fact 0\nfact 1 (rewritten)",)),)}
            )
        call.response = parent_reply()
        return call

    try:
        result = await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        assert result.response.output.parts == (Text(text="parent"),)
        await summarizer._pending_task
        assert agent.event_manager.keys() == ["1", "2", "3"]
        if mode != "omits-source":
            (sent,) = llm.requests
            # The same prefix and tools (the cached prefix), plus the instruction.
            assert sent.turns[:-1] == ctx.request.turns
            assert sent.tools == ctx.request.tools
            assert sent.output_type is None
            # The first summary request lets the model call tools, as the parent did.
            assert sent.tool_use == "may"
            assert len(ctx.request.turns) == (1 if mode == "rewritten" else 2)
            if mode == "rewritten":
                assert "fact 0" in str(sent.turns) and "fact 1" in str(sent.turns)
            summarizer.summarize.assert_not_awaited()
        else:
            assert llm.requests == []
            assert "fact 0" in summarizer.summarize.call_args.args[0]
        summarizer._apply_pending_summary()
        assert agent.event_manager.keys() == ["1..2", "3"]
    finally:
        await agent.aclose()


async def test_cached_summary_never_executes_tools_or_collapses_on_tool_reply():
    agent = Agent(llm=fake_llm())
    for i in range(3):
        agent.event_manager.add(Message(content=str(i)))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    llm = fake_llm(
        Output(
            parts=(
                ToolCall(
                    id="tool", name="execute_python", arguments='{"code":"raise Exception()"}'
                ),
            )
        )
    )
    ctx = LLMCallContext(request=LLMRequest(turns=()), client=llm, event_ids=all_event_ids(agent))

    async def dispatch(call):
        call.response = parent_reply()
        return call

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        await summarizer._pending_task
        summarizer._apply_pending_summary()
        [tag] = [t for t, e in agent.event_manager.items() if isinstance(e, SummaryFailed)]
        assert agent.event_manager.keys() == ["1", "2", "3", tag]
        failure = agent.event_manager[tag]
        # The request offered no tools, so the tool_choice "none" retry could not help.
        assert (failure.reason, failure.path, failure.retried) == ("tool_call", "cached", False)
        assert failure.tool_calls == [{"name": "execute_python", "arguments": "raise Exception()"}]
    finally:
        await agent.aclose()


def python_cell(code):
    import json

    return ToolCall(id="c", name="python_cell", arguments=json.dumps({"code": code}))


@pytest.mark.parametrize(
    "code,expected",
    [
        ("return_result(Done(message='''## Summary\\nkept'''))", "## Summary\nkept"),
        ('return_result(Done(message="s", explanation="short"))', "s"),
        ('return_result(Done("s"))', "s"),
        ('return_result("s")', "s"),
        ('return_result(value="s")', "s"),
        ("print(states)\nreturn_result(Done(message='s'))", None),
        ("return_result(Done(message=summary))", None),
        ("return_result(Done(message=f'{x}'))", None),
        ("return_result(Done(message=open('f').read()))", None),
        ("return_result(Done(**kw))", None),
        ('return_result("s", extra=side_effect())', None),
        ('return_result(value="s", other="t")', None),
        ('return_result(Done(message="s", explanation=side_effect()))', None),
        ('return_result(Done(message="s", message="t"))', None),
        ("self.v.x = 1", None),
        ("return_result(", None),
        # Assign-then-return: the text is message, else the one name the answer uses.
        ("s = 'long'\nreturn_result(Done(message=s, explanation='e'))", "long"),
        ("s = 'long'\nreturn_result(Done(explanation='e', result=TaskResult(report=s)))", "long"),
        ("s = 'long'\nreturn_result(Done(message='', result=TaskResult(report=s)))", "long"),
        ("s = 'long'\nreturn_result(s)", "long"),
        ("s = 'long'\nreturn_result(Done(message='m', result=TaskResult(report=s)))", "long"),
        ("return_result(Done(message='done', explanation='a much longer status line'))", "done"),
        ("s = 'ab'\nreturn_result(Done(message='cd', result=TaskResult(report=s)))", None),
        ("s = 'a'\nt = 'b'\nreturn_result(Done(result=TaskResult(report=s, evidence=t)))", None),
        ("s = 'a'\ns = 'b'\nreturn_result(Done(message=s))", None),
        ("s = f'{x}'\nreturn_result(Done(message=s))", None),
        ("s = read()\nreturn_result(Done(message=s))", None),
        ("s: str = 'a'\nreturn_result(Done(message=s))", None),
        ("s = 'a'\nreturn_result(Done(message=s, result=make(report=s)))", None),
        ("s = 'a'\nreturn_result(Done(message=s, result=x.TaskResult(report=s)))", None),
        ("s = 'a'\nreturn_result(Done(message=s, result=TaskResult(*parts)))", None),
        ("s = 'a'\nreturn_result(Done(result=TaskResult(report=t)))", None),
        ("s = 'a'\nreturn_result(Done(message=s))\nprint(s)", None),
    ],
)
def test_codeact_v2_final_answer_is_parsed_never_executed(code, expected):
    from nooa.agents.summarization import _final_text_from_tool_calls

    assert _final_text_from_tool_calls([python_cell(code)]) == expected


def test_recorded_assign_then_return_cells_give_the_assigned_summary():
    """GPT-6-luna's summary answers from a SWE-bench Pro run (records 46, 106, 108)."""
    import ast
    import json
    from pathlib import Path

    from nooa.agents.summarization import _final_text_from_tool_calls

    cells = json.loads(
        (Path(__file__).parent / "data" / "codeact_v2_summary_cells.json").read_text()
    )
    assert [cell["record"] for cell in cells] == [46, 106, 108]
    for cell in cells:
        summary = ast.literal_eval(ast.parse(cell["code"]).body[0].value)
        assert len(summary) > 1000
        assert _final_text_from_tool_calls([python_cell(cell["code"])]) == summary


@pytest.mark.parametrize(
    ("code", "expected"),
    [
        # nano35-sft's first summary answer in SWE-bench Pro capture run 24454176.
        (
            "# Let me write the context checkpoint as plain text\n"
            'checkpoint = """CONTEXT CHECKPOINT (events 1-638) TASK: fix"""',
            "CONTEXT CHECKPOINT (events 1-638) TASK: fix",
        ),
        ("checkpoint = 'text'", "text"),
        ("checkpoint = 'a'\ns = 'b'", None),
        ("checkpoint = 'a'\nprint(checkpoint)", None),
        ("checkpoint = f'{x}'", None),
        ("checkpoint: str = 'a'", None),
        ("a = b = 'x'", None),
        ("x.checkpoint = 'a'", None),
        ("checkpoint = 1", None),
    ],
)
def test_codeact_v2_lone_string_assignment_is_the_answer(code, expected):
    from nooa.agents.summarization import _final_text_from_tool_calls

    assert _final_text_from_tool_calls([python_cell(code)]) == expected


def test_only_code_tools_and_single_calls_carry_a_final_answer():
    from nooa.agents.summarization import _final_text_from_tool_calls

    code = "return_result('s')"
    other = ToolCall(id="o", name="shell", arguments='{"code": "return_result(1)"}')
    assert _final_text_from_tool_calls([other]) is None
    assert _final_text_from_tool_calls([python_cell(code), python_cell(code)]) is None
    assert (
        _final_text_from_tool_calls([ToolCall(id="b", name="python_cell", arguments="{")]) is None
    )


def python_cell_tool(code: str) -> str:
    """Run code."""
    return code


TOOLS = (Tool.from_callable(python_cell_tool, name="python_cell"),)


CLAUDE = "claude-opus-5.5"  # no model name changes the summary request


def reply(text=None, calls=(), usage=None):
    parts = ((Text(text=text),) if text is not None else ()) + tuple(calls)
    return LLMResponse(output=Output(parts=parts), usage=usage, model_name="fake")


def cached_setup(replies, model=None):
    """An over-budget parent request that carries the source, so the summary reuses it."""
    agent = Agent(llm=fake_llm())
    for i in range(3):
        agent.event_manager.add(Message(content=str(i)))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    llm = fake_llm(*replies, **({"model": model} if model else {}))
    ctx = LLMCallContext(
        request=LLMRequest(turns=(Input(parts=("parent",)),), tools=TOOLS),
        client=llm,
        event_ids=all_event_ids(agent),
    )
    return agent, summarizer, ctx


async def parent_dispatch(call):
    call.response = parent_reply()
    return call


LONG = "Task and user words: ... " + "kept detail; " * 20


def sent(ctx):
    return ctx.client.requests


def sent_tool_uses(ctx):
    return [request.tool_use for request in sent(ctx)]


async def test_codeact_v2_done_reply_becomes_the_summary_in_one_call():
    agent, summarizer, ctx = cached_setup(
        [reply(calls=[python_cell(f"return_result(Done(message='''{LONG}'''))")])]
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == LONG
        assert len(sent(ctx)) == 1
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "retry_reply,expected",
    [
        (reply("retried summary"), "retried summary"),
        # Tool calls off and only a cell: the LLM refuses the reply (BadRequest).
        (reply(calls=[python_cell("print(1)")]), None),
    ],
)
async def test_rejected_tool_reply_retries_once_without_tool_calls(retry_reply, expected):
    agent, summarizer, ctx = cached_setup(
        [reply(calls=[python_cell("print(states)\nreturn_result('s')")]), retry_reply],
        CLAUDE,
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == expected
        first, second = sent(ctx)
        assert first.turns == second.turns  # same turns: the cached prefix is reused
        assert first.tool_use == "may"
        assert second.tool_use == "must_not"
        assert second.tools == TOOLS
        assert ctx.request.tool_use == "may"  # parent request untouched
    finally:
        await agent.aclose()


@pytest.mark.parametrize("unusable", ["return_result('')", "return_result(42)"])
async def test_empty_or_non_string_final_answer_retries_without_tool_calls(unusable):
    agent, summarizer, ctx = cached_setup(
        [reply(calls=[python_cell(unusable)]), reply("retried summary")], CLAUDE
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert sent_tool_uses(ctx) == ["may", "must_not"]
        assert summarizer._failed_summaries == 0
    finally:
        await agent.aclose()


async def test_blank_text_reply_with_tools_retries_without_tool_calls():
    agent, summarizer, ctx = cached_setup([reply("  "), reply("retried summary")], CLAUDE)
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert sent_tool_uses(ctx) == ["may", "must_not"]
    finally:
        await agent.aclose()


async def test_retry_follows_tools_that_middleware_added_and_sees_no_earlier_edits():
    agent, summarizer, ctx = cached_setup(
        [reply(calls=[python_cell("print(1)")]), reply("retried")]
    )
    ctx.request = ctx.request.model_copy(update={"tools": ()})

    async def add_tools(call, nxt):
        if summary_fork_active():
            turns = (*call.request.turns, Input(parts=("appended",)))
            call.request = call.request.model_copy(update={"tools": TOOLS, "turns": turns})
        return await nxt(call)

    agent.event_manager.intercept("llm_call", add_tools)
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried"
        first, second = sent(ctx)
        assert first.turns == second.turns  # the retry starts from the unedited request
        assert second.turns.count(Input(parts=("appended",))) == 1
        assert second.tool_use == "must_not"
    finally:
        await agent.aclose()


@pytest.mark.parametrize("model", [None, "gpt-6.1-sol", "openai/glm-5.3", CLAUDE])
async def test_first_summary_request_keeps_the_parents_tool_choice(model):
    """Nothing is known about the provider's cache yet, so no model name changes the request."""
    agent, summarizer, ctx = cached_setup([reply("the summary")], model)
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "the summary"
        (request,) = sent(ctx)
        assert request.tool_use == "may"
        assert request.tools == TOOLS
        assert summarizer._summary_tools_off is False
    finally:
        await agent.aclose()


def cell_reply(cached=None, total=1000):
    usage = None if cached is None else LLMUsage(input_tokens=total, cached_input_tokens=cached)
    return reply(calls=[python_cell("print(1)")], usage=usage)


def text_reply(text, cached, total=1000):
    return reply(text, usage=LLMUsage(input_tokens=total, cached_input_tokens=cached))


async def summarize_once(agent, summarizer, ctx):
    """Run one parent call that summarizes, then drop its pending summary so the next can start."""
    summarizer._pending_task = None
    summarizer._pending_summary = None
    await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)


async def test_a_cached_retry_turns_tool_calls_off_for_later_summaries():
    agent, summarizer, ctx = cached_setup(
        [cell_reply(cached=990), text_reply("first", cached=950), text_reply("second", cached=950)]
    )
    try:
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "first"
        assert summarizer._summary_tools_off is True
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        # One wasted first answer, then later summaries start with tool calls off.
        assert sent_tool_uses(ctx) == ["may", "must_not", "must_not"]
        assert ctx.request.tool_use == "may"  # parent request untouched
    finally:
        await agent.aclose()


async def test_an_uncached_retry_keeps_tool_calls_on():
    agent, summarizer, ctx = cached_setup(
        [cell_reply(cached=990), text_reply("first", cached=200), text_reply("second", cached=980)]
    )
    try:
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._summary_tools_off is False
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        assert sent_tool_uses(ctx) == ["may", "must_not", "may"]
    finally:
        await agent.aclose()


async def test_a_low_reading_with_tool_calls_off_switches_back():
    """One odd reading cannot fix the choice for the run: every tools-off request is measured."""
    agent, summarizer, ctx = cached_setup(
        [
            cell_reply(cached=990),
            text_reply("first", cached=950),
            text_reply("second", cached=100),
            text_reply("third", cached=990),
        ]
    )
    try:
        await summarize_once(agent, summarizer, ctx)
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._summary_tools_off is False
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "third"
        assert sent_tool_uses(ctx) == ["may", "must_not", "must_not", "may"]
    finally:
        await agent.aclose()


async def test_a_route_that_caches_less_of_every_request_still_turns_tool_calls_off():
    """GPT-6.2 Sol reads ~78% from cache with tools on or off: the shares are compared, not held to a fixed line."""
    agent, summarizer, ctx = cached_setup(
        [cell_reply(cached=780), text_reply("first", cached=790), text_reply("second", cached=770)]
    )
    try:
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._summary_tools_off is True
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        assert summarizer._summary_tools_off is True
        assert sent_tool_uses(ctx) == ["may", "must_not", "must_not"]
    finally:
        await agent.aclose()


async def test_no_cache_counts_keep_tool_calls_on_and_retry_each_time():
    """A provider without cache counts reads as "cache lost": the deliberate fallback."""
    agent, summarizer, ctx = cached_setup(
        [cell_reply(), reply("first"), cell_reply(), reply("second")]
    )
    try:
        await summarize_once(agent, summarizer, ctx)
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        assert summarizer._summary_tools_off is False
        assert sent_tool_uses(ctx) == ["may", "must_not", "may", "must_not"]
    finally:
        await agent.aclose()


async def test_text_beside_a_cell_is_the_summary_when_tool_calls_were_off():
    """Some models call a tool although tool calls are off; the text is kept and the cell never runs."""
    agent, summarizer, ctx = cached_setup(
        [
            reply(
                "## Task and user words\nthe summary",
                calls=[python_cell("print('Checkpoint complete.')")],
            )
        ]
    )
    summarizer._summary_tools_off = True
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "## Task and user words\nthe summary"
        assert sent_tool_uses(ctx) == ["must_not"]
    finally:
        await agent.aclose()


async def test_text_beside_a_cell_retries_when_tool_calls_were_on():
    """With tools on, text next to a work cell is usually a preamble, not the summary."""
    agent, summarizer, ctx = cached_setup(
        [
            reply("Let me check one file.", calls=[python_cell("print(1)")]),
            reply("retried summary"),
        ]
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert sent_tool_uses(ctx) == ["may", "must_not"]
    finally:
        await agent.aclose()


async def test_fork_pause_counts_only_calls_that_would_summarize():
    agent, summarizer, ctx = cached_setup([reply("summary")])
    summarizer.config = summarizer.config.model_copy(update={"preserve_recent": 10})
    summarizer._fork_pause = 1
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._fork_pause == 1  # nothing to summarize: the pause is kept
        summarizer.config = summarizer.config.model_copy(update={"preserve_recent": 1})
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._fork_pause == 0
        assert sent(ctx) == []
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "code",
    ["return_result(" + "-" * 200_000 + "1)", "return_result(" + "+".join(["1"] * 100_000) + ")"],
)
def test_final_answer_too_deep_to_parse_is_not_a_literal(code):
    from nooa.agents.summarization import _literal_final_text

    assert _literal_final_text(code) is None


@pytest.mark.parametrize("starts_with_tools", [True, False])
@pytest.mark.parametrize("final_text", ["recovered checkpoint", " "])
async def test_blank_tools_off_reply_gets_one_explicit_plain_text_retry(
    starts_with_tools, final_text
):
    replies = [reply(calls=[python_cell("print(1)")])] if starts_with_tools else []
    # A response with reasoning but no visible text is still blank. Never archive
    # that reasoning as a checkpoint; ask the model for a final answer instead.
    replies.extend([reply(calls=[Reasoning(text="private draft")]), reply(final_text)])
    agent, summarizer, ctx = cached_setup(replies)
    if not starts_with_tools:
        ctx.request = ctx.request.model_copy(update={"tool_use": "must_not"})
    try:
        original_events = tuple(agent.event_manager.values())
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert sent_tool_uses(ctx) == (["may"] if starts_with_tools else []) + [
            "must_not",
            "must_not",
        ]
        *_, blank, retry = sent(ctx)
        assert retry.turns[:-1] == blank.turns
        assert isinstance(retry.turns[-1], Input)
        assert "plain text only" in retry.turns[-1].parts[0]
        assert "private draft" not in str(retry.turns)
        assert retry.tools == blank.tools
        assert summarizer._pending_summary == (final_text if final_text.strip() else None)
        assert summarizer._failed_summaries == (0 if final_text.strip() else 1)
        assert tuple(agent.event_manager.values()) == original_events
    finally:
        await agent.aclose()


def test_summary_instruction_excludes_itself_from_quoted_messages() -> None:
    """The checkpoint instruction is a user message, so it must say not to quote it."""
    from nooa.agents.summarization import _summary_instruction

    text = _summary_instruction("1", "10", 1000)
    assert "This request is not one of those events: do not quote or summarize it." in text
    assert "reply with the checkpoint as plain text, nothing else" in text


@pytest.mark.parametrize("keep", [1, 2, 3, 4])
def test_the_cut_never_splits_a_tool_call_turn(keep):
    """A response stays with its tool calls and cell output, so replay still carries the source."""
    from nooa.context_blocks import ResultStatus
    from nooa.context_blocks.events import ToolCallEvent
    from nooa.events import PythonOutput
    from nooa.llm_types import LLMResponse as ResponseEvent

    agent = Agent(llm=fake_llm())
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=keep)
    )
    events = [Message(content="task")]
    for n in range(2):
        response = ResponseEvent(content="")
        events += [
            response,
            ToolCallEvent(
                tool_call_id=f"c{n}", name="python_cell", arguments={}, llm_response_id=response.id
            ),
            PythonOutput(
                tool_call_id=f"c{n}", execution_status=ResultStatus.COMPLETE, execution_count=n
            ),
        ]
    pairs = [(str(i), event) for i, event in enumerate(events)]
    chosen = {event_id for _, event_id in summarizer._select_source(pairs)}
    turns = [{e.id for e in events[i : i + 3]} for i in (1, 4)]
    for turn in turns:
        assert turn <= chosen or not (turn & chosen)


async def test_text_beats_a_final_cell_value_when_tool_calls_were_off():
    """return_result("Checkpoint complete.") beside the real text must not replace it."""
    agent, summarizer, ctx = cached_setup(
        [
            reply(
                "## Task and user words\\nthe summary",
                calls=[python_cell("return_result('Checkpoint complete.')")],
            )
        ]
    )
    summarizer._summary_tools_off = True
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "## Task and user words\\nthe summary"
        assert sent_tool_uses(ctx) == ["must_not"]
    finally:
        await agent.aclose()


async def test_cache_learning_follows_tools_that_middleware_added():
    """Tools added by middleware count as offered: the share is learned and later summaries start with tool calls off."""
    agent, summarizer, ctx = cached_setup(
        [cell_reply(cached=990), text_reply("first", cached=950), text_reply("second", cached=950)]
    )
    ctx.request = ctx.request.model_copy(update={"tools": ()})

    async def add_tools(call, nxt):
        if summary_fork_active():
            call.request = call.request.model_copy(update={"tools": TOOLS})
        return await nxt(call)

    agent.event_manager.intercept("llm_call", add_tools)
    try:
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._summary_tools_on_share == pytest.approx(0.99)
        assert summarizer._summary_tools_off is True
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        assert sent_tool_uses(ctx) == ["may", "must_not", "must_not"]
    finally:
        await agent.aclose()


def test_checkpoint_limits_come_from_the_config():
    from nooa.agents.summarization import _summary_instruction

    agent = Agent(llm=fake_llm())
    summarizer = TokenBudgetSummarizer.install(
        agent,
        config=TokenBudgetConfig(summary_window_fraction=0.5, quote_max_chars=1234),
    )
    with patch("nooa.agents.summarization.context_budget", return_value=777) as budget:
        assert summarizer._summary_budget_tokens(object()) == 777
    assert budget.call_args.args[1] == 0.5
    assert "about 1,234 characters" in _summary_instruction("1", "2", 10, 1234)
    with pytest.raises(ValueError):
        TokenBudgetConfig(summary_window_fraction=0)


@pytest.mark.parametrize(
    "short",
    ["return_result('Checkpoint complete.')", "return_result(Done(message='Done.'))"],
)
async def test_a_short_cell_answer_is_a_completion_signal_and_retries(short):
    """A one-line final value is not a checkpoint: it must not archive the events behind it."""
    agent, summarizer, ctx = cached_setup(
        [
            reply(calls=[python_cell(short)]),
            reply("retried summary"),
        ],
        CLAUDE,
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert sent_tool_uses(ctx) == ["may", "must_not"]
    finally:
        await agent.aclose()


async def test_a_tools_on_reply_without_cache_counts_keeps_the_last_share():
    agent, summarizer, ctx = cached_setup(
        [
            text_reply("first", cached=990),
            reply("second", usage=LLMUsage(input_tokens=1000)),
        ]
    )
    try:
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._summary_tools_on_share == pytest.approx(0.99)
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        assert summarizer._summary_tools_on_share == pytest.approx(0.99)
    finally:
        await agent.aclose()


def test_only_the_state_path_uses_the_checkpoint_prompt():
    """MethodSummarizer keeps the topic summary; TokenBudgetSummarizer writes checkpoints."""
    from nooa.agents.summarization import MethodSummarizer, SummarizationAgent

    base = SummarizationAgent.summarize.__doc__ or ""
    checkpoint = TokenBudgetSummarizer.summarize.__doc__ or ""
    assert MethodSummarizer.summarize.__doc__ == base
    assert "context checkpoint" not in base and "{target_chars}" in base
    assert "context checkpoint" in checkpoint
    assert "{" not in checkpoint  # parameters are named, not templated


@pytest.mark.parametrize("usage", [None, LLMUsage(output_tokens=1)])
async def test_an_unreported_input_count_uses_the_runtime_estimate(usage):
    from nooa.context_blocks.models import ContextWindowStats

    agent, summarizer, ctx = cached_setup([reply("the summary")])
    ctx = ctx.model_copy(update={"agent": agent, "runtime": agent.runtime})
    # The request just sent: 800 rendered chars, about 200 tokens at 4 chars per token.
    agent.runtime._last_context_stats = ContextWindowStats(
        context_blocks_count=1, events_count=3, context_blocks_chars=400, events_chars=400
    )
    assert agent.runtime.estimated_prompt_tokens == 200

    async def unreported(call):
        call.response = reply("parent", usage=usage)
        return call

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, unreported)
        assert summarizer._pending_summary == "the summary"
    finally:
        await agent.aclose()
