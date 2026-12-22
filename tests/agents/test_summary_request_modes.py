# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from unittest.mock import AsyncMock, patch

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.agents.summarization import copy_request_structure, summary_fork_active
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import Message, SummaryFailed
from nooa.runtime.middleware import LLMCallContext
from nooa.unifiedllm import CacheBoundary, FakeLLMClient, LLMResponse, LLMUsage, ToolCall


def all_event_ids(agent):
    return frozenset(event.id for event in agent.event_manager.values())


def test_copy_request_structure_detaches_mutable_data_only():
    response = LLMResponse(content="native")
    boundary = CacheBoundary()
    original = [{"content": [{"text": "parent"}]}, response, boundary]
    copied = copy_request_structure(original)
    copied[0]["content"][0]["text"] = "summary"
    assert original[0]["content"][0]["text"] == "parent"
    assert copied[1] is response and copied[2] is boundary


@pytest.mark.parametrize("placement", ["before", "after"])
@pytest.mark.parametrize("mutation", ["replace", "in_place"])
async def test_summary_middleware_edits_reach_dispatch_without_changing_parent(placement, mutation):
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    seen = []

    async def middleware(request, nxt):
        if summary_fork_active():
            seen.append("summary")
            if mutation == "replace":
                request.messages = [*request.messages, {"role": "user", "content": "summary-only"}]
                request.params = {**request.params, "temperature": 0.25}
            else:
                request.messages.append({"role": "user", "content": "summary-only"})
                request.params["temperature"] = 0.25
            request.messages[0]["content"][0]["text"] = "edited summary"
            request.params["extra_body"]["nested"] = "edited summary"
        else:
            seen.append("parent")
            request.messages.insert(0, {"role": "system", "content": [{"text": "policy"}]})
        return await nxt(request)

    if placement == "before":
        agent.event_manager.intercept("llm_call", middleware)
    TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1))
    if placement == "after":
        agent.event_manager.intercept("llm_call", middleware)
    agent.llm.acall = AsyncMock(return_value=LLMResponse(content="summary"))
    ctx = LLMCallContext(
        messages=[{"role": "user", "content": "facts"}],
        params={"extra_body": {"nested": "parent"}},
        client=agent.llm,
        event_ids=all_event_ids(agent),
    )

    async def dispatch(request):
        request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=100))
        return request

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        sent = agent.llm.acall.call_args
        assert seen == ["parent", "summary"]
        assert sent.args[0][-1]["content"] == "summary-only"
        assert sent.args[0][0]["content"][0]["text"] == "edited summary"
        assert sent.kwargs["temperature"] == 0.25
        assert sent.kwargs["extra_body"]["nested"] == "edited summary"
        assert ctx.messages[0]["content"][0]["text"] == "policy"
        assert len(ctx.messages) == 2
        assert ctx.params == {"extra_body": {"nested": "parent"}}
        assert sum(m["role"] == "system" for m in sent.args[0]) == 1
    finally:
        await agent.aclose()


@pytest.mark.parametrize("mode", ["default", "omits-source", "rewritten"])
async def test_summary_request_mode_preserves_prefix_or_uses_state(mode):
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=f"fact {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    summarizer.summarize = AsyncMock(return_value="independent")
    agent.llm.acall = AsyncMock(return_value=LLMResponse(content="cached"))
    prefix = [{"role": "user", "content": "facts"}, CacheBoundary()]
    params = {"tools": [{"name": "execute_python"}], "prompt_cache_key": "key"}
    ctx = LLMCallContext(
        messages=prefix,
        params=params,
        client=agent.llm,
        event_ids=frozenset() if mode == "omits-source" else all_event_ids(agent),
    )

    async def dispatch(request):
        if mode == "rewritten":
            # Rewrites keep the source events, as event_ids still claims them.
            request.messages = [{"role": "user", "content": "fact 0\nfact 1 (rewritten)"}]
        request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=100))
        return request

    try:
        result = await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        assert result.response.content == "parent"
        assert summarizer._pending_task.done()
        assert agent.event_manager.keys() == ["1", "2", "3"]
        if mode != "omits-source":
            messages = agent.llm.acall.call_args.args[0]
            assert messages[:-1] == ctx.messages
            # The first summary request keeps every parent setting.
            assert agent.llm.acall.call_args.kwargs == {**params, "output_model": None}
            assert len(ctx.messages) == (1 if mode == "rewritten" else 2)
            if mode == "rewritten":
                assert "fact 0" in str(messages) and "fact 1" in str(messages)
            summarizer.summarize.assert_not_awaited()
        else:
            agent.llm.acall.assert_not_awaited()
            assert "fact 0" in summarizer.summarize.call_args.args[0]
        summarizer._apply_pending_summary()
        assert agent.event_manager.keys() == ["1..2", "3"]
    finally:
        await agent.aclose()


async def test_cached_summary_never_executes_tools_or_collapses_on_tool_reply():
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=str(i)))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    agent.llm.acall = AsyncMock(
        return_value=LLMResponse(
            tool_calls=[
                ToolCall(id="tool", name="execute_python", arguments='{"code":"raise Exception()"}')
            ]
        )
    )
    ctx = LLMCallContext(messages=[], client=agent.llm, event_ids=all_event_ids(agent))

    async def dispatch(request):
        request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=100))
        return request

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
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


TOOLS = [{"type": "function", "name": "python_cell"}]


CLAUDE = "claude-opus-5.5"  # no model name changes the summary request


def cached_setup(replies, model=None):
    """An over-budget parent request that carries the source, so the summary reuses it."""
    agent = Agent(llm=FakeLLMClient())
    for i in range(3):
        agent.event_manager.add(Message(content=str(i)))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1, preserve_recent=1)
    )
    agent.llm.acall = AsyncMock(side_effect=replies)
    ctx = LLMCallContext(
        messages=[{"role": "user", "content": "parent"}],
        params={"tools": TOOLS, "tool_choice": "auto", **({"model": model} if model else {})},
        client=agent.llm,
        event_ids=all_event_ids(agent),
    )
    return agent, summarizer, ctx


async def parent_dispatch(request):
    request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=100))
    return request


LONG = "Task and user words: ... " + "kept detail; " * 20


async def test_codeact_v2_done_reply_becomes_the_summary_in_one_call():
    agent, summarizer, ctx = cached_setup(
        [LLMResponse(tool_calls=[python_cell(f"return_result(Done(message='''{LONG}'''))")])]
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == LONG
        agent.llm.acall.assert_awaited_once()
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "retry_reply,expected",
    [
        (LLMResponse(content="retried summary"), "retried summary"),
        (LLMResponse(tool_calls=[python_cell("print(1)")]), None),
    ],
)
async def test_rejected_tool_reply_retries_once_without_tool_calls(retry_reply, expected):
    agent, summarizer, ctx = cached_setup(
        [
            LLMResponse(tool_calls=[python_cell("print(states)\nreturn_result('s')")]),
            retry_reply,
        ],
        CLAUDE,
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == expected
        assert agent.llm.acall.await_count == 2
        first, second = agent.llm.acall.call_args_list
        assert first.args == second.args  # same messages: the cached prefix is reused
        assert first.kwargs["tool_choice"] == "auto"
        assert second.kwargs["tool_choice"] == "none"
        assert second.kwargs["tools"] == TOOLS
        assert ctx.params["tool_choice"] == "auto"  # parent request untouched
    finally:
        await agent.aclose()


@pytest.mark.parametrize("unusable", ["return_result('')", "return_result(42)"])
async def test_empty_or_non_string_final_answer_retries_without_tool_calls(unusable):
    agent, summarizer, ctx = cached_setup(
        [
            LLMResponse(tool_calls=[python_cell(unusable)]),
            LLMResponse(content="retried summary"),
        ],
        CLAUDE,
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert agent.llm.acall.await_count == 2
        assert agent.llm.acall.call_args_list[1].kwargs["tool_choice"] == "none"
        assert summarizer._failed_summaries == 0
    finally:
        await agent.aclose()


async def test_blank_text_reply_with_tools_retries_without_tool_calls():
    agent, summarizer, ctx = cached_setup(
        [LLMResponse(content="  "), LLMResponse(content="retried summary")], CLAUDE
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert agent.llm.acall.call_args_list[1].kwargs["tool_choice"] == "none"
    finally:
        await agent.aclose()


async def test_retry_follows_tools_that_middleware_added_and_sees_no_earlier_edits():
    agent, summarizer, ctx = cached_setup(
        [LLMResponse(tool_calls=[python_cell("print(1)")]), LLMResponse(content="retried")]
    )
    ctx.params = {}

    async def add_tools(request, nxt):
        if summary_fork_active():
            request.params = {**request.params, "tools": TOOLS}  # replaces the dict
            request.messages.append({"role": "user", "content": "appended"})  # in place
        return await nxt(request)

    agent.event_manager.intercept("llm_call", add_tools)
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried"
        first, second = agent.llm.acall.call_args_list
        assert first.args == second.args  # the retry starts from the unedited request
        assert sum(m.get("content") == "appended" for m in second.args[0]) == 1
        assert second.kwargs["tool_choice"] == "none"
    finally:
        await agent.aclose()


@pytest.mark.parametrize("model", [None, "gpt-6.1-sol", "openai/glm-5.3", CLAUDE])
async def test_first_summary_request_keeps_the_parents_tool_choice(model):
    """Nothing is known about the provider's cache yet, so no model name changes the request."""
    agent, summarizer, ctx = cached_setup([LLMResponse(content="the summary")], model)
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "the summary"
        agent.llm.acall.assert_awaited_once()
        sent = agent.llm.acall.call_args.kwargs
        assert sent["tool_choice"] == "auto"
        assert sent["tools"] == TOOLS
        assert summarizer._summary_tools_off is False
    finally:
        await agent.aclose()


def cell_reply(cached=None, total=1000):
    usage = None if cached is None else LLMUsage(input_tokens=total, cached_input_tokens=cached)
    return LLMResponse(tool_calls=[python_cell("print(1)")], usage=usage)


def text_reply(text, cached, total=1000):
    return LLMResponse(content=text, usage=LLMUsage(input_tokens=total, cached_input_tokens=cached))


async def summarize_once(agent, summarizer, ctx):
    """Run one parent call that summarizes, then drop its pending summary so the next can start."""
    summarizer._pending_task = None
    summarizer._pending_summary = None
    await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)


def sent_tool_choices(agent):
    return [c.kwargs["tool_choice"] for c in agent.llm.acall.call_args_list]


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
        # One wasted first answer, then later summaries go straight to "none".
        assert sent_tool_choices(agent) == ["auto", "none", "none"]
        assert ctx.params["tool_choice"] == "auto"  # parent request untouched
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
        assert sent_tool_choices(agent) == ["auto", "none", "auto"]
    finally:
        await agent.aclose()


async def test_a_low_reading_with_tool_calls_off_switches_back():
    """One odd reading cannot fix the choice for the run: every "none" request is measured."""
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
        assert sent_tool_choices(agent) == ["auto", "none", "none", "auto"]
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
        assert sent_tool_choices(agent) == ["auto", "none", "none"]
    finally:
        await agent.aclose()


async def test_no_cache_counts_keep_tool_calls_on_and_retry_each_time():
    """A provider without cache counts reads as "cache lost": the deliberate fallback."""
    agent, summarizer, ctx = cached_setup(
        [cell_reply(), LLMResponse(content="first"), cell_reply(), LLMResponse(content="second")]
    )
    try:
        await summarize_once(agent, summarizer, ctx)
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        assert summarizer._summary_tools_off is False
        assert sent_tool_choices(agent) == ["auto", "none", "auto", "none"]
    finally:
        await agent.aclose()


async def test_text_beside_a_cell_is_the_summary_when_tool_calls_were_off(caplog):
    """Some servers ignore tool_choice "none"; the text is kept, the cell never runs, and a warning is logged."""
    agent, summarizer, ctx = cached_setup(
        [
            LLMResponse(
                content="## Task and user words\nthe summary",
                tool_calls=[python_cell("print('Checkpoint complete.')")],
            )
        ]
    )
    summarizer._summary_tools_off = True
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "## Task and user words\nthe summary"
        assert any(
            r.levelname == "WARNING" and "tool_choice was none" in r.getMessage()
            for r in caplog.records
        )
        agent.llm.acall.assert_awaited_once()
        assert agent.llm.acall.call_args.kwargs["tool_choice"] == "none"
    finally:
        await agent.aclose()


async def test_text_beside_a_cell_retries_when_tool_calls_were_on():
    """With tools on, text next to a work cell is usually a preamble, not the summary."""
    agent, summarizer, ctx = cached_setup(
        [
            LLMResponse(content="Let me check one file.", tool_calls=[python_cell("print(1)")]),
            LLMResponse(content="retried summary"),
        ]
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert sent_tool_choices(agent) == ["auto", "none"]
    finally:
        await agent.aclose()


async def test_fork_pause_counts_only_calls_that_would_summarize():
    agent, summarizer, ctx = cached_setup([LLMResponse(content="summary")])
    summarizer.config = summarizer.config.model_copy(update={"preserve_recent": 10})
    summarizer._fork_pause = 1
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._fork_pause == 1  # nothing to summarize: the pause is kept
        summarizer.config = summarizer.config.model_copy(update={"preserve_recent": 1})
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._fork_pause == 0
        agent.llm.acall.assert_not_awaited()
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "code",
    ["return_result(" + "-" * 200_000 + "1)", "return_result(" + "+".join(["1"] * 100_000) + ")"],
)
def test_final_answer_too_deep_to_parse_is_not_a_literal(code):
    from nooa.agents.summarization import _literal_final_text

    assert _literal_final_text(code) is None


async def test_no_retry_when_the_first_request_already_disabled_tool_calls():
    agent, summarizer, ctx = cached_setup([LLMResponse(content=" "), LLMResponse(content="unused")])
    ctx.params = {"tools": TOOLS, "tool_choice": "none"}
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        agent.llm.acall.assert_awaited_once()
        assert summarizer._pending_summary is None
        assert summarizer._failed_summaries == 1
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

    agent = Agent(llm=FakeLLMClient())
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


async def test_text_beats_a_final_cell_value_when_tool_calls_were_off(caplog):
    """CodeRabbit #700: return_result("Checkpoint complete.") beside the real text must not replace it."""
    agent, summarizer, ctx = cached_setup(
        [
            LLMResponse(
                content="## Task and user words\\nthe summary",
                tool_calls=[python_cell("return_result('Checkpoint complete.')")],
            )
        ]
    )
    summarizer._summary_tools_off = True
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "## Task and user words\\nthe summary"
        assert any("tool_choice was none" in r.getMessage() for r in caplog.records)
        agent.llm.acall.assert_awaited_once()
    finally:
        await agent.aclose()


async def test_cache_learning_follows_tools_that_middleware_added():
    """Tools added by middleware count as offered: the share is learned and later summaries start with "none"."""
    agent, summarizer, ctx = cached_setup(
        [cell_reply(cached=990), text_reply("first", cached=950), text_reply("second", cached=950)]
    )
    ctx.params = {}

    async def add_tools(request, nxt):
        if summary_fork_active():
            request.params = {**request.params, "tools": TOOLS}
        return await nxt(request)

    agent.event_manager.intercept("llm_call", add_tools)
    try:
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._summary_tools_on_share == pytest.approx(0.99)
        assert summarizer._summary_tools_off is True
        await summarize_once(agent, summarizer, ctx)
        assert summarizer._pending_summary == "second"
        calls = agent.llm.acall.call_args_list
        assert [c.kwargs.get("tool_choice") for c in calls] == [None, "none", "none"]
    finally:
        await agent.aclose()


def test_checkpoint_limits_come_from_the_config():
    from nooa.agents.summarization import _summary_instruction

    agent = Agent(llm=FakeLLMClient())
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
            LLMResponse(tool_calls=[python_cell(short)]),
            LLMResponse(content="retried summary"),
        ],
        CLAUDE,
    )
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, parent_dispatch)
        assert summarizer._pending_summary == "retried summary"
        assert sent_tool_choices(agent) == ["auto", "none"]
    finally:
        await agent.aclose()


async def test_a_tools_on_reply_without_cache_counts_keeps_the_last_share():
    agent, summarizer, ctx = cached_setup(
        [
            text_reply("first", cached=990),
            LLMResponse(content="second", usage=LLMUsage(input_tokens=1000)),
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
