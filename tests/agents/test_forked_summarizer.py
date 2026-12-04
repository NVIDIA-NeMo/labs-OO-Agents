# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A summary forks the sent request, never the running agent or its tools."""

import asyncio
from unittest.mock import AsyncMock

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import BeforeTurn, Message
from nooa.runtime.middleware import LLMCallContext
from nooa.unifiedllm import CacheBoundary, FakeLLMClient, LLMResponse, LLMUsage, ToolCall


def test_install_requires_target_event_manager():
    _, summarizer, _ = setup()
    summarizer._uninstall()
    summarizer.target_event_manager = None
    with pytest.raises(ValueError, match="target_event_manager is None"):
        summarizer._install()


def response(text="summary", **kwargs):
    return LLMResponse(content=text, usage=LLMUsage(input_tokens=1000, output_tokens=5), **kwargs)


def setup():
    agent = Agent(llm=FakeLLMClient())
    for i in range(4):
        agent.event_manager.add(Message(content=f"fact {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1)
    )
    turn = response("old answer")
    boundary = CacheBoundary()
    ctx = LLMCallContext(
        agent=agent,
        runtime=agent.runtime,
        client=agent.llm,
        messages=[
            {"role": "system", "content": "stable"},
            turn,
            boundary,
            {"role": "user", "content": [{"type": "text", "text": "live=1"}]},
        ],
        params={
            "tools": [],
            "output_model": None,
            "tool_choice": "auto",
            "prompt_cache_key": "parent-shard",
            "extra_body": {"setting": "original"},
        },
    )
    return agent, summarizer, ctx


@pytest.mark.asyncio
async def test_fork_blocks_parent_and_is_applied_only_at_boundary():
    agent, summarizer, ctx = setup()
    entered, release = asyncio.Event(), asyncio.Event()
    seen = []

    async def summary_call(messages, **params):
        seen.append((messages, params))
        entered.set()
        await release.wait()
        return response()

    agent.llm.acall = summary_call
    parent = response("parent answer")

    async def core(request):
        request.response = parent
        return request

    parent_call = asyncio.create_task(agent.event_manager.run_middleware("llm_call", ctx, core))
    await asyncio.wait_for(entered.wait(), 1)
    assert not parent_call.done()
    assert summarizer._pending_task is not None
    assert not summarizer._pending_task.done()
    assert agent.event_manager.keys() == ["1", "2", "3", "4"]
    assert seen[0][0][1] is ctx.messages[1]
    assert seen[0][0][2] is ctx.messages[2]
    assert seen[0][1] == ctx.params
    assert seen[0][0][-1]["role"] == "user"
    assert "1" in seen[0][0][-1]["content"] and "3" in seen[0][0][-1]["content"]
    ctx.messages[-1]["content"][0]["text"] = "changed"
    ctx.params["extra_body"]["setting"] = "changed"
    assert seen[0][0][-2]["content"][0]["text"] == "live=1"
    assert seen[0][1]["extra_body"]["setting"] == "original"
    agent.event_manager.add(Message(content="new work"))
    release.set()
    result = await asyncio.wait_for(parent_call, 1)
    assert result.response is parent
    assert agent.event_manager.keys() == ["1", "2", "3", "4", "5"]
    agent.event_manager.add(
        BeforeTurn(
            method_name="reply", strategy="CodeActStrategy", generation_id="test", turn_number=2
        )
    )
    assert agent.event_manager.keys() == ["1..3", "4", "5"]
    assert agent.event_manager["1..3"].summary_text == "summary"
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_fork_runs_middleware_without_recursive_forks_or_parent_statistics():
    agent, summarizer, ctx = setup()
    agent.runtime._last_prompt_tokens_actual = 42
    visits = []

    async def policy(request, nxt):
        visits.append(request)
        return await nxt(request)

    agent.event_manager.intercept("llm_call", policy)
    agent.llm.acall = AsyncMock(return_value=response())

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert summarizer._pending_task is not None
    await summarizer._pending_task
    assert len(visits) == 2
    assert agent.llm.acall.await_count == 1
    assert agent.runtime.last_prompt_tokens_actual == 42
    assert len(agent.event_manager.keys()) == 4
    summarizer._uninstall()


@pytest.mark.asyncio
@pytest.mark.parametrize("problem", ["error", "tool", "empty", "stale"])
async def test_bad_or_stale_summary_never_collapses_history(problem, caplog):
    agent, summarizer, ctx = setup()
    summarizer.summarize = AsyncMock(side_effect=RuntimeError("standalone also failed"))
    if problem == "error":
        agent.llm.acall = AsyncMock(side_effect=RuntimeError("provider failed"))
    elif problem == "tool":
        agent.llm.acall = AsyncMock(
            return_value=response(
                "",
                tool_calls=[
                    ToolCall(
                        id="x", name="execute_python", arguments='{"code":"raise AssertionError"}'
                    )
                ],
            )
        )
    else:
        agent.llm.acall = AsyncMock(return_value=response("" if problem == "empty" else "summary"))

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert summarizer._pending_task is not None
    await summarizer._pending_task
    if problem == "stale":
        agent.event_manager.collapse("2", "3", "other summary")
    before = agent.event_manager.keys()
    summarizer._apply_pending_summary()
    assert agent.event_manager.keys() == before
    assert caplog.records
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_uninstall_cancels_fork_and_removes_middleware():
    agent, summarizer, ctx = setup()
    entered = asyncio.Event()

    async def wait(*args, **kwargs):
        entered.set()
        await asyncio.Event().wait()

    agent.llm.acall = wait

    async def core(request):
        request.response = response("parent")
        return request

    parent_call = asyncio.create_task(agent.event_manager.run_middleware("llm_call", ctx, core))
    await asyncio.wait_for(entered.wait(), 1)
    assert summarizer._pending_task is not None
    task = summarizer._pending_task
    summarizer._uninstall()
    with pytest.raises(asyncio.CancelledError):
        await task
    with pytest.raises(asyncio.CancelledError):
        await parent_call
    assert agent.event_manager._middleware["llm_call"] == []


@pytest.mark.asyncio
@pytest.mark.parametrize("result,valid", [("summary", True), (42, False), ("", False)])
async def test_return_result_is_read_as_data_never_executed(result, valid):
    import json

    agent, summarizer, ctx = setup()
    summarizer.summarize = AsyncMock(side_effect=RuntimeError("standalone also failed"))
    agent.llm.acall = AsyncMock(
        return_value=response(
            "",
            tool_calls=[
                ToolCall(id="r", name="return_result", arguments=json.dumps({"result": result}))
            ],
        )
    )

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    assert summarizer._pending_summary == ("summary" if valid else None)
    summarizer._uninstall()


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
        ("self.v.x = 1", None),
        ("return_result(", None),
    ],
)
def test_codeact_v2_final_answer_is_parsed_never_executed(code, expected):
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


@pytest.mark.asyncio
async def test_codeact_v2_done_reply_becomes_the_summary_in_one_call():
    agent, summarizer, ctx = setup()
    ctx.params["tools"] = [{"type": "function", "name": "python_cell"}]
    agent.llm.acall = AsyncMock(
        return_value=response(
            "", tool_calls=[python_cell("return_result(Done(message='''the summary'''))")]
        )
    )

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    assert summarizer._pending_summary == "the summary"
    agent.llm.acall.assert_awaited_once()
    await summarizer.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "retry_reply,expected",
    [
        (response("retried summary"), "retried summary"),
        (response("", tool_calls=[python_cell("print(1)")]), None),
    ],
)
async def test_rejected_tool_reply_retries_once_without_tool_calls(retry_reply, expected):
    agent, summarizer, ctx = setup()
    tools = [{"type": "function", "name": "python_cell"}]
    ctx.params["tools"] = tools
    agent.llm.acall = AsyncMock(
        side_effect=[
            response("", tool_calls=[python_cell("print(states)\nreturn_result('s')")]),
            retry_reply,
        ]
    )

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    assert summarizer._pending_summary == expected
    assert agent.llm.acall.await_count == 2
    first, second = agent.llm.acall.call_args_list
    assert first.args == second.args  # same messages: the cached prefix is reused
    assert first.kwargs["tool_choice"] == "auto"
    assert second.kwargs["tool_choice"] == "none"
    assert second.kwargs["tools"] == tools
    assert ctx.params["tool_choice"] == "auto"  # parent request untouched
    await summarizer.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("unusable", ["return_result('')", "return_result(42)"])
async def test_empty_or_non_string_final_answer_retries_without_tool_calls(unusable):
    agent, summarizer, ctx = setup()
    ctx.params["tools"] = [{"type": "function", "name": "python_cell"}]
    agent.llm.acall = AsyncMock(
        side_effect=[
            response("", tool_calls=[python_cell(unusable)]),
            response("retried summary"),
        ]
    )

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    assert summarizer._pending_summary == "retried summary"
    assert agent.llm.acall.await_count == 2
    assert agent.llm.acall.call_args_list[1].kwargs["tool_choice"] == "none"
    assert summarizer._failed_forks == 0
    await summarizer.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", ["history", "client"])
async def test_unavailable_fork_preserves_history_without_fallback(missing, caplog):
    agent, summarizer, ctx = setup()
    ctx.filtered_history = missing == "history"
    if missing == "client":
        ctx = ctx.model_copy(update={"client": None})
    summarizer.summarize = AsyncMock(return_value="standalone summary")
    agent.llm.acall = AsyncMock()

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert summarizer._pending_task is None
    summarizer.summarize.assert_not_awaited()
    agent.llm.acall.assert_not_awaited()
    assert "Skipping" in caplog.text
    assert agent.event_manager.keys() == ["1", "2", "3", "4"]
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_pending_summary_is_not_replaced_or_queued():
    agent, summarizer, ctx = setup()
    agent.llm.acall = AsyncMock(return_value=response())

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    task = summarizer._pending_task
    assert task.done()
    await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert summarizer._pending_task is task
    agent.llm.acall.assert_awaited_once()
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_install_does_not_change_parent_request_and_fork_uses_effective_client(monkeypatch):
    from nooa.runtime.actor import _current_llm_var, _current_method_var

    agent = Agent(llm=FakeLLMClient())
    effective = FakeLLMClient()
    for i in range(4):
        agent.event_manager.add(Message(content=f"fact {i}"))
    messages = [
        {"role": "system", "content": "stable"},
        CacheBoundary(),
        {"role": "user", "content": "live=1"},
    ]
    monkeypatch.setattr(agent.runtime, "_build_messages", AsyncMock(return_value=messages))
    calls = []

    async def call(messages, **kwargs):
        calls.append((list(messages), dict(kwargs)))
        return response("done")

    effective.acall = call

    async def work():
        pass

    llm_token = _current_llm_var.set(effective)
    method_token = _current_method_var.set(work)
    try:
        await agent.runtime.generate(tools=[], tool_choice="auto", temperature=0.3)
        summarizer = TokenBudgetSummarizer.install(
            agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1)
        )
        policy_params = []

        async def policy(ctx, nxt):
            policy_params.append(dict(ctx.params))
            return await nxt(ctx)

        agent.event_manager.intercept("llm_call", policy)
        await agent.runtime.generate(tools=[], tool_choice="auto", temperature=0.3)
        assert summarizer._pending_task is not None
        await summarizer._pending_task
        assert calls[0] == calls[1]
        assert calls[2][1] == calls[1][1]
        assert calls[2][0][:-1] == calls[1][0]
        assert calls[2][0][1] is calls[1][0][1]
        assert "prompt_cache_key" not in policy_params[0]
        assert policy_params[1]["prompt_cache_key"] == calls[0][1]["prompt_cache_key"]
        summarizer._uninstall()
    finally:
        _current_method_var.reset(method_token)
        _current_llm_var.reset(llm_token)


@pytest.mark.asyncio
async def test_fork_preparation_failure_does_not_fail_parent(caplog):
    agent, summarizer, ctx = setup()

    class Unreadable(dict):
        def items(self):
            raise TypeError("invalid message mapping")

    ctx.messages[0] = Unreadable(role="system", content="broken")

    async def core(request):
        request.response = response("parent answer")
        return request

    result = await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert result.response.content == "parent answer"
    assert summarizer._pending_task is None
    assert "fork" in caplog.text.lower()
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_fork_borrows_bound_tools_without_copying_their_owner():
    from nooa.unifiedllm import Tool

    agent, summarizer, ctx = setup()
    copies = []

    class Owner:
        def __deepcopy__(self, memo):
            copies.append(self)
            return Owner()

        def run(self, code: str) -> str:
            raise AssertionError("Never execute this tool")

    tool = Tool(name="run", callable=Owner().run, description="Run work")
    ctx.params["tools"] = [tool]
    agent.llm.acall = AsyncMock(return_value=response())

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    assert copies == []
    assert agent.llm.acall.call_args.kwargs["tools"][0] is tool
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_unusable_fork_has_no_standalone_fallback():
    agent, summarizer, ctx = setup()
    agent.llm.acall = AsyncMock(
        return_value=response(
            "",
            tool_calls=[
                ToolCall(id="r", name="return_result", arguments='{"result":{"reason":"done"}}')
            ],
        )
    )
    summarizer.summarize = AsyncMock(return_value="fallback summary")

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    assert summarizer._pending_summary is None
    summarizer.summarize.assert_not_awaited()
    agent.llm.acall.assert_awaited_once()
    summarizer._uninstall()


def test_model_switch_keeps_fork_subscription():
    from nooa.interactive import apply_model_limits

    agent = Agent(llm=FakeLLMClient())
    summarizer = TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig())
    apply_model_limits(agent)
    assert summarizer._unsub_llm is not None
    assert "reuse_parent_prefix" not in TokenBudgetConfig.model_fields
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_structured_parent_preserves_output_contract_without_mutating_parent():
    from pydantic import BaseModel

    agent, summarizer, ctx = setup()
    ctx.params["output_model"] = BaseModel
    agent.llm.acall = AsyncMock(return_value=response("summary"))
    summarizer.summarize = AsyncMock(side_effect=AssertionError("No standalone path"))

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    assert agent.llm.acall.call_args.kwargs["output_model"] is ctx.params["output_model"]
    assert ctx.params["output_model"] is BaseModel
    assert summarizer._pending_summary == "summary"
    summarizer.summarize.assert_not_awaited()
    await summarizer.aclose()


def test_separate_summary_client_is_rejected_before_install():
    agent = Agent(llm=FakeLLMClient())
    with pytest.raises(TypeError, match="parent"):
        TokenBudgetSummarizer.install(agent, llm=FakeLLMClient())
    assert not agent.event_manager._middleware.get("llm_call")


@pytest.mark.asyncio
@pytest.mark.parametrize("finish_reason", ["length", "error"])
async def test_repeated_failures_stop_spending_without_collapsing(caplog, finish_reason):
    agent, summarizer, ctx = setup()
    agent.llm.acall = AsyncMock(return_value=response("partial", finish_reason=finish_reason))

    async def core(request):
        request.response = response("parent")
        return request

    for _ in range(4):
        await agent.event_manager.run_middleware("llm_call", ctx, core)
        if summarizer._pending_task:
            await summarizer._pending_task
        summarizer._apply_pending_summary()
    assert agent.llm.acall.await_count == 2
    assert agent.event_manager.keys() == ["1", "2", "3", "4"]
    assert "paused for 2 eligible calls" in caplog.text
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_failed_forks_pause_then_resume_with_growing_pause(caplog):
    agent, summarizer, ctx = setup()
    agent.llm.acall = AsyncMock(
        side_effect=[response(""), response(""), response(""), response("ok")]
    )

    async def core(request):
        request.response = response("parent")
        return request

    forked = []
    for _ in range(10):
        before = agent.llm.acall.await_count
        await agent.event_manager.run_middleware("llm_call", ctx, core)
        forked.append(agent.llm.acall.await_count > before)
        if summarizer._pending_task:
            await summarizer._pending_task
            if forked[-1] and summarizer._pending_summary == "ok":
                break
            summarizer._apply_pending_summary()
    # Fail, fail, pause 2, fail, pause 4, then a successful summary.
    assert forked == [True, True, False, False, True, False, False, False, False, True]
    assert summarizer._pending_summary == "ok"
    assert summarizer._failed_forks == 0
    assert summarizer._unsub_llm is not None
    assert "paused for 4 eligible calls" in caplog.text
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_filtered_history_warns_once_and_never_uses_standalone(caplog):
    agent, summarizer, ctx = setup()
    ctx.filtered_history = True
    summarizer.summarize = AsyncMock()

    async def core(request):
        request.response = response("parent")
        return request

    for _ in range(3):
        await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert len([r for r in caplog.records if "filtered history" in r.message]) == 1
    summarizer.summarize.assert_not_awaited()
    await summarizer.aclose()


@pytest.mark.parametrize("class_filter", [False, True])
def test_known_history_filter_warns_at_install(class_filter, caplog):
    from nooa.runtime.event_query import EventQuery

    query = EventQuery.current_call()
    if class_filter:

        class FilteredAgent(Agent, event_query=query):
            pass

        agent = FilteredAgent(llm=FakeLLMClient())
    else:
        agent = Agent(llm=FakeLLMClient(), event_query=query)
    summarizer = TokenBudgetSummarizer.install(agent)
    assert "filtered history" in caplog.text
    assert summarizer._unsub_after is None
    summarizer._uninstall()


@pytest.mark.asyncio
async def test_success_resets_consecutive_failure_stop():
    agent, summarizer, ctx = setup()
    agent.llm.acall = AsyncMock(side_effect=[response(""), response("ok"), response("")])

    async def core(request):
        request.response = response("parent")
        return request

    for _ in range(3):
        await agent.event_manager.run_middleware("llm_call", ctx, core)
        await summarizer._pending_task
        summarizer._apply_pending_summary()
    assert agent.llm.acall.await_count == 3
    assert summarizer._unsub_llm is not None
    await summarizer.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "tokens,preserve,expected",
    [(1000, 1, True), (100, 1, False), (0, 1, False), (1000, 4, False), (1000, 0, True)],
)
async def test_trigger_uses_current_provider_usage_and_preserves_recent(tokens, preserve, expected):
    agent, summarizer, ctx = setup()
    summarizer.config = TokenBudgetConfig(max_tokens=100, preserve_recent=preserve)
    agent.runtime._last_prompt_tokens_actual = 1000000  # Stale count must not trigger.
    agent.llm.acall = AsyncMock(return_value=response("summary"))

    async def core(request):
        request.response = LLMResponse(content="parent", usage=LLMUsage(input_tokens=tokens))
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert (summarizer._pending_task is not None) is expected
    if expected:
        await summarizer._pending_task
        assert summarizer._pending_range == ("1", str(4 - preserve))
    await summarizer.aclose()


@pytest.mark.asyncio
async def test_aclose_cancels_summary_and_waiting_parent():
    agent, summarizer, ctx = setup()
    entered, cancelled = asyncio.Event(), asyncio.Event()

    async def wait(*args, **kwargs):
        entered.set()
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    agent.llm.acall = wait

    async def core(request):
        request.response = response("parent")
        return request

    parent_call = asyncio.create_task(agent.event_manager.run_middleware("llm_call", ctx, core))
    await asyncio.wait_for(entered.wait(), 1)
    try:
        await agent.aclose()
        with pytest.raises(asyncio.CancelledError):
            await parent_call
        assert cancelled.is_set()
        assert summarizer._pending_task is None
        assert agent.event_manager._middleware["llm_call"] == []
    finally:
        summarizer._uninstall()


@pytest.mark.asyncio
async def test_uninstall_removes_close_subscription():
    agent, summarizer, _ = setup()
    summarizer._uninstall()
    assert agent.event_manager._close_callbacks == []


@pytest.mark.asyncio
async def test_close_callbacks_are_awaited_once_in_reverse_order(caplog):
    agent = Agent(llm=FakeLLMClient())
    calls = []

    async def first():
        await asyncio.sleep(0)
        calls.append("first")

    async def broken():
        calls.append("broken")
        raise ValueError("cleanup failed")

    removed = AsyncMock()
    agent.event_manager.on_close(first)
    unsubscribe = agent.event_manager.on_close(removed)
    agent.event_manager.on_close(broken)
    unsubscribe()
    unsubscribe()
    await agent.aclose()
    await agent.aclose()
    assert calls == ["broken", "first"]
    removed.assert_not_awaited()
    assert "cleanup failed" in caplog.text


@pytest.mark.asyncio
async def test_append_only_fork_resists_middleware_prompt_and_tool_rewrites():
    agent, summarizer, ctx = setup()
    tool = object()
    ctx.params["tools"] = [tool]
    ctx.params["extra_body"]["tool_choice"] = "required"

    async def policy(request, nxt):
        if "Background memory compaction" in str(request.messages):
            request.messages[0]["content"] = "Replacement execution prompt"
            request = request.model_copy(update={"client": FakeLLMClient()})
            request.params.update(tools=[], tool_choice="required", output_model=str)
            request.params["extra_body"]["tool_choice"] = "required"
        return await nxt(request)

    agent.event_manager.intercept("llm_call", policy)
    agent.llm.acall = AsyncMock(return_value=response())

    async def core(request):
        request.response = response("parent")
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    await summarizer._pending_task
    args = agent.llm.acall.call_args
    assert args.args[0][:-1] == ctx.messages
    assert args.kwargs["tools"] == [tool]
    assert args.kwargs["tool_choice"] == "auto"
    assert args.kwargs["output_model"] is None
    assert args.kwargs["extra_body"]["tool_choice"] == "required"
    assert ctx.params["extra_body"]["tool_choice"] == "required"
    assert ctx.params["tool_choice"] == "auto"
    assert ctx.messages[0]["content"] == "stable"
    summarizer._uninstall()
