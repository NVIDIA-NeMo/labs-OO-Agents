# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every failed automatic summary leaves a durable SummaryFailed record of why."""

import json

import pytest
from pydantic import BaseModel

from nooa import Agent, strategy
from nooa.agents import TokenBudgetSummarizer
from nooa.config import CodeActConfig
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.context_view import is_model_visible
from nooa.errors import GenerationError
from nooa.events import Message, SummaryFailed
from nooa.llm import BadRequest, Input, InvalidOutput, LLMRequest, Output, Text, Tool, ToolCall
from nooa.llm import LLMResponse as CallResponse
from nooa.llm import LLMUsage as CallUsage
from nooa.llm.testing import fake_llm
from nooa.llm_types import LLMResponse, LLMUsage
from nooa.runtime.event_backend import InMemoryBackend
from nooa.runtime.middleware import LLMCallContext
from nooa.runtime.request_view import request_messages
from nooa.storage.sqlite import SQLiteEventBackend
from nooa.strategies.codeact import CodeActStrategy


class _NoArgs(BaseModel):
    pass


TOOLS = (Tool(name="python_cell", description="Run code.", parameters_model=_NoArgs),)


def cell(code, call_id="c", name="python_cell"):
    return ToolCall(id=call_id, name=name, arguments=json.dumps({"code": code}))


def failures(agent):
    return [event for event in agent.event_manager.values() if isinstance(event, SummaryFailed)]


def install(agent_messages=4):
    agent = Agent(llm=fake_llm())
    for index in range(agent_messages):
        agent.event_manager.add(Message(content=f"fact {index}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1)
    )
    return agent, summarizer


async def dispatch(request):
    """The parent call: an over-budget reply."""
    request.response = CallResponse(
        output=Output(parts=(Text(text="parent"),)),
        usage=CallUsage(input_tokens=1000),
        model_name="fake",
    )
    return request


def parent_ctx(agent, llm, *, tools=True, cached=True):
    """A parent call context; ``cached``: its request carries the whole history."""
    return LLMCallContext(
        agent=agent,
        runtime=agent.runtime,
        client=llm,
        request=LLMRequest(turns=(Input(parts=("parent",)),), tools=TOOLS if tools else ()),
        event_ids=(
            frozenset(event.id for event in agent.event_manager.values()) if cached else frozenset()
        ),
    )


async def run_cached(agent, summarizer, replies, *, tools=True):
    """One over-budget parent call whose request carries the whole history (cached path)."""
    llm = fake_llm(*replies)
    ctx = parent_ctx(agent, llm, tools=tools)
    await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
    summarizer._apply_pending_summary()
    return llm


async def test_length_cut_reply_records_finish_reason_and_usage():
    agent, summarizer = install()
    try:
        await run_cached(
            agent,
            summarizer,
            [
                LLMResponse(
                    content="partial",
                    finish_reason="length",
                    usage=LLMUsage(input_tokens=900, output_tokens=4096),
                )
            ],
        )
        [failure] = failures(agent)
        assert failure.path == "cached"
        assert failure.reason == "length"
        assert (failure.start_tag, failure.end_tag) == ("1", "3")
        assert failure.finish_reason == "length"
        assert (failure.input_tokens, failure.output_tokens) == (900, 4096)
        assert failure.content_chars == len("partial")
        assert failure.retried is False and failure.retry_outcome is None
        assert (failure.consecutive_failures, failure.pause_calls) == (1, 0)
        assert failure.exception_type == "nooa.llm.errors.OutputLimit"
        assert "OutputLimit" in failure.message
        assert not is_model_visible(failure)
    finally:
        await agent.aclose()


async def test_cell_reply_then_empty_retry_records_both_attempts():
    agent, summarizer = install()
    code = "print(states)\nreturn_result(Done(message='x'))  " + "#" * 400
    try:
        llm = await run_cached(
            agent,
            summarizer,
            [
                LLMResponse(tool_calls=[cell(code)], finish_reason="tool_calls"),
                LLMResponse(content="  ", usage=LLMUsage(input_tokens=10, output_tokens=1)),
            ],
        )
        assert [request.tool_use for request in llm.requests] == ["may", "must_not"]
        [failure] = failures(agent)
        assert failure.reason == "empty"
        assert failure.retried is True
        assert failure.first_reason == "tool_call"
        assert failure.retry_outcome == "empty"
        assert failure.content_chars == 2 and failure.output_tokens == 1
    finally:
        await agent.aclose()


async def test_cell_reply_then_tools_off_retry_records_tool_call_names_and_code_preview():
    agent, summarizer = install()
    code = "x = compute()\n" + "y" * 500
    try:
        await run_cached(
            agent,
            summarizer,
            [
                LLMResponse(tool_calls=[cell(code)], finish_reason="tool_calls"),
                LLMResponse(tool_calls=[cell(code)], finish_reason="tool_calls"),
            ],
        )
        [failure] = failures(agent)
        # The tools-off retry cannot call tools: its reply is empty, and the record
        # keeps the first answer's cell.
        assert failure.reason == "empty"
        assert (failure.retried, failure.first_reason, failure.retry_outcome) == (
            True,
            "tool_call",
            "empty",
        )
        from nooa._bounded_text import cut_text

        assert failure.tool_calls == [{"name": "python_cell", "arguments": cut_text(code, 200)}]
        assert "chars omitted; full output not kept" in failure.tool_calls[0]["arguments"]
        assert failure.message == "SummaryAttemptError: Summary must be nonempty text"
    finally:
        await agent.aclose()


async def test_empty_reply_without_tools_records_empty():
    agent, summarizer = install()
    try:
        await run_cached(agent, summarizer, [LLMResponse(content="")], tools=False)
        [failure] = failures(agent)
        assert (failure.reason, failure.retried, failure.content_chars) == ("empty", False, 0)
    finally:
        await agent.aclose()


async def test_client_exception_records_type_and_message_and_the_pause():
    agent, summarizer = install()
    try:
        await run_cached(agent, summarizer, [BadRequest("upstream 502 Bad Gateway")])
        agent.event_manager.add(Message(content="more work"))
        await run_cached(agent, summarizer, [BadRequest("upstream 502 Bad Gateway")])
        first, second = failures(agent)
        assert first.reason == second.reason == "exception"
        assert first.exception_type == "nooa.llm.errors.BadRequest"
        assert first.exception_message == "upstream 502 Bad Gateway"
        assert first.finish_reason is None and first.tool_calls == []
        assert (first.consecutive_failures, first.pause_calls) == (1, 0)
        assert (second.consecutive_failures, second.pause_calls) == (2, 2)
        assert summarizer._fork_pause == 2  # the pause logic is unchanged
    finally:
        await agent.aclose()


async def test_state_path_exception_and_length_are_recorded():
    agent, summarizer = install()
    cut = LLMResponse(content="cut", finish_reason="length", usage=LLMUsage(output_tokens=77))
    try:
        ctx = parent_ctx(agent, fake_llm(cut), tools=False, cached=False)
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        summarizer._apply_pending_summary()
        agent.event_manager.add(Message(content="more work"))
        ctx = parent_ctx(agent, fake_llm(BadRequest("read timed out")), tools=False, cached=False)
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        summarizer._apply_pending_summary()
        length, error = failures(agent)
        assert (length.path, length.reason, length.output_tokens) == ("state", "length", 77)
        assert (error.path, error.reason) == ("state", "exception")
        assert "read timed out" in (error.exception_message or "")
    finally:
        await agent.aclose()


@pytest.mark.parametrize("backend", ["memory", "sqlite"])
def test_summary_failed_round_trips_through_storage(backend, sqlite_conn):
    store = InMemoryBackend() if backend == "memory" else SQLiteEventBackend(sqlite_conn)
    event = SummaryFailed(
        start_tag="1",
        end_tag="9",
        path="cached",
        reason="tool_call",
        tool_calls=[{"name": "python_cell", "arguments": "x = 1"}],
        retried=True,
        first_reason="tool_call",
        retry_outcome="tool_call",
        consecutive_failures=3,
        pause_calls=4,
    )
    store.store("10", event)
    if backend == "sqlite":
        store = SQLiteEventBackend(sqlite_conn)
    loaded = store.get("10")
    assert type(loaded) is SummaryFailed
    assert loaded.model_dump(exclude={"tag"}) == event.model_dump(exclude={"tag"})


class Worker(Agent, llm=fake_llm()):
    @strategy(CodeActStrategy(config=CodeActConfig(max_retries=1, max_iterations=6)))
    async def task(self) -> str:
        """Do the task."""
        ...


def response(content="", calls=None, finish=None, tokens=50):
    return LLMResponse(
        content=content,
        tool_calls=calls or [],
        finish_reason=finish or ("tool_calls" if calls else "stop"),
        usage=LLMUsage(input_tokens=tokens, output_tokens=10),
    )


async def run_worker(summary_reply):
    """A CodeAct run whose third call goes over budget; returns the agent and every request."""
    script = [
        response(calls=[cell("a = 1", "c1", "execute_python")]),
        response(calls=[cell("b = 2", "c2", "execute_python")]),
        response(calls=[cell("c = 3", "c3", "execute_python")], tokens=5000),
        summary_reply,
        response(calls=[ToolCall(id="r", name="return_result", arguments='{"result": "ok"}')]),
        response("ok"),
    ]
    llm = fake_llm(*script)
    agent = Worker(llm=llm)
    TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1000, preserve_recent=2)
    )
    try:
        await agent.task()
    except GenerationError:
        pass
    sent = [str(request_messages(request.turns)) for request in llm.requests]
    return agent, sent


async def test_failure_record_never_reaches_a_prompt():
    agent, sent = await run_worker(response("", finish="length", tokens=5100))
    try:
        [failure] = failures(agent)
        assert failure.reason == "length"
        later = sent[4:]
        assert later, "the run continued after the failed summary"
        # The worker's module is shown in its context, so look for the record's own fields.
        for body in later:
            assert "consecutive_failures" not in body
            assert "Summary response did not complete" not in body
    finally:
        await agent.aclose()


def test_gym_records_failed_attempts_with_their_reason():
    pytest.importorskip("nooa_bench")
    from nooa_bench.gym import CompactionRecord, GymEpisode, _ToolHooks

    agent = Agent(llm=fake_llm())
    hooks = _ToolHooks([])
    hooks._watch(agent)
    agent.event_manager.add(
        SummaryFailed(
            start_tag="1",
            end_tag="5",
            path="state",
            reason="length",
            finish_reason="length",
            output_tokens=4096,
            consecutive_failures=2,
            pause_calls=2,
        )
    )
    [record] = hooks.compactions
    assert (record.outcome, record.trigger, record.summary, record.collapsed_tags) == (
        "failed",
        "automatic",
        None,
        [],
    )
    assert record.failure["reason"] == "length"
    assert record.failure["range"] == ["1", "5"]
    assert record.failure["output_tokens"] == 4096
    assert (record.failure["consecutive_failures"], record.failure["pause_calls"]) == (2, 2)
    hooks.close()

    episode = GymEpisode(
        output_items=[],
        conversation=[],
        model_calls=[],
        tool_calls=[],
        return_value=None,
        stop_reason="completed",
        compactions=[record, CompactionRecord("root", "automatic", "s", ["1"], 1.0)],
    )
    restored = GymEpisode.from_json(episode.to_json())
    assert restored == episode
    assert restored.compactions[1].outcome == "applied"
    assert restored.compactions[1].failure is None
    # A record written before outcome/failure existed still loads as an applied compaction.
    legacy = json.loads(episode.to_json())
    for item in legacy["compactions"]:
        del item["outcome"], item["failure"]
    old = GymEpisode.from_json(json.dumps(legacy))
    assert [c.outcome for c in old.compactions] == ["applied", "applied"]


async def test_empty_state_summary_keeps_response_usage():
    """A state summary that returns whitespace in structured output retains its response details."""
    agent, summarizer = install()
    raw = json.dumps({"value": "   "})
    reply = LLMResponse(content=raw, usage=LLMUsage(input_tokens=420, output_tokens=15))
    try:
        ctx = parent_ctx(agent, fake_llm(reply), tools=False, cached=False)
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        summarizer._apply_pending_summary()
        [failure] = failures(agent)
        # A completed nooa.llm reply has no finish reason: only a cut-off or refusal sets one.
        assert (failure.path, failure.reason, failure.finish_reason) == ("state", "empty", None)
        assert (failure.input_tokens, failure.output_tokens) == (420, 15)
        assert failure.content_chars == len(raw)
    finally:
        await agent.aclose()


async def test_invalid_state_summary_keeps_last_partial_response_details():
    agent, summarizer = install()
    raw = '{"unexpected": true}'
    invalid = InvalidOutput(
        "Invalid summary output",
        partial=CallResponse(
            output=Output(parts=(Text(text=raw), cell("print(1)"))),
            usage=CallUsage(input_tokens=420, output_tokens=15),
            model_name="fake",
        ),
    )
    try:
        # Predict consumes InvalidOutput and asks for a repair, which fails before a reply.
        llm = fake_llm(invalid, BadRequest("Repair request failed"))
        ctx = parent_ctx(agent, llm, tools=False, cached=False)
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        summarizer._apply_pending_summary()
        [failure] = failures(agent)
        assert len(llm.requests) == 2
        assert (failure.path, failure.reason, failure.finish_reason) == ("state", "exception", None)
        assert (failure.input_tokens, failure.output_tokens) == (420, 15)
        assert failure.content_chars == len(raw)
        assert failure.tool_calls == [{"name": "python_cell", "arguments": "print(1)"}]
    finally:
        await agent.aclose()


async def test_stale_summary_after_tools_off_retry_keeps_retry_metadata():
    """When a tools-off retry succeeds and is later discarded as stale, retry metadata survives."""
    agent, summarizer = install()
    good_summary = "Checkpoint: facts 0..2 recorded with enough length to apply cleanly."
    llm = fake_llm(
        LLMResponse(tool_calls=[cell("print(1)")], finish_reason="tool_calls"),
        LLMResponse(content=good_summary, usage=LLMUsage(input_tokens=50, output_tokens=20)),
    )
    ctx = parent_ctx(agent, llm)
    try:
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        # Mutate the source range before BeforeTurn applies the pending summary.
        agent.event_manager.collapse("1", "2", "agent collapsed early")
        summarizer._apply_pending_summary()
        [failure] = failures(agent)
        assert failure.reason == "stale"
        assert failure.retried is True
        assert failure.first_reason == "tool_call"
        assert failure.retry_outcome == "ok"
        assert failure.tool_calls == []
        # The discarded retry's usage survives on the stale record.
        assert (failure.finish_reason, failure.input_tokens, failure.output_tokens) == (
            None,
            50,
            20,
        )
        assert failure.content_chars == len(good_summary)
    finally:
        await agent.aclose()


async def test_stale_state_summary_keeps_response_usage():
    """A completed state summary discarded as stale keeps its response details."""
    agent, summarizer = install()
    raw = json.dumps({"value": "Checkpoint: facts 0..2 recorded with enough length."})
    reply = LLMResponse(content=raw, usage=LLMUsage(input_tokens=300, output_tokens=12))
    try:
        ctx = parent_ctx(agent, fake_llm(reply), tools=False, cached=False)
        await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
        await summarizer._pending_task
        agent.event_manager.collapse("1", "2", "agent collapsed early")
        summarizer._apply_pending_summary()
        [failure] = failures(agent)
        assert (failure.path, failure.reason) == ("state", "stale")
        assert (failure.finish_reason, failure.input_tokens, failure.output_tokens) == (
            None,
            300,
            12,
        )
        assert failure.content_chars == len(raw)
        assert summarizer._pending_response is None
    finally:
        await agent.aclose()


async def test_diagnostic_limits_follow_truncation_config_and_use_snapshot_markers():
    """SummaryFailed argument and message bounds come from effective(TruncationConfig)."""
    from nooa.config import TruncationConfig
    from nooa.config.effective import _current_truncation_config_var

    for field in (
        "summary_failure_argument_chars",
        "summary_failure_message_chars",
        "trace_event_text_chars",
    ):
        with pytest.raises(ValueError, match=field):
            TruncationConfig(**{field: 0})

    code = "START_CODE_" + "a" * 200 + "_END_CODE"
    err_text = "START_ERR_" + "b" * 200 + "_END_ERR"
    agent, summarizer = install()
    token = _current_truncation_config_var.set(
        TruncationConfig(summary_failure_argument_chars=40, summary_failure_message_chars=60)
    )
    try:
        await run_cached(
            agent,
            summarizer,
            [
                LLMResponse(tool_calls=[cell(code)], finish_reason="tool_calls"),
                LLMResponse(tool_calls=[cell(code)], finish_reason="tool_calls"),
            ],
        )
        agent.event_manager.add(Message(content="another"))
        await run_cached(agent, summarizer, [BadRequest(err_text)])
        arg_fail, err_fail = failures(agent)
        preview = arg_fail.tool_calls[0]["arguments"]
        assert preview.startswith("START_CODE_") and preview.endswith("_END_CODE")
        assert "chars omitted; full output not kept" in preview
        assert (err_fail.exception_message or "").startswith("START_ERR_")
        assert (err_fail.exception_message or "").endswith("_END_ERR")
        assert "chars omitted; full output not kept" in (err_fail.exception_message or "")
        assert "chars omitted; full output not kept" in err_fail.message
    finally:
        _current_truncation_config_var.reset(token)
        await agent.aclose()

    # None disables the cut and keeps the whole diagnostic text.
    agent2, summarizer2 = install()
    token = _current_truncation_config_var.set(
        TruncationConfig(summary_failure_argument_chars=None, summary_failure_message_chars=None)
    )
    try:
        await run_cached(
            agent2,
            summarizer2,
            [
                LLMResponse(tool_calls=[cell(code)], finish_reason="tool_calls"),
                LLMResponse(tool_calls=[cell(code)], finish_reason="tool_calls"),
            ],
        )
        [fail] = failures(agent2)
        assert fail.tool_calls[0]["arguments"] == code
    finally:
        _current_truncation_config_var.reset(token)
        await agent2.aclose()


async def test_deeply_nested_tool_arguments_never_block_tools_off_retry():
    """Overly nested JSON in tool arguments must not crash before the tools-off retry runs."""
    nested = "[" * 2000 + "]" * 2000
    bad_calls = [
        ToolCall(id="c1", name="python_cell", arguments=nested),
        ToolCall(id="c2", name="python_cell", arguments=nested),
    ]
    agent, summarizer = install()
    try:
        llm = await run_cached(
            agent,
            summarizer,
            [
                LLMResponse(tool_calls=bad_calls, finish_reason="tool_calls"),
                LLMResponse(content="Checkpoint: recovered via tools-off retry."),
            ],
        )
        assert len(llm.requests) == 2
        assert failures(agent) == []
    finally:
        await agent.aclose()
