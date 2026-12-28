# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compaction is visible in a trace: each summary call is an ``llm_call`` span marked
``nooa.llm.purpose=compaction``, and applied or failed compactions are span events."""

from __future__ import annotations

import json

import pytest
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from nooa import Agent, strategy
from nooa.agents import TokenBudgetSummarizer
from nooa.config import CodeActConfig
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.errors import GenerationError
from nooa.events import DebugTrace, Feedback, SummaryFailed
from nooa.runtime.hooks import LLMCallObservation, llm_call_purpose, set_hooks
from nooa.strategies.codeact import CodeActStrategy
from nooa.tracing._hooks_impl import OpenInferenceHooks
from nooa.unifiedllm import FakeLLMClient, LLMResponse, LLMUsage, ToolCall

SUMMARY = "**Summary:** a = 1 and b = 2 were set. " + "Details. " * 40


@pytest.fixture
def traced(monkeypatch):
    # Only this test's exporter: no auto-probed live exporter beside it.
    monkeypatch.setattr("nooa.agent._auto_tracing_attempted", True)
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    set_hooks(OpenInferenceHooks(tracer=provider.get_tracer("test")))
    try:
        yield exporter
    finally:
        set_hooks(None)
        exporter.clear()


class Worker(Agent, llm=FakeLLMClient()):
    @strategy(CodeActStrategy(config=CodeActConfig(max_retries=1, max_iterations=6)))
    async def task(self) -> str:
        """Do the task."""
        ...


class PatientWorker(Agent, llm=FakeLLMClient()):
    @strategy(CodeActStrategy(config=CodeActConfig(max_retries=5, max_iterations=8)))
    async def task(self) -> str:
        """Do the task."""
        ...


def cell(code, call_id):
    return ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))


def response(content="", calls=None, finish=None, tokens=50, output=10):
    return LLMResponse(
        content=content,
        tool_calls=calls or [],
        finish_reason=finish or ("tool_calls" if calls else "stop"),
        usage=LLMUsage(input_tokens=tokens, output_tokens=output),
    )


async def run_worker(summary_reply):
    """A CodeAct run whose third call goes over budget, so its next call is a summary."""
    script = [
        response(calls=[cell("a = 1", "c1")]),
        response(calls=[cell("b = 2", "c2")]),
        response(calls=[cell("c = 3", "c3")], tokens=5000),
        summary_reply,
        response(calls=[ToolCall(id="r", name="return_result", arguments='{"result": "ok"}')]),
        response("ok"),
    ]
    agent = Worker(llm=FakeLLMClient(scripted_responses=script))
    TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1000, preserve_recent=2)
    )
    try:
        await agent.task()
    except GenerationError:
        pass
    return agent


def compaction_calls(exporter):
    return [
        span
        for span in exporter.get_finished_spans()
        if span.name == "llm_call" and span.attributes.get("nooa.llm.purpose") == "compaction"
    ]


def span_events(exporter, name):
    return [
        (span, event)
        for span in exporter.get_finished_spans()
        for event in span.events
        if event.name == name
    ]


async def test_failed_compaction_is_an_llm_call_span_and_a_failure_event(traced):
    agent = await run_worker(response("cut", finish="length", tokens=5100, output=4096))
    try:
        [failure] = [e for e in agent.event_manager.values() if isinstance(e, SummaryFailed)]
        [call] = compaction_calls(traced)
        attrs = dict(call.attributes)
        assert attrs["agent.method"] == "summarize"
        assert attrs["nooa.llm.finish_reason"] == "length"
        assert attrs["gen_ai.usage.input_tokens"] == 5100
        assert attrs["gen_ai.usage.output_tokens"] == 4096
        assert attrs["nooa.llm.retry"] is False
        # Nested under the parent's generation, like the agent's own calls.
        generations = {
            s.context.span_id for s in traced.get_finished_spans() if s.name == "generation"
        }
        assert call.parent is not None and call.parent.span_id in generations
        # The agent's own turns stay marked as policy calls.
        policy = [
            s
            for s in traced.get_finished_spans()
            if s.name == "llm_call" and s.attributes.get("nooa.llm.purpose") == "policy"
        ]
        assert len(policy) >= 3

        [(_, event)] = span_events(traced, "nooa.compaction.failed")
        e = dict(event.attributes)
        assert e["nooa.compaction.reason"] == "length"
        assert e["nooa.compaction.finish_reason"] == "length"
        assert e["nooa.compaction.output_tokens"] == 4096
        assert e["nooa.compaction.path"] == failure.path
        assert (e["nooa.compaction.start_tag"], e["nooa.compaction.end_tag"]) == (
            failure.start_tag,
            failure.end_tag,
        )
        assert e["nooa.compaction.consecutive_failures"] == 1
        assert e["nooa.compaction.retried"] is False
        assert e["nooa.compaction.exception_type"].endswith("SummaryAttemptError")
        assert not span_events(traced, "nooa.compaction.applied")
    finally:
        await agent.aclose()


async def test_applied_compaction_is_an_llm_call_span_and_an_applied_event(traced):
    agent = await run_worker(response(SUMMARY, tokens=5100, output=300))
    try:
        [call] = compaction_calls(traced)
        attrs = dict(call.attributes)
        assert attrs["nooa.llm.success"] is True
        assert attrs["nooa.llm.finish_reason"] == "stop"
        assert attrs["gen_ai.usage.output_tokens"] == 300
        [(_, event)] = span_events(traced, "nooa.compaction.applied")
        e = dict(event.attributes)
        assert e["nooa.compaction.has_summary"] is True
        assert e["nooa.compaction.summary_chars"] == len(SUMMARY)
        assert e["nooa.compaction.collapsed_count"] > 0
        assert ".." in e["nooa.compaction.summary_tag"]
        assert not span_events(traced, "nooa.compaction.failed")
        # Summary text is not copied into the trace event.
        assert SUMMARY not in json.dumps({k: str(v) for k, v in e.items()})
    finally:
        await agent.aclose()


async def test_cell_answer_and_retry_are_two_compaction_calls(traced):
    code = "return_result('Checkpoint complete.')"
    script_reply = response(calls=[cell(code, "s1")], tokens=5100)
    agent = Worker(
        llm=FakeLLMClient(
            scripted_responses=[
                response(calls=[cell("a = 1", "c1")]),
                response(calls=[cell("b = 2", "c2")]),
                response(calls=[cell("c = 3", "c3")], tokens=5000),
                script_reply,
                response(SUMMARY, tokens=5100, output=200),
                response(
                    calls=[ToolCall(id="r", name="return_result", arguments='{"result": "ok"}')]
                ),
                response("ok"),
            ]
        )
    )
    TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1000, preserve_recent=2)
    )
    try:
        try:
            await agent.task()
        except GenerationError:
            pass
        first, retry = sorted(compaction_calls(traced), key=lambda s: s.start_time)
        assert first.attributes["nooa.llm.retry"] is False
        assert first.attributes["nooa.llm.tool_calls.count"] == 1
        assert retry.attributes["nooa.llm.retry"] is True
        assert retry.attributes["nooa.llm.tool_choice"] == "none"
        assert span_events(traced, "nooa.compaction.applied")
    finally:
        await agent.aclose()


async def test_errored_compaction_call_is_an_error_span_and_a_failure_event(traced):
    script = [
        response(calls=[cell("a = 1", "c1")]),
        response(calls=[cell("b = 2", "c2")]),
        response(calls=[cell("c = 3", "c3")], tokens=5000),
        response(calls=[ToolCall(id="r", name="return_result", arguments='{"result": "ok"}')]),
        response("ok"),
    ]
    llm = FakeLLMClient(scripted_responses=script)
    original = llm.acall
    calls = []

    async def fourth_call_fails(*args, **kwargs):
        calls.append(1)
        if len(calls) == 4:  # the summary request
            raise ConnectionError("upstream 502")
        return await original(*args, **kwargs)

    llm.acall = fourth_call_fails
    agent = Worker(llm=llm)
    TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=1000, preserve_recent=2)
    )
    try:
        try:
            await agent.task()
        except GenerationError:
            pass
        [call] = compaction_calls(traced)
        assert call.attributes["error.type"] == "ConnectionError"
        assert call.attributes["nooa.llm.success"] is False
        assert call.status.status_code.name == "ERROR"
        [(_, event)] = span_events(traced, "nooa.compaction.failed")
        assert event.attributes["nooa.compaction.reason"] == "exception"
        assert event.attributes["nooa.compaction.exception_type"] == "builtins.ConnectionError"
        assert event.attributes["nooa.compaction.exception_message"] == "upstream 502"
    finally:
        await agent.aclose()


def test_an_observation_reports_once_with_the_purpose_in_force(traced):
    agent = Agent(llm=FakeLLMClient())
    with llm_call_purpose("compaction"):
        observation = LLMCallObservation(agent=agent, method_name="summarize")
    observation.finish(exception_type="ConnectionError")
    observation.finish(exception_type="ignored")
    [span] = compaction_calls(traced)
    assert span.attributes["error.type"] == "ConnectionError"


async def test_output_limit_feedback_and_debug_trace_reach_the_trace(traced):
    agent = PatientWorker(
        llm=FakeLLMClient(
            scripted_responses=[
                response(calls=[cell("x = 1" * 10, "c1")], finish="length"),
                response(
                    calls=[ToolCall(id="r", name="return_result", arguments='{"result": "ok"}')]
                ),
                response("ok"),
            ]
        )
    )
    try:
        await agent.task()
        assert any(isinstance(e, DebugTrace) for e in agent.event_manager.values())
        assert any(isinstance(e, Feedback) for e in agent.event_manager.values())
        [(_, debug)] = span_events(traced, "nooa.debug")
        assert debug.attributes["nooa.event.content"].startswith("Truncated response")
        assert span_events(traced, "nooa.feedback")
    finally:
        await agent.aclose()


async def test_generation_error_is_recorded_on_the_generation_span(traced):
    agent = PatientWorker(
        llm=FakeLLMClient(
            scripted_responses=[
                response(calls=[cell("x", f"c{i}")], finish="length") for i in range(8)
            ]
        )
    )
    try:
        with pytest.raises(GenerationError):
            await agent.task()
        errored = [
            s
            for s in traced.get_finished_spans()
            if s.name == "generation" and s.attributes.get("error.type") == "OutputTokensExhausted"
        ]
        assert errored
        assert len(span_events(traced, "nooa.feedback")) >= 1
    finally:
        await agent.aclose()


def test_trace_event_text_uses_snapshot_and_truncation_config():
    from nooa.config import TruncationConfig
    from nooa.config.effective import _current_truncation_config_var

    long_content = "HEAD_DBG_" + "x" * 120 + "_TAIL_DBG"
    long_msg = "HEAD_MSG_" + "m" * 120 + "_TAIL_MSG"
    long_exc = "HEAD_EXC_" + "e" * 120 + "_TAIL_EXC"
    token = _current_truncation_config_var.set(TruncationConfig(trace_event_text_chars=40))
    try:
        name, dbg_attrs = DebugTrace(content=long_content)._trace_event()
        assert name == "nooa.debug"
        assert dbg_attrs["nooa.event.content"].startswith("HEAD_DBG_")
        assert dbg_attrs["nooa.event.content"].endswith("_TAIL_DBG")
        assert "chars omitted; full output not kept" in dbg_attrs["nooa.event.content"]
        assert dbg_attrs["nooa.event.content_chars"] == len(long_content)

        fname, fail_attrs = SummaryFailed(
            reason="exception", message=long_msg, exception_message=long_exc
        )._trace_event()
        assert fname == "nooa.compaction.failed"
        assert fail_attrs["nooa.compaction.message"].startswith("HEAD_MSG_")
        assert fail_attrs["nooa.compaction.message"].endswith("_TAIL_MSG")
        assert "chars omitted; full output not kept" in fail_attrs["nooa.compaction.message"]
        assert fail_attrs["nooa.compaction.message_chars"] == len(long_msg)
        assert fail_attrs["nooa.compaction.exception_message"].startswith("HEAD_EXC_")
        assert fail_attrs["nooa.compaction.exception_message"].endswith("_TAIL_EXC")
        assert (
            "chars omitted; full output not kept" in fail_attrs["nooa.compaction.exception_message"]
        )
        assert fail_attrs["nooa.compaction.exception_message_chars"] == len(long_exc)
    finally:
        _current_truncation_config_var.reset(token)

    token = _current_truncation_config_var.set(TruncationConfig(trace_event_text_chars=None))
    try:
        _, dbg_attrs = DebugTrace(content=long_content)._trace_event()
        assert dbg_attrs["nooa.event.content"] == long_content
    finally:
        _current_truncation_config_var.reset(token)
