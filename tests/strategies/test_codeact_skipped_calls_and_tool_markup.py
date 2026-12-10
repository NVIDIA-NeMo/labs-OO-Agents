# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CodeAct: calls after a failed or finishing call get results; text-only
replies that wrote a tool call as text are told so."""

import json
from collections.abc import Mapping

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.context_blocks import ResultStatus, ToolCallEvent
from nooa.events import Error
from nooa.llm import ToolCall
from nooa.llm.testing import FakeLLM, fake_llm
from nooa.llm_types import LLMResponse
from nooa.runtime.harness_metrics import HarnessMetrics
from nooa.runtime.request_view import request_messages
from nooa.strategies.codeact import (
    TEXT_ONLY_TOOL_MARKUP_NOTE,
    CodeActStrategy,
    text_only_tool_call_markup,
)
from nooa.strategies.codeact_v2 import CodeActV2

_STRATEGIES = [(CodeActV2, "python_cell"), (CodeActStrategy, "execute_python")]
_FAILED = (
    "Not executed: an earlier call in this response ({tool} call 1) failed, "
    "so nothing after it ran."
)
_FINISHED = "Not executed: an earlier call in this response already finished the turn."


def _cells(tool: str, *codes: str, prefix: str = "c") -> LLMResponse:
    return LLMResponse(
        parts=tuple(
            ToolCall(id=f"{prefix}{i}", name=tool, arguments=json.dumps({"code": code}))
            for i, code in enumerate(codes)
        ),
        finish_reason="tool_calls",
    )


def _text(content: str, reasoning: str | None = None) -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content=content,
        tool_calls=[],
        finish_reason="stop",
        reasoning=reasoning,
    )


@pytest.fixture
def metrics(monkeypatch):
    metrics = HarnessMetrics()
    monkeypatch.setattr("nooa.strategies.codeact.get_harness_metrics", lambda: metrics)
    return metrics


def _agent(responses, strategy_type, *, postconditions=()):
    llm = fake_llm(*responses)
    config = CodeActConfig(
        prefill=None, max_retries=5, max_iterations=10, postconditions=postconditions
    )

    class ToolAgent(Agent, llm=llm):
        def __init__(self, **kwargs):
            super().__init__(**kwargs)
            self.runs = 0

        def bump(self) -> int:
            """Count a run."""
            self.runs += 1
            return self.runs

        @strategy(strategy_type(config=config))
        async def answer(self) -> str:
            """Return an answer."""
            ...

    return ToolAgent(), llm


def _results(agent) -> dict[str, ToolCallEvent]:
    return {e.tool_call_id: e for e in agent.event_manager.values() if isinstance(e, ToolCallEvent)}


def _tool_messages(llm: FakeLLM, call_index: int) -> dict[str, str]:
    return {
        m["tool_call_id"]: m["content"]
        for m in request_messages(llm.requests[call_index].turns)
        if isinstance(m, Mapping) and m.get("role") == "tool"
    }


@pytest.mark.parametrize("strategy_type,tool", _STRATEGIES)
async def test_calls_after_a_failed_call_get_not_executed_results(strategy_type, tool, metrics):
    agent, llm = _agent(
        [
            _cells(tool, "1/0", "self.bump()", "self.bump()"),
            _cells(tool, "return_result('ok')", prefix="r"),
        ],
        strategy_type,
    )
    try:
        assert await agent.answer() == "ok"
        assert agent.runs == 0
        results = _results(agent)
        assert results["c0"].result.result_status == ResultStatus.ERROR
        for call_id in ("c1", "c2"):
            assert results[call_id].result.content == _FAILED.format(tool=tool)
            assert results[call_id].result.result_status == ResultStatus.ERROR
            assert results[call_id].arguments == {"code": "self.bump()"}
        assert metrics.tool_call_skipped_count == 2
        # The next request replays the whole batch: every call has a result.
        replayed = _tool_messages(llm, 1)
        assert set(replayed) == {"c0", "c1", "c2"}
        assert replayed["c1"] == _FAILED.format(tool=tool)
    finally:
        await agent.aclose()


@pytest.mark.parametrize("strategy_type,tool", _STRATEGIES)
async def test_calls_after_a_finishing_call_get_not_executed_results(strategy_type, tool, metrics):
    agent, _ = _agent([_cells(tool, "return_result('done')", "self.bump()")], strategy_type)
    try:
        assert await agent.answer() == "done"
        assert agent.runs == 0
        skipped = _results(agent)["c1"]
        assert skipped.result.content == _FINISHED
        assert metrics.tool_call_skipped_count == 1
    finally:
        await agent.aclose()


async def test_v1_return_result_tool_then_cell_gets_finished_result():
    tool = "execute_python"
    response = LLMResponse(
        parts=(
            ToolCall(id="c0", name="return_result", arguments=json.dumps({"result": "x"})),
            ToolCall(id="c1", name=tool, arguments=json.dumps({"code": "self.bump()"})),
        ),
        finish_reason="tool_calls",
    )
    agent, _ = _agent([response], CodeActStrategy)
    try:
        assert await agent.answer() == "x"
        assert agent.runs == 0
        assert _results(agent)["c1"].result.content == _FINISHED
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "strategy_type,tool,direct",
    [(CodeActStrategy, "execute_python", True)]
    + [(strategy_type, tool, False) for strategy_type, tool in _STRATEGIES],
)
@pytest.mark.parametrize("error_type", [TypeError, RuntimeError])
async def test_postcondition_crash_records_failure_and_skipped_calls(
    strategy_type, tool, direct, error_type
):
    original = error_type("broken postcondition")

    def broken_postcondition(agent, result, call):
        raise original

    response = _cells(tool, "return_result('done')", "self.bump()")
    if direct:
        response = LLMResponse(
            parts=(
                ToolCall(id="c0", name="return_result", arguments='{"result": "done"}'),
                response.tool_calls[1],
            ),
            finish_reason="tool_calls",
        )
    agent, llm = _agent([response], strategy_type, postconditions=[broken_postcondition])
    try:
        with pytest.raises(RuntimeError, match="postcondition") as raised:
            await agent.answer()
        assert raised.value.__cause__ is original
        assert len(llm.requests) == 1
        assert agent.runs == 0
        results = _results(agent)
        assert results["c0"].result.result_status == ResultStatus.ERROR
        if direct:
            assert "RuntimeError: method postcondition" in results["c0"].result.content
        else:
            # A nested generation may already have seen the stable receipt.
            assert results["c0"].result.content == "status: accepted"
            assert any("RuntimeError: method postcondition" in e for e in _corrections(agent))
        assert results["c1"].result.result_status == ResultStatus.ERROR
        assert results["c1"].result.content == _FAILED.format(
            tool="return_result" if direct else tool
        )
    finally:
        await agent.aclose()


async def test_postcondition_failure_updates_archived_call_by_tag():
    call_tag = None

    def collapse_then_fail(agent, result, call):
        nonlocal call_tag
        manager = agent.event_manager
        tags = manager.keys()
        call_tag = next(tag for tag in tags if isinstance(manager.get(tag), ToolCallEvent))
        manager.collapse(tags[0], tags[-1])
        raise TypeError("broken postcondition")

    agent, _ = _agent(
        [_cells("execute_python", "return_result('done')", "self.bump()")],
        CodeActStrategy,
        postconditions=[collapse_then_fail],
    )
    try:
        with pytest.raises(RuntimeError, match="postcondition"):
            await agent.answer()
        manager = agent.event_manager
        assert call_tag is not None and call_tag not in manager.keys()
        archived = manager.get(call_tag)
        assert isinstance(archived, ToolCallEvent)
        assert archived.result is not None
        assert archived.result.result_status == ResultStatus.ERROR
        assert archived.result.content == "status: accepted"
        skipped = _results(agent)["c1"].result
        assert skipped is not None and skipped.content == _FAILED.format(tool="execute_python")
    finally:
        await agent.aclose()


async def test_failure_after_history_reset_leaves_replacement_call_untouched():
    def reset_then_fail(agent, result, call):
        manager = agent.event_manager
        tag = next(tag for tag in manager.keys() if isinstance(manager.get(tag), ToolCallEvent))
        manager.clear()
        for _ in range(int(tag) - 1):
            manager.add(Error(content="new history"))
        replacement = ToolCallEvent(tool_call_id="c0", name="replacement", arguments={})
        assert manager.add(replacement) == tag
        raise TypeError("broken postcondition")

    agent, _ = _agent(
        [_cells("execute_python", "return_result('done')", "self.bump()")],
        CodeActStrategy,
        postconditions=[reset_then_fail],
    )
    try:
        with pytest.raises(RuntimeError, match="postcondition") as raised:
            await agent.answer()
        assert isinstance(raised.value.__cause__, TypeError)
        assert set(_results(agent)) == {"c0"}
        assert _results(agent)["c0"].result is None
    finally:
        await agent.aclose()


async def test_recording_failure_preserves_original_postcondition_error(monkeypatch, caplog):
    def broken_postcondition(agent, result, call):
        raise TypeError("broken postcondition")

    agent, _ = _agent(
        [
            LLMResponse(
                parts=(ToolCall(id="c0", name="return_result", arguments='{"result": "x"}'),),
                finish_reason="tool_calls",
            )
        ],
        CodeActStrategy,
        postconditions=[broken_postcondition],
    )
    real_update = agent.event_manager.update

    def update(*args, **kwargs):
        result = kwargs.get("result")
        if result is not None and result.result_status == ResultStatus.ERROR:
            raise OSError("store unavailable")
        return real_update(*args, **kwargs)

    monkeypatch.setattr(agent.event_manager, "update", update)
    try:
        with pytest.raises(RuntimeError, match="postcondition"):
            await agent.answer()
        assert "store unavailable" in caplog.text
    finally:
        await agent.aclose()


@pytest.mark.parametrize("strategy_type,tool", _STRATEGIES)
async def test_all_calls_that_succeed_get_no_skip_results(strategy_type, tool, metrics):
    agent, _ = _agent(
        [_cells(tool, "self.bump()", "self.bump()", "return_result('ok')")], strategy_type
    )
    try:
        assert await agent.answer() == "ok"
        assert agent.runs == 2
        assert metrics.tool_call_skipped_count == 0
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "text,marker",
    [
        (
            "<think>run it\n<tool_call>\n<function=python_cell>\n<parameter=code>\n"
            "print(1)\n</parameter>\n</function>\n</tool_call></think>",
            "<tool_call>",
        ),
        ("<function=python_cell>", "<function="),
        ("<parameter=code>x</parameter>", "<parameter="),
        ("return_result(Done(explanation='ok'))</arg_value>", "</arg_value>"),
        ('<invoke name="python_cell">', "<invoke"),
        (
            '{"name": "python_cell", "arguments": {"code": "1"}}',
            '{"name": "python_cell", "arguments":',
        ),
        (
            '{"arguments": {"code": "print({1})"}, "name": "python_cell"}',
            '{"arguments": {"code": "print({1})"}, "name": "python_cell"}',
        ),
        (
            '{"id": "call_1", "arguments": {"code": "say(\\"hi\\")"}, "name": "python_cell"}',
            '{"id": "call_1", "arguments": {"code": "say(\\"hi\\")"}, "name": "python_cell"}',
        ),
        (
            '{"parameters": {"value": {"explanation": "ok", "items": [1, {"a": 2}]}}, "name": "return_result"}',
            '{"parameters": {"value": {"explanation": "ok", "items": [1, {"a": 2}]}}, "name": "return_result"}',
        ),
        (
            '{"arguments": "{\\"code\\": \\"1\\"}", "name": "python_cell"}',
            '{"arguments": "{\\"code\\": \\"1\\"}", "name": "python_cell"}',
        ),
        (
            'I will run {"x": 1} then {"tool_calls": [{"arguments": {"code": "1"}, "name": "python_cell"}]} now.',
            '{"tool_calls": [{"arguments": {"code": "1"}, "name": "python_cell"}]}',
        ),
        (
            '<think>cut off {"arguments": {"code": "1"}, "name": "python_cell"}, so '
            '{"name": "python_cell", "arguments": {"code": "1"',
            '{"name": "python_cell", "arguments":',
        ),
    ],
)
def test_tool_call_markup_is_detected(text, marker):
    assert text_only_tool_call_markup(text) == marker


@pytest.mark.parametrize(
    "text",
    [
        None,
        "",
        "I am done.",
        "Call `return_result(value)` next.",
        '{"name": "x"}',
        '{"arguments": {"code": "1"}}',
        '{"arguments": {"code": "1"}, "label": "x"}',
        '{"name": 3, "arguments": {}}',
        '{"items": [{"name": "x"}, {"arguments": {}}]}',
        "f({'name': 'x', 'arguments': {}})",
        "a <b> c",
    ],
)
def test_plain_text_has_no_tool_call_markup(text):
    assert text_only_tool_call_markup(text) is None


@pytest.mark.parametrize(
    "text",
    [
        "{a" * 100_000,  # 200k chars, a decode attempt fails at every brace
        '{"a": "' * 30_000,  # every attempt reads to the end before failing
        '{"a":' * 40_000,  # over-deep nesting (RecursionError in the decoder)
        "[{" * 100_000,
    ],
    ids=["brace-letter", "unterminated-strings", "deep-nesting", "list-brace"],
)
def test_json_tool_call_search_is_bounded_on_adversarial_text(text):
    import time

    started = time.perf_counter()
    assert text_only_tool_call_markup(text) is None
    assert time.perf_counter() - started < 1.0


def test_json_tool_call_found_after_some_noise_but_not_past_scan_cap():
    from nooa.strategies import codeact

    call = '{"arguments": {"code": "1"}, "name": "python_cell"}'
    assert text_only_tool_call_markup("{a " * 50 + call) == call
    beyond = "x" * codeact._JSON_SCAN_MAX_CHARS + call
    assert text_only_tool_call_markup(beyond) is None


_NEMOTRON = (
    "<think>I will run it.\n<tool_call>\n<function=python_cell>\n<parameter=code>\n"
    "return_result('ok')\n</parameter>\n</function>\n</tool_call>\n</think>"
)


def _corrections(agent) -> list[str]:
    return [e.content for e in agent.event_manager.values() if isinstance(e, Error)]


@pytest.mark.parametrize("strategy_type,tool", _STRATEGIES)
@pytest.mark.parametrize("where", ["content", "reasoning"])
async def test_text_only_reminder_says_tool_call_was_sent_as_text(
    strategy_type, tool, where, metrics
):
    reply = _text(_NEMOTRON) if where == "content" else _text("Done.", reasoning=_NEMOTRON)
    agent, _ = _agent([reply, _cells(tool, "return_result('ok')")], strategy_type)
    try:
        assert await agent.answer() == "ok"
        (correction,) = _corrections(agent)
        assert correction.startswith(TEXT_ONLY_TOOL_MARKUP_NOTE + " Your last reply was plain text")
        assert metrics.text_only_tool_markup_count == 1
        # The recovered call is not executed: only the real call ran.
        calls = [i for i in _results(agent) if not i.startswith("codeact_inline")]
        assert calls == ["c0"]
    finally:
        await agent.aclose()


@pytest.mark.parametrize("strategy_type,tool", _STRATEGIES)
async def test_text_only_reminder_without_markup_is_unchanged(strategy_type, tool, metrics):
    agent, _ = _agent([_text("I am done."), _cells(tool, "return_result('ok')")], strategy_type)
    try:
        assert await agent.answer() == "ok"
        (correction,) = _corrections(agent)
        assert correction.startswith("Your last reply was plain text with no tool call.")
        assert "written as text" not in correction
        assert metrics.text_only_tool_markup_count == 0
    finally:
        await agent.aclose()


def test_text_only_reminder_texts():
    assert TEXT_ONLY_TOOL_MARKUP_NOTE == (
        "Your reply contained a tool call written as text (inside <think>, or as "
        "XML/markup), so it was not run. Tool calls only run when sent as real tool "
        "calls, after your reasoning."
    )


def test_both_text_only_corrections_come_from_one_function():
    """CodeActV2 reuses the core correction (L6); its text is unchanged."""
    from types import SimpleNamespace

    from nooa.strategies.codeact import _text_only_correction
    from nooa.strategies.codeact_v2 import CodeActV2

    context = SimpleNamespace(
        content="plain words",
        response=SimpleNamespace(reasoning=None),
        call=SimpleNamespace(method_name="answer"),
    )
    v2 = CodeActV2()._retry_text_only_response(context)
    expected = (
        "Your last reply was plain text with no tool call. It was preserved, but a bare message "
        "cannot end the turn or run code. To finish `answer`, call `python_cell` with "
        "`return_result(value)` inside the cell. To continue working, call `python_cell` with "
        "the next computation."
    )
    assert _text_only_correction(context, python_tool="python_cell").content == expected
    assert v2.kind == "retry" and [event.content for event in v2.events] == [expected]
    assert _text_only_correction(context).content == (
        "Your last reply was plain text with no tool call. It was preserved, but a bare message "
        "cannot end the turn or run code. To finish `answer`, call `return_result(value)`. To do "
        "more work, call `execute_python(code)`. Re-issue your response now as one of those "
        "tool calls."
    )
