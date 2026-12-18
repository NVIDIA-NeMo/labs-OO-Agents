# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for the single-tool CodeAct V2 strategy."""

import json
from types import ModuleType
from typing import Any, cast

import pytest

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.context_blocks import (
    DynamicLiveContext,
    RenderConfig,
    ToolCallEvent,
)
from nooa.events import PythonOutput, Task
from nooa.llm.testing import fake_llm
from nooa.strategies.codeact import CodeActStrategy
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.unifiedllm import (
    AssistantReasoning,
    AssistantText,
    CacheBoundary,
    FakeLLMClient,
    LLMResponse,
    ToolCall,
)


def _python_cell(code: str, call_id: str = "call_1") -> ToolCall:
    return ToolCall(
        id=call_id,
        name="python_cell",
        arguments=json.dumps({"code": code}),
    )


def _response(code: str, call_id: str = "call_1") -> LLMResponse:
    return LLMResponse(
        raw_response=None,
        content="",
        tool_calls=[_python_cell(code, call_id)],
        finish_reason="tool_calls",
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy_type,tool_name", [(CodeActStrategy, "execute_python"), (CodeActV2, "python_cell")]
)
async def test_current_call_id_matches_events(strategy_type, tool_name):
    code = (
        "call = self.runtime.current_call\n"
        "events = self.runtime.event_manager.filter(call_id=call.id)\n"
        "return_result({'count': len(events), 'id': call.id, "
        "'tag': getattr(call, 'task_tag', None)})"
    )
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                tool_calls=[
                    ToolCall(id="cell", name=tool_name, arguments=json.dumps({"code": code}))
                ],
                finish_reason="tool_calls",
            )
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(strategy_type(config=CodeActConfig(prefill=None)))
        async def answer(self) -> dict:
            """Inspect this invocation's events."""
            ...

    agent = TestAgent()
    try:
        result = await agent.answer()
        assert result["count"] > 0
        task = next(event for event in agent.events.query(type="Task"))
        assert task.call_id == result["id"]
        assert task.tag == result["tag"]
        assert result["id"] != result["tag"]
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy_type,tool_name", [(CodeActStrategy, "execute_python"), (CodeActV2, "python_cell")]
)
async def test_helper_from_an_ended_call_prints_into_the_next_calls_cell(strategy_type, tool_name):
    define = (
        "def helper():\n"
        "    print('from helper')\n"
        "    return self is not None\n"
        "self.saved['helper'] = helper\n"
        "return_result(1)"
    )
    use = "return_result(self.saved['helper']())"

    def cell(code: str, call_id: str) -> LLMResponse:
        arguments = json.dumps({"code": code})
        return LLMResponse(
            tool_calls=[ToolCall(id=call_id, name=tool_name, arguments=arguments)],
            finish_reason="tool_calls",
        )

    llm = FakeLLMClient(scripted_responses=[cell(define, "a"), cell(use, "b")])

    class TestAgent(Agent, llm=llm):
        @strategy(strategy_type(config=CodeActConfig(prefill=None)))
        async def define(self) -> int:
            """Define the helper."""
            ...

        @strategy(strategy_type(config=CodeActConfig(prefill=None)))
        async def use(self) -> bool:
            """Use the helper."""
            ...

    agent = TestAgent()
    agent.saved = {}
    try:
        assert await agent.define() == 1
        assert await agent.use() is True
        outputs = [event.stdout for event in agent.events.query(type="PythonOutput")]
        assert outputs[-1] == "from helper\n", outputs
    finally:
        await agent.aclose()


@pytest.mark.parametrize("replacement", [42, [1, 2], json])
def test_cell_state_uses_rebound_input_type(replacement):
    from nooa.strategies.current_call import CurrentCall

    call = CurrentCall(id="id", method_name="answer", decorator="strategy", kwargs={"value": "old"})
    call.execution_locals = {"value": replacement}
    state = CodeActV2._cell_state(call)
    assert state["cell_locals"]["value"] == type(replacement).__name__


def test_cell_state_lists_cell_helpers_with_their_docstring():
    from nooa.strategies.current_call import CurrentCall

    cell: dict = {"__name__": "__cell__"}
    exec(
        "def merge(rows):\n"
        '    """Return the rows merged by id.\n\n    More detail.\n    """\n'
        "    return rows\n"
        "def bare():\n    return 1\n"
        'class Plan:\n    """Steps left to do."""\n',
        cell,
    )
    cell["dumps"] = json.dumps  # imported, not a helper of this cell
    call = CurrentCall(id="id", method_name="answer", decorator="strategy", kwargs={})
    call.execution_locals = cell
    state = CodeActV2._cell_state(call)["cell_locals"]
    assert state["merge"] == "function: Return the rows merged by id."
    assert state["bare"] == "function"
    assert state["Plan"] == "type: Steps left to do."
    assert "dumps" not in state


@pytest.mark.asyncio
async def test_opaque_return_validation_hint_names_python_cell():
    llm = FakeLLMClient(
        scripted_responses=[
            _response("return_result(42)"),
            _response("return_result(json)", "fixed"),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> ModuleType:
            """Return the json module."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() is json
        errors = "\n".join(event.stderr for event in agent.events.query(type="PythonOutput"))
        assert "Hint: Use python_cell()" in errors
        assert "Hint: Use execute_python()" not in errors
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_integer_collapse_succeeds_without_warning():
    llm = FakeLLMClient(
        scripted_responses=[
            _response('self.events.collapse("1..2", 3, summary_text="combined recap")'),
            _response("return_result('done')", "finish"),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> str:
            """Compact the earlier work, then finish."""
            ...

    agent = TestAgent()
    try:
        for i in range(3):
            agent.event_manager.add(Task(prompt=f"earlier work {i}"))
        agent.events.collapse("1", "2", summary_text="earlier recap")
        assert await agent.answer() == "done"
        assert "Please use strings" not in str(llm.last_messages)
        assert "Warning: self.events.collapse" not in str(llm.last_messages)
        assert agent.events["1..3"].summary_text == "combined recap"
        assert agent.events["1..3"].children_tags == ["1..2", "3"]
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_a_real_return_result_tool_error_gets_the_tool_form_and_no_old_tip():
    """With a return_result tool, the hint is the tool form (M5); the old Tip is gone."""
    from nooa.interactive import Done, NeedInput
    from nooa.strategies.codeact import CodeActStrategy

    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(ToolCall(id="bad", name="return_result", arguments='{"result": "x"}'),),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                parts=(
                    ToolCall(
                        id="ok",
                        name="return_result",
                        arguments=json.dumps({"result": {"explanation": "done"}}),
                    ),
                ),
                finish_reason="tool_calls",
            ),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActStrategy(config=CodeActConfig(prefill=None)))
        async def answer(self) -> Done | NeedInput:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() == Done(explanation="done")
        [bad] = [
            event.result.content
            for event in agent.runtime.event_manager.all_events()
            if isinstance(event, ToolCallEvent) and event.tool_call_id == "bad" and event.result
        ]
    finally:
        await agent.aclose()
    assert bad.startswith("Invalid result: ")
    assert (
        "In execute_python code, call it as one of: return_result(Done(explanation=...)), "
        "return_result(NeedInput(question=...)). As a direct return_result tool call, pass "
        'JSON arguments: {"result": {"explanation": ...}} or {"result": {"question": ...}}.'
    ) in bad
    assert bad.endswith(
        "The turn goes on: fix the value and call return_result again (retry 1 of 2)."
    )
    assert "Tip:" not in bad and "Please call return_result again" not in bad


@pytest.mark.asyncio
async def test_invalid_results_have_their_own_budget_and_say_the_attempt():
    """One budget (H3): invalid results count on their own, not toward max_retries' errors."""

    def cell(code: str, call_id: str) -> LLMResponse:
        return LLMResponse(
            parts=(ToolCall(id=call_id, name="python_cell", arguments=json.dumps({"code": code})),),
            finish_reason="tool_calls",
        )

    llm = FakeLLMClient(
        scripted_responses=[
            cell("return_result('not a number')", "r1"),
            cell("1 / 0", "e1"),
            cell("return_result('still not')", "r2"),
            cell("1 / 0", "e2"),
            cell("return_result(42)", "ok"),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None, max_retries=3)))
        async def answer(self) -> int:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        # Before: 2 invalid results + 2 cell errors = 4 errors >= max_retries 3.
        assert await agent.answer() == 42
        rendered = str(llm.last_messages)
    finally:
        await agent.aclose()
    attempt = "The turn goes on: fix the value and call return_result again (retry {} of 2)."
    assert attempt.format(1) in rendered and attempt.format(2) in rendered


@pytest.mark.asyncio
async def test_provider_return_result_value_is_the_field_when_the_type_has_one():
    """As in a cell, value= is the return type's field when it has one (one rule, H2)."""
    from pydantic import BaseModel

    class Scored(BaseModel):
        value: int

    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(ToolCall(id="a", name="return_result", arguments='{"value": 7}'),),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                parts=(ToolCall(id="b", name="return_result", arguments='{"value": 8}'),),
                finish_reason="tool_calls",
            ),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> Scored:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() == Scored(value=7)  # the first call, not a retry
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("key", ["value", "result"])
async def test_provider_return_result_with_one_value_finishes_like_the_builtin(key, monkeypatch):
    """Nemotron/GLM call return_result as a provider tool: take its value, validated."""
    from nooa.runtime.harness_metrics import HarnessMetrics

    flushed: list[dict] = []
    real_flush = HarnessMetrics.flush_to_span

    def flush(self):
        flushed.append(self.to_span_attributes())
        real_flush(self)

    monkeypatch.setattr(HarnessMetrics, "flush_to_span", flush)
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(ToolCall(id="bad", name="return_result", arguments=json.dumps({key: "x"})),),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                parts=(ToolCall(id="ok", name="return_result", arguments=json.dumps({key: 42})),),
                finish_reason="tool_calls",
            ),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> int:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() == 42
        rendered = str(llm.last_messages)
        # The same validation and retry as the builtin, in the alias wording.
        assert "and that value isn't a valid result:" in rendered
        assert "Invalid result" not in rendered
        assert "Unknown tool" not in rendered
        assert [tool.name for tool in llm.last_tools] == ["python_cell"]
    finally:
        await agent.aclose()
    assert sum(a.get("harness.return_result_tool_alias.count", 0) for a in flushed) == 2


@pytest.mark.asyncio
async def test_aliased_return_result_says_how_it_was_taken_and_shows_the_cell_form():
    """The alias says it was taken as return_result(x); an invalid value gets the cell form."""
    from nooa.interactive import Done, NeedInput

    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(
                    ToolCall(
                        id="bad",
                        name="return_result",
                        arguments=json.dumps({"value": "NeedInput(question='which?')"}),
                    ),
                ),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                parts=(
                    ToolCall(
                        id="ok",
                        name="return_result",
                        arguments=json.dumps({"result": {"explanation": "done"}}),
                    ),
                ),
                finish_reason="tool_calls",
            ),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> Done | NeedInput:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        result = await agent.answer()
        assert isinstance(result, Done) and result.explanation == "done"
        results = {
            event.tool_call_id: event.result.content
            for event in agent.runtime.event_manager.all_events()
            if isinstance(event, ToolCallEvent) and event.result is not None
        }
    finally:
        await agent.aclose()
    bad = results["bad"]
    assert bad.splitlines()[0] == (
        "return_result isn't a tool. It's a function you call inside python_cell. I ran your "
        "call as python_cell code return_result(\"NeedInput(question='which?')\"), and that "
        "value isn't a valid result:"
    )
    # The validation errors follow; the cell form comes last and no JSON arguments.
    assert bad.splitlines()[1].startswith("return_result() failed")
    assert bad.splitlines()[-2:] == [
        "To finish, call python_cell with one of: "
        "return_result(Done(explanation=...)), return_result(NeedInput(question=...)).",
        # One budget for every agent (H3): max_retries (3 errors, so 2 retries) when
        # max_result_retries is unset.
        "The turn goes on (retry 1 of 2).",
    ]
    # Done and NeedInput are not bound in this cell namespace: no doc() line.
    assert "Fields: print(doc(" not in bad
    assert "JSON" not in bad and '{"result"' not in bad
    assert "Please call return_result again" not in bad
    assert results["ok"] == (
        "Result accepted. return_result isn't a tool. It's a function you call inside "
        "python_cell; this call ran as return_result({'explanation': 'done'})."
    )


@pytest.mark.asyncio
async def test_provider_return_result_gets_single_tool_recovery_guidance():
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(ToolCall(id="bad", name="return_result", arguments='{"a": 4, "b": 2}'),),
                finish_reason="tool_calls",
            ),
            _response("return_result(42)", "fixed"),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> int:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() == 42
        assert "return_result is a Python builtin, not a provider tool" in str(llm.last_messages)
        assert [tool.name for tool in llm.last_tools] == ["python_cell"]
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "strategy_type,tool_name",
    [
        (CodeActStrategy, "execute_python"),
        (CodeActV2, "python_cell"),
    ],
)
async def test_inline_completed_value_survives_into_next_invocation(strategy_type, tool_name):
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(ToolCall(id=str(i), name=tool_name, arguments=json.dumps({"code": code})),),
                finish_reason="tool_calls",
            )
            for i, code in enumerate(("return_result(str(12345 * 6789))", "return_result('done')"))
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(strategy_type(config=CodeActConfig(prefill=None)))
        async def answer(self) -> str:
            """Return a computed answer."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() == "83810205"
        assert await agent.answer() == "done"
        assert "83810205" in str(llm.last_messages)
        outputs = [e for e in agent.event_manager.all_events() if isinstance(e, PythonOutput)]
        assert outputs[0].value == "83810205"
    finally:
        await agent.aclose()


@pytest.mark.parametrize(
    "strategy_type,tool_name",
    [(CodeActStrategy, "execute_python"), (CodeActV2, "python_cell")],
)
@pytest.mark.parametrize("arguments", ["[]", '"text"', "null", "42"])
@pytest.mark.asyncio
async def test_non_object_arguments_allow_model_recovery(arguments, strategy_type, tool_name):
    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(ToolCall(id="bad", name=tool_name, arguments=arguments),),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                parts=(
                    ToolCall(
                        id="fixed",
                        name=tool_name,
                        arguments=json.dumps({"code": "return_result(42)"}),
                    ),
                ),
                finish_reason="tool_calls",
            ),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(strategy_type())
        async def answer(self) -> int:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() == 42
        assert "tool arguments must be a JSON object" in str(llm.last_messages)
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_text_only_retry_preserves_response_and_uses_python_cell():
    original = LLMResponse(
        parts=(
            AssistantReasoning(text="reasoning", native={"opaque": "retained"}),
            AssistantText(text="I will calculate the result."),
        ),
    )

    class RecordingLLM(FakeLLMClient):
        async def acall(self, messages, **kwargs):
            self.request_messages = list(messages)
            return await super().acall(messages, **kwargs)

    llm = RecordingLLM(scripted_responses=[original, _response("return_result(42)")])

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> int:
            """Calculate the result."""
            ...

    # The state block after the boundary is inspected on the retry request.
    agent = TestAgent(render_config=RenderConfig(live_context=DynamicLiveContext()))
    assert await agent.answer() == 42
    assert agent.event_manager[original.id] is original
    assert any(message is original for message in llm.request_messages)
    assert dict(original.parts[0].native) == {"opaque": "retained"}
    feedback = [
        message["content"]
        for message in llm.last_messages
        if "last reply was plain text" in str(message.get("content", ""))
    ]
    assert len(feedback) == 1
    assert "python_cell" in feedback[0]
    assert "execute_python" not in feedback[0]
    assert "preserved" in feedback[0]
    boundary = next(
        i for i, message in enumerate(llm.request_messages) if isinstance(message, CacheBoundary)
    )
    state_indices = [
        i
        for i, message in enumerate(llm.request_messages)
        if "## Python cell state" in str(message.get("content", ""))
    ]
    assert state_indices
    assert all(i > boundary for i in state_indices)


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["default", "empty", "custom"])
async def test_python_cell_describes_effective_restrictions_once_and_matches_validators(mode):
    import ast
    import asyncio
    import os
    import time

    from nooa.runtime.code_validator import (
        BlockingCallValidator,
        SecurityValidator,
        ValidationContext,
    )
    from nooa.runtime.restrictions import RestrictionsConfig

    options = {"restricted_imports": frozenset()}
    if mode == "empty":
        options.update(blocked_modules=frozenset(), blocked_calls={})
    elif mode == "custom":
        options.update(
            blocked_modules=frozenset({"math"}),
            restricted_imports=frozenset({"json"}),
            blocked_calls={"os": frozenset({"getcwd"}), "time": frozenset()},
        )
    restrictions = RestrictionsConfig(**options)
    cell_strategy = CodeActV2(config=CodeActConfig(prefill=None, restrictions=restrictions))
    llm = FakeLLMClient([_response("return_result(42)")])

    class TestAgent(Agent, llm=llm):
        @strategy(cell_strategy)
        async def answer(self) -> int:
            """Return an integer."""
            ...

    agent = TestAgent()
    try:
        assert await agent.answer() == 42
    finally:
        await agent.aclose()
    [tool] = llm.calls[0].tools
    assert tool.name == "python_cell"
    description = tool.description
    assert description.count(cell_strategy._restrictions_text()) == 1
    messages = "\n".join(str(m.get("content", "")) for m in llm.calls[0].messages)
    assert cell_strategy._restrictions_text() not in messages
    for atom_only in ("self.jobs", "self.shell", "Subagent", "Shell"):
        assert atom_only not in description
    assert "literal dunder names" in description and "`.__dict__`" in description
    assert "public agent attributes" in description and "shared classes" in description
    assert "Scheduling blocking work as a task does not offload it" in description
    if mode == "empty":
        assert "Blocked imports:" not in description
        assert "Blocked calls by module" not in description
        assert "asyncio.run" not in description and "loop.run_until_complete" not in description
    elif mode == "custom":
        assert "Blocked imports: `json`, `math`" in description
        assert "Blocked calls by module (functions/methods): os: getcwd\n" in description
        assert "time: " not in description and "`subprocess`" not in description
    else:
        assert "`subprocess`" in description and "`urllib.request`" in description
        assert (
            "asyncio: run, run_coroutine_threadsafe, run_forever, run_until_complete" in description
        )
        assert "time: sleep" in description
        assert "asyncio.run_until_complete" not in description

    # Parse only: these samples are never executed. The same effective config drives both checks.
    context = ValidationContext(
        blocked_modules=restrictions.blocked_modules,
        restricted_imports=restrictions.restricted_imports,
        exec_globals={"os": os, "time": time, "asyncio": asyncio},
    )
    samples = {
        "import subprocess": mode == "default",
        "import math": mode == "custom",
        "import json": mode == "custom",
        "os.getcwd()": mode == "custom",
        "time.sleep(1)": mode == "default",
        "asyncio.run(coro)": mode == "default",
    }
    for code, blocked in samples.items():
        tree = ast.parse(code)
        issues = SecurityValidator().validate(tree, context)
        issues += BlockingCallValidator(restrictions).validate(tree, context)
        assert bool(issues) is blocked, (mode, code, issues)


def test_restriction_docs_use_captured_config_not_later_global_overrides(monkeypatch):
    from nooa.runtime import restrictions as module

    monkeypatch.setattr(module, "_global_restricted_imports", frozenset({"json"}))
    config = CodeActConfig(
        restrictions=module.RestrictionsConfig(blocked_modules=frozenset(), blocked_calls={})
    )
    cell_strategy = CodeActV2(config=config)
    monkeypatch.setattr(module, "_global_restricted_imports", frozenset({"math"}))
    assert "Blocked imports: `json`\n" in cell_strategy._restrictions_text()
    assert "`math`" not in cell_strategy._restrictions_text()
    assert cell_strategy._restrictions_text() == CodeActStrategy(config=config)._restrictions_text()


@pytest.mark.asyncio
async def test_explicit_return_completes_with_only_python_cell_tool():
    fake_llm = FakeLLMClient(scripted_responses=[_response("return 42")])

    class TestAgent(Agent, llm=fake_llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> int:
            """Return an integer."""
            ...

    agent = TestAgent()
    assert await agent.answer() == 42
    assert [tool.name for tool in fake_llm.last_tools or []] == ["python_cell"]
    system_prompt = "\n".join(
        str(message.get("content", ""))
        for message in fake_llm.last_messages
        if message.get("role") == "system"
    )
    assert "<strategy_prompt" not in system_prompt
    assert "## Strategy" not in system_prompt
    assert "execute_python" not in system_prompt
    assert "python_cell()" in system_prompt
    tool = (fake_llm.last_tools or [])[0]
    assert "current method call's Python session" in tool.description
    normalized_description = " ".join(tool.description.split())
    assert "caller controls whether locals survive" in normalized_description
    assert "application-specific state guidance" in normalized_description
    assert "Cell locals are discarded" not in normalized_description
    assert "self.v" not in normalized_description
    assert "self.shell" not in normalized_description
    assert CodeActV2()._always_available_text() in tool.description
    assert "`print(doc(x))`" in tool.description
    assert CodeActV2()._restrictions_text() in tool.description
    for name in (
        "self",
        "print()",
        "pprint()",
        "doc()",
        "python_cell_state()",
        "return_result()",
        "asyncio",
        "typing",
    ):
        assert f"`{name}`" in tool.description
    assert "plain-text replies do not execute work" in tool.description
    assert "return_result(value)" in tool.description
    assert "Restrictions (will throw)" in tool.description
    completion_events = [
        event
        for event in agent.event_manager.values()
        if isinstance(event, ToolCallEvent) and event.name == "return_result"
    ]
    assert len(completion_events) == 1
    assert completion_events[0].metadata["synthetic_type"] == "codeact_inline_return"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "expression, value", [("'working notes'", None), ("42", 42), ("[1, 2]", [1, 2])]
)
async def test_trailing_expression_does_not_complete(expression, value):
    fake_llm = FakeLLMClient(
        scripted_responses=[
            _response(expression, "call_1"),
            _response("return 'done'", "call_2"),
        ]
    )

    class TestAgent(Agent, llm=fake_llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> str:
            """Return a string."""
            ...

    agent = TestAgent()
    assert await agent.answer() == "done"
    outputs = [event for event in agent.event_manager.values() if isinstance(event, PythonOutput)]
    assert len(outputs) == 2
    assert outputs[0].value == value
    assert outputs[0].explicit_return is False
    assert outputs[1].value == "done"
    assert outputs[1].explicit_return is True


def test_prompt_and_execution_context_advertise_inline_return_result():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    assert "return_result" in strategy_instance._always_available_text()
    assert strategy_instance._available_tool_names() == "python_cell"


def test_public_export_is_the_supported_strategy():
    from nooa import CodeActV2 as top_level
    from nooa.strategies import CodeActV2 as supported

    assert top_level is supported is CodeActV2
    assert supported().name == "CODEACT_V2"


def test_lite_strategy_is_not_exported():
    import importlib.util

    import nooa
    import nooa.experimental
    import nooa.strategies
    import nooa.strategies.experimental

    for module in (nooa, nooa.experimental, nooa.strategies, nooa.strategies.experimental):
        assert not hasattr(module, "CodeActLiteStrategy")
        assert "CodeActLiteStrategy" not in module.__all__
    assert importlib.util.find_spec("nooa.strategies.codeact_lite") is None


@pytest.mark.asyncio
async def test_return_result_is_available_inside_python_cells():
    fake_llm = FakeLLMClient(scripted_responses=[_response("return_result(41)", "call_1")])

    class TestAgent(Agent, llm=fake_llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> int:
            """Return an integer."""
            ...

    agent = TestAgent()
    assert await agent.answer() == 41
    outputs = [event for event in agent.event_manager.values() if isinstance(event, PythonOutput)]
    assert len(outputs) == 1
    # Retain the accepted value on the real output, not an invented tool replay.
    assert outputs[0].value == 41
    assert outputs[0].error == ""
    completion_events = [
        event
        for event in agent.event_manager.values()
        if isinstance(event, ToolCallEvent) and event.name == "return_result"
    ]
    assert len(completion_events) == 1
    assert completion_events[0].metadata["synthetic_type"] == "codeact_inline_return"


@pytest.mark.asyncio
async def test_python_cell_context_lists_static_module_capabilities():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    json_module = __import__("json")
    pandas_module = __import__("pandas")
    agent_module = ModuleType("test_capability_agent")
    agent_module.json = json_module
    agent_module.pd = pandas_module
    agent = type("Agent", (), {})()
    agent.__class__.__module__ = agent_module.__name__
    runtime = type("Runtime", (), {"agent": agent})()

    import sys

    sys.modules[agent_module.__name__] = agent_module
    try:
        rendered = await strategy_instance.python_cell_context(runtime)
    finally:
        sys.modules.pop(agent_module.__name__, None)

    assert rendered.startswith("```python\n# Python cell context\n")
    assert rendered.endswith("\n```")
    assert rendered.count("```") == 2
    assert "capabilities already in scope" not in rendered
    import ast

    ast.parse(rendered.removeprefix("```python\n").removesuffix("\n```"))
    assert "import pandas as pd" in rendered
    assert "import json" in rendered
    assert "return_result" in rendered
    # The injected media helpers are advertised, with the Image name clarified.
    assert (
        "# show(obj) attaches a nooa.media.Image/Audio/Video/File so you can see or hear it;\n"
        "# here `Image` is nooa.media.Image (e.g. Image.from_file(path)), not PIL.Image."
    ) in rendered
    assert "nooa.media.Image (e.g. Image.from_file(path)), not PIL.Image" in rendered


@pytest.mark.asyncio
@pytest.mark.parametrize("block_math", [False, True])
async def test_python_cell_context_includes_imported_symbols_and_respects_visibility(
    monkeypatch, block_math
):
    import sys

    from nooa.runtime.restrictions import DEFAULT_BLOCKED_MODULES, RestrictionsConfig

    parent = ModuleType("parent_capability_agent")
    leaf = ModuleType("leaf_capability_agent")
    monkeypatch.setitem(sys.modules, parent.__name__, parent)
    monkeypatch.setitem(sys.modules, leaf.__name__, leaf)
    exec("from math import floor as root, trunc as inherited\nclass Parent: pass", vars(parent))
    exec(
        "from parent_capability_agent import Parent\n"
        "from math import sqrt as root\n"
        "from decimal import Decimal as Number\n"
        "from subprocess import run as launch\n"
        "from typing import Annotated\n"
        "from nooa import hidden\n"
        "secret: Annotated[object, hidden] = root\n"
        "class Leaf(Parent): pass\n",
        vars(leaf),
    )
    blocked = DEFAULT_BLOCKED_MODULES | ({"math"} if block_math else set())
    strategy_instance = CodeActV2(
        config=CodeActConfig(restrictions=RestrictionsConfig(blocked_modules=blocked))
    )
    agent = leaf.Leaf()
    runtime = type("Runtime", (), {"agent": agent})()
    rendered = await strategy_instance.python_cell_context(runtime)
    assert "from decimal import Decimal as Number" in rendered
    assert "launch" not in rendered
    assert "secret" not in rendered
    assert "math.floor" not in rendered
    if block_math:
        assert "from math import" not in rendered
    else:
        assert "from math import sqrt as root, trunc as inherited" in rendered


@pytest.mark.asyncio
async def test_imported_capability_is_advertised_and_executes_without_generic_context(monkeypatch):
    import sys

    module = ModuleType("imported_capability_agent")
    monkeypatch.setitem(sys.modules, module.__name__, module)
    exec(
        "from math import sqrt as root\n"
        "from nooa import Agent, strategy\n"
        "from nooa.config import CodeActConfig\n"
        "from nooa.strategies.codeact_v2 import CodeActV2\n"
        "class ImportedAgent(Agent):\n"
        "    @strategy(CodeActV2(config=CodeActConfig(prefill=None)))\n"
        "    async def answer(self) -> float:\n"
        "        ...\n",
        vars(module),
    )
    llm = FakeLLMClient(scripted_responses=[_response("return_result(root(81))")])
    agent = module.ImportedAgent(llm=llm)
    try:
        assert await agent.answer() == 9.0
        assert "from math import sqrt as root" in str(llm.last_messages)
        assert "<execution_context" not in str(llm.last_messages)
        assert "<python_cell_context" in str(llm.last_messages)
    finally:
        await agent.aclose()


async def test_python_cell_owns_the_single_static_execution_context():
    from nooa import Agent
    from nooa.strategies.current_call import CurrentCall

    strategy_instance = CodeActV2()
    view = strategy_instance.default_context_view
    call = CurrentCall(
        id="test", method_name="run", decorator="strategy", strategy=strategy_instance
    )
    blocks = await view.instruction_blocks(Agent(llm=fake_llm()), call)
    assert "execution_context" not in blocks
    assert blocks["python_cell_context"].prefix is True
    assert blocks["python_cell_state"].prefix is False
    order = view.block_order
    assert "execution_context" not in order
    assert order.index("python_cell_state") == order.index("python_cell_context") + 1


@pytest.mark.asyncio
async def test_python_cell_state_summarizes_initial_state():
    fake_llm = FakeLLMClient(scripted_responses=[_response("return_result(question)")])

    class TestAgent(Agent, llm=fake_llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self, question: str) -> str:
            """Return the question."""
            ...

    agent = TestAgent()
    session_locals = {"prior_value": 7}
    answer = cast(Any, agent.answer)
    assert await answer("hello", _session_locals=session_locals) == "hello"
    rendered_context = "\n".join(
        str(message.get("content", "")) for message in fake_llm.last_messages
    )
    state_block = rendered_context.split("## Python cell state", 1)[1]
    assert "Previous cell outputs" not in state_block
    assert (
        "Cell locals (includes method inputs; reuse unchanged values): "
        "prior_value (int), question (str)" in state_block
    )
    assert "self.v" not in state_block


@pytest.mark.asyncio
async def test_python_cell_state_lists_user_created_locals():
    fake_llm = FakeLLMClient(
        scripted_responses=[
            _response("working_value = question.upper()", "call_1"),
            _response("return_result(working_value)", "call_2"),
        ]
    )

    class TestAgent(Agent, llm=fake_llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self, question: str) -> str:
            """Uppercase the question."""
            ...

    # The state block of the last request is inspected: regenerate it every request.
    agent = TestAgent(render_config=RenderConfig(live_context=DynamicLiveContext()))
    assert await agent.answer("hello") == "HELLO"
    rendered_context = "\n".join(
        str(message.get("content", "")) for message in fake_llm.last_messages
    )
    state_block = rendered_context.split("## Python cell state", 1)[1]
    assert (
        "Cell locals (includes method inputs; reuse unchanged values): "
        "question (str), working_value (str)" in state_block
    )
    assert "Previous cell outputs" not in state_block


@pytest.mark.asyncio
async def test_python_cell_state_context_bounds_many_values():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    call = type(
        "Call",
        (),
        {
            "bound_parameters": lambda self: {},
            "execution_locals": {f"value_{index:02}": "x" * 1_000 for index in range(40)},
            "session_locals": None,
        },
    )()
    runtime = type("Runtime", (), {"current_call": call, "agent": object()})()

    rendered = await strategy_instance.python_cell_state_context(runtime)

    assert "(+20 more; `print(python_cell_state())`)" in rendered
    assert "value_19" in rendered
    assert "value_20" not in rendered
    assert len(rendered) < 5_000


@pytest.mark.asyncio
async def test_python_cell_state_does_not_inspect_agent_shell():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    call = type(
        "Call",
        (),
        {
            "bound_parameters": lambda self: {},
            "execution_locals": {"message": "</python_cell_state><attack>"},
            "session_locals": None,
        },
    )()
    shell = type("Shell", (), {"cwd": "</python_cell_state><attack>\n`forged`" + "x" * 500})()
    agent = type("Agent", (), {"shell": shell})()
    runtime = type("Runtime", (), {"current_call": call, "agent": agent})()

    rendered = await strategy_instance.python_cell_state_context(runtime)

    assert "</python_cell_state>" not in rendered
    assert "forged" not in rendered
    assert "\n`forged`" not in rendered
    assert len(rendered) < 500
    assert "Cell locals (includes method inputs; reuse unchanged values): message (str)" in rendered


@pytest.mark.asyncio
async def test_python_cell_state_omits_inputs_outputs_and_framework_objects():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    call = type(
        "Call",
        (),
        {
            "bound_parameters": lambda self: {"notification": {"user_messages": ["secret"]}},
            "execution_locals": {
                "Out": object(),
                "notification": {"user_messages": ["secret"]},
                "ResultType": str,
                "helper": lambda: None,
                "working_path": "repo",
                "large_text": "x" * 1_000,
            },
            "session_locals": None,
        },
    )()
    runtime = type("Runtime", (), {"current_call": call, "agent": object()})()

    rendered = await strategy_instance.python_cell_state_context(runtime)

    assert "notification (dict)" in rendered
    assert "secret" not in rendered
    assert "ResultType" not in rendered
    assert "helper" not in rendered
    assert (
        "Cell locals (includes method inputs; reuse unchanged values): "
        "large_text (str), notification (dict), working_path (str)" in rendered
    )
    assert "x" * 100 not in rendered


@pytest.mark.asyncio
async def test_python_cell_state_does_not_inspect_agent_vars():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    call = type(
        "Call",
        (),
        {"bound_parameters": lambda self: {}, "execution_locals": {}, "session_locals": None},
    )()
    agent = type(
        "Agent", (), {"vars": {"token": "top-secret", "plan": "draft", "</python_cell_state>": 1}}
    )()
    runtime = type("Runtime", (), {"current_call": call, "agent": agent})()

    rendered = await strategy_instance.python_cell_state_context(runtime)

    assert "self.v" not in rendered
    assert "token (str)" not in rendered
    assert "plan (str)" not in rendered
    assert "&lt;/python_cell_state&gt;" not in rendered
    assert "top-secret" not in rendered
    assert "draft" not in rendered


@pytest.mark.asyncio
async def test_python_cell_state_ignores_agent_cwd_and_bounds_local_names():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    long_name = "local_" + "x" * 500 + "\nforged"
    call = type(
        "Call",
        (),
        {
            "bound_parameters": lambda self: {},
            "execution_locals": {long_name: object()},
            "session_locals": None,
        },
    )()
    agent = type("Agent", (), {"cwd": "/fallback/" + "y" * 500})()
    runtime = type("Runtime", (), {"current_call": call, "agent": agent})()

    rendered = await strategy_instance.python_cell_state_context(runtime)

    assert "Working directory" not in rendered
    assert "`self.shell.cwd`" not in rendered
    assert "\nforged" not in rendered
    assert "\\nforged" not in rendered  # truncated before the injected suffix
    assert len(rendered) < 500


@pytest.mark.asyncio
async def test_python_cell_state_context_lists_import_aliases_without_module_repr():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    call = type(
        "Call",
        (),
        {
            "bound_parameters": lambda self: {},
            "execution_locals": {
                "json_alias": __import__("json"),
                "path_module": __import__("pathlib"),
            },
            "session_locals": None,
        },
    )()
    runtime = type("Runtime", (), {"current_call": call, "agent": object()})()

    rendered = await strategy_instance.python_cell_state_context(runtime)

    assert "Cell imports: json_alias → json, path_module → pathlib" in rendered
    assert "<module " not in rendered
    assert "Cell locals (includes method inputs): none" in rendered


@pytest.mark.asyncio
async def test_python_cell_state_helper_returns_complete_inventory():
    strategy_instance = CodeActV2(config=CodeActConfig(prefill=None))
    call = type(
        "Call",
        (),
        {
            "bound_parameters": lambda self: {"question": "input"},
            "execution_locals": {
                "Out": object(),
                "question": "input",
                "json_alias": __import__("json"),
                **{f"value_{index:02}": index for index in range(25)},
            },
            "session_locals": None,
            "kwargs": {},
            "return_type": str,
        },
    )()
    agent = type("Agent", (), {"vars": {"plan": "draft"}})()
    runtime = type("Runtime", (), {"agent": agent})()

    builtins = strategy_instance._build_builtins(runtime, call)
    inventory = builtins["python_cell_state"]()

    assert "self.v" not in inventory
    assert len(inventory["cell_locals"]) == 26
    assert inventory["cell_locals"]["value_24"] == "int"
    assert inventory["cell_locals"]["question"] == "str"
    assert "Out" not in inventory["cell_locals"]
    assert "json_alias" not in inventory["cell_locals"]
    assert inventory["cell_imports"] == {"json_alias": "json"}


class _ChainTools:
    async def read(self, path: str) -> str:
        return path

    def search(self, query: str) -> str:
        return query


@pytest.mark.asyncio
async def test_never_awaited_coroutine_warning_becomes_a_one_line_hint():
    """#447: CPython's "coroutine ... was never awaited" + tracemalloc note is
    rewritten to name the call and the fix; the cell output shows only the hint."""
    llm = FakeLLMClient(
        scripted_responses=[
            # An alias hides the call from the static check; the coroutine is
            # created, never awaited, and collected inside the cell.
            _response('read = self.tools.read\nread("f.py")\nprint("done")', "alias"),
            _response("return_result('ok')", "finish"),
        ]
    )

    class TestAgent(Agent, llm=llm):
        tools: _ChainTools

        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> str:
            """Answer."""
            ...

    import warnings

    agent = TestAgent()
    agent.tools = _ChainTools()
    try:
        # pytest records (and this project's config ignores) these warnings;
        # print them to stderr as an uncaptured process does, so the warning
        # reaches the cell's captured stderr as in production.
        import sys

        with warnings.catch_warnings():
            warnings.simplefilter("always", RuntimeWarning)
            warnings.showwarning = warnings._showwarning_orig  # type: ignore[attr-defined]
            warnings._showwarnmsg_impl = lambda msg: sys.stderr.write(  # type: ignore[attr-defined]
                warnings._formatwarnmsg(msg)  # type: ignore[attr-defined]
            )
            assert await agent.answer() == "ok"
        output = next(
            str(event) for event in agent.events.query(type="PythonOutput") if "done" in str(event)
        )
        assert (
            "`_ChainTools.read(...)` was called without await and never ran; "
            "use `await self.tools.read(...)`" in output
        ), output
        assert "tracemalloc" not in output
        assert "was never awaited" not in output
    finally:
        await agent.aclose()


@pytest.mark.asyncio
async def test_aliased_return_result_shows_a_value_field_it_was_given():
    """A return type with its own ``value`` field: the note shows return_result(value=x)."""
    from pydantic import BaseModel

    class Answer(BaseModel):
        value: int

    llm = FakeLLMClient(
        scripted_responses=[
            LLMResponse(
                parts=(ToolCall(id="bad", name="return_result", arguments='{"value": "many"}'),),
                finish_reason="tool_calls",
            ),
            LLMResponse(
                parts=(ToolCall(id="ok", name="return_result", arguments='{"value": 5}'),),
                finish_reason="tool_calls",
            ),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None)))
        async def answer(self) -> Answer:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        assert (await agent.answer()).value == 5
        results = {
            event.tool_call_id: event.result.content
            for event in agent.runtime.event_manager.all_events()
            if isinstance(event, ToolCallEvent) and event.result is not None
        }
    finally:
        await agent.aclose()
    assert results["bad"].splitlines()[0] == (
        "return_result isn't a tool. It's a function you call inside python_cell. I ran your "
        "call as python_cell code return_result(value='many'), and that value isn't a valid "
        "result:"
    )
    assert results["ok"] == (
        "Result accepted. return_result isn't a tool. It's a function you call inside "
        "python_cell; this call ran as return_result(value=5)."
    )


@pytest.mark.asyncio
async def test_max_result_retries_zero_fails_on_the_first_invalid_result():
    """0 is a budget, not "unset": the first invalid return_result ends the run."""
    from nooa.errors import ResultValidationLimitExceeded

    llm = FakeLLMClient(
        scripted_responses=[
            _response('return_result("not a number")', "bad"),
            _response("return_result(42)", "ok"),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None, max_result_retries=0)))
        async def answer(self) -> int:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        with pytest.raises(ResultValidationLimitExceeded, match="after 1 attempts"):
            await agent.answer()
    finally:
        await agent.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("invalid", "succeeds"),
    [(1, True), (2, False)],
)
async def test_max_result_retries_counts_retries_after_the_first(invalid, succeeds):
    """max_result_retries=1 is one retry: one invalid value is recoverable, two are not."""
    from nooa.errors import GenerationError

    llm = FakeLLMClient(
        scripted_responses=[
            *[_response(f'return_result("bad {i}")', f"bad{i}") for i in range(invalid)],
            _response("return_result(42)", "ok"),
        ]
    )

    class TestAgent(Agent, llm=llm):
        @strategy(CodeActV2(config=CodeActConfig(prefill=None, max_result_retries=1)))
        async def answer(self) -> int:
            """Return the answer."""
            ...

    agent = TestAgent()
    try:
        if succeeds:
            assert await agent.answer() == 42
            assert "(retry 1 of 1)" in str(llm.last_messages)
        else:
            with pytest.raises(GenerationError, match=r"after 2 attempts \(1 retries allowed\)"):
                await agent.answer()
    finally:
        await agent.aclose()
