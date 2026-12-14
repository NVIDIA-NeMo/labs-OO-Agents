# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CodeActConfig.python_tool_name: the model-facing name of the Python cell tool."""

import json
import re
from collections.abc import Mapping
from types import SimpleNamespace
from typing import Any, cast

import pytest
from pydantic import ValidationError

from nooa import Agent, strategy
from nooa.config import CodeActConfig
from nooa.strategies.codeact import CodeActStrategy, TextOnlyResponseContext
from nooa.strategies.codeact_v2 import CodeActV2
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

DEFAULT_NAMES = {CodeActStrategy: "execute_python", CodeActV2: "python_cell"}


def _call(name: str, arguments: dict[str, Any], call_id: str) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(id=call_id, name=name, arguments=json.dumps(arguments))],
        finish_reason="tool_calls",
    )


def _text(content: str) -> LLMResponse:
    return LLMResponse(content=content, finish_reason="stop")


def _strings(value: Any) -> list[str]:
    """Every string inside a message, unescaped: contents, tool-call names and arguments."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, (list, tuple)):
        return [text for item in value for text in _strings(item)]
    return []


def _request_text(llm: FakeLLMClient) -> str:
    """Everything the model received: messages, tool names and tool descriptions."""
    parts: list[str] = []
    for call in llm.calls:
        parts.extend(_strings(call.messages))
        for tool in call.tools or ():
            parts.extend((tool.name, tool.description or ""))
    return "\n".join(parts)


def _mentions(text: str, name: str) -> bool:
    """Whether *name* occurs as a whole identifier, not as part of a longer one."""
    return re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text) is not None


async def _run(strategy_type: type[CodeActStrategy], config: CodeActConfig, script: list) -> tuple:
    llm = FakeLLMClient(scripted_responses=script)

    class Calculator(Agent, llm=llm):
        @strategy(strategy_type(config=config))
        async def answer(self, question: str) -> int:
            """Answer the question."""
            ...

    agent = Calculator()
    try:
        result = await agent.answer("six times seven")
    finally:
        await agent.aclose()
    return result, llm


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_renamed_tool_completes_and_old_name_is_absent(strategy_type):
    """A model that calls the configured name completes; no request names the default tool."""
    script = [
        _text("Let me think about it."),  # text-only correction
        LLMResponse(content="", finish_reason="tool_calls"),  # empty-response reminder
        _call("not_a_tool", {"x": 1}, "a"),  # unknown-tool feedback
        _call("python", {"code": "x = 6 * 7"}, "b"),
        _call("python", {"code": "return_result(x)"}, "c"),
    ]
    result, llm = await _run(strategy_type, CodeActConfig(python_tool_name="python"), script)

    assert result == 42
    assert all([tool.name for tool in call.tools or ()][0] == "python" for call in llm.calls)
    request = _request_text(llm)
    assert not _mentions(request, DEFAULT_NAMES[strategy_type])
    assert "Available tools: python" in request  # unknown-tool feedback
    if strategy_type is CodeActStrategy:
        assert "`python(code)` — run a code cell" in request  # strategy prompt
        assert "To do more work, call `python(code)`." in request  # text-only correction
        assert "Empty response received. Use `python(code)`" in request  # reminder
    else:
        assert "inside python()" in request  # cell context block
        assert "To continue working, call `python` with" in request  # text-only correction
        assert "Empty response received. Call `python(code)`." in request  # reminder


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_default_tool_name_is_unchanged(strategy_type):
    default = DEFAULT_NAMES[strategy_type]
    script = [
        _text("Let me think about it."),
        _call(default, {"code": "return_result(42)"}, "a"),
    ]
    result, llm = await _run(strategy_type, CodeActConfig(), script)

    assert result == 42
    assert [tool.name for tool in llm.calls[0].tools or ()][0] == default
    assert f"`{default}" in _request_text(llm)
    assert strategy_type()._python_tool_name() == default


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
async def test_default_name_is_unknown_once_renamed(strategy_type):
    default = DEFAULT_NAMES[strategy_type]
    script = [
        _call(default, {"code": "return_result(1)"}, "a"),
        _call("run_code", {"code": "return_result(2)"}, "b"),
    ]
    result, llm = await _run(strategy_type, CodeActConfig(python_tool_name="run_code"), script)

    assert result == 2
    assert f"Unknown tool `{default}`. Available tools: run_code" in _request_text(llm)


@pytest.mark.asyncio
@pytest.mark.parametrize("strategy_type", [CodeActStrategy, CodeActV2])
@pytest.mark.parametrize("configured", [None, "cell"])
async def test_text_only_handler_receives_the_tool_name(strategy_type, configured):
    seen: list[str] = []

    class Recording(strategy_type):
        def __init__(self, config: CodeActConfig) -> None:
            super().__init__(config=config)
            own_handler = self.on_text_only

            def handler(context: TextOnlyResponseContext):
                seen.append(context.python_tool_name)
                return own_handler(context)

            self.on_text_only = handler

    name = configured or DEFAULT_NAMES[strategy_type]
    script = [_text("thinking"), _call(name, {"code": "return_result(3)"}, "a")]
    result, _ = await _run(Recording, CodeActConfig(python_tool_name=configured), script)

    assert result == 3
    assert seen == [name]


def test_text_only_context_requires_the_tool_name():
    with pytest.raises(TypeError, match="python_tool_name"):
        TextOnlyResponseContext(  # type: ignore[call-arg]
            response=_text("thinking"), content="thinking", call=cast(Any, None), return_type=int
        )


@pytest.mark.parametrize("name", ["python", "run_code", "_cell", "Py-2", "a" * 64])
def test_valid_names_are_accepted(name):
    assert CodeActConfig(python_tool_name=name).python_tool_name == name


@pytest.mark.parametrize(
    "name", ["", "execute python", "1python", "-python", "py.cell", "a" * 65, "py(code)"]
)
def test_invalid_names_are_rejected(name):
    with pytest.raises(ValidationError, match="not a valid tool name"):
        CodeActConfig(python_tool_name=name)


def test_return_result_is_rejected():
    with pytest.raises(ValidationError, match="cannot be 'return_result'"):
        CodeActConfig(python_tool_name="return_result")


@pytest.mark.asyncio
async def test_codeact_v2_return_result_alias_note_names_the_configured_tool():
    """A provider ``return_result`` call on the single-tool strategy points at the renamed cell."""
    script = [
        _call("return_result", {"result": "not a number"}, "a"),
        _call("python", {"code": "return_result(7)"}, "b"),
    ]
    result, llm = await _run(CodeActV2, CodeActConfig(python_tool_name="python"), script)

    assert result == 7
    request = _request_text(llm)
    assert "I ran your call as python code return_result(" in request
    assert not _mentions(request, "python_cell")


def test_merge_with_carries_the_name():
    merged = CodeActConfig(max_iterations=3).merge_with(CodeActConfig(python_tool_name="python"))
    assert merged.python_tool_name == "python"
    assert merged.max_iterations == 3
    reset = merged.merge_with(CodeActConfig(python_tool_name=None))
    assert reset.python_tool_name is None


def test_request_text_finds_a_name_at_the_start_of_a_line():
    call = SimpleNamespace(
        messages=(
            {"content": "Instructions\nexecute_python(code)"},
            {"content": [{"type": "text", "text": "Notes\npython_cell_state()"}]},
        ),
        tools=(),
    )
    text = _request_text(cast(FakeLLMClient, SimpleNamespace(calls=(call,))))
    assert _mentions(text, "execute_python")
    assert not _mentions(text, "python_cell")
