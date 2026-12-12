# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The playground re-runs a traced conversation on a model loaded with ``nooa.llm``."""

import pytest

from nooa.llm import Input, Instructions, Output, Text, ToolCall, ToolResult
from nooa.llm.testing import fake_llm, tool_reply
from nooa.viewer import trace_routes


@pytest.fixture
def loaded(monkeypatch):
    """Record what the playground loads and play one reply on a fake LLM."""
    seen: dict = {}

    def load_llm(alias, *, config, max_output_tokens):
        seen.update(alias=alias, entry=config[alias], max_output_tokens=max_output_tokens)
        seen["llm"] = fake_llm(seen.pop("reply", "ok"), model="model-x")
        return seen["llm"]

    monkeypatch.setattr("nooa.llm.load_llm", load_llm)
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("tool_name", ["execute_python", "python_cell"])
async def test_playground_declares_historical_python_tool(monkeypatch, loaded, tool_name):
    monkeypatch.setattr(trace_routes, "get_model_config", lambda model: None)
    result = await trace_routes.run_inference(
        trace_routes.InferenceRequest(
            model="openai/model",
            messages=[
                {"role": "system", "content": "be brief"},
                {"role": "user", "content": "add"},
                {
                    "role": "assistant",
                    "tool_calls": [
                        {"id": "call", "name": tool_name, "arguments": {"code": "1 + 1"}}
                    ],
                },
                {"role": "tool", "tool_call_id": "call", "content": "2"},
            ],
        )
    )
    assert result["status"] == "success"
    assert result["response"]["content"] == "ok"
    assert result["model"] == "model-x"
    request = loaded["llm"].requests[0]
    tools = {tool.name: tool for tool in request.tools}
    assert tools[tool_name].parameters_model.model_json_schema()["required"] == ["code"]
    assert "python_cell" not in {
        tool["function"]["name"] for tool in trace_routes.DEFAULT_SANDBOX_TOOLS
    }
    assert request.turns == (
        Instructions(text="be brief"),
        Input(parts=("add",)),
        Output(parts=(ToolCall(id="call", name=tool_name, arguments='{"code": "1 + 1"}'),)),
        Input(parts=(ToolResult(tool_call_id="call", content="2"),)),
    )
    assert loaded["entry"] == {
        "adapter": "litellm-chat",
        "model": "openai/model",
        "temperature": 0.7,
        "capabilities": {"tools": True},
    }
    assert loaded["max_output_tokens"] == 4096


@pytest.mark.asyncio
async def test_a_reply_with_a_tool_call_comes_back_as_a_chat_message(monkeypatch, loaded):
    monkeypatch.setattr(trace_routes, "get_model_config", lambda model: None)
    loaded["reply"] = tool_reply("execute_python", {"code": "2 * 3"})
    result = await trace_routes.run_inference(
        trace_routes.InferenceRequest(model="m", messages=[{"role": "user", "content": "go"}])
    )
    (call,) = result["response"]["tool_calls"]
    assert call["type"] == "function"
    assert call["function"]["name"] == "execute_python"
    assert call["function"]["arguments"] == '{"code": "2 * 3"}'
    assert result["response"]["content"] is None


@pytest.mark.asyncio
@pytest.mark.parametrize(("key", "allowed"), [("VIEWER_KEY", True), ("HOME", False)])
async def test_a_custom_model_reads_only_a_key_the_viewer_config_names(
    monkeypatch, loaded, key, allowed
):
    monkeypatch.setattr(
        trace_routes,
        "get_model_config",
        lambda model: {"endpoint": "https://gw.example/v1", "api_key_env": key},
    )
    monkeypatch.setattr(trace_routes, "get_known_api_key_patterns", lambda: ["VIEWER_KEY"])
    await trace_routes.run_inference(
        trace_routes.InferenceRequest(model="qwen", messages=[{"role": "user", "content": "hi"}])
    )
    assert loaded["entry"]["api_base"] == "https://gw.example/v1"
    assert loaded["entry"]["model"] == "openai/qwen"
    assert ("api_key_env" in loaded["entry"]) is allowed
    if allowed:
        assert loaded["entry"]["api_key_env"] == "VIEWER_KEY"


def test_an_assistant_turn_keeps_its_text_and_calls():
    turns = trace_routes.messages_to_turns(
        [
            {
                "role": "assistant",
                "content": "let me check",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "done"},
        ]
    )
    assert turns[0] == Output(
        parts=(Text(text="let me check"), ToolCall(id="a", name="f", arguments="{}"))
    )


def test_tool_results_and_the_next_user_message_are_one_input():
    turns = trace_routes.messages_to_turns(
        [
            {"role": "user", "content": "start"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "f", "arguments": "{}"}},
                    {"id": "b", "type": "function", "function": {"name": "g", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "tool_call_id": "a", "content": "one"},
            {"role": "tool", "tool_call_id": "b", "content": "two"},
            {"role": "user", "content": "and now?"},
        ]
    )
    assert len(turns) == 3
    assert turns[0] == Input(parts=("start",))
    assert turns[2] == Input(
        parts=(
            ToolResult(tool_call_id="a", content="one"),
            ToolResult(tool_call_id="b", content="two"),
            "and now?",
        )
    )
