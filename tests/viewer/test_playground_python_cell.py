# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The playground re-runs a traced conversation on a model loaded with ``nooa.llm``."""

import base64

import pytest
from fastapi import HTTPException

from nooa.llm import Capabilities, Input, Instructions, Output, Text, ToolCall, ToolResult
from nooa.llm.testing import fake_llm, tool_reply
from nooa.media import Image
from nooa.viewer import trace_routes

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 16


@pytest.fixture
def loaded(monkeypatch):
    """Record what the playground loads and play one reply on a fake LLM."""
    seen: dict = {}

    def load_llm(alias, *, config, max_output_tokens):
        seen.update(alias=alias, entry=config[alias], max_output_tokens=max_output_tokens)
        # The fake model claims what the entry claims, so the request check runs as for real.
        capabilities = Capabilities.model_validate(config[alias]["capabilities"])
        seen["llm"] = fake_llm(seen.pop("reply", "ok"), model="model-x", capabilities=capabilities)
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
        "capabilities": {
            "tools": True,
            "media_input": {
                "image/*": {"inline": True, "url": True},
                "video/*": {"inline": True, "url": True},
                "audio/wav": {"inline": True, "url": False},
                "audio/mpeg": {"inline": True, "url": False},
                "application/pdf": {"inline": True, "url": False},
            },
        },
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


async def _replay(content):
    """Run the playground on one user message with ``content``."""
    return await trace_routes.run_inference(
        trace_routes.InferenceRequest(model="m", messages=[{"role": "user", "content": content}])
    )


@pytest.mark.asyncio
async def test_a_user_message_with_an_inline_image_reaches_the_model(monkeypatch, loaded):
    monkeypatch.setattr(trace_routes, "get_model_config", lambda model: None)
    data_url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    result = await _replay(
        [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": data_url}},
        ]
    )
    assert result["status"] == "success"
    (turn,) = loaded["llm"].requests[0].turns
    text, image = turn.parts
    assert text == "what is this?"
    assert isinstance(image, Image)
    assert image.media_type == "image/png"
    assert image.data_url == data_url


@pytest.mark.asyncio
async def test_a_linked_image_reaches_the_model_as_a_link(monkeypatch, loaded):
    monkeypatch.setattr(trace_routes, "get_model_config", lambda model: None)
    await _replay([{"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg"}}])
    (turn,) = loaded["llm"].requests[0].turns
    (image,) = turn.parts
    assert isinstance(image, Image)
    assert image.data_url == "https://example.com/cat.jpg"
    assert image.media_type == "image/jpeg"


def test_a_tool_result_keeps_its_image():
    data_url = "data:image/png;base64," + base64.b64encode(PNG).decode()
    turns = trace_routes.messages_to_turns(
        [
            {
                "role": "tool",
                "tool_call_id": "a",
                "content": [
                    {"type": "text", "text": "the plot"},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            }
        ]
    )
    (result,) = turns[0].parts
    text, image = result.content
    assert text == "the plot"
    assert isinstance(image, Image)


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ([{"type": "input_audio", "input_audio": {}}], "needs a URL"),
        ([{"type": "refusal", "refusal": "no"}], "'refusal'"),
        ([{"type": "video_url", "video_url": {"url": "file:///v.mp4"}}], "data: or http(s)"),
        ([{"type": "image_url", "image_url": {"url": "file:///etc/passwd"}}], "data: or http(s)"),
        ([{"type": "image_url", "image_url": {"url": "data:image/png;base64,@@"}}], "base64"),
    ],
)
def test_a_block_the_playground_cannot_replay_is_a_clear_400(content, message):
    with pytest.raises(HTTPException) as caught:
        trace_routes.messages_to_turns([{"role": "user", "content": content}])
    assert caught.value.status_code == 400
    assert message in caught.value.detail


def test_an_image_in_an_assistant_message_is_a_clear_400():
    with pytest.raises(HTTPException) as caught:
        trace_routes.messages_to_turns(
            [
                {
                    "role": "assistant",
                    "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}],
                }
            ]
        )
    assert caught.value.status_code == 400
    assert "assistant" in caught.value.detail


@pytest.mark.asyncio
async def test_an_image_keeps_its_detail_and_type_hint(monkeypatch, loaded):
    monkeypatch.setattr(trace_routes, "get_model_config", lambda model: None)
    block = {"url": "https://example.com/cat", "detail": "high", "format": "image/webp"}
    await _replay([{"type": "image_url", "image_url": block}])
    (turn,) = loaded["llm"].requests[0].turns
    (image,) = turn.parts
    assert isinstance(image, Image)
    assert image.media_type == "image/webp"
    assert image.vendor_metadata == {"detail": "high"}


@pytest.mark.asyncio
async def test_audio_video_and_pdf_blocks_reach_the_model(monkeypatch, loaded):
    from nooa.media import Audio, File, Video

    monkeypatch.setattr(trace_routes, "get_model_config", lambda model: None)
    pdf = "data:application/pdf;base64," + base64.b64encode(b"%PDF-1.4").decode()
    result = await _replay(
        [
            {
                "type": "input_audio",
                "input_audio": {"data": base64.b64encode(b"RIFF").decode(), "format": "wav"},
            },
            {"type": "video_url", "video_url": {"url": "https://example.com/clip.mp4"}},
            {"type": "file", "file": {"file_data": pdf}},
        ]
    )
    assert result["status"] == "success"
    (turn,) = loaded["llm"].requests[0].turns
    audio, video, file = turn.parts
    assert isinstance(audio, Audio) and audio.media_type == "audio/wav"
    assert isinstance(video, Video) and video.media_type == "video/mp4"
    assert isinstance(file, File) and file.media_type == "application/pdf"


@pytest.mark.parametrize(
    "model_config", [None, {"endpoint": "https://gw.example/v1", "api_key_env": "VIEWER_KEY"}]
)
def test_the_playground_entry_loads_with_the_real_loader(monkeypatch, model_config):
    """The entry claims only what litellm-chat can send, so loading it succeeds."""
    pytest.importorskip("litellm")
    from nooa.llm import load_llm

    monkeypatch.setenv("VIEWER_KEY", "sk-test")
    monkeypatch.setattr(trace_routes, "get_model_config", lambda model: model_config)
    monkeypatch.setattr(trace_routes, "get_known_api_key_patterns", lambda: ["VIEWER_KEY"])
    request = trace_routes.InferenceRequest(
        model="openai/model", messages=[{"role": "user", "content": "hi"}]
    )
    llm = load_llm(
        request.model,
        config={request.model: trace_routes._playground_entry(request)},
        max_output_tokens=4096,
    )
    media = llm.capabilities.media_input
    assert media["image/*"].url and media["video/*"].url
    assert media["audio/wav"].inline and not media["audio/wav"].url
    assert media["application/pdf"].inline and not media["application/pdf"].url
