# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests of the ``litellm-responses`` adapter's mapping details.

As in the contract tests, LiteLLM runs for real on a replaced HTTP layer;
the request bodies checked here are what the provider would receive: the
Responses API for ``openai/`` models, the provider's own API for models
LiteLLM sends through its chat bridge.
"""

from __future__ import annotations

import hashlib
import json
import sys
from typing import Any

import litellm
import pytest
from litellm.types.llms.openai import ResponsesAPIResponse
from litellm.types.router import RetryPolicy
from pydantic import BaseModel, ValidationError

from nooa.llm import (
    LLM,
    CacheBoundary,
    Capabilities,
    Input,
    Instructions,
    LLMFailure,
    LLMRequest,
    MediaCapabilities,
    MediaSupport,
    Output,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.llm.adapters.litellm_responses import (
    LiteLLMResponsesAdapter,
    LiteLLMResponsesSettings,
)
from nooa.media import Audio, File, Image, Video
from tests.llm.adapters.litellm_chat_recordings import (
    ANTHROPIC_MODEL,
    SIGNATURE,
    THINKING,
    anthropic_error,
    completion,
    message,
    openai_error,
    text_block,
)
from tests.llm.adapters.litellm_replay import Replay, install_replay
from tests.llm.adapters.litellm_responses_recordings import (
    OPENAI_MODEL,
    REASONING_MODEL,
    function_call,
    output_text,
    reasoning_item,
    response,
)
from tests.llm.contract.suite import PNG, PNG_BASE64, Answer, LookupArgs

KEY_ENV = "NOOA_TEST_LITELLM_KEY"
OPENAI = f"openai/{OPENAI_MODEL}"
O4 = f"openai/{REASONING_MODEL}"
ANTHROPIC = f"anthropic/{ANTHROPIC_MODEL}"
GEMINI = "gemini/gemini-2.5-flash"
DEEPSEEK = "deepseek/deepseek-reasoner"
HOSTS = {
    ANTHROPIC: "api.anthropic.com",
    GEMINI: "generativelanguage.googleapis.com",
    DEEPSEEK: "api.deepseek.com",
}
LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)
CAPS = Capabilities(
    tools=True,
    structured_output=("json_schema",),
    media=MediaCapabilities(image=MediaSupport(url=True), pdf=MediaSupport(url=True)),
)


@pytest.fixture(autouse=True)
def _key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "sk-test")


class Wire:
    """An adapter on a replaying transport, and what it sent."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        model: str,
        recordings: list[dict[str, Any]],
        capabilities: Capabilities = CAPS,
        **settings: Any,
    ) -> None:
        self.replay = Replay(recordings, HOSTS.get(model, "api.openai.com"))
        install_replay(monkeypatch, self.replay)
        self.adapter = LiteLLMResponsesAdapter(
            LiteLLMResponsesSettings(model=model, api_key_env=KEY_ENV, **settings), capabilities
        )

    @property
    def body(self) -> dict[str, Any]:
        return self.replay.bodies[-1]

    def headers(self) -> Any:
        return self.replay.requests[-1].headers


class Seen:
    """A stand-in for ``litellm.aresponses`` that keeps its keyword arguments."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, reply: Any = None) -> None:
        self.kwargs: dict[str, Any] = {}
        self.reply = reply
        monkeypatch.setattr(litellm, "aresponses", self)

    async def __call__(self, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        if self.reply is None:
            raise ValueError("stop here")
        return self.reply


def ask(*parts: Any) -> Input:
    return Input(parts=list(parts) or ["Say hello."])


def request(*turns: Any, **kwargs: Any) -> LLMRequest:
    return LLMRequest(turns=list(turns) or [ask()], **kwargs)


def adapter(model: str = OPENAI, capabilities: Capabilities = CAPS, **settings: Any):
    return LiteLLMResponsesAdapter(LiteLLMResponsesSettings(model=model, **settings), capabilities)


async def fail(target: LiteLLMResponsesAdapter, req: LLMRequest) -> LLMFailure:
    with pytest.raises(LLMFailure) as caught:
        await target.send(req)
    return caught.value


def hashed(call_id: str) -> str:
    return "call_" + hashlib.sha256(call_id.encode()).hexdigest()[:24]


def texts(resp: Any) -> list[str]:
    return [p.text for p in resp.output.parts if isinstance(p, Text)]


# ---- settings ----


def test_settings_are_frozen_and_closed() -> None:
    settings = LiteLLMResponsesSettings(model=OPENAI)
    with pytest.raises(ValidationError):
        LiteLLMResponsesSettings(model=OPENAI, max_tokens=10)  # a litellm-chat key
    with pytest.raises(ValidationError):
        settings.model = "other"  # type: ignore[misc]
    assert settings.store is False and settings.instruction_role == "developer"
    assert settings.api_key_env is None  # LiteLLM's own key lookup


def test_missing_key_is_config(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV)
    with pytest.raises(LLMFailure) as caught:
        adapter(api_key_env=KEY_ENV)
    assert caught.value.kind == "config" and KEY_ENV in caught.value.message


def test_replay_scope_names_route_endpoint_and_model() -> None:
    assert adapter(ANTHROPIC).replay_scope == f"litellm-responses:bridged:default:{ANTHROPIC}"
    based = adapter("hosted_vllm/qwen3", api_base="http://vllm:8000/v1")
    assert based.replay_scope == "litellm-responses:native:http://vllm:8000/v1:hosted_vllm/qwen3"
    bridged = adapter(OPENAI, litellm_params={"use_chat_completions_api": True})
    assert bridged.replay_scope != adapter(OPENAI).replay_scope  # the routes write other items


GROQ_BASE = "https://api.groq.com/openai/v1"
ROUTES = [
    (OPENAI, None, {}, False),
    ("azure/gpt-5", None, {}, False),
    ("hosted_vllm/qwen3", "http://vllm:8000/v1", {}, False),
    ("xai/grok-4", None, {}, False),
    ("openrouter/openai/gpt-5", None, {}, False),
    (ANTHROPIC, None, {}, True),
    (GEMINI, None, {}, True),
    ("bedrock/anthropic.claude-sonnet-4-5", None, {}, True),
    ("groq/llama-3.3-70b-versatile", None, {}, True),
    ("openai/chat_completions/gpt-4.1", None, {}, True),
    (OPENAI, None, {"use_chat_completions_api": True}, True),
    ("gpt-4.1", None, {"custom_llm_provider": "groq"}, True),
    # LiteLLM finds the provider from the model string, not from api_base.
    ("gpt-4.1", GROQ_BASE, {}, False),
    # Only openai/chat_completions/ asks for the bridge; Azure keeps the name.
    ("azure/chat_completions/gpt-5", None, {}, False),
]


@pytest.mark.parametrize(("model", "api_base", "params", "bridged"), ROUTES)
def test_bridged_follows_litellm_routing(
    monkeypatch: pytest.MonkeyPatch, model: str, api_base: str | None, params: dict, bridged: bool
) -> None:
    """``bridged`` is what LiteLLM's own dispatch does with the same settings."""
    target = adapter(model, api_base=api_base, litellm_params=params)
    assert target.bridged is bridged
    dispatch = sys.modules["litellm.responses.main"]
    routes: list[str] = []

    def handler(route: str) -> Any:
        def stop(**_: Any) -> Any:
            routes.append(route)
            raise _Dispatched

        return stop

    monkeypatch.setattr(dispatch.base_llm_http_handler, "response_api_handler", handler("native"))
    monkeypatch.setattr(
        dispatch.litellm_completion_transformation_handler,
        "response_api_handler",
        handler("bridged"),
    )
    with pytest.raises(Exception):  # noqa: B017 - LiteLLM wraps what the handler raised
        litellm.responses(**target._kwargs(request()))
    assert routes == ["bridged" if bridged else "native"]


class _Dispatched(Exception):
    """Raised by a stand-in for LiteLLM's handlers, once the route is known."""


@pytest.mark.parametrize(
    ("capabilities", "problem"),
    [
        (Capabilities(media=MediaCapabilities(audio=MediaSupport())), "audio"),
        (Capabilities(media=MediaCapabilities(video=MediaSupport())), "video"),
        (Capabilities(structured_output=("grammar",)), "grammar"),
    ],
)
def test_unsendable_capabilities_are_config(capabilities: Capabilities, problem: str) -> None:
    with pytest.raises(LLMFailure) as caught:
        adapter(capabilities=capabilities)
    assert caught.value.kind == "config" and problem in caught.value.message


def test_litellm_params_reject_what_the_adapter_sets() -> None:
    for key in ("num_retries", "retry_policy", "input", "store", "include", "api_key", "text"):
        with pytest.raises(ValidationError, match=key):
            LiteLLMResponsesSettings(model=OPENAI, litellm_params={key: 1})


async def test_call_turns_litellm_retries_off(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = Seen(monkeypatch)
    target = adapter(timeout=12, litellm_params={"vertex_credentials": {"type": "x"}})
    with pytest.raises(ValueError):  # not a LiteLLM error: a bug, it propagates
        await target.send(request(Instructions(text="Be brief."), ask()))
    kwargs = seen.kwargs
    assert kwargs["input"][0] == {"type": "message", "role": "developer", "content": "Be brief."}
    assert kwargs["num_retries"] == 0 and kwargs["max_retries"] == 0
    assert kwargs["retry_policy"] == RetryPolicy()  # all counts None: no retry
    assert kwargs["timeout"] == 12 and kwargs["drop_params"] is False
    assert kwargs["store"] is False
    assert "api_key" not in kwargs  # LiteLLM looks the key up itself
    assert "include" not in kwargs  # no reasoning levels, no reasoning to send back
    assert kwargs["vertex_credentials"] == {"type": "x"}
    assert kwargs["vertex_credentials"] is not target.settings.litellm_params["vertex_credentials"]


async def test_settings_are_sent_and_globals_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    before = (litellm.drop_params, litellm.num_retries)
    wire = Wire(
        monkeypatch,
        O4,
        [response()],
        max_output_tokens=321,
        temperature=0.2,
        top_p=0.9,
        reasoning_effort="low",
        reasoning_summary="auto",
        verbosity="low",
        truncation="auto",
        service_tier="flex",
        parallel_tool_calls=False,
        user="user-1",
        extra_headers={"X-Team": "nooa"},
        extra_body={"prompt_cache_key": "agent-1"},
    )
    await wire.adapter.send(request(tools=[LOOKUP]))
    body = wire.body
    assert body["max_output_tokens"] == 321
    assert body["temperature"] == 0.2 and body["top_p"] == 0.9
    assert body["reasoning"] == {"effort": "low", "summary": "auto"}
    assert body["text"] == {"verbosity": "low"}
    assert body["truncation"] == "auto" and body["service_tier"] == "flex"
    assert body["parallel_tool_calls"] is False and body["user"] == "user-1"
    assert body["store"] is False and body["include"] == ["reasoning.encrypted_content"]
    assert body["prompt_cache_key"] == "agent-1"
    for internal in ("retry_policy", "num_retries", "max_retries", "drop_params", "timeout"):
        assert internal not in body
    assert wire.headers()["x-team"] == "nooa"
    assert wire.headers()["authorization"] == "Bearer sk-test"
    assert wire.replay.requests[-1].url.path == "/v1/responses"
    assert (litellm.drop_params, litellm.num_retries) == before


async def test_reasoning_effort_becomes_anthropic_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [message()], reasoning_effort="low", max_output_tokens=8000)
    await wire.adapter.send(request())
    assert wire.body["thinking"]["type"] == "enabled"
    assert wire.body["max_tokens"] == 8000


# ---- request mapping ----


async def test_input_and_output_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [response()])
    earlier = Output(
        parts=(
            Text(text="Let me look."),
            ToolCall(id="call_1", name="lookup", arguments='{"query":  "a"}'),
        )
    )
    await wire.adapter.send(
        request(
            Instructions(text="Be brief."),
            ask("Look it up."),
            earlier,
            Input(
                parts=[
                    "Before.",
                    ToolResult(tool_call_id="call_1", content="2.1 million"),
                    "Thanks.",
                ]
            ),
            Instructions(text="Answer in French."),
            tools=[LOOKUP],
        )
    )
    items = wire.body["input"]
    assert [(i["type"], i.get("role")) for i in items] == [
        ("message", "developer"),
        ("message", "user"),
        ("message", "assistant"),
        ("function_call", None),
        ("message", "user"),
        ("function_call_output", None),
        ("message", "user"),
        ("message", "developer"),
    ]
    assert items[2]["content"] == "Let me look."
    assert items[3] == {
        "type": "function_call",
        "call_id": "call_1",
        "name": "lookup",
        "arguments": '{"query":  "a"}',
    }
    assert items[5] == {
        "type": "function_call_output",
        "call_id": "call_1",
        "output": "2.1 million",
    }
    assert wire.body["tools"][0]["strict"] is True
    assert wire.body["tool_choice"] == "auto"


async def test_media_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [response()])
    image = Image.from_bytes(PNG, media_type="image/png")
    image.vendor_metadata["detail"] = "low"
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    pdf.vendor_metadata["filename"] = "report.pdf"
    link = File.from_url("https://example.com/a.pdf", media_type="application/pdf")
    await wire.adapter.send(request(ask("Look.", image, pdf, link)))
    parts = wire.body["input"][0]["content"]
    assert parts[1] == {
        "type": "input_image",
        "image_url": f"data:image/png;base64,{PNG_BASE64}",
        "detail": "low",
    }
    assert parts[2]["type"] == "input_file" and parts[2]["filename"] == "report.pdf"
    assert parts[2]["file_data"].startswith("data:application/pdf;base64,")
    assert parts[3] == {"type": "input_file", "file_url": "https://example.com/a.pdf"}


@pytest.mark.parametrize(
    "item",
    [
        Audio.from_bytes(b"RIFF0000WAVE", media_type="audio/wav"),
        Video.from_bytes(b"\x00\x00\x00\x18ftypmp42", media_type="video/mp4"),
        File.from_bytes(b"a,b", media_type="text/csv"),
    ],
)
async def test_unsendable_media_is_bad_request(item: Any) -> None:
    failure = await fail(adapter(), request(ask("Look.", item)))
    assert failure.kind == "bad_request"


async def test_media_of_a_tool_result_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [response()])
    image = Image.from_bytes(PNG, media_type="image/png")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    await wire.adapter.send(
        request(
            ask("Take a screenshot."),
            Output(parts=(ToolCall(id="call_1", name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="call_1", content=["Shot:", image, pdf])]),
            tools=[LOOKUP],
        )
    )
    output = wire.body["input"][-1]["output"]
    assert [part["type"] for part in output] == ["input_text", "input_image", "input_file"]


async def test_pdf_of_a_tool_result_follows_through_the_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The bridge drops files from tool outputs, so the PDF goes in a user message after it."""
    wire = Wire(monkeypatch, ANTHROPIC, [message()], CAPS)
    image = Image.from_bytes(PNG, media_type="image/png")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    await wire.adapter.send(
        request(
            ask("Read the report."),
            Output(parts=(ToolCall(id="call.1", name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="call.1", content=["Report:", image, pdf])]),
            tools=[LOOKUP],
        )
    )
    sent_id = hashed("call.1")
    messages = wire.body["messages"]
    assert messages[1]["content"][0]["id"] == sent_id
    last = messages[-1]["content"]
    assert last[0]["type"] == "tool_result" and last[0]["tool_use_id"] == sent_id
    assert [block["type"] for block in last[0]["content"]] == ["text", "image", "text"]
    assert last[1] == {"type": "text", "text": f"[files of tool result {sent_id}]"}
    assert last[2]["type"] == "document"


async def test_unsafe_tool_call_ids_stay_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    """``call.1`` and ``call_1`` would be one id after LiteLLM's rewrite; hashed they stay two."""
    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    calls = (
        ToolCall(id="call.1", name="lookup", arguments='{"query": "a"}'),
        ToolCall(id="call_1", name="lookup", arguments='{"query": "b"}'),
    )
    results = [ToolResult(tool_call_id=c.id, content=c.arguments) for c in calls]
    await wire.adapter.send(
        request(ask("Look both up."), Output(parts=calls), Input(parts=results), tools=[LOOKUP])
    )
    messages = wire.body["messages"]
    uses = [b["id"] for b in messages[1]["content"] if b["type"] == "tool_use"]
    answered = [b["tool_use_id"] for b in messages[2]["content"] if b["type"] == "tool_result"]
    assert uses == answered == [hashed("call.1"), "call_1"]


async def test_unsafe_id_of_a_native_call_is_hashed(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = Seen(monkeypatch)
    target = adapter(ANTHROPIC)
    item = function_call(call_id="call.9")
    earlier = Output(
        parts=(ToolCall(id="call.9", name="lookup", arguments="{}", native=item),),
        replay_scope=target.replay_scope,
    )
    result = Input(parts=[ToolResult(tool_call_id="call.9", content="x")])
    with pytest.raises(ValueError):
        await target.send(request(ask(), earlier, result, tools=[LOOKUP]))
    call, output = seen.kwargs["input"][1:]
    assert call == {**item, "call_id": hashed("call.9")}
    assert output["call_id"] == hashed("call.9")


async def test_native_items_go_back_exactly(monkeypatch: pytest.MonkeyPatch) -> None:
    first = response(
        reasoning_item(),
        output_text("Let me look.", phase="commentary"),
        function_call(),
        model=REASONING_MODEL,
    )
    wire = Wire(monkeypatch, O4, [first, response()])
    reply = await wire.adapter.send(request(tools=[LOOKUP]))
    assert reply.finish_reason == "tool_calls"
    result = Input(parts=[ToolResult(tool_call_id="call_Hq3nB8xYt2", content="2.1 million")])
    await wire.adapter.send(request(ask(), reply.output, result, tools=[LOOKUP]))
    items = wire.body["input"]
    sent = first["json"]["output"]
    assert items[1] == sent[0]  # the reasoning item, with its encrypted content
    assert items[2]["phase"] == "commentary"
    assert {k: v for k, v in items[2].items() if k != "content"} == {
        k: v for k, v in sent[1].items() if k != "content"
    }
    assert items[3] == sent[2]
    assert wire.body["include"] == ["reasoning.encrypted_content"]


async def test_reasoning_without_encrypted_content(monkeypatch: pytest.MonkeyPatch) -> None:
    """Natively with store off it can't be found, so it is left out; stored, it goes back."""
    item = reasoning_item(encrypted=None)
    earlier = Output(
        parts=(Reasoning(text="t", native=item), Text(text="391")),
        replay_scope=f"litellm-responses:native:default:{O4}",
    )
    turns = (ask("17 * 23?"), earlier, ask("Plus 17?"))
    off = Wire(monkeypatch, O4, [response()])
    await off.adapter.send(request(*turns))
    assert [i["type"] for i in off.body["input"]] == ["message", "message", "message"]
    stored = Wire(monkeypatch, O4, [response()], store=True)
    await stored.adapter.send(request(*turns))
    assert stored.body["input"][1] == item
    assert "include" not in stored.body


async def test_deepseek_reasoning_goes_back_through_the_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A readable reasoning text (no encrypted content) is kept: the bridge sends it back."""
    thought = "17 * 23 = 391."
    wire = Wire(
        monkeypatch,
        DEEPSEEK,
        [completion("391", reasoning_content=thought), completion("408")],
    )
    first = request(ask("17 * 23?"))
    reply = await wire.adapter.send(first)
    [reasoning] = [p for p in reply.output.parts if isinstance(p, Reasoning)]
    assert reasoning.text == thought
    await wire.adapter.send(request(*first.turns, reply.output, ask("Plus 17?")))
    assistant = wire.body["messages"][1]
    assert assistant["role"] == "assistant" and assistant["reasoning_content"] == thought


async def test_signed_thinking_goes_back_to_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        ANTHROPIC,
        [
            message(
                {"type": "thinking", "thinking": THINKING, "signature": SIGNATURE},
                {"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix"},
                {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {"query": "x"}},
            ),
            message(),
        ],
    )
    first = request(ask("Think, then look it up."), tools=[LOOKUP])
    reply = await wire.adapter.send(first)
    [reasoning] = [p for p in reply.output.parts if isinstance(p, Reasoning)]
    assert reasoning.text == THINKING
    assert reply.finish_reason == "tool_calls"
    assert texts(reply) == []  # the bridge's empty message is not a text part
    result = Input(parts=[ToolResult(tool_call_id="toolu_1", content="x")])
    await wire.adapter.send(request(*first.turns, reply.output, result, tools=[LOOKUP]))
    assistant = wire.body["messages"][1]["content"]
    assert [block["type"] for block in assistant] == ["thinking", "redacted_thinking", "tool_use"]
    assert assistant[0]["signature"] == SIGNATURE
    assert assistant[1]["data"] == "EmwKAhgBEgy3va3pzix"


GEMINI_CALL = {
    "candidates": [
        {
            "content": {
                "role": "model",
                "parts": [
                    {
                        "functionCall": {"name": "lookup", "args": {"query": "Paris"}},
                        "thoughtSignature": "CiQB0e2Kb7xJ4mXq",
                    }
                ],
            },
            "finishReason": "STOP",
            "index": 0,
        }
    ],
    "usageMetadata": {"promptTokenCount": 30, "candidatesTokenCount": 8, "totalTokenCount": 38},
    "modelVersion": "gemini-2.5-flash",
    "responseId": "resp-1",
}
GEMINI_TEXT = {
    **GEMINI_CALL,
    "candidates": [
        {"content": {"role": "model", "parts": [{"text": "Done."}]}, "finishReason": "STOP"}
    ],
}


async def test_gemini_thought_signature_goes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        GEMINI,
        [{"status": 200, "json": GEMINI_CALL}, {"status": 200, "json": GEMINI_TEXT}],
        Capabilities(tools=True),
    )
    first = request(ask("Look up Paris."), tools=[LOOKUP])
    reply = await wire.adapter.send(first)
    [call] = [p for p in reply.output.parts if isinstance(p, ToolCall)]
    result = Input(parts=[ToolResult(tool_call_id=call.id, content="2.1 million")])
    await wire.adapter.send(request(*first.turns, reply.output, result, tools=[LOOKUP]))
    model_turn = wire.body["contents"][1]
    assert model_turn["parts"][0]["thoughtSignature"] == "CiQB0e2Kb7xJ4mXq"


async def test_requests_are_built_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM changes the input it gets; the adapter's request and native data stay intact."""
    wire = Wire(monkeypatch, ANTHROPIC, [message(), message()])
    req = request(Instructions(text="Be brief."), CacheBoundary(), ask())
    await wire.adapter.send(req)
    await wire.adapter.send(req)
    assert wire.replay.bodies[0] == wire.replay.bodies[1]


async def test_cache_boundary_marks_last_part_through_the_bridge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    turns: list[Any] = [Instructions(text="Be brief."), CacheBoundary()]
    for n in range(5):
        turns += [ask(f"Question {n}"), Output(parts=(Text(text=f"Answer {n}"),)), CacheBoundary()]
    turns.append(ask("Last question"))
    await wire.adapter.send(request(*turns))
    body = wire.body
    marked = [
        block["text"]
        for block in [*body["system"], *(b for m in body["messages"] for b in m["content"])]
        if "cache_control" in block
    ]
    # six boundaries; only the last four (the longest prefixes) are marked
    assert marked == ["Answer 1", "Answer 2", "Answer 3", "Answer 4"]


@pytest.mark.parametrize(
    ("model", "settings", "recording"),
    [
        (OPENAI, {}, response()),  # natively: OpenAI caches on its own
        (GEMINI, {}, {"status": 200, "json": GEMINI_TEXT}),  # no Gemini context caching
        (ANTHROPIC, {"cache_control": False}, message()),
    ],
    ids=["openai-native", "gemini-bridged", "anthropic-off"],
)
async def test_cache_boundary_sends_no_mark(
    monkeypatch: pytest.MonkeyPatch, model: str, settings: dict, recording: dict
) -> None:
    wire = Wire(monkeypatch, model, [recording], **settings)
    await wire.adapter.send(request(Instructions(text="Be brief."), CacheBoundary(), ask()))
    assert len(wire.replay.requests) == 1
    assert "cache_control" not in json.dumps(wire.body)


async def test_no_cache_mark_leaves_the_adapter_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = Seen(monkeypatch)
    with pytest.raises(ValueError):
        await adapter().send(request(Instructions(text="Be brief."), CacheBoundary(), ask()))
    assert "cache_control" not in json.dumps(seen.kwargs["input"])


async def test_bad_tool_name_is_bad_request() -> None:
    tool = Tool(name="look up", description="d", parameters_model=LookupArgs)
    assert (await fail(adapter(), request(tools=[tool]))).kind == "bad_request"


async def test_named_tool_choice(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [response(function_call())])
    await wire.adapter.send(request(tools=[LOOKUP], tool_choice="lookup"))
    assert wire.body["tool_choice"] == {"type": "function", "name": "lookup"}


class Loose(BaseModel):
    city: str
    population: int | None = None


async def test_structured_output_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [response(output_text(json.dumps({"city": "Paris"})))])
    reply = await wire.adapter.send(request(output_type=Loose))
    assert reply.parsed == Loose(city="Paris")
    fmt = wire.body["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["name"] == "Loose" and fmt["strict"] is False


async def test_json_object_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    caps = Capabilities(structured_output=("json_object",))
    answer = output_text(json.dumps({"city": "P", "population": 1}))
    wire = Wire(monkeypatch, OPENAI, [response(answer)], caps)
    reply = await wire.adapter.send(request(output_type=Answer))
    assert reply.parsed == Answer(city="P", population=1)
    assert wire.body["text"]["format"] == {"type": "json_object"}
    assert "population" in wire.body["input"][-1]["content"]


async def test_schema_in_instructions_through_the_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    fenced = "```json\n" + json.dumps({"city": "P", "population": 1}) + "\n```"
    wire = Wire(monkeypatch, ANTHROPIC, [message(text_block(fenced))], Capabilities())
    reply = await wire.adapter.send(request(output_type=Answer))
    assert reply.parsed == Answer(city="P", population=1)
    assert "output_format" not in wire.body
    assert "population" in json.dumps(wire.body["system"])


async def test_json_schema_through_the_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = json.dumps({"city": "P", "population": 1})
    wire = Wire(monkeypatch, ANTHROPIC, [message(text_block(answer))])
    reply = await wire.adapter.send(request(output_type=Answer))
    assert reply.parsed == Answer(city="P", population=1)
    assert "population" in json.dumps(wire.body["output_format"])


# ---- response mapping ----


async def test_usage_and_cost_natively(monkeypatch: pytest.MonkeyPatch) -> None:
    usage = response(input_tokens=400, cached_tokens=300, output_tokens=50, reasoning_tokens=20)
    usage["json"]["usage"]["input_tokens_details"]["cache_write_tokens"] = 60
    wire = Wire(monkeypatch, OPENAI, [usage])
    reply = await wire.adapter.send(request())
    assert reply.usage is not None
    assert reply.usage.input_tokens == 400 and reply.usage.cached_input_tokens == 300
    assert reply.usage.cache_write_input_tokens == 60
    assert reply.usage.output_tokens == 50 and reply.usage.reasoning_tokens == 20
    assert reply.usage.cost_usd > 0  # LiteLLM's price table knows the model
    assert reply.model_name == OPENAI_MODEL


async def test_usage_through_the_bridge(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        ANTHROPIC,
        [message(input_tokens=10, cache_read=400, cache_write=200, output_tokens=7)],
    )
    reply = await wire.adapter.send(request())
    usage = reply.usage
    assert usage is not None
    assert usage.input_tokens == 610  # LiteLLM counts all input, cached included
    assert usage.cached_input_tokens == 400 and usage.cache_write_input_tokens == 200
    assert usage.output_tokens == 7 and usage.cost_usd > 0
    assert reply.model_name == ANTHROPIC_MODEL


async def test_unknown_cost_is_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, "openai/my-local-model", [response(model="my-local-model")])
    reply = await wire.adapter.send(request())
    assert reply.usage is not None and reply.usage.cost_usd == 0


async def test_cut_off_reply(monkeypatch: pytest.MonkeyPatch) -> None:
    cut = response(
        output_text('{"city": "Pa'), status="incomplete", incomplete_reason="max_output_tokens"
    )
    wire = Wire(monkeypatch, OPENAI, [cut, cut])
    assert (await wire.adapter.send(request())).finish_reason == "length"
    assert (await fail(wire.adapter, request(output_type=Answer))).kind == "output_limit"


async def test_content_filter_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    filtered = response(
        output_text('{"city": "Pa'), status="incomplete", incomplete_reason="content_filter"
    )
    wire = Wire(monkeypatch, OPENAI, [filtered, filtered])
    assert (await wire.adapter.send(request())).finish_reason == "error"
    failure = await fail(wire.adapter, request(output_type=Answer))
    assert failure.kind == "bad_request" and "content filter" in failure.message


async def test_cut_off_through_the_bridge_is_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """The bridge reports a cut-off reply as incomplete without a reason (a documented loss)."""
    wire = Wire(
        monkeypatch, ANTHROPIC, [message(text_block("Once upon"), stop_reason="max_tokens")]
    )
    reply = await wire.adapter.send(request())
    assert reply.finish_reason == "error" and texts(reply) == ["Once upon"]


async def test_cut_off_through_the_bridge_at_a_set_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    """With max_output_tokens set, a reply without a reason that used all of it was cut off."""
    cut = message(text_block('{"city": "Pa'), stop_reason="max_tokens", output_tokens=5)
    wire = Wire(monkeypatch, ANTHROPIC, [cut, cut], max_output_tokens=5)
    assert (await wire.adapter.send(request())).finish_reason == "length"
    assert (await fail(wire.adapter, request(output_type=Answer))).kind == "output_limit"


async def test_incomplete_without_a_reason_below_the_ceiling(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Below the ceiling (or without one) an incomplete reply without a reason is an error."""
    short = response(output_text('{"city": "Pa'), status="incomplete", output_tokens=3)
    wire = Wire(monkeypatch, OPENAI, [short, short, short], max_output_tokens=4)
    assert (await wire.adapter.send(request())).finish_reason == "error"
    assert (await fail(wire.adapter, request(output_type=Answer))).kind == "bad_request"
    unset = Wire(monkeypatch, OPENAI, [short])
    assert (await unset.adapter.send(request())).finish_reason == "error"
    at = response(output_text("Once"), status="incomplete", output_tokens=4)
    ceiling = Wire(monkeypatch, OPENAI, [at], max_output_tokens=4)
    assert (await ceiling.adapter.send(request())).finish_reason == "length"


async def test_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    refused = {
        "type": "message",
        "id": "msg_1",
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "refusal", "refusal": "I can't help."}],
    }
    wire = Wire(monkeypatch, OPENAI, [response(refused), response(refused)])
    reply = await wire.adapter.send(request())
    assert texts(reply) == ["I can't help."] and reply.finish_reason == "stop"
    failure = await fail(wire.adapter, request(output_type=Answer))
    assert failure.kind == "bad_request" and "refused" in failure.message


async def test_commentary_is_not_the_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = json.dumps({"city": "P", "population": 1})
    wire = Wire(
        monkeypatch,
        OPENAI,
        [response(output_text("Checking.", phase="commentary"), output_text(answer, item_id="m2"))],
    )
    reply = await wire.adapter.send(request(output_type=Answer))
    assert reply.parsed == Answer(city="P", population=1)
    assert texts(reply) == ["Checking.", answer]


@pytest.mark.parametrize(
    ("model", "reply"),
    [
        (OPENAI, response(output_text(""))),
        (OPENAI, {"status": 200, "json": {**response()["json"], "output": []}}),
        (ANTHROPIC, {"status": 200, "json": {**message()["json"], "content": []}}),
    ],
    ids=["openai-empty-text", "openai-no-output", "anthropic-empty"],
)
async def test_empty_reply_is_error(
    monkeypatch: pytest.MonkeyPatch, model: str, reply: dict[str, Any]
) -> None:
    wire = Wire(monkeypatch, model, [reply, reply])
    answer = await wire.adapter.send(request())
    assert answer.finish_reason == "error" and answer.output.parts == ()
    failure = await fail(wire.adapter, request(output_type=Answer))
    assert failure.kind == "bad_request" and "no answer" in failure.message


async def test_tool_call_reply_is_not_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [response(function_call())])
    reply = await wire.adapter.send(request(tools=[LOOKUP], output_type=Answer))
    assert reply.parsed is None and reply.finish_reason == "tool_calls"


async def test_function_call_without_call_id(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {k: v for k, v in function_call().items() if k != "call_id"}
    wire = Wire(monkeypatch, OPENAI, [response(call), response()])
    reply = await wire.adapter.send(request(tools=[LOOKUP]))
    [part] = [p for p in reply.output.parts if isinstance(p, ToolCall)]
    assert part.id == "call_0"
    result = Input(parts=[ToolResult(tool_call_id="call_0", content="x")])
    await wire.adapter.send(request(ask(), reply.output, result, tools=[LOOKUP]))
    assert wire.body["input"][1]["call_id"] == wire.body["input"][2]["call_id"] == "call_0"


@pytest.mark.parametrize(
    ("error", "kind"),
    [
        ({"code": "server_error", "message": "Something went wrong."}, "transient"),
        ({"code": "rate_limit_exceeded", "message": "Slow down."}, "rate_limit"),
        ({"code": "invalid_prompt", "message": "Flagged."}, "bad_request"),
    ],
)
async def test_failed_response(monkeypatch: pytest.MonkeyPatch, error: dict, kind: str) -> None:
    wire = Wire(monkeypatch, OPENAI, [response(status="failed", error=error)])
    failure = await fail(wire.adapter, request())
    assert failure.kind == kind and error["message"] in failure.message


@pytest.mark.parametrize("status", ["queued", "in_progress", "cancelled"])
async def test_unfinished_response_is_bad_request(
    monkeypatch: pytest.MonkeyPatch, status: str
) -> None:
    wire = Wire(monkeypatch, OPENAI, [response(status=status)])
    failure = await fail(wire.adapter, request())
    assert failure.kind == "bad_request" and status in failure.message


@pytest.mark.parametrize(
    "reply",
    [
        object(),
        ResponsesAPIResponse.model_construct(status="failed", error=None, output=[]),
        ResponsesAPIResponse.model_construct(status="completed", output="nope"),
    ],
    ids=["not-a-response", "failed-without-error", "output-not-a-list"],
)
async def test_reply_without_the_shape_is_bad_request(
    monkeypatch: pytest.MonkeyPatch, reply: Any
) -> None:
    Seen(monkeypatch, reply)
    failure = await fail(adapter(), request())
    assert failure.kind == "bad_request" and "shape" in failure.message


async def test_invalid_reply_values_are_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [response(function_call(name=""))])
    failure = await fail(wire.adapter, request(tools=[LOOKUP]))
    assert failure.kind == "bad_request" and "invalid value" in failure.message


# ---- errors ----


@pytest.mark.parametrize(
    ("model", "recording", "kind"),
    [
        (
            OPENAI,
            openai_error(429, "You exceeded your current quota.", code="insufficient_quota"),
            "config",
        ),
        (
            OPENAI,
            openai_error(
                400,
                "Invalid 'max_output_tokens': integer above maximum value. Expected a value "
                "<= 32768, but got 999999 instead.",
                code="integer_above_max_value",
            ),
            "config",
        ),
        (
            ANTHROPIC,
            anthropic_error(
                400,
                "invalid_request_error",
                "max_tokens: 999999 > 64000, which is the maximum allowed number of output tokens",
            ),
            "config",
        ),
        (OPENAI, openai_error(502, "Bad gateway", type_="server_error"), "transient"),
        (
            OPENAI,
            {**openai_error(503, "Unavailable"), "headers": {"x-should-retry": "false"}},
            "bad_request",
        ),
        (ANTHROPIC, anthropic_error(529, "overloaded_error", "Overloaded"), "transient"),
    ],
)
async def test_error_kinds(
    monkeypatch: pytest.MonkeyPatch, model: str, recording: dict[str, Any], kind: str
) -> None:
    wire = Wire(monkeypatch, model, [recording])
    failure = await fail(wire.adapter, request())
    assert failure.kind == kind and failure.status_code == recording["status"]
    assert failure.message.startswith("litellm-responses: ")


async def test_too_large_request_with_media_is_media_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    too_large = anthropic_error(
        413, "request_too_large", "Request exceeds the maximum allowed number of bytes."
    )
    wire = Wire(monkeypatch, ANTHROPIC, [too_large])
    image = Image.from_bytes(PNG, media_type="image/png")
    assert (await fail(wire.adapter, request(ask("Look.", image)))).kind == "media_limit"


async def test_retry_after_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    recording = openai_error(
        429, "Slow down", headers={"retry-after-ms": "1500", "retry-after": "9"}
    )
    wire = Wire(monkeypatch, OPENAI, [recording])
    failure = await fail(wire.adapter, request())
    assert failure.kind == "rate_limit" and failure.retry_after == 1.5


async def test_litellm_errors_without_http(monkeypatch: pytest.MonkeyPatch) -> None:
    errors = iter(
        [
            litellm.exceptions.BudgetExceededError(current_cost=2.0, max_budget=1.0),
            litellm.exceptions.UnsupportedParamsError(
                message="truncation is not supported", model="m", llm_provider="p"
            ),
            litellm.exceptions.ContextWindowExceededError(
                message="too long", model="m", llm_provider="p"
            ),
            litellm.exceptions.ServiceUnavailableError(message="down", llm_provider="p", model="m"),
        ]
    )

    async def fake(**kwargs: Any) -> Any:
        raise next(errors)

    monkeypatch.setattr(litellm, "aresponses", fake)
    target = adapter()
    kinds = [(await fail(target, request())) for _ in range(4)]
    assert [(f.kind, f.status_code) for f in kinds] == [
        ("config", None),
        ("config", None),
        ("context_window", None),
        ("transient", None),
    ]


async def test_failure_inside_litellm_is_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM wraps its own bugs into its own errors; those are not retried."""

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise KeyError("output")

    from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig

    wire = Wire(monkeypatch, OPENAI, [response()])
    monkeypatch.setattr(OpenAIResponsesAPIConfig, "transform_response_api_response", broken)
    failure = await fail(wire.adapter, request())
    assert failure.kind == "bad_request" and failure.status_code is None
    assert "KeyError" in failure.message


async def test_through_llm_retries_once_per_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside ``LLM`` the retries are the LLM class's: one request per attempt."""
    wire = Wire(
        monkeypatch,
        OPENAI,
        [openai_error(503, "overloaded", type_="server_error"), response(output_text("Hi"))],
    )
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    reply = await LLM(wire.adapter, sleep=sleep).acall(request())
    assert texts(reply) == ["Hi"]
    assert len(wire.replay.bodies) == 2 and len(waits) == 1


@pytest.mark.parametrize(
    ("model", "recording"),
    [
        (OPENAI, openai_error(503, "overloaded", type_="server_error")),
        (ANTHROPIC, anthropic_error(529, "overloaded_error", "Overloaded")),
    ],
)
async def test_send_ignores_global_num_retries(
    monkeypatch: pytest.MonkeyPatch, model: str, recording: dict[str, Any]
) -> None:
    """A process-wide litellm.num_retries doesn't make async calls retry."""
    monkeypatch.setattr(litellm, "num_retries", 3)  # restored after the test
    wire = Wire(monkeypatch, model, [recording])
    assert (await fail(wire.adapter, request())).kind == "transient"
    assert len(wire.replay.requests) == 1
    assert "retry_policy" not in wire.body


@pytest.mark.parametrize(
    ("model", "recording"),
    [
        (OPENAI, openai_error(503, "overloaded", type_="server_error")),
        (ANTHROPIC, anthropic_error(529, "overloaded_error", "Overloaded")),
    ],
)
def test_sync_send_ignores_global_num_retries(
    monkeypatch: pytest.MonkeyPatch, model: str, recording: dict[str, Any]
) -> None:
    """A process-wide litellm.num_retries doesn't make blocking calls retry."""
    monkeypatch.setattr(litellm, "num_retries", 3)  # restored after the test
    wire = Wire(monkeypatch, model, [recording])
    with pytest.raises(LLMFailure) as caught:
        wire.adapter.send_sync(request())
    assert caught.value.kind == "transient"
    assert len(wire.replay.requests) == 1
    assert "retry_policy" not in wire.body


@pytest.mark.parametrize(
    ("model", "recording"),
    [(OPENAI, response(output_text("Hi"))), (ANTHROPIC, message(text_block("Hi")))],
)
def test_sync_send(monkeypatch: pytest.MonkeyPatch, model: str, recording: dict) -> None:
    wire = Wire(monkeypatch, model, [recording])
    assert texts(wire.adapter.send_sync(request())) == ["Hi"]
