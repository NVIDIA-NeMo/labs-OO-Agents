# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests of the ``litellm-chat`` adapter's mapping details.

As in the contract tests, LiteLLM runs for real on a replaced HTTP layer;
the request bodies checked here are what the provider would receive.
"""

from __future__ import annotations

import base64
import hashlib
import json
from typing import Annotated, Any, Literal

import pytest

# The LiteLLM SDK is an optional extra (nooa[litellm]); without it these tests do not apply.
litellm = pytest.importorskip("litellm")
from litellm.types.router import RetryPolicy
from pydantic import BaseModel, Field, ValidationError

from nooa.llm import (
    LLM,
    AuthError,
    BadRequest,
    CacheBoundary,
    Capabilities,
    ConfigError,
    ContextExceeded,
    Input,
    Instructions,
    LLMRequest,
    MediaLimit,
    MediaRejected,
    MediaSupport,
    ModelError,
    Output,
    OutputLimit,
    RateLimited,
    Reasoning,
    Refused,
    Text,
    Tool,
    ToolCall,
    ToolResult,
    Transient,
)
from nooa.llm.adapters._shared import json_instruction, tool_schema
from nooa.llm.adapters.litellm_chat import (
    LiteLLMChatAdapter,
    LiteLLMChatSettings,
    _cost,
    _schema_name,
    _strict_schema,
)
from nooa.media import Audio, File, Image, Video
from tests.llm.adapters.litellm_chat_test_helpers import (
    ANTHROPIC_MODEL,
    OPENAI_MODEL,
    SIGNATURE,
    THINKING,
    Replay,
    anthropic_error,
    anthropic_lookup,
    completion,
    install_replay,
    message,
    openai_error,
    openai_lookup,
    replay_check,  # noqa: F401 - autouse fixture
    text_block,
)
from tests.llm.contract.llm_suite import PNG, PNG_BASE64, Answer, LookupArgs

KEY_ENV = "NOOA_TEST_LITELLM_KEY"
OPENAI = f"openai/{OPENAI_MODEL}"
ANTHROPIC = f"anthropic/{ANTHROPIC_MODEL}"
GEMINI = "gemini/gemini-2.5-flash"
GEMINI_HOST = "generativelanguage.googleapis.com"
HOSTS = {
    OPENAI: "api.openai.com",
    ANTHROPIC: "api.anthropic.com",
    GEMINI: GEMINI_HOST,
    "deepseek/deepseek-reasoner": "api.deepseek.com",
}
LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)
ALL_MEDIA = Capabilities(
    tools=True,
    media_input={
        "image/*": MediaSupport(url=True),
        "application/pdf": MediaSupport(),
        "audio/wav": MediaSupport(),
        "audio/mpeg": MediaSupport(),
        "video/*": MediaSupport(url=True),
    },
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
        capabilities: Capabilities = ALL_MEDIA,
        **settings: Any,
    ) -> None:
        self.replay = Replay(recordings, HOSTS.get(model, "api.openai.com"))
        install_replay(monkeypatch, self.replay)
        settings.setdefault("response_format", "json_schema")
        self.adapter = LiteLLMChatAdapter(
            LiteLLMChatSettings(model=model, api_key_env=KEY_ENV, **settings), capabilities
        )

    @property
    def body(self) -> dict[str, Any]:
        return self.replay.bodies[-1]

    def headers(self) -> Any:
        return self.replay.requests[-1].headers


def ask(*parts: Any) -> Input:
    return Input(parts=list(parts) or ["Say hello."])


def request(*turns: Any, **kwargs: Any) -> LLMRequest:
    return LLMRequest(turns=list(turns) or [ask()], **kwargs)


async def fail(adapter: LiteLLMChatAdapter, req: LLMRequest) -> ModelError:
    with pytest.raises(ModelError) as caught:
        await adapter.asend(req)
    return caught.value


# ---- settings ----


def test_settings_are_frozen_and_closed() -> None:
    settings = LiteLLMChatSettings(model=OPENAI)
    with pytest.raises(ValidationError):
        LiteLLMChatSettings(model=OPENAI, base_url="https://x")  # an openai-chat key
    with pytest.raises(ValidationError):
        settings.model = "other"  # type: ignore[misc]
    assert settings.api_key_env is None  # LiteLLM's own key lookup


def test_missing_key_fails_the_first_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV)
    target = LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI, api_key_env=KEY_ENV), ALL_MEDIA)
    with pytest.raises(ModelError) as caught:
        target.send(request())  # fails before LiteLLM is called
    assert type(caught.value) is ConfigError
    assert KEY_ENV in caught.value.message


@pytest.mark.parametrize(
    ("media", "problem"),
    [
        ({"application/pdf": MediaSupport(url=True)}, "as links (PDFs"),
        ({"audio/wav": MediaSupport(url=True)}, "as links (audio"),
        ({"audio/flac": MediaSupport()}, "WAV or MP3 only"),
        ({"audio/*": MediaSupport()}, "list audio/wav or audio/mpeg"),
        ({"text/plain": MediaSupport()}, "text/plain"),
    ],
)
def test_unsendable_capabilities_are_config(media: dict[str, MediaSupport], problem: str) -> None:
    with pytest.raises(ModelError) as caught:
        LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI), Capabilities(media_input=media))
    assert type(caught.value) is ConfigError and problem in caught.value.message


def test_unknown_response_format_is_rejected() -> None:
    with pytest.raises(ValidationError, match="response_format"):
        LiteLLMChatSettings(model=OPENAI, response_format="grammar")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("media_output", "settings", "problem"),
    [
        (("video/*",), {}, "video"),
        (("image/png",), {}, "image"),
        (("audio/*",), {}, "audio"),
        (("text/plain",), {}, "text/plain"),
    ],
)
def test_media_output_needs_the_settings_that_enable_it(
    media_output: tuple[Any, ...], settings: dict[str, Any], problem: str
) -> None:
    with pytest.raises(ModelError) as caught:
        LiteLLMChatAdapter(
            LiteLLMChatSettings(model=OPENAI, **settings), Capabilities(media_output=media_output)
        )
    assert type(caught.value) is ConfigError and problem in caught.value.message


async def test_settings_are_sent_and_globals_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    before = (litellm.drop_params, litellm.num_retries)
    wire = Wire(
        monkeypatch,
        OPENAI,
        [completion()],
        temperature=0.2,
        top_p=0.9,
        max_output_tokens=321,
        extra_headers={"X-Team": "nooa"},
        extra_body={"service_tier": "flex"},
        stop=["END"],
        seed=7,
        frequency_penalty=0.5,
        presence_penalty=-0.5,
        user="user-1",
    )
    await wire.adapter.asend(request(Instructions(text="Be brief."), ask()))
    body = wire.body
    assert body["temperature"] == 0.2 and body["top_p"] == 0.9
    assert body["stop"] == ["END"] and body["seed"] == 7 and body["user"] == "user-1"
    assert body["frequency_penalty"] == 0.5 and body["presence_penalty"] == -0.5
    for internal in ("retry_policy", "num_retries", "max_retries", "drop_params"):
        assert internal not in body
    assert body.get("max_tokens") == 321 or body.get("max_completion_tokens") == 321
    assert body["service_tier"] == "flex"
    assert wire.headers()["x-team"] == "nooa"
    assert wire.headers()["authorization"] == "Bearer sk-test"
    assert (litellm.drop_params, litellm.num_retries) == before


async def test_top_k_on_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [message()], top_k=40)
    await wire.adapter.asend(request())
    assert wire.body["top_k"] == 40


def test_litellm_params_reject_what_the_adapter_sets() -> None:
    for key in ("num_retries", "max_retries", "messages", "model", "retry_policy", "api_key"):
        with pytest.raises(ValidationError, match=key):
            LiteLLMChatSettings(model=OPENAI, litellm_params={key: 1})


async def test_litellm_params_are_keyword_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise ValueError("stop here")

    monkeypatch.setattr(litellm, "acompletion", fake)
    params = {"aws_region_name": "eu-west-1", "vertex_credentials": {"type": "x"}}
    adapter = LiteLLMChatAdapter(
        LiteLLMChatSettings(model="bedrock/anthropic.claude-x", litellm_params=params),
        Capabilities(),
    )
    with pytest.raises(ValueError):
        await adapter.asend(request())
    assert seen["aws_region_name"] == "eu-west-1"
    assert seen["vertex_credentials"] == {"type": "x"}
    assert seen["vertex_credentials"] is not params["vertex_credentials"]  # a fresh copy
    assert "extra_body" not in seen


def test_connection_settings_are_not_request_fields() -> None:
    for key in ("api_base", "api_version", "extra_headers"):
        with pytest.raises(ValidationError, match=key):
            LiteLLMChatSettings(model=OPENAI, reasoning_settings={"low": {key: "x"}})
        with pytest.raises(ValidationError, match=key):
            LiteLLMChatSettings(model=OPENAI, litellm_params={key: "x"})


async def test_connection_settings_are_keyword_arguments(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise ValueError("stop here")

    monkeypatch.setattr(litellm, "acompletion", fake)
    headers = {"X-Team": "nooa"}
    settings = LiteLLMChatSettings(
        model="azure/my-deployment",
        api_base="https://example.openai.azure.com",
        api_version="2024-10-21",
        extra_headers=headers,
    )
    with pytest.raises(ValueError):
        await LiteLLMChatAdapter(settings, Capabilities()).asend(request())
    assert seen["api_base"] == "https://example.openai.azure.com"
    assert seen["api_version"] == "2024-10-21"
    assert seen["extra_headers"] == headers and seen["extra_headers"] is not headers


async def test_reasoning_effort_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    levels = Capabilities(reasoning_levels=("low", "high"))
    wire = Wire(monkeypatch, "openai/o4-mini", [completion()], levels, reasoning_level="high")
    await wire.adapter.asend(request())
    assert wire.body["reasoning_effort"] == "high"


async def test_reasoning_settings_replace_the_effort(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        OPENAI,
        [completion()],
        Capabilities(reasoning_levels=("off", "high")),
        reasoning_level="off",
        reasoning_settings={"off": {"extra_body": {"enable_thinking": False}, "temperature": 0.3}},
    )
    await wire.adapter.asend(request())
    assert "reasoning_effort" not in wire.body
    assert wire.body["temperature"] == 0.3
    assert wire.body["enable_thinking"] is False


def test_unknown_level_and_high_ceiling_are_config() -> None:
    caps = Capabilities(reasoning_levels=("low",), max_output_tokens=100)
    for settings in ({"reasoning_level": "high"}, {"max_output_tokens": 101}):
        with pytest.raises(ConfigError):
            LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI, **settings), caps)


async def test_reasoning_effort_becomes_anthropic_thinking(monkeypatch: pytest.MonkeyPatch) -> None:
    levels = Capabilities(reasoning_levels=("low",))
    wire = Wire(monkeypatch, ANTHROPIC, [message()], levels, reasoning_level="low")
    await wire.adapter.asend(request())
    assert wire.body["thinking"]["type"] == "enabled"


async def test_prompt_cache_key_reaches_openai(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion(), completion()], prompt_cache_key="llm-1")
    await wire.adapter.asend(request())
    assert wire.body["prompt_cache_key"] == "llm-1"
    wire.adapter.send(request())
    assert wire.body["prompt_cache_key"] == "llm-1"


async def test_each_adapter_makes_its_own_prompt_cache_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = []
    for _ in range(2):
        wire = Wire(monkeypatch, OPENAI, [completion(), completion()])
        await wire.adapter.asend(request())
        first = wire.body["prompt_cache_key"]
        await wire.adapter.asend(request())
        assert wire.body["prompt_cache_key"] == first  # the same for every call
        keys.append(first)
    assert keys[0] != keys[1] and all(len(key) == 32 for key in keys)


async def test_prompt_cache_key_is_left_out_where_litellm_rejects_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiteLLM raises an unsupported-parameter error for Anthropic and Gemini; they get no key."""
    wire = Wire(monkeypatch, ANTHROPIC, [message()], prompt_cache_key="llm-1")
    await wire.adapter.asend(request())
    assert "prompt_cache_key" not in json.dumps(wire.body)
    wire = Wire(monkeypatch, GEMINI, [{"status": 200, "json": GEMINI_TEXT}], prompt_cache_key="k")
    await wire.adapter.asend(request())
    assert "prompt_cache_key" not in json.dumps(wire.body)
    # Why the adapter checks first. Other code in the process may set the global
    # litellm.drop_params=True, which makes LiteLLM drop the key and send the call.
    monkeypatch.setattr(litellm, "drop_params", False)
    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.completion(
            model=ANTHROPIC, messages=[{"role": "user", "content": "Hi"}], prompt_cache_key="k"
        )


def test_prompt_cache_key_is_not_a_litellm_param() -> None:
    with pytest.raises(ValidationError, match="prompt_cache_key"):
        LiteLLMChatSettings(model=OPENAI, litellm_params={"prompt_cache_key": "k"})


@pytest.mark.parametrize(
    "key", ["timeout", "drop_params", "modalities", "audio", "model_list", "fallbacks"]
)
def test_litellm_params_cannot_set_what_the_adapter_owns(key: str) -> None:
    with pytest.raises(ValidationError, match=key):
        LiteLLMChatSettings(model=OPENAI, litellm_params={key: 5})


async def test_call_turns_litellm_retries_off(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise ValueError("stop here")

    monkeypatch.setattr(litellm, "acompletion", fake)
    adapter = LiteLLMChatAdapter(
        LiteLLMChatSettings(model=OPENAI, timeout=12, instruction_role="developer"), Capabilities()
    )
    with pytest.raises(ValueError):  # not a LiteLLM error: a bug, it propagates
        await adapter.asend(request(Instructions(text="Be brief."), ask()))
    assert seen["messages"][0] == {"role": "developer", "content": "Be brief."}
    assert seen["num_retries"] == 0 and seen["max_retries"] == 0
    assert seen["retry_policy"] == RetryPolicy()  # all counts None: no retry
    assert seen["timeout"] == 12 and seen["drop_params"] is False
    assert "api_key" not in seen  # LiteLLM looks the key up itself


async def test_drop_params_is_passed_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise ValueError("stop here")

    monkeypatch.setattr(litellm, "acompletion", fake)
    before = litellm.drop_params
    adapter = LiteLLMChatAdapter(
        LiteLLMChatSettings(model=OPENAI, drop_params=True), Capabilities()
    )
    with pytest.raises(ValueError):
        await adapter.asend(request())
    assert seen["drop_params"] is True
    assert litellm.drop_params == before  # never the process-wide setting


# ---- request mapping ----


async def test_input_and_output_mapping(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion()])
    output = Output(
        parts=(
            Text(text="Let me look."),
            Text(text="One moment."),
            ToolCall(id="call_1", name="lookup", arguments='{"query":  "a"}'),
        )
    )
    await wire.adapter.asend(
        request(
            Instructions(text="Be brief."),
            ask("Look it up."),
            output,
            Input(parts=[ToolResult(tool_call_id="call_1", content="2.1 million"), "Thanks."]),
            Instructions(text="Answer in French."),
            tools=[LOOKUP],
        )
    )
    messages = wire.body["messages"]
    assert [m["role"] for m in messages] == [
        "system",
        "user",
        "assistant",
        "tool",
        "user",
        "system",
    ]
    assert messages[2]["content"] == "Let me look.\nOne moment."
    assert messages[2]["tool_calls"][0]["function"]["arguments"] == '{"query":  "a"}'
    assert messages[3] == {"role": "tool", "tool_call_id": "call_1", "content": "2.1 million"}
    assert messages[5]["content"] == "Answer in French."


async def test_media_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion()])
    image = Image.from_bytes(PNG, media_type="image/png")
    image.vendor_metadata["detail"] = "low"
    audio = Audio.from_bytes(b"RIFF0000WAVE", media_type="audio/wav")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    video = Video.from_bytes(b"\x00\x00\x00\x18ftypmp42", media_type="video/mp4")
    await wire.adapter.asend(request(ask("Look.", image, audio, pdf, video)))
    parts = wire.body["messages"][0]["content"]
    assert parts[1] == {
        "type": "image_url",
        "image_url": {"url": f"data:image/png;base64,{PNG_BASE64}", "detail": "low"},
    }
    assert parts[2]["type"] == "input_audio"
    assert parts[2]["input_audio"] == {
        "data": base64.b64encode(b"RIFF0000WAVE").decode(),
        "format": "wav",
    }
    assert parts[3]["type"] == "file"
    assert parts[3]["file"]["filename"] == "document.pdf"
    assert parts[3]["file"]["file_data"].startswith("data:application/pdf;base64,")
    assert parts[4]["type"] == "file"
    assert parts[4]["file"]["file_data"].startswith("data:video/mp4;base64,")


async def test_media_on_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    image = Image.from_bytes(PNG, media_type="image/png")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    await wire.adapter.asend(request(ask("Look.", image, pdf)))
    blocks = wire.body["messages"][0]["content"]
    assert blocks[1] == {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": PNG_BASE64},
    }
    assert blocks[2]["type"] == "document"
    assert blocks[2]["source"]["media_type"] == "application/pdf"


@pytest.mark.parametrize(
    "item",
    [
        Audio.from_bytes(b"OggS", media_type="audio/ogg"),
        File.from_bytes(b"a,b", media_type="text/csv"),
    ],
)
async def test_unsendable_media_is_bad_request(item: Any) -> None:
    adapter = LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI), ALL_MEDIA)
    failure = await fail(adapter, request(ask("Look.", item)))
    assert type(failure) is BadRequest


async def test_media_of_a_tool_result_follow_in_a_user_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    image = Image.from_bytes(PNG, media_type="image/png")
    await wire.adapter.asend(
        request(
            ask("Take a screenshot."),
            Output(parts=(ToolCall(id="call.1", name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="call.1", content=["Screenshot:", image])]),
            tools=[LOOKUP],
        )
    )
    # LiteLLM joins the tool result and the user message into one user turn;
    # the id Anthropic would reject is hashed, the same for the call and its result
    sent_id = hashed("call.1")
    last = wire.body["messages"][-1]["content"]
    assert last[0]["type"] == "tool_result"
    assert last[0]["tool_use_id"] == wire.body["messages"][1]["content"][0]["id"] == sent_id
    assert "Screenshot:" in json.dumps(last[0]["content"])
    assert last[1] == {"type": "text", "text": f"[media of tool result {sent_id}]"}
    assert last[2]["type"] == "image"


def hashed(call_id: str) -> str:
    return "call_" + hashlib.sha256(call_id.encode()).hexdigest()[:24]


async def test_unsafe_tool_call_ids_stay_distinct(monkeypatch: pytest.MonkeyPatch) -> None:
    """``call.1`` and ``call_1`` would be one id after LiteLLM's rewrite; hashed they stay two."""
    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    calls = (
        ToolCall(id="call.1", name="lookup", arguments='{"query": "a"}'),
        ToolCall(id="call_1", name="lookup", arguments='{"query": "b"}'),
    )
    results = [ToolResult(tool_call_id=c.id, content=c.arguments) for c in calls]
    await wire.adapter.asend(
        request(ask("Look both up."), Output(parts=calls), Input(parts=results), tools=[LOOKUP])
    )
    uses = [b["id"] for b in wire.body["messages"][1]["content"] if b["type"] == "tool_use"]
    answered = [
        b["tool_use_id"] for b in wire.body["messages"][2]["content"] if b["type"] == "tool_result"
    ]
    assert uses == answered == [hashed("call.1"), "call_1"]


async def test_a_reply_call_without_an_id_gets_a_unique_stand_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An empty id becomes ``call_<i>``, never one the reply or the history already uses."""
    recording = openai_lookup(call_id="")
    calls = recording["json"]["choices"][0]["message"]["tool_calls"]
    calls.append({**calls[0], "id": "call_0"})
    history = (
        ask("Look it up."),
        Output(parts=(ToolCall(id="call_0_1", name="lookup", arguments="{}"),)),
        Input(parts=[ToolResult(tool_call_id="call_0_1", content="done")]),
    )
    wire = Wire(monkeypatch, OPENAI, [recording])
    response = await wire.adapter.asend(request(*history, tools=[LOOKUP]))
    ids = [p.id for p in response.output.parts if isinstance(p, ToolCall)]
    assert ids == ["call_0_2", "call_0"]


async def test_reasoning_content_goes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    earlier = Output(
        parts=(
            Reasoning(text="think", native={"reasoning_content": "think"}),
            Text(text="391"),
        )
    )
    turns = (ask("17 * 23?"), earlier, ask("Plus 17?"))
    sent = Wire(monkeypatch, "deepseek/deepseek-reasoner", [completion()])
    await sent.adapter.asend(request(*turns))
    assert sent.body["messages"][1]["reasoning_content"] == "think"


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
    response = await wire.adapter.asend(first)
    [reasoning] = [p for p in response.output.parts if isinstance(p, Reasoning)]
    assert reasoning.text == THINKING
    assert any(isinstance(p, ToolCall) for p in response.output.parts)
    follow_up = request(
        *first.turns,
        response.output,
        Input(parts=[ToolResult(tool_call_id="toolu_1", content="x")]),
        tools=[LOOKUP],
    )
    await wire.adapter.asend(follow_up)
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
    "usageMetadata": {
        "promptTokenCount": 30,
        "candidatesTokenCount": 8,
        "totalTokenCount": 52,
        "thoughtsTokenCount": 14,
        "cachedContentTokenCount": 12,
    },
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
    replay = Replay(
        [{"status": 200, "json": GEMINI_CALL}, {"status": 200, "json": GEMINI_TEXT}],
        "generativelanguage.googleapis.com",
    )
    install_replay(monkeypatch, replay)
    adapter = LiteLLMChatAdapter(
        LiteLLMChatSettings(model="gemini/gemini-2.5-flash", api_key_env=KEY_ENV),
        Capabilities(tools=True),
    )
    first = request(ask("Look up Paris."), tools=[LOOKUP])
    response = await adapter.asend(first)
    [call] = [p for p in response.output.parts if isinstance(p, ToolCall)]
    assert response.usage is not None
    assert response.usage.reasoning_tokens == 14 and response.usage.cached_input_tokens == 12
    result = Input(parts=[ToolResult(tool_call_id=call.id, content="2.1 million")])
    await adapter.asend(request(*first.turns, response.output, result, tools=[LOOKUP]))
    model_turn = replay.bodies[-1]["contents"][1]
    assert model_turn["parts"][0]["thoughtSignature"] == "CiQB0e2Kb7xJ4mXq"


async def test_requests_are_built_fresh(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM changes the messages it gets; the adapter's request and native data stay intact."""
    wire = Wire(monkeypatch, OPENAI, [completion(), completion()])
    req = request(Instructions(text="Be brief."), CacheBoundary(), ask())
    await wire.adapter.asend(req)
    await wire.adapter.asend(req)
    assert wire.replay.bodies[0] == wire.replay.bodies[1]


async def test_cache_boundary_marks_last_part_on_anthropic(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    turns: list[Any] = [Instructions(text="Be brief."), CacheBoundary()]
    for n in range(5):
        turns += [ask(f"Question {n}"), Output(parts=(Text(text=f"Answer {n}"),)), CacheBoundary()]
    turns.append(ask("Last question"))
    await wire.adapter.asend(request(*turns))
    body = wire.body
    marked = [
        block["text"]
        for block in [*body["system"], *(b for m in body["messages"] for b in m["content"])]
        if "cache_control" in block
    ]
    # six boundaries; only the last four (the longest prefixes) are marked
    assert marked == ["Answer 1", "Answer 2", "Answer 3", "Answer 4"]


async def test_cache_boundary_on_openai_sends_no_mark(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion()])
    await wire.adapter.asend(request(Instructions(text="Be brief."), CacheBoundary(), ask()))
    assert "cache_control" not in json.dumps(wire.body)  # LiteLLM strips it for OpenAI


async def test_cache_marks_off_on_gemini_makes_one_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """A mark would make LiteLLM create a Gemini context cache: two more calls, billed storage."""
    wire = Wire(monkeypatch, GEMINI, [{"status": 200, "json": GEMINI_TEXT}], cache_marks=False)
    long = Instructions(text="Answer in French. " * 3000)
    await wire.adapter.asend(request(long, CacheBoundary(), ask()))
    assert [r.url.path for r in wire.replay.requests] == [
        "/v1beta/models/gemini-2.5-flash:generateContent"
    ]
    assert "cachedContent" not in wire.body and "cache_control" not in json.dumps(wire.body)


@pytest.mark.parametrize("cache_marks", [True, False])
async def test_cache_marks_setting_decides_the_marks(
    monkeypatch: pytest.MonkeyPatch, cache_marks: bool
) -> None:
    """The setting alone decides, whatever the model's provider prefix."""
    seen: dict[str, Any] = {}

    async def fake(**kwargs: Any) -> Any:
        seen.update(kwargs)
        raise ValueError("stop here")

    monkeypatch.setattr(litellm, "acompletion", fake)
    adapter = LiteLLMChatAdapter(
        LiteLLMChatSettings(model="vertex_ai/gemini-2.5-pro", cache_marks=cache_marks),
        Capabilities(),
    )
    with pytest.raises(ValueError):
        await adapter.asend(request(Instructions(text="Be brief."), CacheBoundary(), ask()))
    assert ("cache_control" in json.dumps(seen["messages"])) is cache_marks


async def test_bad_tool_name_is_bad_request() -> None:
    adapter = LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI), ALL_MEDIA)
    # Tool itself rejects the name; the adapter checks again for tools built around it
    tool = Tool.model_construct(name="look up", description="d", parameters_model=LookupArgs)
    failure = await fail(adapter, request(tools=[tool]))
    assert type(failure) is BadRequest


class Loose(BaseModel):
    city: str
    population: int | None = None


async def test_schema_with_optional_field_is_not_strict(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion(json.dumps({"city": "Paris"}))])
    response = await wire.adapter.asend(request(output_type=Loose))
    assert response.parsed == Loose(city="Paris")
    assert wire.body["response_format"]["json_schema"]["strict"] is False


async def test_json_object_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = completion(json.dumps({"city": "P", "population": 1}))
    wire = Wire(monkeypatch, OPENAI, [answer], response_format="json_object")
    response = await wire.adapter.asend(request(output_type=Answer))
    assert response.parsed == Answer(city="P", population=1)
    assert wire.body["response_format"] == {"type": "json_object"}
    # the schema joins the last user message: no system message after the start
    last = wire.body["messages"][-1]
    assert last["role"] == "user" and "population" in json.dumps(last["content"])
    assert all(message["role"] != "system" for message in wire.body["messages"])


async def test_json_schema_is_the_default_response_format(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert LiteLLMChatSettings(model=OPENAI).response_format == "json_schema"
    answer = completion(json.dumps({"city": "P", "population": 1}))
    wire = Wire(monkeypatch, OPENAI, [answer])
    await wire.adapter.asend(request(output_type=Answer))
    assert wire.body["response_format"]["type"] == "json_schema"


async def test_the_schema_instruction_follows_an_answer_as_user_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    answer = completion(json.dumps({"city": "P", "population": 1}))
    wire = Wire(monkeypatch, OPENAI, [answer], response_format=None)
    turns = (Instructions(text="Be brief."), ask(), Output(parts=(Text(text="Thinking aloud."),)))
    await wire.adapter.asend(request(*turns, output_type=Answer))
    messages = wire.body["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert "population" in messages[-1]["content"]


async def test_schema_in_instructions_without_formats(monkeypatch: pytest.MonkeyPatch) -> None:
    fenced = "```json\n" + json.dumps({"city": "P", "population": 1}) + "\n```"
    wire = Wire(
        monkeypatch, ANTHROPIC, [message(text_block(fenced))], Capabilities(), response_format=None
    )
    response = await wire.adapter.asend(request(output_type=Answer))
    assert response.parsed == Answer(city="P", population=1)
    assert "output_format" not in wire.body
    # in the last user message: Anthropic would take a system message only at the start
    assert wire.body["messages"][-1]["role"] == "user"
    assert "population" in json.dumps(wire.body["messages"][-1]["content"])
    assert "population" not in json.dumps(wire.body.get("system"))


# ---- response mapping ----


async def test_usage_and_cost_on_anthropic(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        ANTHROPIC,
        [message(input_tokens=10, cache_read=400, cache_write=200, output_tokens=7)],
    )
    response = await wire.adapter.asend(request())
    usage = response.usage
    assert usage is not None
    assert usage.input_tokens == 610  # LiteLLM counts all input, cached included
    assert usage.cached_input_tokens == 400
    assert usage.cache_write_input_tokens == 200
    assert usage.output_tokens == 7
    assert usage.cost_usd > 0  # LiteLLM's price table knows the model
    assert response.model_name == ANTHROPIC_MODEL


async def test_reasoning_tokens_and_unknown_cost(monkeypatch: pytest.MonkeyPatch) -> None:
    answer = completion(reasoning_tokens=40, completion_tokens=50)
    answer["json"] = {**answer["json"], "model": "my-local-model"}
    wire = Wire(monkeypatch, "openai/my-local-model", [answer])
    response = await wire.adapter.asend(request())
    assert response.usage is not None
    assert response.usage.reasoning_tokens == 40
    assert response.usage.cost_usd is None  # no price for the model: unknown, not 0


@pytest.mark.parametrize(
    ("estimate", "cost_usd"),
    [(0.0, None), (0.25, 0.25)],  # 0 for a model with no price is unknown
)
async def test_cost_is_litellms_estimate(
    monkeypatch: pytest.MonkeyPatch, estimate: object, cost_usd: float | None
) -> None:
    answer = completion()
    answer["json"] = {**answer["json"], "model": "my-local-model"}  # no price of its own
    wire = Wire(monkeypatch, "openai/my-local-model", [answer])
    monkeypatch.setattr(litellm, "completion_cost", lambda **_: estimate)
    response = await wire.adapter.asend(request())
    assert response.usage is not None
    assert response.usage.cost_usd == cost_usd
    assert (response.usage.cost_usd is None) == (cost_usd is None)


def test_cost_reads_litellms_response_cost_first(monkeypatch: pytest.MonkeyPatch) -> None:
    class Priced:
        _hidden_params = {"response_cost": 0.25}

    assert _cost(Priced(), "openai/my-local-model") == 0.25
    Priced._hidden_params = {"response_cost": None}
    # no price LiteLLM knows for the plain object
    assert _cost(Priced(), "openai/my-local-model") is None
    Priced._hidden_params = {"response_cost": 0}
    # LiteLLM's price table is stubbed: the real one may change or be fetched
    table = {"free/model": {"input_cost_per_token": 0.0, "output_cost_per_token": 0.0}}

    def model_info(model: str) -> dict:
        if model not in table:
            raise Exception("model isn't mapped yet")  # what LiteLLM raises
        return table[model]

    monkeypatch.setattr(litellm, "get_model_info", model_info)
    assert _cost(Priced(), "free/model") == 0.0  # priced at 0 in the table: free
    # 0 for a model LiteLLM has no price for: unknown, not free
    assert _cost(Priced(), "openai/my-local-model") is None


async def test_cut_off_answer_is_output_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch, ANTHROPIC, [message(text_block('{"city": "Pa'), stop_reason="max_tokens")]
    )
    failure = await fail(wire.adapter, request(output_type=Answer))
    assert type(failure) is OutputLimit
    assert isinstance(failure, OutputLimit) and failure.partial is not None
    assert [p.text for p in failure.partial.output.parts if isinstance(p, Text)] == ['{"city": "Pa']
    assert failure.partial.parsed is None


async def test_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion(None, refusal="I can't help.")])
    failure = await fail(wire.adapter, request(output_type=Answer))
    assert isinstance(failure, Refused) and failure.reason == "I can't help."
    assert failure.partial is not None
    assert [p.text for p in failure.partial.output.parts if isinstance(p, Text)] == [
        "I can't help."
    ]


async def test_anthropic_refusal_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM maps Anthropic's refusal stop reason to content_filter."""
    wire = Wire(monkeypatch, ANTHROPIC, [message(text_block(""), stop_reason="refusal")])
    failure = await fail(wire.adapter, request())
    assert isinstance(failure, Refused) and failure.reason == "content_filter"


async def test_content_filter_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion("Hi", finish_reason="content_filter")])
    failure = await fail(wire.adapter, request())
    assert isinstance(failure, Refused) and failure.reason == "content_filter"
    assert failure.partial is not None


async def test_unknown_finish_reason_with_text_is_an_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LiteLLM itself turns a finish reason it doesn't know into "stop"."""
    wire = Wire(monkeypatch, OPENAI, [completion("Hi", finish_reason="weird")])
    response = await wire.adapter.asend(request())
    assert [p.text for p in response.output.parts if isinstance(p, Text)] == ["Hi"]


AUDIO_REPLY = {
    "id": "audio_6853b2f1c4e08191",
    "data": base64.b64encode(b"RIFF....WAVE").decode(),
    "expires_at": 2000000000,
    "transcript": "Hello there.",
}


async def test_audio_output_and_its_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        OPENAI,
        [completion(None, audio=AUDIO_REPLY), completion("Bye.")],
        Capabilities(media_output=("audio/*",)),
        modalities=("text", "audio"),
        audio={"voice": "alloy", "format": "mp3"},
    )
    first = request(ask("Say hello."))
    response = await wire.adapter.asend(first)
    assert wire.body["modalities"] == ["text", "audio"]
    assert wire.body["audio"] == {"voice": "alloy", "format": "mp3"}
    [audio] = [p for p in response.output.parts if isinstance(p, Audio)]
    assert audio.media_type == "audio/mpeg"
    assert [p.text for p in response.output.parts if isinstance(p, Text)] == ["Hello there."]
    await wire.adapter.asend(request(*first.turns, response.output, ask("Again.")))
    assistant = wire.body["messages"][1]
    assert assistant["audio"] == {"id": "audio_6853b2f1c4e08191"}
    assert AUDIO_REPLY["data"] not in json.dumps(wire.body)


async def test_images_in_the_message_become_image_parts(monkeypatch: pytest.MonkeyPatch) -> None:
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG_BASE64}"}}
    wire = Wire(
        monkeypatch,
        OPENAI,
        [completion("Here it is.", images=[image])],
        Capabilities(media_output=("image/*",)),
        modalities=("image", "text"),
    )
    response = await wire.adapter.asend(request())
    [picture] = [p for p in response.output.parts if isinstance(p, Image)]
    assert picture.data_url.endswith(PNG_BASE64)


GEMINI_MALFORMED = {
    **GEMINI_CALL,
    "candidates": [
        {"content": {"role": "model", "parts": []}, "finishReason": "MALFORMED_FUNCTION_CALL"}
    ],
}


@pytest.mark.parametrize(
    ("model", "reply"),
    [
        (OPENAI, completion(None)),
        (OPENAI, completion("")),
        (ANTHROPIC, {"status": 200, "json": {**message()["json"], "content": []}}),
        (GEMINI, {"status": 200, "json": GEMINI_MALFORMED}),
    ],
    ids=["openai-null", "openai-empty", "anthropic-empty", "gemini-malformed-call"],
)
async def test_empty_reply_is_error(
    monkeypatch: pytest.MonkeyPatch, model: str, reply: dict[str, Any]
) -> None:
    """LiteLLM reports these as "stop"; nothing readable came back, so it is an error."""
    wire = Wire(monkeypatch, model, [reply])
    failure = await fail(wire.adapter, request())
    assert type(failure) is BadRequest and "holds no text" in failure.message


async def test_tool_call_reply_is_not_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [anthropic_lookup()])
    response = await wire.adapter.asend(request(tools=[LOOKUP], output_type=Answer))
    assert response.parsed is None
    assert any(isinstance(p, ToolCall) for p in response.output.parts)


# ---- errors ----


@pytest.mark.parametrize(
    ("model", "recording", "cls"),
    [
        pytest.param(
            OPENAI,
            openai_error(429, "You exceeded your current quota.", code="insufficient_quota"),
            ConfigError,
            id="429-insufficient-quota-is-config-error",  # a spent quota: not retried
        ),
        pytest.param(
            OPENAI,
            openai_error(429, "Error code: billing_hard_limit_reached. Raise your limit."),
            ConfigError,
            id="429-billing-code-in-message-is-config-error",
        ),
        pytest.param(
            OPENAI,
            openai_error(
                429,
                "You exceeded your current quota, please check your plan and billing details.",
                type_="requests",
                code="rate_limit_exceeded",
            ),
            RateLimited,
            id="429-quota-sentence-without-billing-code-is-rate-limit",
        ),
        (
            ANTHROPIC,
            anthropic_error(
                400,
                "invalid_request_error",
                "Your credit balance is too low to access the Anthropic API.",
            ),
            ConfigError,
        ),
        (
            OPENAI,
            openai_error(
                400,
                "max_tokens is too large: 999999. This model supports at most 32768 completion tokens",
            ),
            ConfigError,
        ),
        (
            ANTHROPIC,
            anthropic_error(
                400,
                "invalid_request_error",
                "max_tokens: 999999 > 64000, which is the maximum allowed number of output tokens",
            ),
            ConfigError,
        ),
        (
            ANTHROPIC,
            anthropic_error(
                413, "request_too_large", "Request exceeds the maximum allowed number of bytes."
            ),
            ContextExceeded,
        ),
        (OPENAI, openai_error(502, "Bad gateway", type_="server_error"), Transient),
        pytest.param(
            OPENAI,
            openai_error(503, "The billing service is unavailable, try again."),
            Transient,
            id="5xx-mentioning-billing-stays-transient",
        ),
        (
            OPENAI,
            openai_error(403, "Project does not have access", type_="permission_denied"),
            AuthError,
        ),
        (
            OPENAI,
            {**openai_error(503, "Unavailable"), "headers": {"x-should-retry": "false"}},
            BadRequest,
        ),
        (OPENAI, openai_error(400, "Failed to load image: cannot identify image"), MediaRejected),
        (OPENAI, openai_error(400, "cannot identify image file <_io.BytesIO>"), MediaRejected),
    ],
)
async def test_error_classes(
    monkeypatch: pytest.MonkeyPatch, model: str, recording: dict[str, Any], cls: type[ModelError]
) -> None:
    wire = Wire(monkeypatch, model, [recording])
    failure = await fail(wire.adapter, request())
    assert type(failure) is cls
    # the status LiteLLM reports (it reports Anthropic's 413 as 400)
    assert failure.message.startswith("litellm-chat: HTTP ")


def gemini_error(status: int, state: str, text: str) -> dict[str, Any]:
    return {"status": status, "json": {"error": {"code": status, "message": text, "status": state}}}


@pytest.mark.parametrize(
    ("recording", "cls"),
    [
        # Gemini's per-minute limit mentions quota and billing: still a rate limit
        (
            gemini_error(
                429,
                "RESOURCE_EXHAUSTED",
                "You exceeded your current quota, please check your plan and billing details.",
            ),
            RateLimited,
        ),
        (gemini_error(503, "UNAVAILABLE", "The model is overloaded."), Transient),
        (
            gemini_error(
                400,
                "INVALID_ARGUMENT",
                "The input token count (1200000) exceeds the maximum number of tokens "
                "allowed (1048576).",
            ),
            ContextExceeded,
        ),
    ],
)
async def test_gemini_error_classes(
    monkeypatch: pytest.MonkeyPatch, recording: dict[str, Any], cls: type[ModelError]
) -> None:
    """LiteLLM's own HTTP client on Gemini: the third transport family, next to openai and anthropic."""
    wire = Wire(monkeypatch, GEMINI, [recording])
    failure = await fail(wire.adapter, request())
    # LiteLLM reports Gemini's 503 as 500: still transient
    assert type(failure) is cls and failure.message.startswith("litellm-chat: HTTP ")


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_a_dropped_connection_on_gemini_is_transient(
    monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """LiteLLM raises its APIConnectionError for a failure without a status code."""
    wire = Wire(monkeypatch, GEMINI, [{"raise": "connection"}, {"raise": "connection"}])
    with pytest.raises(ModelError) as caught:
        if mode == "sync":
            wire.adapter.send(request())
        else:
            await wire.adapter.asend(request())
    assert type(caught.value) is Transient
    assert isinstance(caught.value.__cause__, litellm.exceptions.APIConnectionError)
    assert 1 <= len(wire.replay.requests) <= 2  # LiteLLM's own client may reconnect once


@pytest.mark.parametrize(
    ("headers", "cls"), [({"x-should-retry": "false"}, BadRequest), ({}, Transient)]
)
async def test_a_connection_error_the_server_says_not_to_retry_is_bad_request(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str], cls: type[ModelError]
) -> None:
    """LiteLLM raises its APIConnectionError for Gemini's 502, and keeps the headers."""
    recording = {**gemini_error(502, "UNAVAILABLE", "Bad gateway."), "headers": headers}
    wire = Wire(monkeypatch, GEMINI, [recording])
    failure = await fail(wire.adapter, request())
    assert isinstance(failure.__cause__, litellm.exceptions.APIConnectionError)
    assert type(failure) is cls


async def test_missing_gateway_key_is_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """The openai SDK sends nothing without a key; a gateway needs api_key_env set."""
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_ADMIN_KEY", raising=False)
    replay = Replay([], "gateway.example")
    install_replay(monkeypatch, replay)
    adapter = LiteLLMChatAdapter(
        LiteLLMChatSettings(
            model=OPENAI,
            api_base="https://gateway.example/v1",
            extra_headers={"Authorization": "Bearer gw-token"},
        ),
        Capabilities(),
    )
    failure = await fail(adapter, request())
    assert type(failure) is ConfigError and "credentials" in failure.message.lower()
    assert replay.requests == []


async def test_reply_without_choices_is_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    body = {"id": "chatcmpl-1", "object": "chat.completion", "created": 1765000000}
    wire = Wire(monkeypatch, OPENAI, [{"status": 200, "json": body}])
    failure = await fail(wire.adapter, request())
    assert type(failure) is BadRequest


@pytest.mark.parametrize(
    "error",
    [
        litellm.exceptions.ServiceUnavailableError(message="down", llm_provider="p", model="m"),
        litellm.exceptions.BadGatewayError(message="bad gateway", llm_provider="p", model="m"),
    ],
)
async def test_server_errors_without_http_are_transient(
    monkeypatch: pytest.MonkeyPatch, error: Exception
) -> None:
    async def fake(**kwargs: Any) -> Any:
        raise error

    monkeypatch.setattr(litellm, "acompletion", fake)
    adapter = LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI), Capabilities())
    assert type(await fail(adapter, request())) is Transient


async def test_too_large_request_with_media_is_media_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(
        monkeypatch,
        ANTHROPIC,
        [
            anthropic_error(
                413, "request_too_large", "Request exceeds the maximum allowed number of bytes."
            )
        ],
    )
    image = Image.from_bytes(PNG, media_type="image/png")
    failure = await fail(wire.adapter, request(ask("Look.", image)))
    assert type(failure) is MediaLimit
    assert failure.limit is None  # the limit was about bytes, not a count


async def test_media_limit_carries_the_stated_image_count(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = "Too many images: 7 (max 5)"
    wire = Wire(monkeypatch, OPENAI, [openai_error(400, text)])
    image = Image.from_bytes(PNG, media_type="image/png")
    failure = await fail(wire.adapter, request(ask("Look.", image)))
    assert type(failure) is MediaLimit
    assert failure.limit == 5


@pytest.mark.parametrize("model", [OPENAI, ANTHROPIC])
async def test_must_not_keeps_the_tools_and_sends_tool_choice_none(
    monkeypatch: pytest.MonkeyPatch, model: str
) -> None:
    reply = completion() if model == OPENAI else message()
    wire = Wire(monkeypatch, model, [reply, reply])
    await wire.adapter.asend(request(tools=[LOOKUP], tool_use="must_not"))
    must_not = wire.body
    await wire.adapter.asend(request(tools=[LOOKUP]))
    may = wire.body
    assert "tool_choice" not in may
    assert must_not["tools"] == may["tools"]  # the same prefix, the same cache
    assert must_not["tool_choice"] == ("none" if model == OPENAI else {"type": "none"})


async def test_retry_after_ms(monkeypatch: pytest.MonkeyPatch) -> None:
    recording = openai_error(
        429, "Slow down", headers={"retry-after-ms": "1500", "retry-after": "9"}
    )
    wire = Wire(monkeypatch, OPENAI, [recording])
    failure = await fail(wire.adapter, request())
    assert type(failure) is RateLimited and failure.retry_after == 1.5


async def test_litellm_errors_without_http(monkeypatch: pytest.MonkeyPatch) -> None:
    errors = iter(
        [
            litellm.exceptions.BudgetExceededError(current_cost=2.0, max_budget=1.0),
            litellm.exceptions.UnsupportedParamsError(
                message="top_k is not supported", model="m", llm_provider="p"
            ),
            litellm.exceptions.ContextWindowExceededError(
                message="too long", model="m", llm_provider="p"
            ),
        ]
    )

    async def fake(**kwargs: Any) -> Any:
        raise next(errors)

    monkeypatch.setattr(litellm, "acompletion", fake)
    adapter = LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI), Capabilities())
    failures = [(await fail(adapter, request())) for _ in range(3)]
    assert [type(f) for f in failures] == [ConfigError, ConfigError, ContextExceeded]


async def test_failure_inside_litellm_is_transient(monkeypatch: pytest.MonkeyPatch) -> None:
    """LiteLLM wraps its own bugs into its connection error, mapped by class: retried."""

    def broken(*args: Any, **kwargs: Any) -> Any:
        raise KeyError("choices")

    from litellm.llms.anthropic.chat.transformation import AnthropicConfig

    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    monkeypatch.setattr(AnthropicConfig, "transform_response", broken)
    failure = await fail(wire.adapter, request())
    assert type(failure) is Transient
    assert "KeyError" in failure.message


async def test_through_llm_retries_once_per_attempt(monkeypatch: pytest.MonkeyPatch) -> None:
    """Inside ``LLM`` the retries are the LLM class's: one request per attempt."""
    wire = Wire(
        monkeypatch,
        OPENAI,
        [openai_error(503, "overloaded", type_="server_error"), completion("Hi")],
    )
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        waits.append(seconds)

    response = await LLM(wire.adapter, model="m", sleep=sleep).acall(request())
    assert [p.text for p in response.output.parts if isinstance(p, Text)] == ["Hi"]
    assert len(wire.replay.bodies) == 2 and len(waits) == 1


def test_sync_send_ignores_global_num_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    """A process-wide litellm.num_retries doesn't make blocking calls retry."""
    monkeypatch.setattr(litellm, "num_retries", 3)  # restored after the test
    wire = Wire(monkeypatch, OPENAI, [openai_error(503, "overloaded", type_="server_error")])
    with pytest.raises(ModelError) as caught:
        wire.adapter.send(request())
    assert type(caught.value) is Transient and "HTTP 503" in caught.value.message
    assert len(wire.replay.requests) == 1
    assert "retry_policy" not in wire.body
    # LiteLLM itself resets the global after a failed blocking call
    assert litellm.num_retries is None


def test_sync_send(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, ANTHROPIC, [message(text_block("Hi"))])
    response = wire.adapter.send(request())
    assert [p.text for p in response.output.parts if isinstance(p, Text)] == ["Hi"]


# ---- extras, environment headers, reply shapes, usage ----


@pytest.mark.parametrize(
    "key", ["model", "messages", "tools", "tool_choice", "response_format", "stream", "thinking"]
)
def test_extra_body_cannot_set_what_the_adapter_sets(key: str) -> None:
    with pytest.raises(ModelError) as caught:
        LiteLLMChatAdapter(LiteLLMChatSettings(model=OPENAI, extra_body={key: 1}), Capabilities())
    assert type(caught.value) is ConfigError
    assert f"extra_body can't set {key}" in caught.value.message
    assert "use the adapter's own setting" in caught.value.message


async def test_extra_body_keeps_other_fields(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion()], extra_body={"repetition_penalty": 1.1})
    await wire.adapter.asend(request())
    assert wire.body["repetition_penalty"] == 1.1


@pytest.mark.parametrize("mode", ["sync", "async"])
@pytest.mark.parametrize("model", [OPENAI, ANTHROPIC])
async def test_a_reply_body_that_is_not_json_maps_as_litellm_classifies_it(
    monkeypatch: pytest.MonkeyPatch, model: str, mode: str
) -> None:
    """LiteLLM wraps the decoding error: as a server error (openai SDK) or as unclassified.

    Unclassified is LiteLLM's ``APIConnectionError``, which is ``Transient``.
    """
    wire = Wire(monkeypatch, model, [{"status": 200, "content": b'{"id": "x", "choi'}])
    with pytest.raises(ModelError) as caught:
        if mode == "sync":
            wire.adapter.send(request())
        else:
            await wire.adapter.asend(request())
    assert type(caught.value) is Transient


def _answer_beside_a_call() -> dict[str, Any]:
    recording = openai_lookup()
    recording["json"]["choices"][0]["message"]["content"] = '{"city": "Paris", "population": 2}'
    return recording


async def test_must_not_parses_the_answer_beside_a_tool_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire = Wire(monkeypatch, OPENAI, [_answer_beside_a_call(), _answer_beside_a_call()])
    req = request(tools=[LOOKUP], tool_use="must_not", output_type=Answer)
    response = await wire.adapter.asend(req)
    assert response.parsed == Answer(city="Paris", population=2)
    through_llm = await LLM(wire.adapter, model="m").acall(req)
    assert through_llm.parsed == Answer(city="Paris", population=2)
    assert not any(isinstance(p, ToolCall) for p in through_llm.output.parts)


async def test_unreported_usage_counts_are_none(monkeypatch: pytest.MonkeyPatch) -> None:
    reply = completion()
    usage = reply["json"]["usage"]
    del usage["prompt_tokens_details"], usage["completion_tokens_details"]
    wire = Wire(monkeypatch, OPENAI, [reply])
    response = await wire.adapter.asend(request())
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (19, 3)
    assert response.usage.cached_input_tokens is None
    assert response.usage.cache_write_input_tokens is None
    assert response.usage.reasoning_tokens is None


async def test_a_usage_count_that_is_not_a_count_is_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = completion()
    usage = reply["json"]["usage"]
    # LiteLLM itself rejects a count that is not an integer; a negative one gets through
    usage["prompt_tokens_details"]["cached_tokens"] = -1
    usage["completion_tokens_details"]["reasoning_tokens"] = -2
    wire = Wire(monkeypatch, OPENAI, [reply])
    response = await wire.adapter.asend(request())
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (19, 3)
    assert response.usage.cached_input_tokens is None
    assert response.usage.reasoning_tokens is None


async def test_reported_zero_counts_stay_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    wire = Wire(monkeypatch, OPENAI, [completion()])
    response = await wire.adapter.asend(request())
    assert response.usage is not None
    assert response.usage.cached_input_tokens == 0 and response.usage.reasoning_tokens == 0


# ---- OpenAI's JSON schema rules (_schema_name, _strict_schema) ----


def test_schema_helpers():
    class Answer(BaseModel):
        city: str
        population: int

    schema = Answer.model_json_schema()
    strict = _strict_schema(schema)
    assert strict is not None and strict["additionalProperties"] is False
    assert "additionalProperties" not in schema  # the input is not changed
    assert _schema_name(Answer) == "Answer"
    assert json_instruction({"type": "object"}).endswith('{"type": "object"}')
    # a list schema (a RootModel of a list) asks for a value, not an object
    assert "one JSON value" in json_instruction({"type": "array", "items": {"type": "string"}})


def test_optional_fields_and_open_objects_are_not_strict():
    class Optional_(BaseModel):
        note: str | None = None

    class Open(BaseModel):
        extra: dict[str, int]

    assert _strict_schema(Optional_.model_json_schema()) is None
    assert _strict_schema(Open.model_json_schema()) is None


def test_schemas_with_keywords_the_walk_does_not_visit_are_not_strict():
    class Cat(BaseModel):
        kind: Literal["cat"]
        lives: int

    class Dog(BaseModel):
        kind: Literal["dog"]
        extra: dict[str, int]  # an open object, only reachable through oneOf

    class Pet(BaseModel):
        pet: Annotated[Cat | Dog, Field(discriminator="kind")]

    class Pair(BaseModel):
        pair: tuple[int, str]

    pet_schema = Pet.model_json_schema()
    assert "oneOf" in json.dumps(pet_schema)  # the discriminated union
    assert _strict_schema(pet_schema) is None
    pair_schema = Pair.model_json_schema()
    assert "prefixItems" in json.dumps(pair_schema)  # the tuple
    assert _strict_schema(pair_schema) is None
    for keyword in ("not", "if", "patternProperties", "dependentRequired"):
        schema = {"type": "object", "properties": {}, "required": [], keyword: {}}
        assert _strict_schema(schema) is None, keyword


def test_strict_schema_needs_an_object_root():
    from pydantic import RootModel

    assert RootModel[list[str]].model_json_schema()["type"] == "array"
    assert _strict_schema(RootModel[list[str]].model_json_schema()) is None
    union = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert _strict_schema(union) is None
    nested = {
        "type": "object",
        "properties": {"tags": {"type": "array", "items": {"type": "string"}}, "v": union},
        "required": ["tags", "v"],
    }
    assert _strict_schema(nested) == {**nested, "additionalProperties": False}


def test_strict_schema_allof():
    def wrapped(field):
        return {"type": "object", "properties": {"f": field}, "required": ["f"]}

    two = {"type": "string", "allOf": [{"minLength": 1}, {"maxLength": 5}]}
    assert _strict_schema(wrapped(two)) is None  # strict mode has no allOf
    tighter_beside = {"type": "string", "maxLength": 2, "allOf": [{"maxLength": 5}]}
    assert _strict_schema(wrapped(tighter_beside)) is None  # flattening would loosen it
    one = {"type": "string", "description": "d", "allOf": [{"maxLength": 5}]}
    strict = _strict_schema(wrapped(one))
    assert strict is not None
    assert strict["properties"]["f"] == {"type": "string", "description": "d", "maxLength": 5}


def test_tool_schema_without_titles_stays_strict():
    class Lookup(BaseModel):
        title: str
        page: int

    schema = tool_schema(Tool(name="t", description="x", parameters_model=Lookup))
    assert _strict_schema(schema) == {**schema, "additionalProperties": False}


async def test_the_requests_cache_key_is_the_prompt_cache_key_of_any_adapter(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    keys = []
    for _ in range(2):
        wire = Wire(monkeypatch, OPENAI, [completion()])
        await wire.adapter.asend(request(cache_key="conversation-7"))
        keys.append(wire.body["prompt_cache_key"])
    assert keys == ["conversation-7", "conversation-7"]
    # where LiteLLM's route rejects the key, the request's is left out too
    wire = Wire(monkeypatch, ANTHROPIC, [message()])
    await wire.adapter.asend(request(cache_key="conversation-7"))
    assert "conversation-7" not in json.dumps(wire.body)


async def test_context_overflow_carries_the_stated_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    overflow = openai_error(
        400,
        "This model's maximum context length is 262144 tokens. However, your request has "
        "270000 input tokens. Please reduce the length of the input messages.",
        code="context_length_exceeded",
    )
    wire = Wire(monkeypatch, OPENAI, [overflow])
    failure = await fail(wire.adapter, request())
    assert type(failure) is ContextExceeded
    assert failure.prompt_tokens == 270_000
    assert failure.context_window == 262_144
