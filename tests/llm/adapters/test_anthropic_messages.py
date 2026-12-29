# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapping details of the ``anthropic-messages`` adapter that the contract suite leaves open."""

from __future__ import annotations

import gc
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import pytest

# The Anthropic SDK is an optional extra (nooa[anthropic]); without it these tests do not apply.
anthropic = pytest.importorskip("anthropic")
from pydantic import BaseModel, Field, ValidationError

from nooa.llm import (
    LLM,
    AuthError,
    BadRequest,
    CacheBoundary,
    CallTimeout,
    Capabilities,
    ConfigError,
    ContextExceeded,
    Input,
    Instructions,
    InvalidOutput,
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
from nooa.llm.adapters import _shared as shared
from nooa.llm.adapters._shared import tool_schema
from nooa.llm.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    AnthropicMessagesSettings,
    _wire_id,
    connection_options,
)
from nooa.media import Audio, File, Image, Video
from tests.llm.adapters.anthropic_messages_test_helpers import (
    ANSWER,
    ERRORS,
    MODEL,
    REDACTED,
    SIGNATURE,
    Replay,
    error,
    lookup_call,
    message,
    text,
    thinking,
    tool_use,
)
from tests.llm.contract.llm_suite import PNG, Answer, LookupArgs

KEY_ENV = "NOOA_TEST_ANTHROPIC_KEY"
LEVELS = ("low", "medium", "high", "xhigh", "max")
CAPS = Capabilities(max_output_tokens=8192)
ALL_MEDIA = Capabilities(
    tools=True,
    media_input={"image/*": MediaSupport(url=True), "application/pdf": MediaSupport(url=True)},
    reasoning_levels=LEVELS,
    max_output_tokens=8192,
)
LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)
IMAGE = Image.from_bytes(PNG, media_type="image/png")
PDF = File.from_bytes(b"%PDF-1.4 test", media_type="application/pdf")


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "sk-ant-test")


def make(
    *recordings: dict[str, Any],
    capabilities: Capabilities = ALL_MEDIA,
    **settings: Any,
) -> tuple[AnthropicMessagesAdapter, Replay]:
    replay = Replay(list(recordings) or [message()])
    adapter = AnthropicMessagesAdapter(
        AnthropicMessagesSettings(
            **{"model": MODEL, "api_key_env": KEY_ENV, "structured_outputs": True, **settings}
        ),
        capabilities,
        http_client=replay.async_client(),
        sync_http_client=replay.sync_client(),
    )
    return adapter, replay


def ask(*parts: Any) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=list(parts))])


def sent(request: LLMRequest, **settings: Any) -> dict[str, Any]:
    adapter, replay = make(**settings)
    adapter.send(request)
    return replay.bodies[0]


# ---- settings ----


def test_settings_defaults_and_schema() -> None:
    settings = AnthropicMessagesSettings(model=MODEL, base_url="https://gateway.test/")
    assert settings.base_url == "https://gateway.test"
    assert settings.api_key_env == "ANTHROPIC_API_KEY"
    assert settings.max_output_tokens is None and settings.timeout == 600
    assert settings.disable_parallel_tool_use is False
    assert settings.structured_outputs is False
    with pytest.raises(ValidationError):
        settings.model = "other"  # type: ignore[misc]
    for bad in (
        {"model": ""},
        {"model": MODEL, "temperature": 0.5},  # the API has no sampling parameters
        {"model": MODEL, "max_output_tokens": 0},
        {"model": MODEL, "max_tokens": 8192},  # the standard name is max_output_tokens
        {"model": MODEL, "cache_ttl": "10m"},
        {"model": MODEL, "reasoning_settings": {"high": {"effort": "high"}}},
        {"model": MODEL, "mid_conversation_instructions": "system"},  # not a setting
    ):
        with pytest.raises(ValidationError):
            AnthropicMessagesSettings(**bad)


@pytest.mark.parametrize(
    "settings",
    [
        {"thinking": {"type": "enabled"}},
        {"thinking": {"type": "enabled", "budget_tokens": 512}},
        {"thinking": {"type": "adaptive", "budget_tokens": 2048}},
        {"thinking": {"type": "disabled", "display": "omitted"}},
        {"thinking": {"type": "between_tools", "display": "omitted"}},
        {"thinking": {"type": "between_tools", "budget_tokens": 2048}},
    ],
)
def test_thinking_settings_that_the_api_rejects_fail_at_load(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AnthropicMessagesSettings(model=MODEL, **settings)


def test_missing_api_key_fails_the_first_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOOA_TEST_UNSET_KEY", raising=False)
    adapter = AnthropicMessagesAdapter(
        AnthropicMessagesSettings(model=MODEL, api_key_env="NOOA_TEST_UNSET_KEY"),
        CAPS,
    )
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Hi."))
    assert type(caught.value) is ConfigError
    assert "NOOA_TEST_UNSET_KEY" in str(caught.value)


def test_api_key_from_env_and_gateways_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, replay = make()
    adapter.send(ask("Hi"))
    headers = replay.requests[0].headers
    assert "sk-ant-test" in headers.get("authorization", "") + headers.get("x-api-key", "")
    assert str(replay.requests[0].url) == "https://api.anthropic.com/v1/messages"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-from-the-sdk-env")
    replay = Replay([message()])
    keyless = AnthropicMessagesAdapter(
        AnthropicMessagesSettings(
            model=MODEL,
            base_url="https://gateway.test/anthropic",
            api_key_env=None,
            default_headers={"api-key": "gateway-key"},
        ),
        CAPS,
        sync_http_client=replay.sync_client(),
    )
    keyless.send(ask("Hi"))
    headers = replay.requests[0].headers
    # a fixed placeholder, sent as the SDK sends a key
    assert "no-key" in headers.get("authorization", "") + headers.get("x-api-key", "")
    assert headers["api-key"] == "gateway-key"
    assert str(replay.requests[0].url) == "https://gateway.test/anthropic/v1/messages"


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "messages",
        "system",
        "tools",
        "tool_choice",
        "max_tokens",
        "thinking",
        "stop_sequences",
        "output_config",
        "stream",
    ],
)
def test_extra_body_may_not_set_a_field_the_adapter_sets(field: str) -> None:
    with pytest.raises(ConfigError, match=f"extra_body can't set {field}.*adapter's own setting"):
        make(extra_body={field: "x", "top_k": 5})
    with pytest.raises(ConfigError, match=f"extra_body can't set {field}"):
        make(reasoning_level="high", reasoning_settings={"high": {"extra_body": {field: "x"}}})


def test_extra_body_fields_the_adapter_does_not_set_are_sent() -> None:
    body = sent(ask("Hi"), extra_body={"top_k": 5})
    assert body["top_k"] == 5


def test_capabilities_the_adapter_cannot_send_fail_at_construction() -> None:
    for capabilities in (
        Capabilities(media_input={"audio/*": MediaSupport()}),
        Capabilities(media_input={"video/mp4": MediaSupport(url=True)}),
        Capabilities(media_input={"image/bmp": MediaSupport()}),
        Capabilities(media_output=("image/*",)),
    ):
        with pytest.raises(ModelError) as caught:
            make(capabilities=capabilities)
        assert type(caught.value) is ConfigError


def test_load_time_settings_are_sent() -> None:
    adapter, replay = make(
        max_output_tokens=2048,
        stop_sequences=("END",),
        reasoning_level="low",
        service_tier="standard_only",
        metadata={"user_id": "user-hash-1"},
        default_headers={"X-Title": "nooa"},
        extra_headers={"anthropic-beta": "context-1m-2025-08-07"},
        extra_body={"inference_geo": "us", "temperature": 0},
    )
    adapter.send(ask("Hi"))
    [body] = replay.bodies
    assert body["model"] == MODEL and body["max_tokens"] == 2048
    assert body["temperature"] == 0  # only through extra_body, for gateways that take it
    assert body["stop_sequences"] == ["END"]
    assert body["output_config"] == {"effort": "low"}
    assert body["service_tier"] == "standard_only"
    assert body["metadata"] == {"user_id": "user-hash-1"}
    assert body["inference_geo"] == "us"
    headers = replay.requests[0].headers
    assert headers["x-title"] == "nooa"
    assert headers["anthropic-beta"] == "context-1m-2025-08-07"


def test_unset_settings_are_not_sent() -> None:
    assert set(sent(ask("Hi"))) == {"model", "max_tokens", "messages"}


def test_the_ceiling_defaults_to_the_capabilities_and_is_required() -> None:
    assert sent(ask("Hi"))["max_tokens"] == 8192
    assert make()[0].max_output_tokens == 8192  # the ceiling that is sent
    assert make(max_output_tokens=2048)[0].max_output_tokens == 2048
    with pytest.raises(ConfigError, match="set max_output_tokens"):
        make(capabilities=Capabilities())
    with pytest.raises(ConfigError, match="max_output_tokens 9000 is above the model's 8192"):
        make(max_output_tokens=9000)


def test_a_large_ceiling_without_a_timeout_setting_is_sent() -> None:
    # Without a timeout the SDK refuses non-streamed calls whose max_tokens
    # may take longer than ten minutes; the default timeout lets them through.
    capabilities = Capabilities(max_output_tokens=64000)
    adapter, replay = make(capabilities=capabilities)
    adapter.send(ask("Hi"))
    assert adapter.max_output_tokens == 64000
    assert replay.bodies[0]["max_tokens"] == 64000


def test_a_reasoning_level_must_be_one_of_the_capabilities() -> None:
    with pytest.raises(ConfigError, match="reasoning_level 'extreme' is not one of low"):
        make(reasoning_level="extreme")


def test_reasoning_settings_of_the_level_are_sent_instead_of_effort() -> None:
    levels = {"on": {"thinking": {"type": "enabled", "budget_tokens": 2048}}}
    capabilities = ALL_MEDIA.model_copy(update={"reasoning_levels": ("on",)})
    body = sent(
        ask("Hi"),
        capabilities=capabilities,
        reasoning_level="on",
        reasoning_settings=levels,
        stop_sequences=("END",),
    )
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 2048}
    assert body["stop_sequences"] == ["END"] and "output_config" not in body


def test_thinking_settings_are_sent() -> None:
    body = sent(ask("Hi"), thinking={"type": "enabled", "budget_tokens": 4096})
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    body = sent(
        ask("Hi"), thinking={"type": "adaptive", "display": "omitted"}, reasoning_level="high"
    )
    assert body["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert body["output_config"] == {"effort": "high"}
    body = sent(ask("Hi"), thinking={"type": "between_tools"})
    assert body["thinking"] == {"type": "between_tools"}


def _tool_loop(*assistant_parts: Any) -> LLMRequest:
    call = ToolCall(id="toolu_1", name="lookup", arguments='{"query": "a"}')
    return LLMRequest(
        turns=[
            Input(parts=["Q"]),
            Output(parts=(*assistant_parts, call)),
            Input(parts=[ToolResult(tool_call_id="toolu_1", content="found")]),
        ],
        tools=[LOOKUP],
    )


def test_thinking_is_turned_off_for_a_tool_loop_without_leading_thinking() -> None:
    # the turn that called the tool has no thinking block (thinking was off for it)
    body = sent(_tool_loop(), thinking={"type": "adaptive"})
    assert body["thinking"] == {"type": "disabled"}
    auto = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP])
    assert sent(auto, thinking={"type": "adaptive"})["thinking"] == {"type": "adaptive"}
    # between_tools already has thinking off: it is sent as configured
    assert sent(_tool_loop(), thinking={"type": "between_tools"})["thinking"] == {
        "type": "between_tools"
    }


def test_thinking_is_turned_off_for_a_tool_loop_another_model_wrote() -> None:
    # switched in mid-loop: the other model's text stays, its reasoning does not
    body = sent(
        _tool_loop(Text(text="Let me look.")), thinking={"type": "enabled", "budget_tokens": 2048}
    )
    assert body["thinking"] == {"type": "disabled"}


def test_thinking_stays_on_for_a_tool_loop_that_starts_with_thinking() -> None:
    thought = Reasoning(
        text="plan", native={"type": "thinking", "thinking": "plan", "signature": SIGNATURE}
    )
    assert sent(_tool_loop(thought), thinking={"type": "adaptive"})["thinking"] == {
        "type": "adaptive"
    }
    # a later question, not a tool loop: thinking stays on
    request = _tool_loop()
    request = request.model_copy(
        update={"turns": (*request.turns, Output(parts=(Text(text="A"),)), Input(parts=["More?"]))}
    )
    assert sent(request, thinking={"type": "adaptive"})["thinking"] == {"type": "adaptive"}


# ---- instructions and turns ----


def test_leading_instructions_go_to_system_and_late_ones_stay_in_place() -> None:
    request = LLMRequest(
        turns=[
            Instructions(text="Be brief."),
            Instructions(text="Use metric units."),
            Input(parts=["Hi"]),
            Output(parts=(Text(text="Hello."),)),
            Instructions(text="Now in French."),
            Input(parts=["Again"]),
        ]
    )
    body = sent(request)
    assert body["system"] == [
        {"type": "text", "text": "Be brief."},
        {"type": "text", "text": "Use metric units."},
    ]
    assert body["messages"] == [
        {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "Hello."}]},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "<instructions>\nNow in French.\n</instructions>"},
                {"type": "text", "text": "Again"},
            ],
        },
    ]


def test_consecutive_turns_of_one_role_are_merged() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["One"]),
            Input(parts=["Two"]),
            Output(parts=(Text(text="A"),)),
            Output(parts=(Text(text="B"),)),
            Input(parts=["Three"]),
        ]
    )
    messages = sent(request)["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [b["text"] for b in messages[0]["content"]] == ["One", "Two"]
    assert [b["text"] for b in messages[1]["content"]] == ["A", "B"]


def test_a_turn_with_nothing_to_send_adds_no_message() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Q"]),
            Output(parts=(Text(text="A"),)),
            Input(parts=[""]),
            Output(parts=(Text(text="B"),)),
            Input(parts=["Next"]),
        ]
    )
    messages = sent(request)["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert [b["text"] for b in messages[1]["content"]] == ["A", "B"]


def test_a_request_with_no_message_fails_before_sending() -> None:
    class Open(BaseModel):  # no native schema: it is asked for in a last instruction
        values: dict[str, int]

    adapter, replay = make()
    requests = [
        LLMRequest(turns=[Instructions(text="Be brief.")]),
        LLMRequest(turns=[Input(parts=[""])]),
        LLMRequest(turns=[Instructions(text="Be brief.")], output_type=Open),
        LLMRequest(turns=[Instructions(text="Be brief.")], output_type=Answer),
    ]
    for request in requests:
        with pytest.raises(ModelError) as caught:
            adapter.send(request)
        assert type(caught.value) is BadRequest and "no input or output" in str(caught.value)
    assert replay.bodies == []


def test_tool_results_come_first_in_the_user_message() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Look up two things."]),
            Output(
                parts=(
                    ToolCall(id="toolu_a", name="lookup", arguments='{"query":"a"}'),
                    ToolCall(id="toolu_b", name="lookup", arguments='{"query": "b"}'),
                )
            ),
            Instructions(text="Be careful."),
            Input(
                parts=[
                    ToolResult(tool_call_id="toolu_a", content="first"),
                    "Compare them.",
                    ToolResult(tool_call_id="toolu_b", content=["second:", IMAGE]),
                ]
            ),
        ],
        tools=[LOOKUP],
    )
    messages = sent(request)["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": [
            {"type": "tool_use", "id": "toolu_a", "name": "lookup", "input": {"query": "a"}},
            {"type": "tool_use", "id": "toolu_b", "name": "lookup", "input": {"query": "b"}},
        ],
    }
    content = messages[2]["content"]
    assert [block["type"] for block in content] == ["tool_result", "tool_result", "text", "text"]
    assert content[0] == {"type": "tool_result", "tool_use_id": "toolu_a", "content": "first"}
    assert content[1]["content"] == [
        {"type": "text", "text": "second:"},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": _b64(IMAGE)},
        },
    ]
    assert content[2]["text"].startswith("<instructions>")
    assert content[3] == {"type": "text", "text": "Compare them."}


def _b64(item: Any) -> str:
    return item.data_url.split(",", 1)[1]


def test_empty_text_is_left_out() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["", "Hi"]),
            Output(parts=(Text(text=""), ToolCall(id="toolu_1", name="lookup", arguments=""))),
            Input(parts=[ToolResult(tool_call_id="toolu_1", content="done")]),
        ],
        tools=[LOOKUP],
    )
    messages = sent(request)["messages"]
    assert messages[0]["content"] == [{"type": "text", "text": "Hi"}]
    assert messages[1]["content"] == [
        {"type": "tool_use", "id": "toolu_1", "name": "lookup", "input": {}}
    ]


def test_arguments_that_are_not_a_json_object_are_kept_as_text() -> None:
    calls = (
        ToolCall(id="toolu_1", name="lookup", arguments='{"query": "Par'),
        ToolCall(id="toolu_2", name="lookup", arguments="[1, 2]"),
    )
    request = LLMRequest(
        turns=[
            Input(parts=["Q"]),
            Output(parts=calls),
            Input(
                parts=[
                    ToolResult(tool_call_id="toolu_1", content="error"),
                    ToolResult(tool_call_id="toolu_2", content="error"),
                ]
            ),
        ],
        tools=[LOOKUP],
    )
    inputs = [block["input"] for block in sent(request)["messages"][1]["content"]]
    assert inputs == [
        {"invalid_json_arguments": '{"query": "Par'},
        {"invalid_json_arguments": "[1, 2]"},
    ]


# ---- tool-call ids ----


def test_ids_the_api_takes_are_kept() -> None:
    for call_id in ("toolu_01A09q90qw90lq917835lq9", "call_abc-123", "X"):
        assert _wire_id(call_id) == call_id


def test_other_ids_become_a_stable_hash_for_call_and_result() -> None:
    foreign = "call:1/functions.lookup"  # ':' '/' and '.' are not allowed
    hashed = _wire_id(foreign)
    assert hashed == _wire_id(foreign)  # stable
    assert hashed != _wire_id("call:2/functions.lookup")
    assert hashed.startswith("toolu_") and len(hashed) == 38
    request = LLMRequest(
        turns=[
            Input(parts=["Q"]),
            Output(parts=(ToolCall(id=foreign, name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id=foreign, content="2.1 million")]),
        ],
        tools=[LOOKUP],
    )
    messages = sent(request)["messages"]
    assert messages[1]["content"][0]["id"] == hashed
    assert messages[2]["content"][0]["tool_use_id"] == hashed
    assert foreign not in json.dumps(messages)


# ---- media ----


def test_media_blocks() -> None:
    linked = Image.from_url("https://example.test/cat.png")
    jpg = Image.from_bytes(b"\xff\xd8\xff", media_type="image/jpg")
    linked_pdf = File.from_url("https://example.test/report.pdf", media_type="application/pdf")
    content = sent(ask(IMAGE, linked, jpg, PDF, linked_pdf))["messages"][0]["content"]
    assert content == [
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/png", "data": _b64(IMAGE)},
        },
        {"type": "image", "source": {"type": "url", "url": "https://example.test/cat.png"}},
        {
            "type": "image",
            "source": {"type": "base64", "media_type": "image/jpeg", "data": _b64(jpg)},
        },
        {
            "type": "document",
            "source": {"type": "base64", "media_type": "application/pdf", "data": _b64(PDF)},
        },
        {
            "type": "document",
            "source": {"type": "url", "url": "https://example.test/report.pdf"},
        },
    ]


def test_tool_result_with_a_pdf() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Read it."]),
            Output(parts=(ToolCall(id="toolu_1", name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="toolu_1", content=[PDF])]),
        ],
        tools=[LOOKUP],
    )
    [block] = sent(request)["messages"][2]["content"][0]["content"]
    assert block["type"] == "document" and block["source"]["data"] == _b64(PDF)


@pytest.mark.parametrize(
    "item",
    [
        Audio.from_bytes(b"RIFF....WAVE", media_type="audio/wav"),
        Video.from_url("https://example.test/clip.mp4"),
        Image.from_bytes(b"BM", media_type="image/bmp"),
        File.from_bytes(b"a,b", media_type="text/csv"),
    ],
)
def test_unsendable_media_fail_before_sending(item: Any) -> None:
    adapter, replay = make()
    with pytest.raises(ModelError) as caught:
        adapter.send(ask(item))
    assert type(caught.value) is BadRequest
    assert f"can't send {type(item).__name__} ({item.media_type})" in str(caught.value)
    assert replay.bodies == []


# ---- reasoning ----

THINKING_TEXT = "Let me compute 17 * 23.\nThat is 340 + 51 = 391, \u00e9t\u00e9 \u2713."


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_thinking_goes_back_byte_exact_with_its_signature(mode: str) -> None:
    reply = message(
        thinking(THINKING_TEXT),
        {"type": "redacted_thinking", "data": REDACTED},
        text("391"),
        tool_use(query="check 391"),
    )
    adapter, replay = make(reply, message(text("Checked.")), thinking={"type": "adaptive"})
    first = LLMRequest(turns=[Input(parts=["17 * 23?"])], tools=[LOOKUP])

    async def send(request: LLMRequest) -> Any:
        return adapter.send(request) if mode == "sync" else await adapter.asend(request)

    response = await send(first)
    reasoning, redacted, answer, call = response.output.parts
    assert reasoning == Reasoning(
        text=THINKING_TEXT,
        native={"type": "thinking", "thinking": THINKING_TEXT, "signature": SIGNATURE},
    )
    assert redacted == Reasoning(native={"type": "redacted_thinking", "data": REDACTED})
    assert answer == Text(text="391")
    assert isinstance(call, ToolCall)
    follow_up = first.model_copy(
        update={
            "turns": [
                *first.turns,
                response.output,
                Input(parts=[ToolResult(tool_call_id=call.id, content="391")]),
            ]
        }
    )
    await send(follow_up)
    assistant = replay.bodies[1]["messages"][1]
    received = reply["json"]["content"]
    assert assistant == {"role": "assistant", "content": received}
    raw = replay.requests[1].content
    for block in received[:2]:
        assert json.dumps(block, separators=(",", ":"), ensure_ascii=False).encode() in raw


def test_reasoning_without_anthropic_data_is_left_out() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Hi"]),
            Output(parts=(Reasoning(text="thinking"), Text(text="Hello."))),
            Output(parts=(Reasoning(text="more", native={"reasoning_content": "more"}),)),
            Input(parts=["Again"]),
        ]
    )
    messages = sent(request)["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "thinking" not in json.dumps(messages)
    assert "more" not in json.dumps(messages)


def test_thinking_of_another_replay_scope_is_not_sent() -> None:
    adapter, replay = make(message(thinking("secret plan"), text("391")), message(text("ok")))
    llm = LLM(adapter, model="m")
    response = llm.call(ask("17 * 23?"))
    foreign = response.output.model_copy(update={"replay_scope": "openai-chat:x:y"})
    llm.call(LLMRequest(turns=[Input(parts=["17 * 23?"]), foreign, Input(parts=["And?"])]))
    assistant = replay.bodies[1]["messages"][1]
    assert assistant == {"role": "assistant", "content": [{"type": "text", "text": "391"}]}


# ---- cache boundary ----


def test_cache_boundary_marks_the_block_before_it() -> None:
    request = LLMRequest(
        turns=[
            Instructions(text="Be brief."),
            CacheBoundary(),
            Input(parts=["Look:", IMAGE]),
            Output(parts=(Reasoning(native={"type": "redacted_thinking", "data": REDACTED}),)),
            CacheBoundary(),
            Input(parts=["Again"]),
        ]
    )
    body = sent(request, cache_ttl="1h")
    mark = {"type": "ephemeral", "ttl": "1h"}
    assert body["system"] == [{"type": "text", "text": "Be brief.", "cache_control": mark}]
    user, assistant, last = body["messages"]
    # thinking blocks can't carry a breakpoint, so the image before it does
    assert [b.get("cache_control") for b in user["content"]] == [None, mark]
    assert "cache_control" not in assistant["content"][0]
    assert "cache_control" not in json.dumps(last)
    assert "cache_control" not in body


def test_only_the_last_four_breakpoints_are_kept() -> None:
    turns: list[Any] = []
    for n in range(6):
        turns += [Input(parts=[f"q{n}"]), Output(parts=(Text(text=f"a{n}"),)), CacheBoundary()]
    turns.append(Input(parts=["last"]))
    request = LLMRequest(turns=turns)
    marked = [
        block["text"]
        for m in sent(request)["messages"]
        for block in m["content"]
        if "cache_control" in block
    ]
    assert marked == ["a2", "a3", "a4", "a5"]
    body = sent(request, automatic_cache=True)
    marked = [b["text"] for m in body["messages"] for b in m["content"] if "cache_control" in b]
    assert marked == ["a3", "a4", "a5"]  # automatic caching uses one of the four
    assert body["cache_control"] == {"type": "ephemeral"}
    assert body["messages"][1]["content"][0] == {"type": "text", "text": "a0"}


def test_repeated_boundaries_mark_one_block() -> None:
    request = LLMRequest(
        turns=[
            Instructions(text="Be brief."),
            CacheBoundary(),
            CacheBoundary(),
            Input(parts=["Hi"]),
        ]
    )
    body = sent(request)
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}


# ---- tools ----


def test_tools_are_sent_without_a_tool_choice() -> None:
    class Loose(BaseModel):
        query: str
        tags: dict[str, str]

    loose = Tool(name="search", description="Search", parameters_model=Loose)
    body = sent(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP, loose]))
    strict, open_ = body["tools"]
    assert strict["name"] == "lookup" and strict["description"] == "Look up a fact"
    assert strict["strict"] is True
    assert strict["input_schema"]["additionalProperties"] is False
    assert "strict" not in open_  # a dict field is an open object
    assert open_["input_schema"] == tool_schema(loose)
    assert "tool_choice" not in body  # the API's default: the model may call any tool
    plain = sent(
        LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP]),
        structured_outputs=False,
    )
    assert "strict" not in plain["tools"][0]
    assert plain["tools"][0]["input_schema"] == tool_schema(LOOKUP)


def test_a_property_named_like_a_keyword_keeps_a_tool_strict() -> None:
    class Named(BaseModel):
        extra: str = Field(alias="additionalProperties")

    class Open(BaseModel):
        extra: dict[str, int] = Field(alias="additionalProperties")

    named = Tool(name="named", description="x", parameters_model=Named)
    open_ = Tool(name="open", description="x", parameters_model=Open)
    assert "additionalProperties" in tool_schema(named)["properties"]
    body = sent(LLMRequest(turns=[Input(parts=["Hi"])], tools=[named, open_]))
    assert body["tools"][0]["strict"] is True
    assert "strict" not in body["tools"][1]  # a real dict field is still an open object


class Node(BaseModel):
    name: str
    children: list[Node] = []


def test_a_recursive_schema_has_type_object_at_the_top() -> None:
    assert "$ref" in Node.model_json_schema()
    tree = Tool(name="tree", description="A tree", parameters_model=Node)
    for structured_outputs in (True, False):
        body = sent(
            LLMRequest(turns=[Input(parts=["Hi"])], tools=[tree]),
            structured_outputs=structured_outputs,
        )
        schema = body["tools"][0]["input_schema"]
        assert schema["type"] == "object" and "$ref" not in schema
        assert set(schema["properties"]) == {"name", "children"}
        assert "Node" in schema["$defs"]  # the references inside still resolve


class Leaf(BaseModel):
    name: str


class Pair(BaseModel):
    left: Leaf
    right: Leaf


def test_a_recursive_schema_is_not_sent_strict() -> None:
    tree = Tool(name="tree", description="A tree", parameters_model=Node)
    pair = Tool(name="pair", description="Two leaves", parameters_model=Pair)
    assert "$ref" in json.dumps(Pair.model_json_schema())  # an acyclic $ref
    body = sent(LLMRequest(turns=[Input(parts=["Hi"])], tools=[tree, pair]))
    loose, strict = body["tools"]
    assert "strict" not in loose and loose["input_schema"]["$defs"]
    assert strict["strict"] is True
    adapter, replay = make(message(text('{"name": "root"}')))
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], output_type=Node))
    recursive = replay.bodies[0]
    assert "output_config" not in recursive  # asked for in an instruction instead
    assert "children" in json.dumps(recursive["messages"])
    adapter, replay = make(message(text('{"left": {"name": "a"}, "right": {"name": "b"}}')))
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], output_type=Pair))
    acyclic = replay.bodies[0]
    assert acyclic["output_config"]["format"]["type"] == "json_schema"


def test_disable_parallel_tool_use() -> None:
    request = LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP])
    wire = {"type": "auto", "disable_parallel_tool_use": True}
    assert sent(request, disable_parallel_tool_use=True)["tool_choice"] == wire
    assert "tool_choice" not in sent(request, disable_parallel_tool_use=False)
    assert "tool_choice" not in sent(ask("Hi"), disable_parallel_tool_use=True)


@pytest.mark.parametrize("disable", [True, False])
def test_must_not_sends_tool_choice_none(disable: bool) -> None:
    request = LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP], tool_use="must_not")
    body = sent(request, disable_parallel_tool_use=disable)
    assert body["tool_choice"] == {"type": "none"}
    assert [tool["name"] for tool in body["tools"]] == ["lookup"]
    no_tools = LLMRequest(turns=[Input(parts=["Hi"])], tool_use="must_not")
    assert "tool_choice" not in sent(no_tools, disable_parallel_tool_use=disable)


def test_bad_tool_name_fails_before_sending() -> None:
    adapter, replay = make()
    # Tool itself rejects the name; the adapter checks again for tools built around it
    bad = Tool.model_construct(name="look up", description="x", parameters_model=LookupArgs)
    with pytest.raises(ModelError) as caught:
        adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[bad]))
    assert type(caught.value) is BadRequest
    assert replay.bodies == []


# ---- structured output ----


def test_structured_output_uses_output_config_format() -> None:
    adapter, replay = make(message(text(ANSWER)), reasoning_level="medium")
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert response.parsed == Answer(city="Paris", population=2102650)
    output_config = replay.bodies[0]["output_config"]
    assert output_config["effort"] == "medium"
    assert output_config["format"]["type"] == "json_schema"
    schema = output_config["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"city", "population"}


def test_structured_output_without_structured_outputs_asks_in_an_instruction() -> None:
    fenced = f"```json\n{ANSWER}\n```"
    adapter, replay = make(message(text(fenced)), structured_outputs=False)
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert response.parsed == Answer(city="Paris", population=2102650)
    body = replay.bodies[0]
    assert "output_config" not in body
    [user] = body["messages"]
    last = user["content"][-1]["text"]
    assert last.startswith("<instructions>\nAnswer with only one JSON value")
    assert '"population"' in last


def test_an_open_output_type_asks_in_an_instruction() -> None:
    class Open(BaseModel):
        values: dict[str, int]

    adapter, replay = make(message(text('{"values": {"a": 1}}')))
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Open))
    assert response.parsed == Open(values={"a": 1})
    assert "output_config" not in replay.bodies[0]


def test_structured_output_failures() -> None:
    request = LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer)
    cases = [
        (message(text('{"city": "Par'), stop_reason="max_tokens"), OutputLimit),
        (message(text('{"city": "Paris"}')), InvalidOutput),
        (message(text("I can't help with that."), stop_reason="refusal"), Refused),
        (
            message(text('{"city": "Par'), stop_reason="model_context_window_exceeded"),
            ContextExceeded,
        ),
        (message(text('{"city": "Par'), stop_reason="pause_turn"), OutputLimit),
    ]
    for recording, cls in cases:
        adapter, _ = make(recording)
        with pytest.raises(ModelError) as caught:
            adapter.send(request)
        assert type(caught.value) is cls
        stop_reason = recording["json"]["stop_reason"]
        ceiling = "reply ceiling" in str(caught.value)
        assert ceiling == (stop_reason == "max_tokens")


def test_a_tool_call_reply_to_an_output_type_is_not_parsed() -> None:
    adapter, _ = make(lookup_call())
    response = adapter.send(
        LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP], output_type=Answer)
    )
    assert [p.name for p in response.output.parts if isinstance(p, ToolCall)] == ["lookup"]
    assert response.parsed is None


def test_must_not_parses_the_answer_beside_a_tool_call() -> None:
    # The LLM class removes the call; the answer is parsed here, once.
    adapter, _ = make(message(text(ANSWER), tool_use()))
    response = adapter.send(
        LLMRequest(
            turns=[Input(parts=["Q"])], tools=[LOOKUP], output_type=Answer, tool_use="must_not"
        )
    )
    assert response.parsed == Answer.model_validate_json(ANSWER)
    llm = LLM(make(message(text(ANSWER), tool_use()))[0], model=MODEL)
    result = llm.call(
        LLMRequest(
            turns=[Input(parts=["Q"])], tools=[LOOKUP], output_type=Answer, tool_use="must_not"
        )
    )
    assert result.parsed == Answer.model_validate_json(ANSWER)
    assert not any(isinstance(p, ToolCall) for p in result.output.parts)


# ---- response mapping ----


def test_response_mapping_and_usage() -> None:
    adapter, _ = make(
        message(
            thinking("17 * 23 = 391"),
            text("391"),
            input_tokens=30,
            output_tokens=200,
            cache_read=1000,
            cache_write=500,
            thinking_tokens=180,
        )
    )
    response = adapter.send(ask("17 * 23?"))
    assert response.output.parts[1] == Text(text="391")
    usage = response.usage
    assert usage is not None
    # input_tokens counts all input: Anthropic's uncached count plus cache reads and writes
    assert usage.input_tokens == 1530
    assert (usage.cached_input_tokens, usage.cache_write_input_tokens) == (1000, 500)
    # output_tokens already counts the thinking tokens
    assert (usage.output_tokens, usage.reasoning_tokens) == (200, 180)
    assert usage.cost_usd is None  # the API reports no cost: unknown
    assert response.model_name == MODEL
    assert response.raw_response.id.startswith("msg_")


def _usage_of(change: Any) -> Any:
    recording = message()
    change(recording["json"]["usage"])
    adapter, _ = make(recording)
    return adapter.send(ask("Q")).usage


def test_unreported_usage_counts_are_none() -> None:
    usage = _usage_of(
        lambda u: [u.pop(k) for k in ("cache_read_input_tokens", "cache_creation_input_tokens")]
    )
    assert (usage.input_tokens, usage.output_tokens) == (14, 4)
    assert usage.cached_input_tokens is None and usage.cache_write_input_tokens is None
    assert usage.reasoning_tokens is None  # no output_tokens_details
    usage = _usage_of(lambda u: u.update(cache_read_input_tokens=None))
    assert (usage.input_tokens, usage.cached_input_tokens, usage.cache_write_input_tokens) == (
        14,
        None,
        0,
    )
    usage = _usage_of(lambda u: u.pop("input_tokens"))
    assert usage.input_tokens is None and usage.cached_input_tokens == 0
    usage = _usage_of(lambda u: u.pop("output_tokens"))
    assert usage.output_tokens is None


def test_a_usage_count_that_is_not_a_count_is_unknown() -> None:
    usage = _usage_of(lambda u: u.update(cache_read_input_tokens="abc", output_tokens=-1))
    assert (usage.input_tokens, usage.cached_input_tokens) == (14, None)
    assert usage.output_tokens is None
    usage = _usage_of(lambda u: u.update(input_tokens="14"))
    assert usage.input_tokens is None


def test_tool_call_arguments_are_compact_json_of_the_input() -> None:
    call = tool_use(query="Zürich", limit=3)
    adapter, _ = make(message(call))
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert response.output.parts == (
        ToolCall(
            id="toolu_01A09q90qw90lq917835lq9",
            name="lookup",
            arguments='{"query":"Zürich","limit":3}',
        ),
    )


@pytest.mark.parametrize("reason", ["end_turn", "stop_sequence", "tool_use", None, "foo", 5])
def test_other_stop_reasons_are_a_complete_reply(reason: Any) -> None:
    recording = message(text("x"))
    recording["json"]["stop_reason"] = reason
    adapter, _ = make(recording)
    assert adapter.send(ask("Q")).output.parts == (Text(text="x"),)


@pytest.mark.parametrize("reason", ["max_tokens", "pause_turn"])
def test_a_cut_off_reply_raises_output_limit_with_the_partial_response(reason: str) -> None:
    adapter, _ = make(message(thinking("plan"), text("Once upon"), stop_reason=reason))
    with pytest.raises(OutputLimit) as caught:
        adapter.send(ask("Q"))
    partial = caught.value.partial
    assert partial is not None
    assert partial.output.parts[1] == Text(text="Once upon")
    assert partial.usage is not None and partial.usage.output_tokens == 4


def test_a_reply_cut_off_at_the_context_window_raises_context_exceeded() -> None:
    adapter, _ = make(message(text("Once upon"), stop_reason="model_context_window_exceeded"))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is ContextExceeded


def test_a_refusal_raises_refused_with_its_text_and_the_partial_response() -> None:
    adapter, _ = make(message(text("I can't help with that."), stop_reason="refusal"))
    with pytest.raises(Refused) as caught:
        adapter.send(ask("Q"))
    assert caught.value.reason == "I can't help with that."
    assert caught.value.partial is not None
    adapter, _ = make(message(text(""), stop_reason="refusal"))
    with pytest.raises(Refused) as caught:
        adapter.send(ask("Q"))
    assert caught.value.reason is None


def test_a_tool_call_reply_with_a_missing_stop_reason_still_calls_tools() -> None:
    recording = lookup_call()
    recording["json"]["stop_reason"] = None
    adapter, _ = make(recording)
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert [p.name for p in response.output.parts if isinstance(p, ToolCall)] == ["lookup"]


def test_a_reply_with_only_server_blocks_fails() -> None:
    server = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
    adapter, _ = make(message(server, stop_reason="end_turn"))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is BadRequest
    adapter, _ = make(message(server, text("Found it."), stop_reason="end_turn"))
    response = adapter.send(ask("Q"))
    assert response.output.parts == (Text(text="Found it."),)


def test_earlier_media_parts_are_not_sent() -> None:
    adapter, replay = make()
    produced = Output(parts=(IMAGE, Text(text="A square.")))
    adapter.send(LLMRequest(turns=[Input(parts=["Draw"]), produced, Input(parts=["Thanks"])]))
    [_, assistant, _] = replay.bodies[0]["messages"]
    assert assistant["content"] == [{"type": "text", "text": "A square."}]


def test_a_bug_in_the_mapping_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    from nooa.llm.adapters import anthropic_messages

    def broken(usage: Any) -> Any:
        raise TypeError("a bug in the mapping")

    monkeypatch.setattr(anthropic_messages, "_usage", broken)
    adapter, _ = make()
    with pytest.raises(TypeError, match="a bug in the mapping"):
        adapter.send(ask("Q"))


def test_other_exceptions_are_not_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _ = make()

    def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("a bug")

    # the SDK client is built at the first request: patch its class
    monkeypatch.setattr(anthropic.resources.messages.Messages, "create", broken)
    with pytest.raises(RuntimeError, match="a bug"):
        adapter.send(ask("Q"))


# ---- errors ----


@pytest.mark.parametrize(
    ("recording", "cls"),
    [
        *((recording, cls) for cls, recording in ERRORS.items()),
        (error(500, "api_error", "Internal server error"), Transient),
        (error(503, "api_error", "Service unavailable"), Transient),
        (error(529, "overloaded_error", "Overloaded"), Transient),
        (error(408, "timeout_error", "Request timed out"), CallTimeout),
        (error(403, "permission_error", "Your API key does not have permission"), AuthError),
        (
            error(413, "request_too_large", "Request exceeds the maximum allowed size"),
            ContextExceeded,
        ),
        (error(402, "billing_error", "Your account has no payment method."), ConfigError),
        pytest.param(
            error(
                400,
                "invalid_request_error",
                "Your credit balance is too low to access the Anthropic API.",
            ),
            ConfigError,
            id="credit-balance-too-low",
        ),
        pytest.param(
            error(
                429,
                "rate_limit_error",
                "You have reached your monthly spend limit.",
                error_code="enforced_spend_limit_reached",
            ),
            ConfigError,
            id="spend-limit-never-retried",
        ),
        pytest.param(
            error(
                400,
                "invalid_request_error",
                "input length and `max_tokens` exceed context limit: 198000 + 8192 > 200000",
            ),
            ContextExceeded,
            id="input-plus-ceiling-over-the-window",
        ),
        pytest.param(
            error(
                400,
                "invalid_request_error",
                "max_tokens: 100000 > 64000, which is the maximum allowed number of output "
                "tokens for claude-sonnet-4-6",
            ),
            ConfigError,
            id="reply-ceiling-too-large",
        ),
        (
            error(400, "invalid_request_error", "messages.0.content.0: too many images: 101 > 100"),
            MediaLimit,
        ),
        (
            error(400, "invalid_request_error", "A maximum of 100 PDF pages may be provided."),
            MediaLimit,
        ),
        (
            error(
                400,
                "invalid_request_error",
                "Image does not match the provided media type image/png",
            ),
            MediaRejected,
        ),
        (error(400, "invalid_request_error", "The PDF specified was not valid."), MediaRejected),
        pytest.param(
            error(529, "overloaded_error", "Overloaded", headers={"x-should-retry": "false"}),
            BadRequest,
            id="should-retry-false-on-529",
        ),
        pytest.param(
            error(429, "rate_limit_error", "Slow down.", headers={"x-should-retry": "false"}),
            RateLimited,
            id="should-retry-false-keeps-rate-limit",
        ),
    ],
)
def test_error_mapping(recording: dict[str, Any], cls: type[ModelError]) -> None:
    adapter, _ = make(recording)
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is cls
    assert f"HTTP {recording['status']}" in caught.value.message
    assert isinstance(caught.value.__cause__, anthropic.APIStatusError)


@pytest.mark.parametrize(
    ("message", "limit"),
    [
        ("messages.0.content.0: too many images: 101 > 100", 100),
        ("A maximum of 100 PDF pages may be provided.", None),
    ],
)
def test_media_limit_carries_the_stated_count(message: str, limit: int | None) -> None:
    adapter, _ = make(error(400, "invalid_request_error", message))
    with pytest.raises(MediaLimit) as caught:
        adapter.send(ask("Q", IMAGE))
    assert caught.value.limit == limit


def test_payload_too_large_with_media_is_a_media_limit() -> None:
    adapter, _ = make(error(413, "request_too_large", "Request exceeds the maximum allowed size"))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q", IMAGE))
    assert type(caught.value) is MediaLimit


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"retry-after-ms": "1500", "retry-after": "9"}, 1.5),
        ({"retry-after": "3"}, 3.0),
        ({"retry-after": "soon"}, None),
        ({}, None),
    ],
)
def test_retry_after(headers: dict[str, str], expected: float | None) -> None:
    adapter, _ = make(error(429, "rate_limit_error", "Slow down.", headers=headers))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is RateLimited
    assert caught.value.retry_after == expected


def test_retry_after_as_a_date(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 6, 1, 12, 0, 0, tzinfo=UTC)

    class FixedClock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:
            return now

    monkeypatch.setattr(shared, "datetime", FixedClock)
    when = format_datetime(now + timedelta(seconds=30), usegmt=True)
    adapter, _ = make(error(429, "rate_limit_error", "Slow down.", headers={"retry-after": when}))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert caught.value.retry_after == 30.0


async def test_async_send_maps_the_same_way() -> None:
    adapter, replay = make(lookup_call(), ERRORS[AuthError])
    response = await adapter.asend(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert [p.name for p in response.output.parts if isinstance(p, ToolCall)] == ["lookup"]
    with pytest.raises(ModelError) as caught:
        await adapter.asend(ask("Q"))
    assert type(caught.value) is AuthError
    assert len(replay.bodies) == 2


# ---- shared connections ----


async def test_borrowed_http_clients_are_shared_and_not_closed() -> None:
    replay = Replay([message() for _ in range(4)])
    shared = {"http_client": replay.async_client(), "sync_http_client": replay.sync_client()}
    settings = AnthropicMessagesSettings(model=MODEL, api_key_env=KEY_ENV)
    first = AnthropicMessagesAdapter(settings, ALL_MEDIA, **shared)
    second = AnthropicMessagesAdapter(
        settings.model_copy(update={"max_output_tokens": 100}), ALL_MEDIA, **shared
    )
    await first.asend(ask("Hi"))
    first.send(ask("Hi"))
    del first
    gc.collect()  # a released adapter leaves the borrowed clients open
    await second.asend(ask("Hi"))
    second.send(ask("Hi"))
    assert len(replay.bodies) == 4
    assert not shared["http_client"].is_closed and not shared["sync_http_client"].is_closed
    await shared["http_client"].aclose()
    shared["sync_http_client"].close()


async def test_connection_options_are_the_sdk_default_clients() -> None:
    options = connection_options()
    assert set(options) == {"http_client", "sync_http_client"}
    assert isinstance(options["http_client"], anthropic.DefaultAsyncHttpxClient)
    assert isinstance(options["sync_http_client"], anthropic.DefaultHttpxClient)
    other = connection_options()
    assert other["http_client"] is not options["http_client"]
    for pair in (options, other):
        await pair["http_client"].aclose()
        pair["sync_http_client"].close()


# ---- unreadable replies ----


@pytest.mark.parametrize(
    "body",
    [b"<html>Bad gateway</html>", b'{"id": "\xff\xfe"}', b"null", b"[]"],
    ids=["not_json", "not_utf8", "null", "list"],
)
@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_an_unreadable_200_reply_is_a_bad_request(body: bytes, mode: str) -> None:
    adapter, _ = make({"status": 200, "content": body})
    with pytest.raises(ModelError) as caught:
        if mode == "sync":
            adapter.send(ask("Q"))
        else:
            await adapter.asend(ask("Q"))
    assert type(caught.value) is BadRequest
    assert "invalid reply" in caught.value.message


def test_context_overflow_carries_the_stated_sizes() -> None:
    adapter, _ = make(
        error(400, "invalid_request_error", "prompt is too long: 210000 tokens > 200000 maximum")
    )
    with pytest.raises(ContextExceeded) as caught:
        adapter.send(ask("Q"))
    assert caught.value.prompt_tokens == 210_000
    assert caught.value.context_window == 200_000
