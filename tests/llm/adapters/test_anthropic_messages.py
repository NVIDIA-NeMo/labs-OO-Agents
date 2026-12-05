# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapping details of the ``anthropic-messages`` adapter that the contract suite leaves open."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import pytest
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
from nooa.llm.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    AnthropicMessagesSettings,
    _wire_id,
)
from nooa.media import Audio, File, Image, Video
from tests.llm.adapters.anthropic_messages_recordings import (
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
from tests.llm.contract.suite import PNG, Answer, LookupArgs

KEY_ENV = "NOOA_TEST_ANTHROPIC_KEY"
ALL_MEDIA = Capabilities(
    tools=True,
    structured_output=("json_schema",),
    media=MediaCapabilities(image=MediaSupport(url=True), pdf=MediaSupport(url=True)),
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
        AnthropicMessagesSettings(**{"model": MODEL, "api_key_env": KEY_ENV, **settings}),
        capabilities,
        http_client=replay.async_client(),
        sync_http_client=replay.sync_client(),
    )
    return adapter, replay


def ask(*parts: Any) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=list(parts))])


def sent(request: LLMRequest, **settings: Any) -> dict[str, Any]:
    adapter, replay = make(**settings)
    adapter.send_sync(request)
    return replay.bodies[0]


# ---- settings ----


def test_settings_defaults_and_schema() -> None:
    settings = AnthropicMessagesSettings(model=MODEL, base_url="https://gateway.test/")
    assert settings.base_url == "https://gateway.test"
    assert settings.api_key_env == "ANTHROPIC_API_KEY"
    assert settings.max_tokens == 8192
    assert settings.mid_conversation_instructions == "user"
    with pytest.raises(ValidationError):
        settings.model = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="max_output_tokens"):
        AnthropicMessagesSettings(model=MODEL, max_output_tokens=10)  # type: ignore[call-arg]
    for bad in (
        {"model": ""},
        {"model": MODEL, "temperature": 0.5},  # the API has no sampling parameters
        {"model": MODEL, "max_tokens": 0},
        {"model": MODEL, "cache_ttl": "10m"},
        {"model": MODEL, "effort": "extreme"},
        {"model": MODEL, "mid_conversation_instructions": "developer"},
    ):
        with pytest.raises(ValidationError):
            AnthropicMessagesSettings(**bad)


@pytest.mark.parametrize(
    "settings",
    [
        {"thinking": {"type": "enabled"}},
        {"thinking": {"type": "enabled", "budget_tokens": 512}},
        {"thinking": {"type": "adaptive", "budget_tokens": 2048}},
        {"thinking": {"type": "enabled", "budget_tokens": 9000}, "max_tokens": 8192},
        {"thinking": {"type": "disabled", "display": "omitted"}},
        {"thinking": {"type": "between_tools", "display": "omitted"}},
        {"thinking": {"type": "between_tools", "budget_tokens": 2048}},
    ],
)
def test_thinking_settings_that_the_api_rejects_fail_at_load(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        AnthropicMessagesSettings(model=MODEL, **settings)


def test_missing_api_key_is_a_config_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOOA_TEST_UNSET_KEY", raising=False)
    with pytest.raises(LLMFailure) as caught:
        AnthropicMessagesAdapter(
            AnthropicMessagesSettings(model=MODEL, api_key_env="NOOA_TEST_UNSET_KEY"),
            Capabilities(),
        )
    assert caught.value.kind == "config"
    assert "NOOA_TEST_UNSET_KEY" in str(caught.value)


def test_api_key_from_env_and_gateways_without_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, replay = make()
    adapter.send_sync(ask("Hi"))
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
        Capabilities(),
        sync_http_client=replay.sync_client(),
    )
    keyless.send_sync(ask("Hi"))
    headers = replay.requests[0].headers
    assert "authorization" not in headers and "x-api-key" not in headers
    assert headers["api-key"] == "gateway-key"
    assert str(replay.requests[0].url) == "https://gateway.test/anthropic/v1/messages"


@pytest.mark.parametrize(
    ("headers", "sent_name", "dropped_name"),
    [
        ({"default_headers": {"Authorization": "Bearer GW"}}, "authorization", "x-api-key"),
        ({"default_headers": {"x-api-key": "GW"}}, "x-api-key", "authorization"),
        ({"extra_headers": {"authorization": "Bearer GW"}}, "authorization", "x-api-key"),
    ],
)
def test_keyless_gateways_keep_their_own_auth_header(
    headers: dict[str, Any], sent_name: str, dropped_name: str
) -> None:
    replay = Replay([message()])
    keyless = AnthropicMessagesAdapter(
        AnthropicMessagesSettings(model=MODEL, api_key_env=None, **headers),
        Capabilities(),
        sync_http_client=replay.sync_client(),
    )
    keyless.send_sync(ask("Hi"))
    sent_headers = replay.requests[0].headers
    assert sent_headers[sent_name] in ("Bearer GW", "GW")
    assert dropped_name not in sent_headers
    assert "no-key" not in json.dumps(dict(sent_headers))


def test_capabilities_the_adapter_cannot_send_fail_at_construction() -> None:
    for capabilities in (
        Capabilities(media=MediaCapabilities(audio=MediaSupport())),
        Capabilities(media=MediaCapabilities(video=MediaSupport(url=True))),
        Capabilities(media=MediaCapabilities(image=MediaSupport(mime_types=("image/bmp",)))),
        Capabilities(structured_output=("json_object",)),
        Capabilities(max_output_tokens=4096),  # below the default max_tokens of 8192
    ):
        with pytest.raises(LLMFailure) as caught:
            make(capabilities=capabilities)
        assert caught.value.kind == "config"
    make(capabilities=Capabilities(max_output_tokens=4096), max_tokens=4096)


def test_an_effort_the_model_does_not_offer_fails_at_construction() -> None:
    levels = Capabilities(reasoning_levels=("low", "medium", "high"))
    with pytest.raises(LLMFailure) as caught:
        make(capabilities=levels, effort="max")
    assert caught.value.kind == "config" and "effort max" in str(caught.value)
    make(capabilities=levels, effort="high")
    make(capabilities=Capabilities(), effort="max")  # no levels listed: not checked


def test_replay_scope_names_adapter_endpoint_and_model() -> None:
    adapter, _ = make(base_url="https://gateway.test/")
    assert adapter.replay_scope == f"anthropic-messages:https://gateway.test:{MODEL}"
    assert make()[0].replay_scope != make(model="claude-opus-4-8")[0].replay_scope


def test_load_time_settings_are_sent() -> None:
    adapter, replay = make(
        max_tokens=2048,
        stop_sequences=("END",),
        effort="low",
        service_tier="standard_only",
        metadata_user_id="user-hash-1",
        default_headers={"X-Title": "nooa"},
        extra_headers={"anthropic-beta": "context-1m-2025-08-07"},
        extra_body={"inference_geo": "us", "temperature": 0},
    )
    adapter.send_sync(ask("Hi"))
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


def test_thinking_settings_are_sent() -> None:
    body = sent(ask("Hi"), thinking={"type": "enabled", "budget_tokens": 4096})
    assert body["thinking"] == {"type": "enabled", "budget_tokens": 4096}
    body = sent(ask("Hi"), thinking={"type": "adaptive", "display": "omitted"}, effort="high")
    assert body["thinking"] == {"type": "adaptive", "display": "omitted"}
    assert body["output_config"] == {"effort": "high"}
    body = sent(ask("Hi"), thinking={"type": "between_tools"})
    assert body["thinking"] == {"type": "between_tools"}


@pytest.mark.parametrize("choice", ["required", "lookup"])
def test_thinking_is_turned_off_when_a_tool_is_forced(choice: str) -> None:
    request = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP], tool_choice=choice)
    body = sent(request, thinking={"type": "adaptive"})
    assert body["thinking"] == {"type": "disabled"}
    auto = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP])
    assert sent(auto, thinking={"type": "adaptive"})["thinking"] == {"type": "adaptive"}
    # between_tools already has thinking off: it is sent as configured
    assert sent(request, thinking={"type": "between_tools"})["thinking"] == {
        "type": "between_tools"
    }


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


def test_late_instructions_can_go_to_system() -> None:
    request = LLMRequest(
        turns=[
            Instructions(text="Be brief."),
            Input(parts=["Hi"]),
            Output(parts=(Text(text="Hello."),)),
            Instructions(text="Now in French."),
            Input(parts=["Again"]),
        ]
    )
    body = sent(request, mid_conversation_instructions="system")
    assert [block["text"] for block in body["system"]] == ["Be brief.", "Now in French."]
    assert [m["role"] for m in body["messages"]] == ["user", "assistant", "user"]
    assert "French" not in json.dumps(body["messages"])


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
    adapter, replay = make()
    for turns in ([Instructions(text="Be brief.")], [Input(parts=[""])]):
        with pytest.raises(LLMFailure) as caught:
            adapter.send_sync(LLMRequest(turns=turns))
        assert caught.value.kind == "bad_request" and "no input or output" in str(caught.value)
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
    with pytest.raises(LLMFailure) as caught:
        adapter.send_sync(ask(item))
    assert caught.value.kind == "bad_request"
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
        return adapter.send_sync(request) if mode == "sync" else await adapter.send(request)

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
    llm = LLM(adapter)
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


def test_tools_and_tool_choice() -> None:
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
    assert open_["input_schema"] == Loose.model_json_schema()
    assert body["tool_choice"] == {"type": "auto"}
    plain = sent(
        LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP]),
        capabilities=Capabilities(tools=True),
    )
    assert "strict" not in plain["tools"][0]
    assert plain["tools"][0]["input_schema"] == LookupArgs.model_json_schema()


class Node(BaseModel):
    name: str
    children: list[Node] = []


def test_a_recursive_schema_has_type_object_at_the_top() -> None:
    assert "$ref" in Node.model_json_schema()
    tree = Tool(name="tree", description="A tree", parameters_model=Node)
    for capabilities in (ALL_MEDIA, Capabilities(tools=True)):
        body = sent(
            LLMRequest(turns=[Input(parts=["Hi"])], tools=[tree]), capabilities=capabilities
        )
        schema = body["tools"][0]["input_schema"]
        assert schema["type"] == "object" and "$ref" not in schema
        assert set(schema["properties"]) == {"name", "children"}
        assert "Node" in schema["$defs"]  # the references inside still resolve


@pytest.mark.parametrize(
    ("choice", "wire"),
    [
        ("auto", {"type": "auto", "disable_parallel_tool_use": True}),
        ("required", {"type": "any", "disable_parallel_tool_use": True}),
        ("none", {"type": "none"}),
        ("lookup", {"type": "tool", "name": "lookup", "disable_parallel_tool_use": True}),
    ],
)
def test_disable_parallel_tool_use(choice: str, wire: dict[str, Any]) -> None:
    request = LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP], tool_choice=choice)
    assert sent(request, disable_parallel_tool_use=True)["tool_choice"] == wire


def test_bad_tool_name_fails_before_sending() -> None:
    adapter, replay = make()
    bad = Tool(name="look up", description="x", parameters_model=LookupArgs)
    with pytest.raises(LLMFailure) as caught:
        adapter.send_sync(LLMRequest(turns=[Input(parts=["Hi"])], tools=[bad]))
    assert caught.value.kind == "bad_request"
    assert replay.bodies == []


# ---- structured output ----


def test_structured_output_uses_output_config_format() -> None:
    adapter, replay = make(message(text(ANSWER)), effort="medium")
    response = adapter.send_sync(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert response.parsed == Answer(city="Paris", population=2102650)
    output_config = replay.bodies[0]["output_config"]
    assert output_config["effort"] == "medium"
    assert output_config["format"]["type"] == "json_schema"
    schema = output_config["format"]["schema"]
    assert schema["additionalProperties"] is False
    assert set(schema["properties"]) == {"city", "population"}


def test_structured_output_without_json_schema_asks_in_an_instruction() -> None:
    fenced = f"```json\n{ANSWER}\n```"
    adapter, replay = make(message(text(fenced)), capabilities=Capabilities())
    response = adapter.send_sync(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert response.parsed == Answer(city="Paris", population=2102650)
    body = replay.bodies[0]
    assert "output_config" not in body
    [user] = body["messages"]
    last = user["content"][-1]["text"]
    assert last.startswith("<instructions>\nAnswer with only one JSON object")
    assert '"population"' in last


def test_an_open_output_type_asks_in_an_instruction() -> None:
    class Open(BaseModel):
        values: dict[str, int]

    adapter, replay = make(message(text('{"values": {"a": 1}}')))
    response = adapter.send_sync(LLMRequest(turns=[Input(parts=["Q"])], output_type=Open))
    assert response.parsed == Open(values={"a": 1})
    assert "output_config" not in replay.bodies[0]


def test_structured_output_failures() -> None:
    request = LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer)
    cases = [
        (message(text('{"city": "Par'), stop_reason="max_tokens"), "output_limit"),
        (message(text('{"city": "Paris"}')), "bad_request"),
        (message(text("I can't help with that."), stop_reason="refusal"), "bad_request"),
        (
            message(text('{"city": "Par'), stop_reason="model_context_window_exceeded"),
            "context_window",
        ),
        (message(text('{"city": "Par'), stop_reason="pause_turn"), "output_limit"),
    ]
    for recording, kind in cases:
        adapter, _ = make(recording)
        with pytest.raises(LLMFailure) as caught:
            adapter.send_sync(request)
        assert caught.value.kind == kind
        stop_reason = recording["json"]["stop_reason"]
        ceiling = "reply ceiling" in str(caught.value)
        assert ceiling == (stop_reason == "max_tokens")


def test_a_tool_call_reply_to_an_output_type_is_not_parsed() -> None:
    adapter, _ = make(lookup_call())
    response = adapter.send_sync(
        LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP], output_type=Answer)
    )
    assert [p.name for p in response.output.parts if isinstance(p, ToolCall)] == ["lookup"]
    assert response.finish_reason == "tool_calls"
    assert response.parsed is None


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
    response = adapter.send_sync(ask("17 * 23?"))
    assert response.output.parts[1] == Text(text="391")
    assert response.output.replay_scope == adapter.replay_scope
    assert response.finish_reason == "stop"
    usage = response.usage
    assert usage is not None
    # input_tokens counts all input: Anthropic's uncached count plus cache reads and writes
    assert usage.input_tokens == 1530
    assert (usage.cached_input_tokens, usage.cache_write_input_tokens) == (1000, 500)
    assert (usage.output_tokens, usage.reasoning_tokens) == (200, 180)
    assert usage.cost_usd == 0
    assert response.model_name == MODEL
    assert response.raw_response.id.startswith("msg_")


def test_tool_call_arguments_are_compact_json_of_the_input() -> None:
    call = tool_use(query="Zürich", limit=3)
    adapter, _ = make(message(call))
    response = adapter.send_sync(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert response.output.parts == (
        ToolCall(
            id="toolu_01A09q90qw90lq917835lq9",
            name="lookup",
            arguments='{"query":"Zürich","limit":3}',
        ),
    )
    assert response.finish_reason == "tool_calls"


@pytest.mark.parametrize(
    ("reason", "expected"),
    [
        ("end_turn", "stop"),
        ("stop_sequence", "stop"),
        ("max_tokens", "length"),
        ("model_context_window_exceeded", "length"),
        ("pause_turn", "length"),
        ("refusal", "error"),
        (None, "error"),  # the API always sends one: a reply without is broken
        ("foo", "error"),
        (5, "error"),
    ],
)
def test_finish_reasons(reason: Any, expected: str) -> None:
    recording = message(text("x"))
    recording["json"]["stop_reason"] = reason
    adapter, _ = make(recording)
    assert adapter.send_sync(ask("Q")).finish_reason == expected


def test_a_tool_call_reply_with_a_missing_stop_reason_still_calls_tools() -> None:
    recording = lookup_call()
    recording["json"]["stop_reason"] = None
    adapter, _ = make(recording)
    response = adapter.send_sync(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert response.finish_reason == "tool_calls"


def test_a_reply_with_only_server_blocks_finishes_with_error() -> None:
    server = {"type": "server_tool_use", "id": "srvtoolu_1", "name": "web_search", "input": {}}
    adapter, _ = make(message(server, stop_reason="end_turn"))
    response = adapter.send_sync(ask("Q"))
    assert response.output.parts == ()
    assert response.finish_reason == "error"
    adapter, _ = make(message(server, text("Found it."), stop_reason="end_turn"))
    response = adapter.send_sync(ask("Q"))
    assert response.output.parts == (Text(text="Found it."),)
    assert response.finish_reason == "stop"


def _wrong_shape(change: Any) -> dict[str, Any]:
    recording = message()
    change(recording)
    return recording


@pytest.mark.parametrize(
    "recording",
    [
        pytest.param(_wrong_shape(lambda r: r.update(json=["not", "an", "object"])), id="list"),
        pytest.param(_wrong_shape(lambda r: r.update(json="text")), id="string"),
        pytest.param(_wrong_shape(lambda r: r["json"].update(content=None)), id="no-content"),
        pytest.param(_wrong_shape(lambda r: r["json"].update(content="Hi")), id="content-str"),
        pytest.param(
            _wrong_shape(lambda r: r["json"].update(content=[{"text": "Hi"}])), id="no-type"
        ),
        pytest.param(_wrong_shape(lambda r: r["json"].update(content=[5])), id="block-int"),
        pytest.param(
            _wrong_shape(lambda r: r["json"].update(content=[{"type": "text", "text": 5}])),
            id="text-int",
        ),
        pytest.param(_wrong_shape(lambda r: r["json"].update(usage="many")), id="usage-str"),
        pytest.param(
            _wrong_shape(lambda r: r["json"]["usage"].update(input_tokens="ten")),
            id="tokens-str",
        ),
    ],
)
def test_a_reply_of_the_wrong_shape_is_a_bad_request(recording: dict[str, Any]) -> None:
    adapter, _ = make(recording)
    with pytest.raises(LLMFailure) as caught:
        adapter.send_sync(ask("Q"))
    assert type(caught.value) is LLMFailure and caught.value.kind == "bad_request"
    assert "shape" in str(caught.value)


def test_a_bug_in_the_mapping_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    from nooa.llm.adapters import anthropic_messages

    def broken(usage: Any) -> Any:
        raise TypeError("a bug in the mapping")

    monkeypatch.setattr(anthropic_messages, "_usage", broken)
    adapter, _ = make()
    with pytest.raises(TypeError, match="a bug in the mapping"):
        adapter.send_sync(ask("Q"))


def test_other_exceptions_are_not_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _ = make()

    def broken(**_: Any) -> Any:
        raise RuntimeError("a bug")

    monkeypatch.setattr(adapter._sync_client.messages, "create", broken)
    with pytest.raises(RuntimeError, match="a bug"):
        adapter.send_sync(ask("Q"))


# ---- errors ----


@pytest.mark.parametrize(
    ("recording", "kind"),
    [
        *((recording, kind) for kind, recording in ERRORS.items()),
        (error(500, "api_error", "Internal server error"), "transient"),
        (error(503, "api_error", "Service unavailable"), "transient"),
        (error(529, "overloaded_error", "Overloaded"), "transient"),
        (error(408, "timeout_error", "Request timed out"), "timeout"),
        (error(403, "permission_error", "Your API key does not have permission"), "auth"),
        (
            error(413, "request_too_large", "Request exceeds the maximum allowed size"),
            "context_window",
        ),
        (error(402, "billing_error", "Your account has no payment method."), "config"),
        pytest.param(
            error(
                400,
                "invalid_request_error",
                "Your credit balance is too low to access the Anthropic API.",
            ),
            "config",
            id="credit-balance-too-low",
        ),
        pytest.param(
            error(
                429,
                "rate_limit_error",
                "You have reached your monthly spend limit.",
                error_code="enforced_spend_limit_reached",
            ),
            "config",
            id="spend-limit-never-retried",
        ),
        pytest.param(
            error(
                400,
                "invalid_request_error",
                "input length and `max_tokens` exceed context limit: 198000 + 8192 > 200000",
            ),
            "context_window",
            id="input-plus-ceiling-over-the-window",
        ),
        pytest.param(
            error(
                400,
                "invalid_request_error",
                "max_tokens: 100000 > 64000, which is the maximum allowed number of output "
                "tokens for claude-sonnet-4-6",
            ),
            "config",
            id="reply-ceiling-too-large",
        ),
        (
            error(400, "invalid_request_error", "messages.0.content.0: too many images: 101 > 100"),
            "media_limit",
        ),
        (
            error(400, "invalid_request_error", "A maximum of 100 PDF pages may be provided."),
            "media_limit",
        ),
        (
            error(
                400,
                "invalid_request_error",
                "Image does not match the provided media type image/png",
            ),
            "media_rejected",
        ),
        (error(400, "invalid_request_error", "The PDF specified was not valid."), "media_rejected"),
        pytest.param(
            error(529, "overloaded_error", "Overloaded", headers={"x-should-retry": "false"}),
            "bad_request",
            id="should-retry-false-on-529",
        ),
        pytest.param(
            error(429, "rate_limit_error", "Slow down.", headers={"x-should-retry": "false"}),
            "rate_limit",
            id="should-retry-false-keeps-rate-limit",
        ),
    ],
)
def test_error_mapping(recording: dict[str, Any], kind: str) -> None:
    adapter, _ = make(recording)
    with pytest.raises(LLMFailure) as caught:
        adapter.send_sync(ask("Q"))
    assert type(caught.value) is LLMFailure
    assert caught.value.kind == kind
    assert caught.value.status_code == recording["status"]


def test_payload_too_large_with_media_is_a_media_limit() -> None:
    adapter, _ = make(error(413, "request_too_large", "Request exceeds the maximum allowed size"))
    with pytest.raises(LLMFailure) as caught:
        adapter.send_sync(ask("Q", IMAGE))
    assert caught.value.kind == "media_limit"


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
    with pytest.raises(LLMFailure) as caught:
        adapter.send_sync(ask("Q"))
    assert caught.value.kind == "rate_limit"
    assert caught.value.retry_after == expected


def test_retry_after_as_a_date() -> None:
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    adapter, _ = make(error(429, "rate_limit_error", "Slow down.", headers={"retry-after": when}))
    with pytest.raises(LLMFailure) as caught:
        adapter.send_sync(ask("Q"))
    assert caught.value.retry_after is not None and 25 < caught.value.retry_after <= 30


async def test_async_send_maps_the_same_way() -> None:
    adapter, replay = make(lookup_call(), ERRORS["auth"])
    response = await adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert response.finish_reason == "tool_calls"
    with pytest.raises(LLMFailure) as caught:
        await adapter.send(ask("Q"))
    assert caught.value.kind == "auth"
    assert len(replay.bodies) == 2
