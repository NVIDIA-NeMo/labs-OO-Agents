# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapping details of the ``openai-chat`` adapter that the contract suite leaves open."""

from __future__ import annotations

import base64
import gc
import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Annotated, Any, Literal

import pytest

# The OpenAI SDK is an optional extra (nooa[openai]); without it these tests do not apply.
openai = pytest.importorskip("openai")
from pydantic import BaseModel, Field, RootModel, ValidationError

from nooa.llm import (
    AuthError,
    BadRequest,
    CacheBoundary,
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
from nooa.llm.adapters._shared import json_instruction, tool_schema
from nooa.llm.adapters.openai_chat import (
    OpenAIChatAdapter,
    OpenAIChatSettings,
    _schema_name,
    _strict_schema,
    connection_options,
)
from nooa.llm.errors import PrefillRejected
from nooa.media import Audio, File, Image, Video
from tests.llm.adapters.openai_chat_test_helpers import (
    ERRORS,
    MODEL,
    Replay,
    completion,
    error,
    lookup_call,
)
from tests.llm.contract.llm_suite import PNG, Answer, LookupArgs

KEY_ENV = "NOOA_TEST_OPENAI_CHAT_KEY"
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
LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "sk-test")


def make(
    *recordings: dict[str, Any],
    capabilities: Capabilities = ALL_MEDIA,
    **settings: Any,
) -> tuple[OpenAIChatAdapter, Replay]:
    replay = Replay(list(recordings) or [completion()])
    adapter = OpenAIChatAdapter(
        OpenAIChatSettings(**{"model": MODEL, "api_key_env": KEY_ENV, **settings}),
        capabilities,
        http_client=replay.async_client(),
        sync_http_client=replay.sync_client(),
    )
    return adapter, replay


def ask(*parts: Any) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=list(parts))])


# ---- settings ----


def test_settings_defaults_and_schema() -> None:
    settings = OpenAIChatSettings(model="gpt-4.1", base_url="https://example.test/v1/")
    assert settings.base_url == "https://example.test/v1"
    assert settings.api_key_env == "OPENAI_API_KEY"
    assert settings.instruction_role == "system"
    with pytest.raises(ValidationError):
        settings.model = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="max_completion_tokens"):
        OpenAIChatSettings(model="gpt-4.1", max_completion_tokens=10)  # type: ignore[call-arg]
    with pytest.raises(ValidationError):
        OpenAIChatSettings(model="")
    with pytest.raises(ValidationError):
        OpenAIChatSettings(model="gpt-4.1", temperature=3)


def test_missing_api_key_fails_the_first_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOOA_TEST_UNSET_KEY", raising=False)
    adapter = OpenAIChatAdapter(
        OpenAIChatSettings(model=MODEL, api_key_env="NOOA_TEST_UNSET_KEY"), Capabilities()
    )
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Hi."))
    assert type(caught.value) is ConfigError
    assert "NOOA_TEST_UNSET_KEY" in str(caught.value)


def test_api_key_from_env_and_keyless_servers() -> None:
    adapter, replay = make()
    adapter.send(ask("Hi"))
    assert replay.requests[0].headers["authorization"] == "Bearer sk-test"
    replay = Replay([completion()])
    keyless = OpenAIChatAdapter(
        OpenAIChatSettings(model="local", base_url="http://localhost:8000/v1", api_key_env=None),
        Capabilities(),
        sync_http_client=replay.sync_client(),
    )
    keyless.send(ask("Hi"))
    assert replay.requests[0].headers["authorization"] == "Bearer no-key"
    assert str(replay.requests[0].url) == "http://localhost:8000/v1/chat/completions"


def test_capabilities_the_adapter_cannot_send_fail_at_construction() -> None:
    for capabilities in (
        Capabilities(media_input={"application/pdf": MediaSupport(url=True)}),
        Capabilities(media_input={"audio/wav": MediaSupport(url=True)}),
        Capabilities(media_input={"audio/*": MediaSupport()}),  # list audio/wav and audio/mpeg
        Capabilities(media_input={"audio/ogg": MediaSupport()}),
        Capabilities(media_input={"text/plain": MediaSupport()}),
        Capabilities(media_input={"application/*": MediaSupport()}),
        Capabilities(media_output=("image/png",)),
        Capabilities(media_output=("audio/*",)),  # the settings don't turn audio output on
    ):
        with pytest.raises(ModelError) as caught:
            make(capabilities=capabilities)
        assert type(caught.value) is ConfigError


def test_load_time_settings_are_sent() -> None:
    adapter, replay = make(
        capabilities=Capabilities(reasoning_levels=("low",)),
        temperature=0,
        top_p=0.5,
        seed=7,
        stop=("END",),
        max_output_tokens=256,
        reasoning_level="low",
        verbosity="low",
        service_tier="flex",
        default_headers={"X-Title": "nooa"},
        extra_body={"top_k": 20},
    )
    adapter.send(ask("Hi"))
    [body] = replay.bodies
    assert body["model"] == MODEL
    assert body["temperature"] == 0 and body["top_p"] == 0.5 and body["seed"] == 7
    assert body["stop"] == ["END"]
    assert body["max_completion_tokens"] == 256 and "max_tokens" not in body
    assert body["reasoning_effort"] == "low" and body["verbosity"] == "low"
    assert body["service_tier"] == "flex"
    assert body["top_k"] == 20
    assert replay.requests[0].headers["x-title"] == "nooa"


def test_unset_settings_are_not_sent_and_max_output_tokens_is_max_completion_tokens() -> None:
    adapter, replay = make()
    adapter.send(ask("Hi"))
    assert set(replay.bodies[0]) == {"model", "messages", "prompt_cache_key"}
    adapter, replay = make(max_output_tokens=99)
    adapter.send(ask("Hi"))
    assert replay.bodies[0]["max_completion_tokens"] == 99
    assert "max_tokens" not in replay.bodies[0]


def test_reasoning_settings_replace_reasoning_effort_for_their_level() -> None:
    caps = Capabilities(reasoning_levels=("low", "high"))
    settings = {"reasoning_settings": {"high": {"extra_body": {"thinking": True}}}}
    adapter, replay = make(capabilities=caps, reasoning_level="high", **settings)
    adapter.send(ask("Hi"))
    assert replay.bodies[0]["thinking"] is True and "reasoning_effort" not in replay.bodies[0]
    adapter, replay = make(capabilities=caps, reasoning_level="low", **settings)
    adapter.send(ask("Hi"))
    assert replay.bodies[0]["reasoning_effort"] == "low" and "thinking" not in replay.bodies[0]


def test_the_adapter_reads_the_settings_with_the_level_applied() -> None:
    caps = Capabilities(reasoning_levels=("high",), media_output=("audio/*",))
    level = {
        "prompt_cache_options": {"mode": "explicit"},
        "modalities": ("text", "audio"),
        "audio": {"voice": "alloy", "format": "mp3"},
    }
    adapter, replay = make(
        capabilities=caps, reasoning_level="high", reasoning_settings={"high": level}
    )
    adapter.send(
        LLMRequest(turns=[Instructions(text="Be brief."), CacheBoundary(), Input(parts=["Hi"])])
    )
    [body] = replay.bodies
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    assert body["audio"] == {"voice": "alloy", "format": "mp3"}
    assert body["messages"][0]["content"][0]["prompt_cache_breakpoint"] == {"mode": "explicit"}
    # without the level, audio output the capabilities list is not turned on
    with pytest.raises(ConfigError):
        make(capabilities=caps, reasoning_settings={"high": level})


def test_the_audio_checks_see_the_settings_with_the_level_applied() -> None:
    caps = Capabilities(reasoning_levels=("high",), media_output=("audio/wav",))
    # the entry turns audio on, the level gives its voice and format
    entry = {
        "modalities": ("text", "audio"),
        "reasoning_settings": {"high": {"audio": {"voice": "alloy", "format": "wav"}}},
    }
    adapter, replay = make(capabilities=caps, reasoning_level="high", **entry)
    adapter.send(ask("Say hello."))
    assert replay.bodies[0]["audio"] == {"voice": "alloy", "format": "wav"}
    with pytest.raises(ConfigError, match="audio setting"):
        make(capabilities=caps, **entry)
    # the level's format, not the entry's, must match the listed output type
    entry = {
        **AUDIO_SETTINGS,
        "reasoning_settings": {"high": {"audio": {"voice": "alloy", "format": "wav"}}},
    }
    make(capabilities=caps, reasoning_level="high", **entry)
    with pytest.raises(ConfigError, match="produces audio/mpeg"):
        make(capabilities=caps, **entry)


def test_a_level_or_ceiling_the_model_does_not_have_fails_at_construction() -> None:
    caps = Capabilities(reasoning_levels=("low",), max_output_tokens=100)
    for settings in ({"reasoning_level": "high"}, {"max_output_tokens": 101}):
        with pytest.raises(ConfigError):
            make(capabilities=caps, **settings)


@pytest.mark.parametrize(
    "field",
    ["model", "functions", "function_call", "continue_final_message", "add_generation_prompt"],
)
def test_extra_body_of_a_reasoning_level_cannot_set_a_field_the_adapter_sets(field: str) -> None:
    with pytest.raises(ConfigError, match=field):
        make(
            capabilities=Capabilities(reasoning_levels=("low",)),
            reasoning_settings={"low": {"extra_body": {field: "other"}}},
        )


# ---- request mapping ----


def test_instructions_keep_their_position_and_role() -> None:
    request = LLMRequest(
        turns=[
            Instructions(text="Be brief."),
            Input(parts=["Hi"]),
            Output(parts=(Text(text="Hello."),)),
            CacheBoundary(),
            Instructions(text="Now in French."),
            Input(parts=["Again"]),
        ]
    )
    for role in ("system", "developer"):
        adapter, replay = make(instruction_role=role)
        adapter.send(request)
        assert replay.bodies[0]["messages"] == [
            {"role": role, "content": "Be brief."},
            {"role": "user", "content": [{"type": "text", "text": "Hi"}]},
            {"role": "assistant", "content": "Hello."},
            {"role": role, "content": "Now in French."},
            {"role": "user", "content": [{"type": "text", "text": "Again"}]},
        ]


def test_tool_result_media_go_into_a_following_user_message() -> None:
    image = Image.from_bytes(PNG, media_type="image/png")
    request = LLMRequest(
        turns=[
            Input(parts=["Take two screenshots."]),
            Output(
                parts=(
                    ToolCall(id="call_a", name="lookup", arguments='{"query":"a"}'),
                    ToolCall(id="call_b", name="lookup", arguments='{"query": "b"}'),
                )
            ),
            Input(
                parts=[
                    ToolResult(tool_call_id="call_a", content=["Screenshot:", image]),
                    ToolResult(tool_call_id="call_b", content="no screen"),
                    "Compare them.",
                ]
            ),
        ],
        tools=[LOOKUP],
    )
    adapter, replay = make()
    adapter.send(request)
    messages = replay.bodies[0]["messages"]
    assert messages[1] == {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {
                "id": "call_a",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"query":"a"}'},
            },
            {
                "id": "call_b",
                "type": "function",
                "function": {"name": "lookup", "arguments": '{"query": "b"}'},
            },
        ],
    }
    assert messages[2]["role"] == "tool" and messages[2]["tool_call_id"] == "call_a"
    assert messages[2]["content"].startswith("Screenshot:\n[the media of this result follow")
    assert messages[3] == {"role": "tool", "tool_call_id": "call_b", "content": "no screen"}
    assert messages[4] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "[media of tool result call_a]"},
            {"type": "image_url", "image_url": {"url": image.data_url}},
            {"type": "text", "text": "Compare them."},
        ],
    }


def test_media_parts() -> None:
    wav = Audio.from_bytes(b"RIFF....WAVE", media_type="audio/wav")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    linked = Image.from_url("https://example.test/cat.png", detail="low")
    video = Video.from_url("https://example.test/clip.mp4")
    adapter, replay = make()
    adapter.send(ask(linked, wav, pdf, video))
    assert replay.bodies[0]["messages"][0]["content"] == [
        {"type": "image_url", "image_url": {"url": linked.data_url, "detail": "low"}},
        {
            "type": "input_audio",
            "input_audio": {"data": base64.b64encode(b"RIFF....WAVE").decode(), "format": "wav"},
        },
        {"type": "file", "file": {"filename": "document.pdf", "file_data": pdf.data_url}},
        {"type": "video_url", "video_url": {"url": "https://example.test/clip.mp4"}},
    ]


@pytest.mark.parametrize(
    "item",
    [
        Audio.from_url("https://example.test/a.wav"),
        Audio.from_bytes(b"OggS", media_type="audio/ogg"),
        File.from_url("https://example.test/report.pdf"),
        File.from_bytes(b"a,b", media_type="text/csv"),
    ],
)
def test_unsendable_media_fail_before_sending(item: Any) -> None:
    adapter, replay = make()
    with pytest.raises(ModelError) as caught:
        adapter.send(ask(item))
    assert type(caught.value) is BadRequest
    assert replay.bodies == []


def test_reasoning_parts_are_left_out() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Hi"]),
            Output(parts=(Reasoning(text="thinking"), Text(text="Hello."))),
            Output(parts=(Reasoning(text="only thinking"),)),
            Input(parts=["Again"]),
        ]
    )
    adapter, replay = make()
    adapter.send(request)
    messages = replay.bodies[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert "thinking" not in json.dumps(messages)


def test_long_tool_call_ids_are_shortened_consistently() -> None:
    long_id = "toolu_" + "x" * 60  # longer than the 40 characters the API takes
    other_long = "toolu_" + "y" * 60
    image = Image.from_bytes(PNG, media_type="image/png")
    request = LLMRequest(
        turns=[
            Input(parts=["Look these up."]),
            Output(
                parts=(
                    ToolCall(id=long_id, name="lookup", arguments="{}"),
                    ToolCall(id=other_long, name="lookup", arguments="{}"),
                    ToolCall(id="call_short", name="lookup", arguments="{}"),
                )
            ),
            Input(
                parts=[
                    ToolResult(tool_call_id=long_id, content="a"),
                    ToolResult(tool_call_id=other_long, content=["b", image]),
                    ToolResult(tool_call_id="call_short", content="c"),
                ]
            ),
        ],
        tools=[LOOKUP],
    )
    adapter, replay = make(completion(), completion())
    adapter.send(request)
    adapter.send(request)
    first, second = (body["messages"] for body in replay.bodies)
    assert first == second  # the same id always maps to the same short one
    call_ids = [call["id"] for call in first[1]["tool_calls"]]
    result_ids = [message["tool_call_id"] for message in first[2:5]]
    assert call_ids == result_ids
    assert call_ids[2] == "call_short"
    assert len(set(call_ids)) == 3
    for short in call_ids[:2]:
        assert short.startswith("call_")
        assert len(short) <= 40
    assert first[5]["content"][0] == {
        "type": "text",
        "text": f"[media of tool result {call_ids[1]}]",
    }


def test_tool_call_ids_in_the_reply_are_kept_as_written() -> None:
    long_id = "toolu_" + "z" * 60
    call = {"id": long_id, "type": "function", "function": {"name": "lookup", "arguments": "{}"}}
    adapter, _ = make(completion(None, tool_calls=[call]))
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert response.output.parts == (ToolCall(id=long_id, name="lookup", arguments="{}"),)


def test_thought_signature_is_cut_from_a_proxy_tool_call_id() -> None:
    """A LiteLLM proxy appends Gemini's signature to the id; the id keeps only its own part."""
    signature = "AY89a1+8g+Zgpy/sig=="
    fields = {"thought_signature": signature}
    call = {
        "id": f"call_123__thought__{signature}",
        "type": "function",
        "function": {"name": "lookup", "arguments": "{}"},
        "provider_specific_fields": fields,
    }
    adapter, replay = make(completion(None, tool_calls=[call]), completion("done"))
    request = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP])
    response = adapter.send(request)
    (part,) = response.output.parts
    assert isinstance(part, ToolCall) and part.id == "call_123"
    assert part.model_dump(mode="json")["native"] == {"provider_specific_fields": fields}
    result = Input(parts=[ToolResult(tool_call_id=part.id, content="ok")])
    adapter.send(request.model_copy(update={"turns": [*request.turns, response.output, result]}))
    sent = replay.bodies[1]["messages"]
    assert sent[1]["tool_calls"][0]["id"] == "call_123"
    assert sent[1]["tool_calls"][0]["provider_specific_fields"] == fields  # sent back to Gemini
    assert sent[2]["tool_call_id"] == "call_123"


def test_tools_strict_when_the_schema_allows_it() -> None:
    class Loose(BaseModel):
        query: str
        limit: int = 10

    loose = Tool(name="search", description="Search", parameters_model=Loose)
    adapter, replay = make()
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP, loose]))
    strict, open_ = replay.bodies[0]["tools"]
    assert strict["function"]["strict"] is True
    assert strict["function"]["parameters"]["additionalProperties"] is False
    assert "strict" not in open_["function"]
    assert open_["function"]["parameters"] == _tool_schema(Loose)
    assert "tool_choice" not in replay.bodies[0]  # the API's default: the model may call one
    adapter, replay = make()
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP], tool_use="must_not"))
    assert replay.bodies[0]["tool_choice"] == "none"
    assert [tool["function"]["name"] for tool in replay.bodies[0]["tools"]] == ["lookup"]


def test_bad_tool_name() -> None:
    adapter, replay = make()
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP]))
    # Tool itself rejects the name; the adapter checks again for tools built around it
    bad = Tool.model_construct(name="look up", description="x", parameters_model=LookupArgs)
    with pytest.raises(ModelError) as caught:
        adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[bad]))
    assert type(caught.value) is BadRequest
    assert len(replay.bodies) == 1


def test_parallel_tool_calls_only_with_tools() -> None:
    adapter, replay = make(completion(), completion(), parallel_tool_calls=False)
    adapter.send(ask("Hi"))
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP]))
    assert "parallel_tool_calls" not in replay.bodies[0]
    assert replay.bodies[1]["parallel_tool_calls"] is False


# ---- structured output ----

ANSWER = json.dumps({"city": "Paris", "population": 2102650})


def test_structured_output_json_schema_strict() -> None:
    adapter, replay = make(completion(ANSWER), response_format="json_schema")
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert response.parsed == Answer(city="Paris", population=2102650)
    response_format = replay.bodies[0]["response_format"]
    assert response_format["type"] == "json_schema"
    assert response_format["json_schema"]["name"] == "Answer"
    assert response_format["json_schema"]["strict"] is True
    assert response_format["json_schema"]["schema"]["additionalProperties"] is False


def test_structured_output_json_object_and_no_format() -> None:
    fenced = f"```json\n{ANSWER}\n```"
    for response_format, expected in (("json_object", {"type": "json_object"}), (None, None)):
        adapter, replay = make(completion(fenced), response_format=response_format)
        response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
        assert response.parsed == Answer(city="Paris", population=2102650)
        body = replay.bodies[0]
        assert body.get("response_format") == expected
        # the schema joins the last user message: no system message after the start
        assert [message["role"] for message in body["messages"]] == ["user"]
        last = body["messages"][-1]["content"]
        assert last[0] == {"type": "text", "text": "Q"}
        assert "JSON schema" in last[-1]["text"] and '"population"' in last[-1]["text"]


def test_json_schema_is_the_default_response_format() -> None:
    assert OpenAIChatSettings(model=MODEL).response_format == "json_schema"
    adapter, replay = make(completion(ANSWER))
    adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    body = replay.bodies[0]
    assert body["response_format"]["type"] == "json_schema"
    assert [message["role"] for message in body["messages"]] == ["user"]


def test_the_schema_instruction_is_a_new_user_message_after_an_answer() -> None:
    adapter, replay = make(completion(ANSWER), response_format=None)
    turns = [
        Instructions(text="Be brief."),
        Input(parts=["Q"]),
        Output(parts=(Text(text="Thinking aloud."),)),
    ]
    adapter.send(LLMRequest(turns=turns, output_type=Answer))
    messages = replay.bodies[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant", "user"]
    assert '"population"' in messages[-1]["content"]


def test_structured_output_failures() -> None:
    request = LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer)
    cases = [
        (completion('{"city": "Par', finish_reason="length"), OutputLimit),
        (completion('{"city": "Paris"}'), InvalidOutput),
        (completion(None, refusal="I can't help with that."), Refused),
        (completion('{"city": "Pa', finish_reason="content_filter"), Refused),
    ]
    for recording, cls in cases:
        adapter, _ = make(recording)
        with pytest.raises(ModelError) as caught:
            adapter.send(request)
        assert type(caught.value) is cls


def test_a_cut_off_reply_raises_output_limit_with_the_partial_response() -> None:
    adapter, _ = make(completion("Once upon a", finish_reason="length", completion_tokens=3))
    with pytest.raises(OutputLimit) as caught:
        adapter.send(ask("Tell me a story."))
    partial = caught.value.partial
    assert partial is not None and partial.output.parts == (Text(text="Once upon a"),)
    assert partial.usage is not None and partial.usage.output_tokens == 3


def test_refusals_raise_refused_with_reason_and_partial_response() -> None:
    adapter, _ = make(completion(None, refusal="I can't help with that."))
    with pytest.raises(Refused) as caught:
        adapter.send(ask("Q"))
    assert caught.value.reason == "I can't help with that."
    assert caught.value.partial is not None and caught.value.partial.output.parts == ()
    adapter, _ = make(completion("Here is how", finish_reason="content_filter"))
    with pytest.raises(Refused, match="content filter") as caught:
        adapter.send(ask("Q"))
    assert caught.value.reason == "content_filter"
    assert caught.value.partial.output.parts == (Text(text="Here is how"),)


# ---- response mapping ----


def test_response_mapping() -> None:
    adapter, _ = make(
        completion(
            "391",
            prompt_tokens=30,
            completion_tokens=200,
            cached_tokens=0,
            reasoning_tokens=180,
            reasoning_content="17 * 23 = 391",
        ),
        reasoning_field="reasoning_content",
    )
    response = adapter.send(ask("17 * 23?"))
    assert response.output.parts == (
        Reasoning(text="17 * 23 = 391", native={"reasoning_content": "17 * 23 = 391"}),
        Text(text="391"),
    )
    assert response.usage is not None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (30, 200)
    assert response.usage.reasoning_tokens == 180
    assert response.usage.cost_usd is None  # the server sent no cost: unknown
    assert response.model_name == MODEL
    assert response.raw_response.id.startswith("chatcmpl-")


def test_tool_call_arguments_are_kept_exactly() -> None:
    arguments = '{ "query" :  "Paris"\n}'
    call = {
        "id": "call_x",
        "type": "function",
        "function": {"name": "lookup", "arguments": arguments},
    }
    adapter, _ = make(completion(None, tool_calls=[call], finish_reason="stop"))
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert response.output.parts == (ToolCall(id="call_x", name="lookup", arguments=arguments),)


@pytest.mark.parametrize("reason", ["stop", "tool_calls", None, "something_new"])
def test_other_finish_reasons_are_complete_replies(reason: str | None) -> None:
    recording = completion("x")
    recording["json"]["choices"][0]["finish_reason"] = reason
    adapter, _ = make(recording)
    assert adapter.send(ask("Q")).output.parts == (Text(text="x"),)


def test_no_choices_is_a_failure() -> None:
    recording = completion()
    recording["json"]["choices"] = []
    adapter, _ = make(recording)
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is BadRequest


# ---- errors ----

_IMAGE = Image.from_bytes(PNG, media_type="image/png")


@pytest.mark.parametrize(
    ("recording", "cls"),
    [
        *((recording, cls) for cls, recording in ERRORS.items()),
        (error(429, "You exceeded your current quota.", code="insufficient_quota"), ConfigError),
        (error(500, "The server had an error.", type_="server_error"), Transient),
        (error(502, "Bad gateway."), Transient),
        (error(409, "Conflict."), Transient),
        (
            error(
                403, "Project does not have access.", code="unsupported_country_region_territory"
            ),
            AuthError,
        ),
        (error(404, "Not found."), ConfigError),
        (
            error(400, "Unsupported parameter: 'temperature'.", code="unsupported_parameter"),
            ConfigError,
        ),
        (error(400, "Invalid image.", code="invalid_image"), MediaRejected),
        pytest.param(
            error(400, "Failed to load image: cannot identify image file <_io.BytesIO>"),
            MediaRejected,
            id="vllm-failed-to-load-image",
        ),
        pytest.param(
            error(400, "cannot identify image file <_io.BytesIO>"),
            MediaRejected,
            id="vllm-cannot-identify-image",
        ),
        (error(400, "Image is too large: 25 MB, max 20 MB."), MediaLimit),
        (error(413, "Request entity too large."), ContextExceeded),
        pytest.param(
            error(422, "Input validation error: prompt is too long."),
            ContextExceeded,
            id="vllm-tgi-shaped-422-prompt-too-long",
        ),
        pytest.param(
            error(
                400,
                "max_tokens is too large: 100000. This model supports at most 32768 "
                "completion tokens, whereas you provided 100000.",
                code="invalid_value",
                param="max_tokens",
            ),
            ConfigError,
            id="reply-ceiling-too-large",
        ),
        pytest.param(
            error(
                400,
                "'max_tokens' is too large: 40000. This model's maximum context length "
                "is 32768 tokens and your request has 12 input tokens.",
            ),
            ConfigError,
            id="vllm-reply-ceiling-above-context-length",
        ),
        pytest.param(
            error(
                400,
                "'max_tokens' or 'max_completion_tokens' is too large: 4096. This model's "
                "maximum context length is 32768 tokens and your request has 30000 input "
                "tokens (4096 > 32768 - 30000).",
            ),
            ContextExceeded,
            id="vllm-prompt-and-ceiling-above-context-length",
        ),
        *(
            pytest.param(error(400, "Bad image.", code=code), cls, id=code)
            for code, cls in [
                ("invalid_base64_image", MediaRejected),
                ("failed_to_download_image", MediaRejected),
                ("image_file_not_found", MediaRejected),
                ("image_file_too_large", MediaLimit),
            ]
        ),
        (
            error(429, "Billing hard limit reached.", code="billing_hard_limit_reached"),
            ConfigError,
        ),
        (error(429, "Billing is not active.", code="billing_not_active"), ConfigError),
        pytest.param(
            error(503, "Overloaded.", headers={"x-should-retry": "false"}),
            BadRequest,
            id="should-retry-false-on-5xx",
        ),
        pytest.param(
            error(409, "Conflict.", headers={"x-should-retry": "false"}),
            BadRequest,
            id="should-retry-false-on-409",
        ),
        pytest.param(
            error(429, "Slow down.", headers={"x-should-retry": "false"}),
            RateLimited,
            id="should-retry-false-keeps-rate-limit",
        ),
        pytest.param(
            error(503, "Overloaded.", headers={"x-should-retry": "true"}),
            Transient,
            id="should-retry-true",
        ),
    ],
)
def test_error_mapping(recording: dict[str, Any], cls: type[ModelError]) -> None:
    adapter, _ = make(recording)
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is cls
    assert f"HTTP {recording['status']}" in caught.value.message
    assert isinstance(caught.value.__cause__, openai.APIStatusError)


@pytest.mark.parametrize(
    ("message", "limit"),
    [
        ("Too many images: 7 (max 5)", 5),
        ("Image is too large: 25 MB, max 20 MB.", None),
    ],
)
def test_media_limit_carries_the_stated_count(message: str, limit: int | None) -> None:
    adapter, _ = make(error(400, message))
    with pytest.raises(MediaLimit) as caught:
        adapter.send(ask("Q", _IMAGE))
    assert caught.value.limit == limit


def test_payload_too_large_with_media_is_a_media_limit() -> None:
    adapter, _ = make(error(413, "Request entity too large."))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q", _IMAGE))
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
    adapter, _ = make(error(429, "Slow down.", headers=headers))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is RateLimited
    assert caught.value.retry_after == expected


def test_retry_after_as_a_date(monkeypatch: pytest.MonkeyPatch) -> None:
    now = datetime(2026, 1, 5, 12, 0, 0, tzinfo=UTC)

    class _FixedClock(datetime):
        @classmethod
        def now(cls, tz: Any = None) -> datetime:  # type: ignore[override]
            return now

    monkeypatch.setattr("nooa.llm.adapters._shared.datetime", _FixedClock)
    when = format_datetime(now + timedelta(seconds=30), usegmt=True)
    adapter, _ = make(error(429, "Slow down.", headers={"retry-after": when}))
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


# ---- review additions ----


def test_text_parts_are_joined_by_a_newline() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Hi"]),
            Output(parts=(Text(text="First."), Text(text="Second."))),
            Input(parts=["Again"]),
        ]
    )
    adapter, replay = make()
    adapter.send(request)
    assert replay.bodies[0]["messages"][1] == {"role": "assistant", "content": "First.\nSecond."}


def test_a_tool_call_reply_to_an_output_type_is_not_parsed() -> None:
    adapter, _ = make(lookup_call())
    response = adapter.send(
        LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP], output_type=Answer)
    )
    assert [p.name for p in response.output.parts if isinstance(p, ToolCall)] == ["lookup"]
    assert response.parsed is None


def test_usage_cache_writes_and_cost() -> None:
    recording = completion(prompt_tokens=2000, cached_tokens=0)
    usage = recording["json"]["usage"]
    usage["prompt_tokens_details"]["cache_write_tokens"] = 1900
    usage["cost"] = 0.00123  # some servers add the cost in USD
    adapter, _ = make(recording, cost_field="cost")
    response = adapter.send(ask("Q"))
    assert response.usage is not None
    assert response.usage.cache_write_input_tokens == 1900
    assert response.usage.cost_usd == 0.00123
    adapter, _ = make(cost_field="cost")
    plain = adapter.send(ask("Q")).usage
    assert plain is not None and (plain.cache_write_input_tokens, plain.cost_usd) == (None, None)


@pytest.mark.parametrize(
    ("field", "count"),
    [("cached_tokens", "cached_input_tokens"), ("cache_write_tokens", "cache_write_input_tokens")],
)
def test_a_usage_count_that_is_not_a_count_is_unknown(field: str, count: str) -> None:
    recording = completion()
    recording["json"]["usage"]["prompt_tokens_details"][field] = "abc"
    recording["json"]["usage"]["completion_tokens"] = -3
    adapter, _ = make(recording)
    response = adapter.send(ask("Q"))
    assert any(isinstance(p, Text) and p.text == "Hello." for p in response.output.parts)
    assert response.usage is not None
    assert getattr(response.usage, count) is None
    assert (response.usage.input_tokens, response.usage.output_tokens) == (19, None)


def test_usage_cost_is_unknown_without_cost_field() -> None:
    recording = completion()
    recording["json"]["usage"]["cost"] = 0.5
    adapter, _ = make(recording)
    usage = adapter.send(ask("Q")).usage
    assert usage is not None and usage.cost_usd is None


@pytest.mark.parametrize(
    ("path", "cost_usd"),
    [
        ("cost_details.upstream_inference_cost", 0.25),
        ("cost_details.missing", None),
        ("cost_details.upstream_inference_cost.deeper", None),
        ("prompt_tokens", 30.0),  # a field the API defines works too
    ],
)
def test_cost_field_is_a_dotted_path_into_usage(path: str, cost_usd: float | None) -> None:
    recording = completion(prompt_tokens=30)
    recording["json"]["usage"]["cost_details"] = {"upstream_inference_cost": 0.25}
    adapter, _ = make(recording, cost_field=path)
    usage = adapter.send(ask("Q")).usage
    assert usage is not None and usage.cost_usd == cost_usd


# ---- provider extras ----

REASONING_DETAILS = [
    {
        "type": "reasoning.encrypted",
        "data": "gAAAAABpZ3x0b2tlbi1ieXRlcy0tLS0=\n+/é",
        "id": "rs_0a1b2c",
        "format": "openai-responses-v1",
        "index": 0,
    }
]
EXTRA_CONTENT = {"google": {"thought_signature": "CsoBAVSoXO5+tf/sig==\u00e9"}}


def _extras_reply() -> dict[str, Any]:
    recording = lookup_call()
    message = recording["json"]["choices"][0]["message"]
    message["reasoning"] = None  # null fields carry nothing and are not kept
    message["reasoning_content"] = "Look it up first."
    message["reasoning_details"] = REASONING_DETAILS
    message["tool_calls"][0]["extra_content"] = EXTRA_CONTENT
    return recording


def test_unknown_reply_fields_are_kept_as_native_data() -> None:
    adapter, _ = make(_extras_reply(), reasoning_field="reasoning_content")
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    reasoning, call = response.output.parts
    assert isinstance(reasoning, Reasoning) and isinstance(call, ToolCall)
    assert reasoning.text == "Look it up first."
    assert reasoning.model_dump(mode="json")["native"] == {
        "reasoning_content": "Look it up first.",
        "reasoning_details": REASONING_DETAILS,
    }
    assert call.model_dump(mode="json")["native"] == {"extra_content": EXTRA_CONTENT}


@pytest.mark.parametrize(
    ("field", "text"),
    [(None, ""), ("reasoning_content", "Look it up first."), ("reasoning", ""), ("x", "")],
)
def test_reasoning_text_comes_only_from_the_named_field(field: str | None, text: str) -> None:
    adapter, _ = make(_extras_reply(), reasoning_field=field)
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    reasoning = response.output.parts[0]
    assert isinstance(reasoning, Reasoning) and reasoning.text == text
    assert reasoning.native is not None and "reasoning_content" in reasoning.native


@pytest.mark.parametrize("mode", ["sync", "async"])
async def test_unknown_reply_fields_go_back_unchanged(mode: str) -> None:
    adapter, replay = make(_extras_reply(), completion("About 2.1 million."))
    first = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP])

    async def send(request: LLMRequest) -> Any:
        return adapter.send(request) if mode == "sync" else await adapter.asend(request)

    response = await send(first)
    [call] = [p for p in response.output.parts if isinstance(p, ToolCall)]
    follow_up = first.model_copy(
        update={
            "turns": [
                *first.turns,
                response.output,
                Input(parts=[ToolResult(tool_call_id=call.id, content="2.1 million")]),
            ]
        }
    )
    await send(follow_up)
    sent_message = replay.bodies[1]["messages"][1]
    received_message = _extras_reply()["json"]["choices"][0]["message"]
    assert sent_message["reasoning_content"] == received_message["reasoning_content"]
    assert sent_message["reasoning_details"] == received_message["reasoning_details"]
    assert "reasoning" not in sent_message  # it was null
    assert sent_message["tool_calls"] == received_message["tool_calls"]
    # byte-exact: the request holds each value exactly as compact UTF-8 JSON
    raw = replay.requests[1].content
    for value in (REASONING_DETAILS, EXTRA_CONTENT):
        assert json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode() in raw


def test_extras_of_another_replay_scope_are_not_sent() -> None:
    from nooa.llm import LLM

    adapter, replay = make(_extras_reply(), completion("ok"))
    llm = LLM(adapter, model="m")
    first = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP])
    response = llm.call(first)
    [call] = [p for p in response.output.parts if isinstance(p, ToolCall)]
    foreign = response.output.model_copy(update={"replay_scope": "another adapter"})
    llm.call(
        first.model_copy(
            update={
                "turns": [
                    *first.turns,
                    foreign,
                    Input(parts=[ToolResult(tool_call_id=call.id, content="2.1 million")]),
                ]
            }
        )
    )
    sent = replay.bodies[1]["messages"][1]
    assert set(sent) == {"role", "content", "tool_calls"}
    assert set(sent["tool_calls"][0]) == {"id", "type", "function"}


def test_tool_call_without_an_id_gets_its_position() -> None:
    recording = lookup_call()
    calls = recording["json"]["choices"][0]["message"]["tool_calls"]
    calls.append({**calls[0], "id": "call_given"})
    calls[0] = {**calls[0], "id": None}
    adapter, _ = make(recording)
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert [p.id for p in response.output.parts if isinstance(p, ToolCall)] == [
        "call_0",
        "call_given",
    ]


def test_a_generated_call_id_never_repeats_one_of_the_reply_or_the_history() -> None:
    recording = lookup_call()
    calls = recording["json"]["choices"][0]["message"]["tool_calls"]
    # the server named the second call call_0; the history has call_0_1 and call_2
    calls[:] = [{**calls[0], "id": ""}, {**calls[0], "id": "call_0"}, {**calls[0], "id": None}]
    history = [
        Input(parts=["Q"]),
        Output(parts=(ToolCall(id="call_0_1", name="lookup", arguments="{}"),)),
        Input(parts=[ToolResult(tool_call_id="call_0_1", content="done")]),
        Output(parts=(ToolCall(id="call_2", name="lookup", arguments="{}"),)),
        Input(parts=[ToolResult(tool_call_id="call_2", content="done")]),
    ]
    adapter, _ = make(recording)
    response = adapter.send(LLMRequest(turns=history, tools=[LOOKUP]))
    ids = [p.id for p in response.output.parts if isinstance(p, ToolCall)]
    assert ids == ["call_0_2", "call_0", "call_2_1"]


def test_a_bug_in_the_mapping_is_not_a_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    import nooa.llm.adapters.openai_chat as module

    def broken(*_: Any) -> Any:
        raise TypeError("a bug")

    monkeypatch.setattr(module, "_usage", broken)
    adapter, _ = make()
    with pytest.raises(TypeError, match="a bug"):
        adapter.send(ask("Q"))


def test_other_exceptions_are_not_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _ = make()

    def broken(*_: Any, **__: Any) -> Any:
        raise RuntimeError("a bug")

    # the SDK client is built at the first request: patch its class
    monkeypatch.setattr(openai.resources.chat.completions.Completions, "create", broken)
    with pytest.raises(RuntimeError, match="a bug"):
        adapter.send(ask("Q"))


# ---- prompt caching and other load-time settings ----


def test_prompt_cache_and_store_settings_are_sent() -> None:
    adapter, replay = make(
        prompt_cache_options={"mode": "implicit", "ttl": "30m"},
        prompt_cache_retention="24h",
        store=False,
        safety_identifier="user-hash-1",
        metadata={"app": "nooa"},
    )
    adapter.send(LLMRequest(turns=[Instructions(text="Be brief."), CacheBoundary(), _q()]))
    body = replay.bodies[0]
    assert body["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}
    assert body["prompt_cache_retention"] == "24h"
    assert body["store"] is False
    assert body["safety_identifier"] == "user-hash-1"
    assert body["metadata"] == {"app": "nooa"}
    assert "prompt_cache_breakpoint" not in json.dumps(body)  # implicit mode marks nothing
    with pytest.raises(ValidationError):
        OpenAIChatSettings(model=MODEL, prompt_cache_options={"mode": "sometimes"})


def test_prompt_cache_key_is_set_or_made_per_adapter() -> None:
    adapter, replay = make(prompt_cache_key="llm-1")
    adapter.send(ask("Hi"))
    assert replay.bodies[0]["prompt_cache_key"] == "llm-1"
    adapter, replay = make(completion(), completion())
    adapter.send(ask("Hi"))
    adapter.send(ask("Hi again"))
    own = replay.bodies[0]["prompt_cache_key"]
    assert isinstance(own, str) and len(own) == 32
    assert replay.bodies[1]["prompt_cache_key"] == own  # the same key for every call
    other, other_replay = make()
    other.send(ask("Hi"))
    assert other_replay.bodies[0]["prompt_cache_key"] != own  # each adapter its own
    with pytest.raises(ValidationError):
        OpenAIChatSettings(model=MODEL, prompt_cache_key="")


def test_cache_key_header_also_carries_the_prompt_cache_key() -> None:
    adapter, replay = make(prompt_cache_key="llm-1", cache_key_header="X-Session-Affinity")
    adapter.send(ask("Hi"))
    assert replay.requests[0].headers["x-session-affinity"] == "llm-1"
    assert replay.bodies[0]["prompt_cache_key"] == "llm-1"
    adapter, replay = make()
    adapter.send(ask("Hi"))
    assert "x-session-affinity" not in replay.requests[0].headers


def test_cache_key_header_set_by_the_entry_is_kept() -> None:
    adapter, replay = make(
        prompt_cache_key="llm-1",
        cache_key_header="x-session-affinity",
        default_headers={"X-Session-Affinity": "pinned"},
    )
    adapter.send(ask("Hi"))
    assert replay.requests[0].headers["x-session-affinity"] == "pinned"


# ---- audio output ----

AUDIO_SETTINGS = {"modalities": ("text", "audio"), "audio": {"voice": "alloy", "format": "mp3"}}
AUDIO_OUT = Capabilities(media_output=("audio/*",))


def audio_reply(expires_at: int) -> dict[str, Any]:
    audio = {
        "id": "audio_6853b2f1",
        "data": base64.b64encode(b"ID3fake-mp3").decode(),
        "expires_at": expires_at,
        "transcript": "Hello there.",
    }
    return completion(None, audio=audio)


def test_audio_output_settings_are_sent_and_checked() -> None:
    adapter, replay = make(capabilities=AUDIO_OUT, **AUDIO_SETTINGS)
    adapter.send(ask("Say hello."))
    body = replay.bodies[0]
    assert body["modalities"] == ["text", "audio"]
    assert body["audio"] == {"voice": "alloy", "format": "mp3"}
    with pytest.raises(ConfigError, match="audio setting"):
        make(capabilities=AUDIO_OUT, modalities=("text", "audio"))


def test_audio_output_becomes_an_audio_part_and_its_transcript() -> None:
    adapter, _ = make(audio_reply(2_000_000_000), capabilities=AUDIO_OUT, **AUDIO_SETTINGS)
    response = adapter.send(ask("Say hello."))
    audio, transcript = response.output.parts
    assert isinstance(audio, Audio) and audio.media_type == "audio/mpeg"
    assert base64.b64decode(audio.data_url.split(",", 1)[1]) == b"ID3fake-mp3"
    assert transcript.text == "Hello there."
    assert dict(transcript.native) == {"audio_id": "audio_6853b2f1", "expires_at": 2_000_000_000}


@pytest.mark.parametrize(("expires_at", "by_reference"), [(2_000_000_000, True), (1, False)])
def test_audio_output_goes_back_by_reference_until_it_expires(
    expires_at: int, by_reference: bool
) -> None:
    adapter, replay = make(
        audio_reply(expires_at), completion(), capabilities=AUDIO_OUT, **AUDIO_SETTINGS
    )
    first = adapter.send(ask("Say hello."))
    adapter.send(
        LLMRequest(turns=[Input(parts=["Say hello."]), first.output, Input(parts=["Again."])])
    )
    assistant = replay.bodies[1]["messages"][1]
    assert assistant["role"] == "assistant"
    if by_reference:
        assert assistant["audio"] == {"id": "audio_6853b2f1"} and assistant["content"] is None
    else:
        assert "audio" not in assistant and assistant["content"] == "Hello there."
    encoded = base64.b64encode(b"ID3fake-mp3").decode()
    assert encoded not in json.dumps(replay.bodies[1])  # the audio itself is never sent back


async def test_borrowed_http_clients_are_shared_and_not_closed() -> None:
    replay = Replay([completion() for _ in range(4)])
    shared = {"http_client": replay.async_client(), "sync_http_client": replay.sync_client()}
    settings = OpenAIChatSettings(model=MODEL, api_key_env=KEY_ENV)
    first = OpenAIChatAdapter(settings, ALL_MEDIA, **shared)
    second = OpenAIChatAdapter(
        settings.model_copy(update={"temperature": 0.5}), ALL_MEDIA, **shared
    )
    await first.asend(ask("Hi"))
    first.send(ask("Hi"))
    del first
    gc.collect()  # releasing one adapter leaves the borrowed clients to the other
    await second.asend(ask("Hi"))
    second.send(ask("Hi"))
    assert len(replay.bodies) == 4
    assert not shared["http_client"].is_closed and not shared["sync_http_client"].is_closed
    await shared["http_client"].aclose()
    shared["sync_http_client"].close()


async def test_connection_options_are_the_sdk_default_clients() -> None:
    options = connection_options()
    assert set(options) == {"http_client", "sync_http_client"}
    assert isinstance(options["http_client"], openai.DefaultAsyncHttpxClient)
    assert isinstance(options["sync_http_client"], openai.DefaultHttpxClient)
    other = connection_options()
    assert other["http_client"] is not options["http_client"]
    for pair in (options, other):
        await pair["http_client"].aclose()
        pair["sync_http_client"].close()


def _q() -> Input:
    return Input(parts=["Say hello."])


def test_explicit_cache_mode_marks_the_part_before_each_boundary() -> None:
    image = Image.from_bytes(PNG, media_type="image/png")
    video = Video.from_url("https://example.test/clip.mp4")
    request = LLMRequest(
        turns=[
            Instructions(text="Be brief."),
            CacheBoundary(),
            Input(parts=["Look:", image, video]),
            CacheBoundary(),
            Output(parts=(ToolCall(id="call_1", name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="call_1", content="done")]),
            CacheBoundary(),
            _q(),
        ],
        tools=[LOOKUP],
    )
    adapter, replay = make(prompt_cache_options={"mode": "explicit"})
    adapter.send(request)
    body = replay.bodies[0]
    mark = {"mode": "explicit"}
    assert body["prompt_cache_options"] == {"mode": "explicit"}
    system, user, assistant, tool, last = body["messages"]
    assert system["content"] == [
        {"type": "text", "text": "Be brief.", "prompt_cache_breakpoint": mark}
    ]
    # video parts can't carry a breakpoint, so the image before it does
    assert [part.get("prompt_cache_breakpoint") for part in user["content"]] == [None, mark, None]
    assert assistant["content"] is None
    assert tool["content"] == [{"type": "text", "text": "done", "prompt_cache_breakpoint": mark}]
    assert "prompt_cache_breakpoint" not in json.dumps(last)


def test_explicit_cache_mode_keeps_only_the_last_four_breakpoints() -> None:
    turns: list[Any] = []
    for index in range(6):
        turns += [Instructions(text=f"Rule {index}."), CacheBoundary()]
    turns += [CacheBoundary(), _q()]  # a second boundary at the same place adds no mark
    adapter, replay = make(prompt_cache_options={"mode": "explicit"})
    adapter.send(LLMRequest(turns=turns))
    messages = replay.bodies[0]["messages"]
    marked = [
        message["content"][0]["text"]
        for message in messages
        if isinstance(message["content"], list)
        and "prompt_cache_breakpoint" in message["content"][0]
    ]
    assert marked == ["Rule 2.", "Rule 3.", "Rule 4.", "Rule 5."]
    assert json.dumps(replay.bodies[0]).count("prompt_cache_breakpoint") == 4


# ---- strict schemas ----


class _City(BaseModel):
    name: str
    population: int


class _Trip(BaseModel):
    start: _City = Field(description="Where the trip starts")
    stops: list[_City]


class _Node(BaseModel):
    label: str
    children: list[_Node]


class _Shape(BaseModel):
    properties: dict[str, str]  # a field named like a schema keyword, and an open object
    type: str


class _Named(BaseModel):
    properties: str
    type: str


def _tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The parameters schema every adapter starts from: without Pydantic's titles."""
    return tool_schema(Tool(name="t", description="x", parameters_model=model))


def _sdk_strict_tool(model: type[BaseModel]) -> dict[str, Any]:
    """What the openai SDK's converter makes of ``model``'s tool schema, for comparison."""
    from openai.lib._pydantic import _ensure_strict_json_schema

    schema = _tool_schema(model)
    return _ensure_strict_json_schema(schema, path=(), root=schema)


def _sent_schema(model: type[BaseModel]) -> dict[str, Any]:
    adapter, replay = make()
    tool = Tool(name="t", description="x", parameters_model=model)
    adapter.send(LLMRequest(turns=[_q()], tools=[tool]))
    return replay.bodies[0]["tools"][0]["function"]


@pytest.mark.parametrize("model", [LookupArgs, Answer, _Trip, _Node, _Named])
def test_strict_schema_matches_the_sdk(model: type[BaseModel]) -> None:
    function = _sent_schema(model)
    assert function["strict"] is True
    assert function["parameters"] == _sdk_strict_tool(model)


def test_nested_model_with_a_description_is_expanded() -> None:
    schema = _sent_schema(_Trip)["parameters"]
    start = schema["properties"]["start"]
    assert "$ref" not in start
    assert start["description"] == "Where the trip starts"
    assert start["additionalProperties"] is False
    assert schema["$defs"]["_City"]["additionalProperties"] is False


def test_recursive_model_stays_strict() -> None:
    raw = _Node.model_json_schema()
    schema = _sent_schema(_Node)["parameters"]
    if "$ref" in raw:  # the root of a recursive model is a $ref beside $defs
        assert "$ref" not in schema
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert schema["properties"]["children"]["items"] == {"$ref": "#/$defs/_Node"}


def test_fields_named_like_schema_keywords() -> None:
    named = _sent_schema(_Named)["parameters"]
    assert named["properties"]["properties"] == {"type": "string"}
    assert named["properties"]["type"] == {"type": "string"}
    # an open object (a dict field) can't be strict: the schema goes as it is
    shape = _sent_schema(_Shape)
    assert "strict" not in shape and shape["parameters"] == _tool_schema(_Shape)


def test_a_self_expanding_ref_falls_back_to_a_loose_schema() -> None:
    class Loop(BaseModel):
        next: Loop | None = Field(default=None, description="The next one")

    function = _sent_schema(Loop)  # optional, so loose anyway; must not recurse forever
    assert "strict" not in function
    schema = {
        "$defs": {
            "A": {
                "type": "object",
                "properties": {"a": {"$ref": "#/$defs/A", "description": "again"}},
                "required": ["a"],
            }
        },
        "$ref": "#/$defs/A",
    }
    assert _strict_schema(schema) is None


# ---- schema roots and reply details ----


_Names = RootModel[list[str]]


@pytest.mark.parametrize("response_format", ["json_schema", "json_object"])
def test_a_non_object_output_type_is_asked_for_inside_an_object(response_format: str) -> None:
    adapter, replay = make(
        completion(json.dumps({"value": ["Paris", "Lyon"]})), response_format=response_format
    )
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=_Names))
    assert response.parsed == _Names(["Paris", "Lyon"])
    body = replay.bodies[0]
    if response_format == "json_schema":
        sent = body["response_format"]["json_schema"]
        assert sent["strict"] is True
        schema = sent["schema"]
    else:
        schema = json.loads(body["messages"][-1]["content"][-1]["text"].split("\n", 1)[1])
    assert schema["type"] == "object" and schema["required"] == ["value"]
    assert schema["properties"]["value"]["type"] == "array"


def test_a_non_object_output_type_without_a_format_is_not_wrapped() -> None:
    adapter, replay = make(completion('["Paris"]'), response_format=None)
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=_Names))
    assert response.parsed == _Names(["Paris"])
    last = replay.bodies[0]["messages"][-1]["content"][-1]["text"]
    schema = json.loads(last.split("\n", 1)[1])
    assert schema["type"] == "array"


def test_an_unwrapped_answer_to_a_wrapped_schema_does_not_fit() -> None:
    adapter, _ = make(completion('{"names": ["Paris"]}'), response_format="json_schema")
    with pytest.raises(ModelError) as caught:
        adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=_Names))
    assert type(caught.value) is InvalidOutput


def test_custom_tool_calls_are_passed_over() -> None:
    recording = lookup_call()
    calls = recording["json"]["choices"][0]["message"]["tool_calls"]
    calls.insert(0, {"id": "call_c", "type": "custom", "custom": {"name": "x", "input": "y"}})
    adapter, _ = make(recording)
    response = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert [p.id for p in response.output.parts if isinstance(p, ToolCall)] == ["call_Hq3nB8xYt2"]


@pytest.mark.parametrize(
    ("media_output", "ok"),
    [(("audio/*",), True), (("audio/mpeg",), True), (("audio/wav",), False)],
)
def test_exact_audio_output_types_must_match_the_audio_format(
    media_output: tuple[str, ...], ok: bool
) -> None:
    settings = OpenAIChatSettings(model=MODEL, api_key_env=KEY_ENV, **AUDIO_SETTINGS)
    capabilities = Capabilities(media_output=media_output)
    if ok:
        OpenAIChatAdapter(settings, capabilities)
        return
    with pytest.raises(ConfigError, match="audio/wav"):
        OpenAIChatAdapter(settings, capabilities)


def test_a_malformed_inline_audio_is_a_bad_request() -> None:
    adapter, replay = make()
    broken = Audio(data_url="data:audio/wav;base64", media_type="audio/wav")
    with pytest.raises(ModelError) as caught:
        adapter.send(ask(broken))
    assert type(caught.value) is BadRequest
    assert "Audio audio/wav" in caught.value.message
    assert replay.bodies == []


def test_an_output_of_only_reasoning_with_native_data_goes_back() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Hi"]),
            Output(parts=(Reasoning(text="", native={"reasoning_details": REASONING_DETAILS}),)),
            Input(parts=["Again"]),
        ]
    )
    adapter, replay = make()
    adapter.send(request)
    messages = replay.bodies[0]["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1] == {
        "role": "assistant",
        "content": None,
        "reasoning_details": REASONING_DETAILS,
    }


# ---- request fields and headers the adapter owns ----


@pytest.mark.parametrize(
    "field",
    [
        "model",
        "messages",
        "tool_choice",
        "functions",
        "function_call",
        "store",
        "stream",
        "continue_final_message",
        "add_generation_prompt",
    ],
)
def test_extra_body_cannot_set_a_field_the_adapter_sets(field: str) -> None:
    with pytest.raises(ConfigError, match=f"extra_body can't set {field}"):
        make(extra_body={field: "x", "top_k": 5})


@pytest.mark.parametrize("response_format", ["json_object", None])
def test_assistant_prefill_with_structured_output_rejects_non_json_schema(
    response_format: Literal["json_object"] | None,
) -> None:
    adapter, replay = make(
        completion(ANSWER), assistant_prefill=True, response_format=response_format
    )
    prefix = '{"city": "Par'
    request = LLMRequest(
        turns=[Input(parts=["Q"]), Output(parts=(Text(text=prefix),))],
        output_type=Answer,
        assistant_prefill=prefix,
    )
    with pytest.raises(PrefillRejected, match="json_schema"):
        adapter.send(request)
    assert replay.bodies == []
    assert adapter.supports_assistant_prefill is True


def test_assistant_prefill_with_json_schema_keeps_assistant_last() -> None:
    prefix = '{"city": "Par'
    suffix = 'is", "population": 2102650}'
    adapter, replay = make(
        completion(suffix), assistant_prefill=True, response_format="json_schema"
    )
    request = LLMRequest(
        turns=[Input(parts=["Q"]), Output(parts=(Text(text=prefix),))],
        output_type=Answer,
        assistant_prefill=prefix,
    )
    response = adapter.send(request)
    [body] = replay.bodies
    assert body["response_format"]["type"] == "json_schema"
    assert body["continue_final_message"] is True
    assert body["add_generation_prompt"] is False
    assert body["messages"][-1] == {"role": "assistant", "content": prefix}
    assert response.output.parts == (Text(text=suffix),)
    assert response.parsed == Answer(city="Paris", population=2102650)


def test_assistant_prefill_with_json_schema_handles_empty_none_suffix() -> None:
    adapter, _ = make(completion(None), assistant_prefill=True, response_format="json_schema")
    request = LLMRequest(
        turns=[Input(parts=["Q"]), Output(parts=(Text(text=ANSWER),))],
        output_type=Answer,
        assistant_prefill=ANSWER,
    )
    response = adapter.send(request)
    assert response.output.parts == ()
    assert response.parsed == Answer(city="Paris", population=2102650)


def test_extra_body_fields_of_their_own_are_sent() -> None:
    adapter, replay = make(extra_body={"top_k": 5})
    adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP], tool_use="must_not"))
    assert replay.bodies[0]["top_k"] == 5 and replay.bodies[0]["tool_choice"] == "none"


def test_a_wrapped_answer_beside_a_tool_call_is_parsed_under_must_not() -> None:
    recording = lookup_call()
    recording["json"]["choices"][0]["message"]["content"] = json.dumps({"value": ["Paris"]})
    adapter, _ = make(recording, response_format="json_schema")
    request = LLMRequest(
        turns=[Input(parts=["Q"])], tools=[LOOKUP], tool_use="must_not", output_type=_Names
    )
    assert adapter.send(request).parsed == _Names(["Paris"])
    adapter, _ = make(recording, response_format="json_schema")
    tool_turn = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP], output_type=_Names)
    assert adapter.send(tool_turn).parsed is None  # a tool turn is not the answer yet


# ---- OpenAI's JSON schema rules ----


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
    for keyword in ("not", "if", "patternProperties"):
        schema = {"type": "object", "properties": {}, "required": [], keyword: {}}
        assert _strict_schema(schema) is None, keyword


def test_strict_schema_needs_an_object_root():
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


def test_a_ref_whose_siblings_change_a_constraint_is_not_strict():
    class Code(RootModel[str]):
        root: Annotated[str, Field(max_length=2)]

    class Wider(BaseModel):
        a: Annotated[Code, Field(max_length=5)]

    schema = Wider.model_json_schema()
    assert schema["properties"]["a"] == {"$ref": "#/$defs/Code", "maxLength": 5}
    assert _strict_schema(schema) is None  # merging would drop maxLength 2

    class Described(BaseModel):
        a: Annotated[Code, Field(description="the code", title="A")]

    strict = _strict_schema(Described.model_json_schema())
    assert strict is not None
    assert strict["properties"]["a"]["maxLength"] == 2
    assert strict["properties"]["a"]["description"] == "the code"


def test_tool_schema_without_titles_stays_strict():
    class Lookup(BaseModel):
        title: str
        page: int

    schema = tool_schema(Tool(name="t", description="x", parameters_model=Lookup))
    assert _strict_schema(schema) == {**schema, "additionalProperties": False}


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


def test_the_timeout_defaults_to_600_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    settings = OpenAIChatSettings(model="m")
    assert settings.timeout == 600.0
    assert OpenAIChatAdapter(settings, Capabilities())._options["timeout"] == 600.0
    custom = OpenAIChatSettings(model="m", timeout=30)
    assert OpenAIChatAdapter(custom, Capabilities())._options["timeout"] == 30


# ---- generated images (OpenRouter's message.images) ----

GENERATED = base64.b64encode(PNG).decode()


def _image_reply() -> dict[str, Any]:
    # the shape OpenRouter's image models answer with
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{GENERATED}"}}
    return completion("Here is a red square.", images=[image])


def test_images_in_the_message_become_image_parts_and_are_not_resent() -> None:
    adapter, replay = make(
        _image_reply(),
        completion("You're welcome."),
        capabilities=Capabilities(media_output=("image/png",)),
        modalities=("image", "text"),
    )
    first = ask("Draw a red square.")
    response = adapter.send(first)
    images = [part for part in response.output.parts if isinstance(part, Image)]
    assert [image.data_url for image in images] == [f"data:image/png;base64,{GENERATED}"]
    assert images[0].media_type == "image/png"
    # nothing of the image is kept as data to send back
    assert not [part for part in response.output.parts if isinstance(part, Reasoning)]
    assert GENERATED not in json.dumps([getattr(p, "native", None) for p in response.output.parts])
    assert replay.bodies[0]["modalities"] == ["image", "text"]
    adapter.send(LLMRequest(turns=[*first.turns, response.output, Input(parts=["Thanks."])]))
    assert GENERATED not in json.dumps(replay.bodies[1])


def test_image_output_needs_image_in_modalities() -> None:
    with pytest.raises(ConfigError, match="image output without image in modalities"):
        make(capabilities=Capabilities(media_output=("image/*",)))
    with pytest.raises(ConfigError, match="video"):
        make(capabilities=Capabilities(media_output=("video/*",)), modalities=("text",))


def test_the_requests_cache_key_is_the_prompt_cache_key_of_any_adapter() -> None:
    """One conversation keeps its key across adapter instances (a reloaded session)."""
    keys = []
    for _ in range(2):
        adapter, replay = make(completion())
        adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], cache_key="conversation-7"))
        keys.append(replay.bodies[0]["prompt_cache_key"])
    assert keys == ["conversation-7", "conversation-7"]
    adapter, replay = make(completion(), prompt_cache_key="llm-1")
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])]))
    assert replay.bodies[0]["prompt_cache_key"] == "llm-1"  # no cache_key: the setting


def test_context_overflow_carries_the_stated_sizes() -> None:
    adapter, _ = make(
        error(
            400,
            "This model's maximum context length is 128000 tokens. However, your messages "
            "resulted in 130000 tokens. Please reduce the length of the messages.",
            code="context_length_exceeded",
        )
    )
    with pytest.raises(ContextExceeded) as caught:
        adapter.send(ask("Q"))
    assert caught.value.prompt_tokens == 130_000
    assert caught.value.context_window == 128_000


def test_context_overflow_without_sizes_has_none() -> None:
    adapter, _ = make(error(413, "Request entity too large."))
    with pytest.raises(ContextExceeded) as caught:
        adapter.send(ask("Q"))
    assert caught.value.prompt_tokens is None
    assert caught.value.context_window is None
