# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapping details of the ``openai-responses`` adapter that the contract suite leaves open."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Any

import openai
import pytest
from pydantic import BaseModel, Field, ValidationError

from nooa._immutable_json import json_containers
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
from nooa.llm.adapters._shared import tool_schema
from nooa.llm.adapters.openai_responses import (
    OpenAIResponsesAdapter,
    OpenAIResponsesSettings,
    connection_options,
)
from nooa.media import Audio, File, Image, Video
from tests.llm.adapters.openai_responses_recordings import (
    ENCRYPTED,
    ERRORS,
    MODEL,
    SUMMARY,
    Replay,
    answer,
    error,
    function_call,
    image_generation_call,
    lookup_call,
    message,
    reasoning,
    response,
)
from tests.llm.contract.suite import PNG, PNG_BASE64, Answer, LookupArgs

KEY_ENV = "NOOA_TEST_OPENAI_RESPONSES_KEY"
ALL_MEDIA = Capabilities(
    tools=True,
    media={"image/*": MediaSupport(url=True), "application/pdf": MediaSupport(url=True)},
)
REASONING = ALL_MEDIA.model_copy(update={"reasoning_levels": ("low", "medium", "high")})
LOOKUP = Tool(name="lookup", description="Look up a fact", parameters_model=LookupArgs)


@pytest.fixture(autouse=True)
def _api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "sk-test")


def make(
    *recordings: dict[str, Any],
    capabilities: Capabilities = ALL_MEDIA,
    **settings: Any,
) -> tuple[OpenAIResponsesAdapter, Replay]:
    replay = Replay(list(recordings) or [answer()])
    adapter = OpenAIResponsesAdapter(
        OpenAIResponsesSettings(
            **{"model": MODEL, "api_key_env": KEY_ENV, "text_format": "json_schema", **settings}
        ),
        capabilities,
        http_client=replay.async_client(),
        sync_http_client=replay.sync_client(),
    )
    return adapter, replay


def ask(*parts: Any) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=list(parts))])


# ---- settings ----


def test_settings_defaults_and_schema() -> None:
    settings = OpenAIResponsesSettings(model="gpt-5", base_url="https://example.test/v1/")
    assert settings.base_url == "https://example.test/v1"
    assert settings.api_key_env == "OPENAI_API_KEY"
    assert settings.instruction_role == "developer"
    assert settings.store is False
    with pytest.raises(ValidationError):
        settings.model = "other"  # type: ignore[misc]
    with pytest.raises(ValidationError, match="max_completion_tokens"):
        OpenAIResponsesSettings(model="gpt-5", max_completion_tokens=10)  # type: ignore[call-arg]
    for bad in (
        {"model": ""},
        {"model": "gpt-5", "temperature": 3},
        {"model": "gpt-5", "max_output_tokens": 0},
        {"model": "gpt-5", "reasoning_summary": "long"},
        {"model": "gpt-5", "instruction_role": "user"},
        {"model": "gpt-5", "truncation": "middle"},
        {"model": "gpt-5", "text_format": "grammar"},
        {"model": "gpt-5", "tool_choice": "auto"},
    ):
        with pytest.raises(ValidationError):
            OpenAIResponsesSettings(**bad)


def test_missing_api_key_is_a_config_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("NOOA_TEST_UNSET_KEY", raising=False)
    with pytest.raises(ModelError) as caught:
        OpenAIResponsesAdapter(
            OpenAIResponsesSettings(model=MODEL, api_key_env="NOOA_TEST_UNSET_KEY"),
            Capabilities(),
        )
    assert type(caught.value) is ConfigError
    assert "NOOA_TEST_UNSET_KEY" in str(caught.value)


def test_api_key_from_env_and_keyless_servers() -> None:
    adapter, replay = make()
    adapter.send(ask("Hi"))
    assert replay.requests[0].headers["authorization"] == "Bearer sk-test"
    assert str(replay.requests[0].url) == "https://api.openai.com/v1/responses"
    replay = Replay([answer()])
    keyless = OpenAIResponsesAdapter(
        OpenAIResponsesSettings(
            model="local", base_url="http://localhost:8000/v1", api_key_env=None
        ),
        Capabilities(),
        sync_http_client=replay.sync_client(),
    )
    keyless.send(ask("Hi"))
    assert "authorization" not in replay.requests[0].headers
    assert str(replay.requests[0].url) == "http://localhost:8000/v1/responses"


def test_capabilities_the_adapter_cannot_send_fail_at_construction() -> None:
    for capabilities in (
        Capabilities(media={"audio/wav": MediaSupport()}),
        Capabilities(media={"video/*": MediaSupport(url=True)}),
        Capabilities(media={"text/plain": MediaSupport()}),
        Capabilities(media_output=("audio",)),
        Capabilities(media_output=("image",)),  # without the image_generation setting
    ):
        with pytest.raises(ModelError) as caught:
            make(capabilities=capabilities)
        assert type(caught.value) is ConfigError


def test_load_time_settings_are_sent() -> None:
    adapter, replay = make(
        temperature=0,
        top_p=0.5,
        max_output_tokens=256,
        reasoning_effort="low",
        reasoning_summary="auto",
        verbosity="low",
        truncation="auto",
        service_tier="flex",
        reasoning_context="all_turns",
        reasoning_mode="pro",
        default_headers={"X-Title": "nooa"},
        extra_body={"top_k": 20},
    )
    adapter.send(ask("Hi"))
    [body] = replay.bodies
    assert body["model"] == MODEL
    assert body["temperature"] == 0 and body["top_p"] == 0.5
    assert body["max_output_tokens"] == 256
    assert body["reasoning"] == {
        "effort": "low",
        "summary": "auto",
        "context": "all_turns",
        "mode": "pro",
    }
    assert body["text"] == {"verbosity": "low"}
    assert body["truncation"] == "auto" and body["service_tier"] == "flex"
    assert body["store"] is False
    assert body["include"] == ["reasoning.encrypted_content"]  # an effort is set: it reasons
    assert body["top_k"] == 20
    assert "instructions" not in body
    assert replay.requests[0].headers["x-title"] == "nooa"


def test_unset_settings_are_not_sent() -> None:
    adapter, replay = make()
    adapter.send(ask("Hi"))
    assert set(replay.bodies[0]) == {"model", "input", "store", "prompt_cache_key"}
    assert replay.bodies[0]["store"] is False


def test_encrypted_reasoning_is_asked_for_only_when_needed() -> None:
    for capabilities, settings, included in (
        (REASONING, {}, True),  # the model reasons and the server keeps nothing
        (REASONING, {"store": True}, False),  # the server keeps the reasoning itself
        (ALL_MEDIA, {}, False),  # the model doesn't reason; OpenAI would reject the include
    ):
        adapter, replay = make(capabilities=capabilities, **settings)
        adapter.send(ask("Hi"))
        [body] = replay.bodies
        assert ("include" in body) is included
        if included:
            assert body["include"] == ["reasoning.encrypted_content"]
        assert body["store"] is settings.get("store", False)


def _replaying(*items: dict[str, Any]) -> LLMRequest:
    """A request that sends back an earlier output of the adapter made of ``items``."""
    adapter, _ = make(response(*items))
    reply = adapter.send(ask("17 * 23?"))
    return LLMRequest(turns=[*ask("17 * 23?").turns, reply.output, Input(parts=["And 17 * 24?"])])


def test_reasoning_sent_back_asks_for_encrypted_reasoning() -> None:
    # no reasoning levels and no effort, but the history holds reasoning (gpt-5 reasons by default)
    adapter, replay = make()
    adapter.send(_replaying(reasoning(), message("391")))
    [body] = replay.bodies
    assert body["include"] == ["reasoning.encrypted_content"]
    assert [item["type"] for item in body["input"]] == [
        "message",
        "reasoning",
        "message",
        "message",
    ]


def test_reasoning_without_encrypted_content_is_left_out_when_store_is_off() -> None:
    request = _replaying(reasoning(encrypted=None), message("391"))  # received with store on
    adapter, replay = make(capabilities=REASONING)
    adapter.send(request)
    [body] = replay.bodies
    assert "rs_" not in json.dumps(body["input"])  # the API could not find it and would fail
    assert [item["type"] for item in body["input"]] == ["message", "message", "message"]
    assert body["include"] == ["reasoning.encrypted_content"]  # the model reasons
    adapter, replay = make(capabilities=REASONING, store=True)
    adapter.send(request)
    [body] = replay.bodies
    assert [item["type"] for item in body["input"]] == [
        "message",
        "reasoning",
        "message",
        "message",
    ]
    assert "include" not in body  # the server looks the item up itself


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
    for role in ("developer", "system"):
        adapter, replay = make(instruction_role=role)
        adapter.send(request)
        assert replay.bodies[0]["input"] == [
            {"type": "message", "role": role, "content": "Be brief."},
            {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Hi"}]},
            {"type": "message", "role": "assistant", "content": "Hello."},
            {"type": "message", "role": role, "content": "Now in French."},
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Again"}],
            },
        ]
        assert "instructions" not in replay.bodies[0]


def test_tool_results_become_function_call_outputs_in_order() -> None:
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
                    ToolResult(tool_call_id="call_c", content=["two", "lines"]),
                    "Compare them.",
                ]
            ),
        ],
        tools=[LOOKUP],
    )
    adapter, replay = make()
    adapter.send(request)
    assert replay.bodies[0]["input"][1:] == [
        {
            "type": "function_call",
            "call_id": "call_a",
            "name": "lookup",
            "arguments": '{"query":"a"}',
        },
        {
            "type": "function_call",
            "call_id": "call_b",
            "name": "lookup",
            "arguments": '{"query": "b"}',
        },
        {
            "type": "function_call_output",
            "call_id": "call_a",
            "output": [
                {"type": "input_text", "text": "Screenshot:"},
                {"type": "input_image", "image_url": image.data_url, "detail": "auto"},
            ],
        },
        {"type": "function_call_output", "call_id": "call_b", "output": "no screen"},
        {"type": "function_call_output", "call_id": "call_c", "output": "two\nlines"},
        {
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Compare them."}],
        },
    ]


def test_media_parts() -> None:
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf", filename="report.pdf")
    linked_pdf = File.from_url("https://example.test/report.pdf")
    linked = Image.from_url("https://example.test/cat.png", detail="low")
    adapter, replay = make()
    adapter.send(ask("Look:", linked, pdf, linked_pdf))
    assert replay.bodies[0]["input"][0]["content"] == [
        {"type": "input_text", "text": "Look:"},
        {"type": "input_image", "image_url": linked.data_url, "detail": "low"},
        {"type": "input_file", "filename": "report.pdf", "file_data": pdf.data_url},
        {"type": "input_file", "file_url": "https://example.test/report.pdf"},
    ]


@pytest.mark.parametrize(
    "item",
    [
        Audio.from_bytes(b"RIFF....WAVE", media_type="audio/wav"),
        Video.from_url("https://example.test/clip.mp4"),
        File.from_bytes(b"a,b", media_type="text/csv"),
    ],
)
def test_unsendable_media_fail_before_sending(item: Any) -> None:
    adapter, replay = make()
    with pytest.raises(ModelError) as caught:
        adapter.send(ask(item))
    assert type(caught.value) is BadRequest
    assert replay.bodies == []


def test_tools_strict_when_the_schema_allows_it() -> None:
    class Loose(BaseModel):
        query: str
        limit: int = 10

    loose = Tool(name="search", description="Search", parameters_model=Loose)
    adapter, replay = make()
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP, loose]))
    strict, open_ = replay.bodies[0]["tools"]
    assert strict["type"] == "function" and strict["name"] == "lookup"
    assert strict["strict"] is True
    assert strict["parameters"]["additionalProperties"] is False
    assert open_["strict"] is False
    assert open_["parameters"] == _tool_schema(Loose)
    assert "tool_choice" not in replay.bodies[0]  # the API's default: the model may call one


def test_bad_tool_name_fails_before_sending() -> None:
    adapter, replay = make()
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP]))
    # Tool itself rejects the name; the adapter checks again for tools built around it
    bad = Tool.model_construct(name="look up", description="x", parameters_model=LookupArgs)
    with pytest.raises(ModelError) as caught:
        adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[bad]))
    assert type(caught.value) is BadRequest
    assert len(replay.bodies) == 1


def test_parallel_tool_calls_only_with_tools() -> None:
    adapter, replay = make(answer(), answer(), parallel_tool_calls=False)
    adapter.send(ask("Hi"))
    adapter.send(LLMRequest(turns=[Input(parts=["Hi"])], tools=[LOOKUP]))
    assert "parallel_tool_calls" not in replay.bodies[0]
    assert replay.bodies[1]["parallel_tool_calls"] is False


# ---- passing earlier output back ----


def test_output_items_round_trip_exactly() -> None:
    """Reasoning, message and function call items go back exactly as the API sent them."""
    items = [
        reasoning(),
        message("Let me look that up.", phase="commentary"),
        function_call(),
    ]
    first = response(*items, output_tokens=240, reasoning_tokens=200)
    adapter, replay = make(first, answer("2.1 million."), capabilities=REASONING)
    request = LLMRequest(turns=[Input(parts=["Population of Paris?"])], tools=[LOOKUP])
    reply = adapter.send(request)
    assert [type(p) for p in reply.output.parts] == [Reasoning, Text, ToolCall]
    follow_up = LLMRequest(
        turns=[
            *request.turns,
            reply.output,
            Input(parts=[ToolResult(tool_call_id="call_Hq3nB8xYt2", content="2.1 million")]),
        ],
        tools=[LOOKUP],
    )
    adapter.send(follow_up)
    sent = replay.bodies[1]
    assert sent["input"][1:4] == items  # byte for byte: same keys, same values
    assert sent["input"][4] == {
        "type": "function_call_output",
        "call_id": "call_Hq3nB8xYt2",
        "output": "2.1 million",
    }
    assert sent["store"] is False
    assert sent["include"] == ["reasoning.encrypted_content"]
    raw = replay.requests[1].content.decode()
    assert json.dumps(ENCRYPTED) in raw


def test_reasoning_part_mapping() -> None:
    adapter, _ = make(response(reasoning(), message("391")), capabilities=REASONING)
    reply = adapter.send(ask("17 * 23?"))
    thought, text = reply.output.parts
    assert isinstance(thought, Reasoning) and thought.text == SUMMARY
    assert json_containers(thought.native) == reasoning()  # exactly the item the API sent
    assert text == Text(text="391", native=text.native)
    adapter, _ = make(response(reasoning(summary=None), message("391")))
    [thought, _] = adapter.send(ask("17 * 23?")).output.parts
    assert isinstance(thought, Reasoning) and thought.text == ""


def test_reasoning_text_falls_back_to_reasoning_content() -> None:
    item = reasoning(summary=None, encrypted=None)
    item["content"] = [{"type": "reasoning_text", "text": "17 * 23 = 391"}]
    adapter, _ = make(response(item, message("391")))
    [thought, _] = adapter.send(ask("17 * 23?")).output.parts
    assert thought.text == "17 * 23 = 391"


def test_parts_without_native_are_rebuilt_and_bare_reasoning_left_out() -> None:
    request = LLMRequest(
        turns=[
            Input(parts=["Hi"]),
            Output(
                parts=(
                    Reasoning(text="thinking"),
                    Text(text="Hello."),
                    ToolCall(id="call_1", name="lookup", arguments='{"query":"x"}'),
                )
            ),
            Input(parts=[ToolResult(tool_call_id="call_1", content="done")]),
        ],
        tools=[LOOKUP],
    )
    adapter, replay = make()
    adapter.send(request)
    sent = replay.bodies[0]["input"]
    assert sent[1:3] == [
        {"type": "message", "role": "assistant", "content": "Hello."},
        {
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup",
            "arguments": '{"query":"x"}',
        },
    ]
    assert "thinking" not in json.dumps(sent)


def test_another_scope_loses_its_items_through_llm() -> None:
    adapter, replay = make(response(reasoning(), message("391")), answer("408"))
    llm = LLM(adapter, model="m")
    request = ask("17 * 23?")
    reply = llm.call(request)
    foreign = reply.output.model_copy(update={"replay_scope": "openai-chat:x:y"})
    llm.call(LLMRequest(turns=[*request.turns, foreign, Input(parts=["And 17 * 24?"])]))
    sent = replay.bodies[1]["input"]
    assert sent[1] == {"type": "message", "role": "assistant", "content": "391"}
    assert ENCRYPTED not in json.dumps(sent) and "msg_" not in json.dumps(sent)


# ---- structured output ----

ANSWER = json.dumps({"city": "Paris", "population": 2102650})


def test_structured_output_json_schema_strict() -> None:
    adapter, replay = make(answer(ANSWER), verbosity="low")
    reply = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert reply.parsed == Answer(city="Paris", population=2102650)
    text = replay.bodies[0]["text"]
    assert text["verbosity"] == "low"
    assert text["format"]["type"] == "json_schema"
    assert text["format"]["name"] == "Answer"
    assert text["format"]["strict"] is True
    assert text["format"]["schema"]["additionalProperties"] is False


def test_structured_output_json_object_and_no_format() -> None:
    fenced = f"```json\n{ANSWER}\n```"
    for formats, expected in (("json_object", {"type": "json_object"}), (None, None)):
        adapter, replay = make(answer(fenced), text_format=formats)
        reply = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
        assert reply.parsed == Answer(city="Paris", population=2102650)
        body = replay.bodies[0]
        assert body.get("text", {}).get("format") == expected
        last = body["input"][-1]
        assert last["role"] == "developer" and "JSON schema" in last["content"]
        assert '"population"' in last["content"]


def test_structured_output_failures() -> None:
    request = LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer)
    refusal = message("")
    refusal["content"] = [{"type": "refusal", "refusal": "I can't help with that."}]
    cases = [
        (
            response(
                message('{"city": "Par', status="incomplete"),
                status="incomplete",
                incomplete_reason="max_output_tokens",
            ),
            OutputLimit,
        ),
        (answer('{"city": "Paris"}'), BadRequest),
        (response(refusal), Refused),
    ]
    for recording, cls in cases:
        adapter, _ = make(recording)
        with pytest.raises(ModelError) as caught:
            adapter.send(request)
        assert type(caught.value) is cls


def test_a_reply_cut_by_the_content_filter_is_refused() -> None:
    request = LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer)
    recording = response(
        message('{"city": "Pa', status="incomplete"),
        status="incomplete",
        incomplete_reason="content_filter",
    )
    adapter, _ = make(recording)
    with pytest.raises(Refused, match="content filter stopped the reply") as caught:
        adapter.send(request)
    assert caught.value.reason == "content_filter"
    assert caught.value.partial is not None
    [part] = caught.value.partial.output.parts
    assert isinstance(part, Text) and part.text == '{"city": "Pa'


# ---- response mapping ----


def test_response_mapping() -> None:
    adapter, _ = make(
        response(
            reasoning(),
            message("391"),
            input_tokens=30,
            output_tokens=200,
            cached_tokens=12,
            cache_write_tokens=7,
            reasoning_tokens=180,
        )
    )
    reply = adapter.send(ask("17 * 23?"))
    assert reply.usage is not None
    assert (reply.usage.input_tokens, reply.usage.output_tokens) == (30, 200)
    assert reply.usage.cached_input_tokens == 12
    assert reply.usage.cache_write_input_tokens == 7
    assert reply.usage.reasoning_tokens == 180
    assert reply.usage.cost_usd is None  # OpenAI sends no cost: unknown
    assert reply.model_name == MODEL
    assert reply.raw_response.id.startswith("resp_")


@pytest.mark.parametrize(
    ("sent", "cost_usd"),
    [(0, 0.0), (0.5, 0.5), (None, None), ("0.1", None), (True, None), (-1, None)],
)
def test_usage_cost_is_the_servers_or_unknown(sent: object, cost_usd: float | None) -> None:
    recording = response()
    recording["json"]["usage"]["cost"] = sent  # OpenRouter adds the cost in USD
    adapter, _ = make(recording)
    usage = adapter.send(ask("Q")).usage
    assert usage is not None and usage.cost_usd == cost_usd
    assert (usage.cost_usd is None) == (cost_usd is None)


def test_a_refusal_is_refused_with_its_text() -> None:
    refusal = message("")
    refusal["content"] = [{"type": "refusal", "refusal": "I can't help with that."}]
    adapter, _ = make(response(refusal))
    with pytest.raises(Refused) as caught:
        adapter.send(ask("Q"))
    assert caught.value.reason == "I can't help with that."
    assert caught.value.partial is not None
    [part] = caught.value.partial.output.parts
    assert isinstance(part, Text) and part.text == "I can't help with that."


def test_tool_call_arguments_are_kept_exactly() -> None:
    arguments = '{ "query" :  "Paris"\n}'
    item = function_call(call_id="call_x")
    item["arguments"] = arguments
    adapter, _ = make(response(item))
    reply = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    [call] = reply.output.parts
    assert isinstance(call, ToolCall)
    assert (call.id, call.name, call.arguments) == ("call_x", "lookup", arguments)


def test_generated_images_become_image_parts_and_go_back_with_their_call() -> None:
    adapter, replay = make(
        response(image_generation_call(), message("Here it is.")),
        answer(),
        capabilities=Capabilities(media_output=("image",)),
        image_generation={"size": "1024x1024", "type": "ignored"},
    )
    reply = adapter.send(ask("Draw a red square."))
    assert replay.bodies[0]["tools"] == [{"size": "1024x1024", "type": "image_generation"}]
    image, call, text = reply.output.parts
    assert isinstance(image, Image) and image.media_type == "image/png"
    assert image.data_url == f"data:image/png;base64,{PNG_BASE64}"
    assert isinstance(call, Text) and call.text == "" and call.native is not None
    assert "result" not in call.native
    assert isinstance(text, Text) and text.text == "Here it is."
    adapter.send(LLMRequest(turns=[_q(), reply.output, Input(parts=["Thanks"])]))
    sent = [
        item for item in replay.bodies[1]["input"] if item.get("type") == "image_generation_call"
    ]
    assert sent == [{**image_generation_call(), "result": PNG_BASE64}]
    # an image without its call item (another scope's media the history rule let through)
    # is not sent
    bare = Output(parts=(image,))
    adapter, replay = make()
    adapter.send(LLMRequest(turns=[_q(), bare, Input(parts=["Thanks"])]))
    assert PNG_BASE64 not in json.dumps(replay.bodies[0])


def test_built_in_tool_items_are_ignored() -> None:
    search = {"id": "ws_1", "type": "web_search_call", "status": "completed"}
    adapter, _ = make(response(search, message("Found it.")))
    assert adapter.send(ask("Q")).output.parts[0].text == "Found it."  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("reason", "cls"),
    [
        ("max_output_tokens", OutputLimit),
        ("content_filter", Refused),
        (None, BadRequest),
        ("something_new", BadRequest),
    ],
)
def test_incomplete_replies(reason: str | None, cls: type[ModelError]) -> None:
    adapter, _ = make(response(message("x"), status="incomplete", incomplete_reason=reason))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is cls
    if cls is not BadRequest:
        partial = caught.value.partial  # type: ignore[attr-defined]
        assert partial is not None and partial.output.parts[0].text == "x"


def test_a_completed_reply_is_returned() -> None:
    adapter, _ = make(response(message("x"), status="completed"))
    assert adapter.send(ask("Q")).output.parts[0].text == "x"  # type: ignore[union-attr]


@pytest.mark.parametrize(
    ("code", "cls"),
    [
        ("server_error", Transient),
        ("rate_limit_exceeded", RateLimited),
        ("invalid_image_format", MediaRejected),
        ("image_file_too_large", MediaLimit),
        ("vector_store_timeout", CallTimeout),
        ("invalid_prompt", BadRequest),
    ],
)
def test_failed_responses(code: str, cls: type[ModelError]) -> None:
    failed = response(status="failed", error={"code": code, "message": "It failed."})
    failed["json"]["output"] = []
    adapter, _ = make(failed)
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is cls
    assert "HTTP" not in caught.value.message
    assert code in str(caught.value)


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
        (error(403, "Project does not have access.", code="unsupported_country"), AuthError),
        (error(404, "Not found."), ConfigError),
        (
            error(400, "Unsupported parameter: 'temperature'.", code="unsupported_parameter"),
            ConfigError,
        ),
        (error(400, "Invalid image.", code="invalid_base64_image"), MediaRejected),
        (error(400, "Could not fetch.", code="failed_to_download_image"), MediaRejected),
        (error(400, "Image too big.", code="image_file_too_large"), MediaLimit),
        (
            error(
                400,
                "'max_output_tokens' is too large: 40000. This model's maximum context "
                "length is 32768 tokens.",
            ),
            ConfigError,
        ),
        (error(400, "Image is too large: 25 MB, max 20 MB."), MediaLimit),
        (error(413, "Request entity too large."), ContextExceeded),
        (error(422, "Input validation error: prompt is too long."), ContextExceeded),
        (
            error(429, "Billing hard limit reached.", code="billing_hard_limit_reached"),
            ConfigError,
        ),
        (error(429, "Billing is not active.", code="billing_not_active"), ConfigError),
        (
            error(
                400,
                "max_output_tokens is too large: 500000. This model supports at most 128000 "
                "output tokens, whereas you provided 500000.",
                code="invalid_value",
                param="max_output_tokens",
            ),
            ConfigError,
        ),
        (error(503, "Overloaded.", headers={"x-should-retry": "false"}), BadRequest),
        (error(429, "Slow down.", headers={"x-should-retry": "false"}), RateLimited),
    ],
)
def test_error_mapping(recording: dict[str, Any], cls: type[ModelError]) -> None:
    adapter, _ = make(recording)
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert type(caught.value) is cls
    assert f"HTTP {recording['status']}" in caught.value.message
    assert isinstance(caught.value.__cause__, openai.APIStatusError)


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


def test_retry_after_as_a_date() -> None:
    when = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    adapter, _ = make(error(429, "Slow down.", headers={"retry-after": when}))
    with pytest.raises(ModelError) as caught:
        adapter.send(ask("Q"))
    assert caught.value.retry_after is not None and 25 < caught.value.retry_after <= 30


async def test_async_send_maps_the_same_way() -> None:
    adapter, replay = make(lookup_call(), ERRORS[AuthError])
    reply = await adapter.asend(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert any(isinstance(part, ToolCall) for part in reply.output.parts)
    with pytest.raises(ModelError) as caught:
        await adapter.asend(ask("Q"))
    assert type(caught.value) is AuthError
    assert len(replay.bodies) == 2


def test_text_of_several_messages_is_joined_by_a_newline() -> None:
    first = message('{"city": "Paris",', id_="msg_1")
    second = message('"population": 2102650}', id_="msg_2")
    adapter, _ = make(response(first, second))
    reply = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert reply.parsed == Answer(city="Paris", population=2102650)
    assert [p.text for p in reply.output.parts if isinstance(p, Text)] == [
        '{"city": "Paris",',
        '"population": 2102650}',
    ]


def test_commentary_is_not_part_of_the_answer() -> None:
    commentary = message("Let me check the city.", id_="msg_1", phase="commentary")
    final = message('{"city": "Paris", "population": 2102650}', id_="msg_2", phase="final_answer")
    adapter, _ = make(response(commentary, final))
    reply = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert reply.parsed == Answer(city="Paris", population=2102650)
    assert [p.text for p in reply.output.parts if isinstance(p, Text)] == [
        "Let me check the city.",
        '{"city": "Paris", "population": 2102650}',
    ]
    # without a final_answer phase, the messages that are not commentary are the answer
    unmarked = message('{"city": "Paris", "population": 2102650}', id_="msg_2")
    adapter, _ = make(response(commentary, unmarked))
    reply = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], output_type=Answer))
    assert reply.parsed == Answer(city="Paris", population=2102650)


def test_a_tool_call_reply_to_an_output_type_is_not_parsed() -> None:
    adapter, _ = make(response(message("Let me look."), function_call()))
    reply = adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP], output_type=Answer))
    assert reply.parsed is None


def test_function_call_without_a_call_id_gets_its_position() -> None:
    nameless = function_call()
    del nameless["call_id"]
    given = function_call("x", call_id="call_given")
    adapter, replay = make(response(reasoning(), nameless, given), answer())
    request = LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP])
    reply = adapter.send(request)
    calls = [p for p in reply.output.parts if isinstance(p, ToolCall)]
    assert [call.id for call in calls] == ["call_0", "call_given"]
    adapter.send(
        LLMRequest(
            turns=[
                *request.turns,
                reply.output,
                Input(parts=[ToolResult(tool_call_id="call_0", content="done")]),
            ],
            tools=[LOOKUP],
        )
    )
    sent = [item for item in replay.bodies[1]["input"] if item["type"] == "function_call"]
    assert [item["call_id"] for item in sent] == ["call_0", "call_given"]


def _wrong_shapes() -> dict[str, dict[str, Any]]:
    nameless = lookup_call()
    nameless["json"]["output"][0]["arguments"] = None
    nameless["json"]["output"][0]["name"] = None
    no_output = answer()
    del no_output["json"]["output"]
    output_not_a_list = answer()
    output_not_a_list["json"]["output"] = {"type": "message"}
    content_not_a_list = answer()
    content_not_a_list["json"]["output"][0]["content"] = "Hello."
    failed_without_error = response(status="failed")
    shapes = {
        "nameless-call": nameless,
        "no-output": no_output,
        "output-not-a-list": output_not_a_list,
        "content-not-a-list": content_not_a_list,
        "failed-without-error": failed_without_error,
        "not-an-object": {"status": 200, "json": "oops"},
    }
    for status in ("cancelled", "queued", "in_progress"):
        shapes[status] = response(status=status)
    return shapes


@pytest.mark.parametrize("recording", list(_wrong_shapes().values()), ids=list(_wrong_shapes()))
def test_a_reply_of_the_wrong_shape_is_a_bad_request(recording: dict[str, Any]) -> None:
    adapter, _ = make(recording)
    with pytest.raises(ModelError) as caught:
        adapter.send(LLMRequest(turns=[Input(parts=["Q"])], tools=[LOOKUP]))
    assert type(caught.value) is BadRequest
    assert "shape" in str(caught.value)


def test_a_response_without_a_status_is_read() -> None:
    recording = answer()
    del recording["json"]["status"]
    adapter, _ = make(recording)
    assert adapter.send(ask("Q")).output.parts[0].text == "Hello."  # type: ignore[union-attr]


def test_a_bug_in_the_mapping_is_not_a_bad_request(monkeypatch: pytest.MonkeyPatch) -> None:
    import nooa.llm.adapters.openai_responses as module

    def broken(*_: Any) -> Any:
        raise TypeError("a bug")

    monkeypatch.setattr(module, "_usage", broken)
    adapter, _ = make()
    with pytest.raises(TypeError, match="a bug"):
        adapter.send(ask("Q"))


def test_other_exceptions_are_not_mapped(monkeypatch: pytest.MonkeyPatch) -> None:
    adapter, _ = make()

    def broken(**_: Any) -> Any:
        raise RuntimeError("a bug")

    monkeypatch.setattr(adapter._sync_client.responses, "create", broken)
    with pytest.raises(RuntimeError, match="a bug"):
        adapter.send(ask("Q"))


# ---- prompt caching and other load-time settings ----


def test_prompt_cache_and_safety_settings_are_sent() -> None:
    adapter, replay = make(
        prompt_cache_options={"mode": "implicit", "ttl": "30m"},
        prompt_cache_retention="24h",
        safety_identifier="user-hash-1",
        metadata={"app": "nooa"},
    )
    adapter.send(LLMRequest(turns=[Instructions(text="Be brief."), CacheBoundary(), _q()]))
    body = replay.bodies[0]
    assert body["prompt_cache_options"] == {"mode": "implicit", "ttl": "30m"}
    assert body["prompt_cache_retention"] == "24h"
    assert body["safety_identifier"] == "user-hash-1"
    assert body["metadata"] == {"app": "nooa"}
    assert "prompt_cache_breakpoint" not in json.dumps(body)  # implicit mode marks nothing
    with pytest.raises(ValidationError):
        OpenAIResponsesSettings(model=MODEL, prompt_cache_options={"mode": "sometimes"})


def test_prompt_cache_key_is_the_setting_or_one_per_adapter() -> None:
    adapter, replay = make(answer(), answer(), prompt_cache_key="llm-1")
    adapter.send(ask("Hi"))
    assert replay.bodies[0]["prompt_cache_key"] == "llm-1"
    adapter, replay = make(answer(), answer())
    adapter.send(ask("Hi"))
    adapter.send(ask("Hi"))
    own = replay.bodies[0]["prompt_cache_key"]
    assert own and replay.bodies[1]["prompt_cache_key"] == own  # stable per adapter
    other, other_replay = make()
    other.send(ask("Hi"))
    assert other_replay.bodies[0]["prompt_cache_key"] != own
    with pytest.raises(ValidationError):
        OpenAIResponsesSettings(model=MODEL, prompt_cache_key="")


async def test_borrowed_http_clients_are_shared_and_not_closed() -> None:
    replay = Replay([answer(), answer()])
    shared = {"http_client": replay.async_client(), "sync_http_client": replay.sync_client()}
    settings = OpenAIResponsesSettings(model=MODEL, api_key_env=KEY_ENV)
    first = OpenAIResponsesAdapter(settings, ALL_MEDIA, **shared)
    second = OpenAIResponsesAdapter(
        settings.model_copy(update={"temperature": 0.5}), ALL_MEDIA, **shared
    )
    await first.asend(ask("Hi"))
    second.send(ask("Hi"))
    assert len(replay.bodies) == 2
    assert not shared["http_client"].is_closed and not shared["sync_http_client"].is_closed
    await shared["http_client"].aclose()
    shared["sync_http_client"].close()


def test_both_openai_adapters_build_the_same_connection_options() -> None:
    from nooa.llm.adapters import openai_chat

    assert connection_options is openai_chat.connection_options


def _q() -> Input:
    return Input(parts=["Say hello."])


def test_explicit_cache_mode_marks_the_part_before_each_boundary() -> None:
    image = Image.from_bytes(PNG, media_type="image/png")
    request = LLMRequest(
        turns=[
            Instructions(text="Be brief."),
            CacheBoundary(),
            Input(parts=["Look:", image]),
            CacheBoundary(),
            Output(parts=(ToolCall(id="call_1", name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="call_1", content="done")]),
            CacheBoundary(),
            Output(parts=(Text(text="Done."),)),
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
    developer, user, call, output, assistant, last = body["input"]
    assert developer["content"] == [
        {"type": "input_text", "text": "Be brief.", "prompt_cache_breakpoint": mark}
    ]
    assert [part.get("prompt_cache_breakpoint") for part in user["content"]] == [None, mark]
    assert "prompt_cache_breakpoint" not in json.dumps(call)
    # the boundary after the assistant text marks the tool output before it
    assert output["output"] == [
        {"type": "input_text", "text": "done", "prompt_cache_breakpoint": mark}
    ]
    assert assistant == {"type": "message", "role": "assistant", "content": "Done."}
    assert "prompt_cache_breakpoint" not in json.dumps(last)


def test_explicit_cache_mode_keeps_only_the_last_four_breakpoints() -> None:
    turns: list[Any] = []
    for index in range(6):
        turns += [Instructions(text=f"Rule {index}."), CacheBoundary()]
    turns += [CacheBoundary(), _q()]  # a second boundary at the same place adds no mark
    adapter, replay = make(prompt_cache_options={"mode": "explicit"})
    adapter.send(LLMRequest(turns=turns))
    items = replay.bodies[0]["input"]
    marked = [
        item["content"][0]["text"]
        for item in items
        if isinstance(item["content"], list) and "prompt_cache_breakpoint" in item["content"][0]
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


def _sdk_strict(model: type[BaseModel]) -> dict[str, Any]:
    """What the openai SDK's own (private) converter makes of ``model``, for comparison."""
    from openai.lib._pydantic import to_strict_json_schema

    return to_strict_json_schema(model)


def _tool_schema(model: type[BaseModel]) -> dict[str, Any]:
    """The parameters schema every adapter starts from: without Pydantic's titles."""
    return tool_schema(Tool(name="t", description="x", parameters_model=model))


def _sdk_strict_tool(model: type[BaseModel]) -> dict[str, Any]:
    """What the openai SDK's converter makes of ``model``'s tool schema, for comparison."""
    from openai.lib._pydantic import _ensure_strict_json_schema

    schema = _tool_schema(model)
    return _ensure_strict_json_schema(schema, path=(), root=schema)


def _sent_tool(model: type[BaseModel]) -> dict[str, Any]:
    adapter, replay = make()
    tool = Tool(name="t", description="x", parameters_model=model)
    adapter.send(LLMRequest(turns=[_q()], tools=[tool]))
    tool_body: dict[str, Any] = replay.bodies[0]["tools"][0]
    return tool_body


@pytest.mark.parametrize("model", [LookupArgs, Answer, _Trip, _Node, _Named])
def test_strict_schema_matches_the_sdk(model: type[BaseModel]) -> None:
    tool = _sent_tool(model)
    assert tool["strict"] is True
    assert tool["parameters"] == _sdk_strict_tool(model)


def test_nested_model_with_a_description_is_expanded() -> None:
    schema = _sent_tool(_Trip)["parameters"]
    start = schema["properties"]["start"]
    assert "$ref" not in start
    assert start["description"] == "Where the trip starts"
    assert start["additionalProperties"] is False
    assert schema["$defs"]["_City"]["additionalProperties"] is False


def test_recursive_model_stays_strict() -> None:
    raw = _Node.model_json_schema()
    schema = _sent_tool(_Node)["parameters"]
    if "$ref" in raw:  # the root of a recursive model is a $ref beside $defs
        assert "$ref" not in schema
    assert schema["type"] == "object" and schema["additionalProperties"] is False
    assert schema["properties"]["children"]["items"] == {"$ref": "#/$defs/_Node"}


def test_fields_named_like_schema_keywords() -> None:
    named = _sent_tool(_Named)["parameters"]
    assert named["properties"]["properties"] == {"type": "string"}
    assert named["properties"]["type"] == {"type": "string"}
    # an open object (a dict field) can't be strict: the schema goes as it is
    shape = _sent_tool(_Shape)
    assert shape["strict"] is False and shape["parameters"] == _tool_schema(_Shape)


def test_output_type_schema_uses_the_same_conversion() -> None:
    adapter, replay = make(
        answer(json.dumps({"start": {"name": "Paris", "population": 1}, "stops": []}))
    )
    reply = adapter.send(LLMRequest(turns=[_q()], output_type=_Trip))
    assert isinstance(reply.parsed, _Trip)
    text_format = replay.bodies[0]["text"]["format"]
    assert text_format["strict"] is True
    assert text_format["schema"] == _sdk_strict(_Trip)
