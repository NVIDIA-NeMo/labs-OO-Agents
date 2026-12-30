# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Mapping details of the ``google-genai`` adapter that the contract suite leaves open."""

from __future__ import annotations

import base64
import gc
import json
from typing import Any

import pytest

pytest.importorskip("google.genai", reason="needs the gemini extra")

from google.genai import models as genai_models

from nooa.llm import (
    LLM,
    AuthError,
    BadRequest,
    CacheBoundary,
    CallTimeout,
    Capabilities,
    ConfigError,
    Input,
    Instructions,
    LLMRequest,
    MediaSupport,
    ModelError,
    Output,
    OutputLimit,
    Reasoning,
    Refused,
    Text,
    ToolCall,
    ToolResult,
    Transient,
)
from nooa.llm.adapters.google_genai import (
    GoogleGenAIAdapter,
    GoogleGenAISettings,
    connection_options,
)
from nooa.media import File, Image
from tests.llm.adapters.google_genai_test_helpers import (
    ERRORS,
    MODEL,
    SIGNATURE,
    SIGNATURE_2,
    Replay,
    error,
    function_call,
    reply,
    text,
    thought,
)
from tests.llm.contract.llm_suite import LOOKUP, PNG, PNG_BASE64

KEY_ENV = "NOOA_TEST_GEMINI_KEY"
TOKEN_ENV = "NOOA_TEST_HUB_TOKEN"
CAPS = Capabilities(
    tools=True,
    media_input={"image/*": MediaSupport(url=True), "application/pdf": MediaSupport()},
    reasoning_levels=("minimal", "low", "medium", "high"),
    max_output_tokens=65536,
)
SYSTEM = "You are a careful agent. " * 50
CONTEXT = "<context>\nturn 3, 14:05\n</context>"


@pytest.fixture(autouse=True)
def _keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(KEY_ENV, "test-gemini-key")
    monkeypatch.setenv(TOKEN_ENV, "test-hub-token")


def make(
    recordings: list[dict[str, Any]], capabilities: Capabilities = CAPS, **settings: Any
) -> tuple[GoogleGenAIAdapter, Replay]:
    replay = Replay(recordings)
    options = {"model": MODEL, "api_key_env": KEY_ENV, **settings}
    adapter = GoogleGenAIAdapter(
        GoogleGenAISettings(**options),
        capabilities,
        http_client=replay.async_client(),
        sync_http_client=replay.sync_client(),
    )
    return adapter, replay


_DATA_KEYS = frozenset({"args", "response", "properties", "labels"})
"""Keys whose values are data (arguments, results, schemas), not API field names."""


def camel(value: Any) -> Any:
    """``value`` with API field names in lowerCamelCase.

    The SDK writes some nested fields in snake_case (``thinking_level``,
    ``parameters_json_schema``); the API's JSON parser takes both spellings,
    so the tests compare one.
    """
    if isinstance(value, list):
        return [camel(item) for item in value]
    if not isinstance(value, dict):
        return value
    out = {}
    for key, item in value.items():
        head, *rest = key.split("_")
        name = head + "".join(word.title() for word in rest)
        out[name] = item if key in _DATA_KEYS else camel(item)
    return out


def bodies(replay: Replay) -> list[dict[str, Any]]:
    return [camel(body) for body in replay.bodies]


def sent(request: LLMRequest, *recordings: dict[str, Any], **settings: Any) -> dict[str, Any]:
    adapter, replay = make(list(recordings) or [reply()], **settings)
    adapter.send(request)
    return bodies(replay)[0]


def ask(*parts: Any) -> Input:
    return Input(parts=list(parts))


# ---- settings ----


def test_settings_defaults() -> None:
    settings = GoogleGenAISettings(model=MODEL)
    assert settings.api_key_env == "GEMINI_API_KEY"
    assert settings.base_url is None and settings.api_version is None
    assert settings.vertexai is False and settings.timeout is None
    assert settings.reasoning_level is None and settings.max_output_tokens is None
    assert settings.thinking_config is None and settings.temperature is None


def test_unset_settings_are_not_sent() -> None:
    body = sent(LLMRequest(turns=[ask("Hi.")]))
    # automatic_function_calling is the SDK's own (client-side) setting: nothing goes on the wire
    assert body == {
        "contents": [{"role": "user", "parts": [{"text": "Hi."}]}],
        "generationConfig": {},
    }


def test_load_time_settings_are_sent() -> None:
    body = sent(
        LLMRequest(turns=[ask("Hi.")]),
        temperature=0.2,
        top_p=0.9,
        seed=7,
        stop_sequences=["END"],
        max_output_tokens=1024,
        safety_settings=[{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}],
        extra_body={"labels": {"team": "nooa"}},
    )
    config = body["generationConfig"]
    assert config["temperature"] == 0.2 and config["topP"] == 0.9 and config["seed"] == 7
    assert config["stopSequences"] == ["END"] and config["maxOutputTokens"] == 1024
    assert body["safetySettings"] == [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}
    ]
    assert body["labels"] == {"team": "nooa"}


def test_extra_body_may_not_set_a_field_the_adapter_sets() -> None:
    with pytest.raises(ConfigError, match="extra_body can't set contents"):
        make([], extra_body={"contents": []})


def test_missing_api_key_fails_the_first_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(KEY_ENV)
    adapter, _ = make([])
    with pytest.raises(ConfigError, match=KEY_ENV):
        adapter.send(LLMRequest(turns=[ask("Hi.")]))
    with pytest.raises(ConfigError, match="needs an API key"):
        make([], api_key_env=None)


def test_key_and_token_together_are_refused() -> None:
    with pytest.raises(ConfigError, match="not both"):
        make([], vertexai=True, access_token_env=TOKEN_ENV)


def test_capabilities_the_adapter_cannot_send_fail_at_construction() -> None:
    with pytest.raises(ConfigError, match="application/zip"):
        make([], Capabilities(media_input={"application/zip": MediaSupport()}))
    with pytest.raises(ConfigError, match="media output"):
        make([], Capabilities(media_output=("image/png",)))


def test_a_reasoning_level_must_be_one_of_the_capabilities() -> None:
    with pytest.raises(ConfigError, match="reasoning_level 'max'"):
        make([], reasoning_level="max")


# ---- endpoints and auth ----


def test_gemini_api_default_route_and_key_header() -> None:
    adapter, replay = make([reply()])
    adapter.send(LLMRequest(turns=[ask("Hi.")]))
    [request] = replay.requests
    assert str(request.url) == (
        f"https://generativelanguage.googleapis.com/v1/models/{MODEL}:generateContent"
    )
    assert request.headers["x-goog-api-key"] == "test-gemini-key"


def test_vertex_gateway_with_a_static_access_token() -> None:
    # the NVIDIA inference hub's Vertex AI route, configured through settings only
    adapter, replay = make(
        [reply()],
        model="publishers/google/models/gcp/google/gemini-4-neon",
        vertexai=True,
        project="p",
        location="global",
        base_url="https://inference-api.nvidia.com/vertex_ai",
        api_version="v1",
        api_key_env=None,
        access_token_env=TOKEN_ENV,
        headers={"X-Team": "nooa"},
    )
    adapter.send(LLMRequest(turns=[ask("Hi.")]))
    [request] = replay.requests
    assert str(request.url) == (
        "https://inference-api.nvidia.com/vertex_ai/v1/projects/p/locations/global/"
        "publishers/google/models/gcp/google/gemini-4-neon:generateContent"
    )
    assert request.headers["authorization"] == "Bearer test-hub-token"
    assert request.headers["x-team"] == "nooa"
    assert "x-goog-api-key" not in request.headers


def test_missing_access_token_fails_the_first_request(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TOKEN_ENV)
    adapter, replay = make(
        [reply()],
        vertexai=True,
        project="p",
        location="global",
        api_key_env=None,
        access_token_env=TOKEN_ENV,
    )
    with pytest.raises(ConfigError, match=TOKEN_ENV):
        adapter.send(LLMRequest(turns=[ask("Hi.")]))
    assert replay.requests == []


def test_vertex_without_key_needs_project_and_location() -> None:
    with pytest.raises(ConfigError, match="project and location"):
        make([], vertexai=True, api_key_env=None, access_token_env=TOKEN_ENV)


# ---- turns ----


def test_system_prompt_is_the_first_user_content_and_system_instruction_stays_empty() -> None:
    body = sent(
        LLMRequest(turns=[Instructions(text=SYSTEM), Instructions(text="Be brief."), ask("Hi.")])
    )
    assert "systemInstruction" not in body
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": SYSTEM}, {"text": "Be brief."}, {"text": "Hi."}]}
    ]


def test_instructions_placement_defaults_to_the_first_user_content() -> None:
    assert GoogleGenAISettings(model=MODEL).instructions_placement == "user_message"


def test_system_instruction_placement_sends_the_leading_instructions_as_system_instruction() -> (
    None
):
    body = sent(
        LLMRequest(
            turns=[
                Instructions(text=SYSTEM),
                Instructions(text="Be brief."),
                ask("Hi."),
                Output(parts=(Text(text="Hello."),)),
                Instructions(text="Answer in French."),
                ask(CONTEXT),
            ]
        ),
        instructions_placement="system_instruction",
    )
    assert body["systemInstruction"] == {"parts": [{"text": SYSTEM}, {"text": "Be brief."}]}
    # later instructions stay at their place in the contents, as with user_message
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": "Hi."}]},
        {"role": "model", "parts": [{"text": "Hello."}]},
        {
            "role": "user",
            "parts": [
                {"text": "<instructions>\nAnswer in French.\n</instructions>"},
                {"text": CONTEXT},
            ],
        },
    ]


def test_system_instruction_placement_without_instructions_sends_none() -> None:
    body = sent(LLMRequest(turns=[ask("Hi.")]), instructions_placement="system_instruction")
    assert "systemInstruction" not in body
    assert body["contents"] == [{"role": "user", "parts": [{"text": "Hi."}]}]


def test_an_unknown_instructions_placement_is_refused() -> None:
    with pytest.raises(ValueError, match="instructions_placement"):
        GoogleGenAISettings(model=MODEL, instructions_placement="system")


def test_turns_keep_their_order_and_the_trailing_context_stays_last() -> None:
    call = ToolCall(id="call_1", name="lookup", arguments='{"query":"q"}')
    turns = [
        Instructions(text=SYSTEM),
        CacheBoundary(),
        ask("Look it up."),
        Output(parts=(Text(text="Looking."), call)),
        Input(parts=[ToolResult(tool_call_id="call_1", content="42")]),
        Instructions(text="Answer in French."),
        ask(CONTEXT),
    ]
    body = sent(LLMRequest(turns=turns, tools=[LOOKUP]))
    assert body["contents"] == [
        {"role": "user", "parts": [{"text": SYSTEM}, {"text": "Look it up."}]},
        {
            "role": "model",
            "parts": [
                {"text": "Looking."},
                {"functionCall": {"id": "call_1", "name": "lookup", "args": {"query": "q"}}},
            ],
        },
        {
            "role": "user",
            "parts": [
                {
                    "functionResponse": {
                        "id": "call_1",
                        "name": "lookup",
                        "response": {"output": "42"},
                    }
                },
            ],
        },
        {
            # text never follows a function response in one content (Vertex AI rejects it)
            "role": "user",
            "parts": [
                {"text": "<instructions>\nAnswer in French.\n</instructions>"},
                {"text": CONTEXT},
            ],
        },
    ]


def test_consecutive_outputs_are_merged_and_empty_turns_add_nothing() -> None:
    turns = [
        ask("Hi."),
        Output(parts=(Text(text="One."),)),
        Output(parts=(Text(text=""),)),
        Output(parts=(Text(text="Two."),)),
        ask(""),
        ask("Again."),
    ]
    body = sent(LLMRequest(turns=turns))
    assert [c["role"] for c in body["contents"]] == ["user", "model", "user"]
    assert body["contents"][1]["parts"] == [{"text": "One."}, {"text": "Two."}]


def test_a_request_with_nothing_to_send_fails_before_sending() -> None:
    adapter, replay = make([])
    with pytest.raises(BadRequest, match="no content"):
        adapter.send(LLMRequest(turns=[Instructions(text="")]))
    assert replay.bodies == []


def test_media_parts() -> None:
    image = Image.from_bytes(PNG, media_type="image/png")
    linked = Image.from_url("https://example.com/cat.jpg", media_type="image/jpeg")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    body = sent(LLMRequest(turns=[ask("See:", image, linked, pdf)]))
    parts = body["contents"][0]["parts"]
    assert parts[1] == {"inlineData": {"mimeType": "image/png", "data": PNG_BASE64}}
    assert parts[2] == {
        "fileData": {"fileUri": "https://example.com/cat.jpg", "mimeType": "image/jpeg"}
    }
    assert parts[3]["inlineData"]["mimeType"] == "application/pdf"


# ---- tools ----


def test_tools_are_function_declarations_and_must_not_sends_mode_none() -> None:
    request = LLMRequest(turns=[ask("Hi.")], tools=[LOOKUP])
    body = sent(request)
    [declaration] = body["tools"][0]["functionDeclarations"]
    assert declaration["name"] == "lookup"
    assert declaration["parametersJsonSchema"]["properties"] == {"query": {"type": "string"}}
    assert "toolConfig" not in body
    held = sent(request.model_copy(update={"tool_use": "must_not"}))
    assert held["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}


async def test_tool_call_round_trip_sends_the_signature_back_unchanged() -> None:
    first = reply(
        thought("I should look it up.", signature=None),
        function_call(query="Paris"),
        function_call(call_id="call_2", signature=None, query="Lyon"),
        thoughts_tokens=30,
    )
    adapter, replay = make(
        [first, reply(text("Done."))], thinking_config={"include_thoughts": True}
    )
    request = LLMRequest(turns=[ask("Look up Paris and Lyon.")], tools=[LOOKUP])
    response = await adapter.asend(request)
    reasoning, paris, lyon = response.output.parts
    assert isinstance(reasoning, Reasoning) and reasoning.text == "I should look it up."
    assert isinstance(paris, ToolCall) and paris.id == "call_9122797495483494615"
    assert paris.arguments == '{"query":"Paris"}'
    assert dict(paris.native or {}) == {"thought_signature": SIGNATURE}
    assert isinstance(lyon, ToolCall) and lyon.native is None
    results = Input(
        parts=[
            ToolResult(tool_call_id=paris.id, content="2.1 million"),
            ToolResult(tool_call_id=lyon.id, content="0.5 million"),
        ]
    )
    await adapter.asend(
        request.model_copy(update={"turns": (*request.turns, response.output, results)})
    )
    model_turn, results_turn = bodies(replay)[1]["contents"][1:]
    assert model_turn == {
        "role": "model",
        "parts": [
            {"text": "I should look it up.", "thought": True},
            {
                "functionCall": {
                    "id": "call_9122797495483494615",
                    "name": "lookup",
                    "args": {"query": "Paris"},
                },
                "thoughtSignature": SIGNATURE,
            },
            {"functionCall": {"id": "call_2", "name": "lookup", "args": {"query": "Lyon"}}},
        ],
    }
    assert [p["functionResponse"]["name"] for p in results_turn["parts"]] == ["lookup"] * 2
    assert [p["functionResponse"]["id"] for p in results_turn["parts"]] == [paris.id, "call_2"]


def test_a_call_without_an_id_gets_a_stable_one_that_is_not_sent_back() -> None:
    recording = reply(function_call(call_id=None))
    adapter, replay = make([recording, recording, reply()])
    request = LLMRequest(turns=[ask("Look it up.")], tools=[LOOKUP])
    one = adapter.send(request).output.parts[0]
    two = adapter.send(request).output.parts[0]
    assert isinstance(one, ToolCall) and one.id.startswith("call_") and one.id == two.id
    follow_up = request.model_copy(
        update={
            "turns": (
                *request.turns,
                Output(parts=(one,)),
                Input(parts=[ToolResult(tool_call_id=one.id, content="x")]),
            )
        }
    )
    adapter.send(follow_up)
    call, result = (c["parts"][0] for c in bodies(replay)[2]["contents"][1:])
    assert "id" not in call["functionCall"] and call["thoughtSignature"] == SIGNATURE
    assert result["functionResponse"] == {"name": "lookup", "response": {"output": "x"}}


def test_media_in_a_tool_result_go_in_its_function_response() -> None:
    image = Image.from_bytes(PNG, media_type="image/png")
    turns = [
        ask("Take a screenshot."),
        Output(parts=(ToolCall(id="c", name="lookup", arguments="{}"),)),
        Input(parts=[ToolResult(tool_call_id="c", content=["Screenshot:", image])]),
    ]
    body = sent(LLMRequest(turns=turns, tools=[LOOKUP]))
    [part] = body["contents"][2]["parts"]
    assert part["functionResponse"]["response"] == {"output": "Screenshot:"}
    assert part["functionResponse"]["parts"] == [
        {"inlineData": {"mimeType": "image/png", "data": PNG_BASE64}}
    ]


def test_function_responses_stay_together_and_text_after_them_opens_a_new_content() -> None:
    calls = (
        ToolCall(id="a", name="lookup", arguments="{}"),
        ToolCall(id="b", name="lookup", arguments="{}"),
    )
    turns = [
        ask("Two lookups."),
        Output(parts=calls),
        Input(parts=[ToolResult(tool_call_id="a", content="1")]),
        Input(parts=[ToolResult(tool_call_id="b", content="2"), "Go on."]),
        ask(CONTEXT),
    ]
    body = sent(LLMRequest(turns=turns, tools=[LOOKUP]))
    roles = [(c["role"], [next(iter(p)) for p in c["parts"]]) for c in body["contents"]]
    assert roles == [
        ("user", ["text"]),
        ("model", ["functionCall", "functionCall"]),
        ("user", ["functionResponse", "functionResponse"]),
        ("user", ["text", "text"]),
    ]


def test_arguments_that_are_not_a_json_object_are_kept_as_text() -> None:
    turns = [ask("x"), Output(parts=(ToolCall(id="c", name="lookup", arguments='{"q": '),))]
    body = sent(LLMRequest(turns=turns, tools=[LOOKUP]))
    call = body["contents"][1]["parts"][0]["functionCall"]
    assert call["args"] == {"invalid_json_arguments": '{"q": '}


# ---- reasoning ----


def test_reasoning_level_is_sent_as_thinking_level_merged_into_thinking_config() -> None:
    body = sent(
        LLMRequest(turns=[ask("Hi.")]),
        reasoning_level="low",
        thinking_config={"include_thoughts": True},
    )
    assert body["generationConfig"]["thinkingConfig"] == {
        "includeThoughts": True,
        "thinkingLevel": "LOW",
    }


def test_reasoning_settings_of_the_level_are_sent_instead() -> None:
    body = sent(
        LLMRequest(turns=[ask("Hi.")]),
        capabilities=Capabilities(reasoning_levels=("off", "on")),
        reasoning_level="off",
        reasoning_settings={"off": {"thinking_config": {"thinking_budget": 0}}},
    )
    assert body["generationConfig"]["thinkingConfig"] == {"thinkingBudget": 0}


def test_text_and_signature_only_parts_keep_their_signatures() -> None:
    recording = reply(text("391", signature=SIGNATURE), text("", signature=SIGNATURE_2))
    adapter, replay = make([recording, reply()])
    request = LLMRequest(turns=[ask("17 * 23?")])
    output = adapter.send(request).output
    answer, tail = output.parts
    assert isinstance(answer, Text) and dict(answer.native or {}) == {
        "thought_signature": SIGNATURE
    }
    assert isinstance(tail, Reasoning) and tail.text == ""
    adapter.send(request.model_copy(update={"turns": (*request.turns, output, ask("Thanks."))}))
    assert bodies(replay)[1]["contents"][1]["parts"] == [
        {"text": "391", "thoughtSignature": SIGNATURE},
        {"text": "", "thoughtSignature": SIGNATURE_2},
    ]
    # byte-exact: the signature decodes to the bytes the API sent
    wire = bodies(replay)[1]["contents"][1]["parts"][0]["thoughtSignature"]
    assert base64.urlsafe_b64decode(wire) == base64.urlsafe_b64decode(SIGNATURE)


async def test_signatures_of_another_replay_scope_are_not_sent() -> None:
    recording = reply(thought("hmm", signature=SIGNATURE_2), function_call())
    adapter, replay = make([recording, reply()])
    llm = LLM(adapter, model=MODEL)
    request = LLMRequest(turns=[ask("Look it up.")], tools=[LOOKUP])
    output = (await llm.acall(request)).output
    foreign = output.model_copy(update={"replay_scope": "another adapter"})
    call = next(p for p in output.parts if isinstance(p, ToolCall))
    results = Input(parts=[ToolResult(tool_call_id=call.id, content="x")])
    await llm.acall(request.model_copy(update={"turns": (*request.turns, foreign, results)}))
    wire = json.dumps(replay.bodies[1])
    assert SIGNATURE not in wire and SIGNATURE_2 not in wire and "hmm" not in wire
    assert call.id in wire


# ---- replies ----


def test_usage_mapping_with_cached_and_thought_tokens() -> None:
    adapter, _ = make(
        [reply(prompt_tokens=37784, candidates_tokens=40, cached_tokens=35735, thoughts_tokens=60)]
    )
    usage = adapter.send(LLMRequest(turns=[ask("Hi.")])).usage
    assert usage is not None
    assert usage.input_tokens == 37784 and usage.cached_input_tokens == 35735
    assert usage.output_tokens == 100 and usage.reasoning_tokens == 60
    assert usage.cache_write_input_tokens is None and usage.cost_usd is None


def test_unreported_usage_counts_are_none() -> None:
    adapter, _ = make([reply()])
    usage = adapter.send(LLMRequest(turns=[ask("Hi.")])).usage
    assert usage is not None
    assert usage.cached_input_tokens is None and usage.reasoning_tokens is None
    assert usage.output_tokens == 4


def test_cut_off_reply_raises_output_limit() -> None:
    adapter, _ = make([reply(text("Once"), finish_reason="MAX_TOKENS")])
    with pytest.raises(OutputLimit) as caught:
        adapter.send(LLMRequest(turns=[ask("Story.")]))
    assert caught.value.partial is not None


@pytest.mark.parametrize("reason", ["SAFETY", "RECITATION", "PROHIBITED_CONTENT", "SPII"])
def test_safety_finish_reasons_raise_refused(reason: str) -> None:
    adapter, _ = make([reply(text(""), finish_reason=reason)])
    with pytest.raises(Refused, match=reason):
        adapter.send(LLMRequest(turns=[ask("x")]))


def test_a_blocked_prompt_raises_refused() -> None:
    body = {
        "promptFeedback": {"blockReason": "SAFETY", "blockReasonMessage": "blocked for safety"},
        "usageMetadata": {"promptTokenCount": 5},
        "modelVersion": MODEL,
    }
    adapter, _ = make([{"status": 200, "json": body}])
    with pytest.raises(Refused, match="blocked for safety"):
        adapter.send(LLMRequest(turns=[ask("x")]))


def test_a_malformed_function_call_is_transient() -> None:
    adapter, _ = make([reply(text(""), finish_reason="MALFORMED_FUNCTION_CALL")])
    with pytest.raises(Transient, match="MALFORMED_FUNCTION_CALL"):
        adapter.send(LLMRequest(turns=[ask("x")], tools=[LOOKUP]))


@pytest.mark.parametrize("reason", ["UNEXPECTED_TOOL_CALL", "TOO_MANY_TOOL_CALLS"])
def test_tool_call_finish_reasons_are_transient(reason: str) -> None:
    """A tool call against ``must_not``, or too many calls, is no successful reply."""
    adapter, _ = make([reply(text(""), finish_reason=reason)])
    request = LLMRequest(turns=[ask("x")], tools=[LOOKUP], tool_use="must_not")
    with pytest.raises(Transient, match=reason):
        adapter.send(request)


def test_other_with_nothing_to_read_is_transient() -> None:
    adapter, _ = make([reply(text(""), finish_reason="OTHER")])
    with pytest.raises(Transient, match="OTHER"):
        adapter.send(LLMRequest(turns=[ask("x")]))


def test_other_with_text_is_a_reply() -> None:
    adapter, _ = make([reply(text("Hi"), finish_reason="OTHER")])
    [part] = adapter.send(LLMRequest(turns=[ask("x")])).output.parts
    assert isinstance(part, Text) and part.text == "Hi"


def test_made_up_call_ids_differ_without_a_response_id() -> None:
    """Without ``responseId`` the same call in two replies still gets two ids."""
    body = reply(function_call(call_id=None), response_id="")
    adapter, _ = make([body, body])
    request = LLMRequest(turns=[ask("x")], tools=[LOOKUP])
    one = adapter.send(request).output.parts[0]
    two = adapter.send(request).output.parts[0]
    assert isinstance(one, ToolCall) and isinstance(two, ToolCall)
    assert one.id.startswith("call_") and two.id.startswith("call_") and one.id != two.id


def test_structured_output_without_structured_outputs_asks_in_an_instruction() -> None:
    from tests.llm.contract.llm_suite import Answer

    body = sent(
        LLMRequest(turns=[ask("Paris?")], output_type=Answer),
        reply(text('{"city": "Paris", "population": 1}')),
    )
    assert "responseJsonSchema" not in body.get("generationConfig", {})
    last = body["contents"][-1]["parts"][-1]["text"]
    assert last.startswith("<instructions>\nAnswer with only one JSON value")


# ---- errors ----


@pytest.mark.parametrize(("cls", "recording"), list(ERRORS.items()), ids=lambda v: str(v)[:30])
def test_error_mapping(cls: type[ModelError], recording: dict[str, Any]) -> None:
    adapter, _ = make([recording])
    with pytest.raises(ModelError) as caught:
        adapter.send(LLMRequest(turns=[ask("x")]))
    assert type(caught.value) is cls


def test_hub_permission_errors_are_auth_errors() -> None:
    adapter, _ = make([error(403, "PERMISSION_DENIED", "Permission denied on resource.")])
    with pytest.raises(AuthError):
        adapter.send(LLMRequest(turns=[ask("x")]))


def test_a_too_high_ceiling_is_a_config_error() -> None:
    message = "Unable to submit request because max_output_tokens exceeds the maximum (65536)."
    adapter, _ = make([error(400, "INVALID_ARGUMENT", message)])
    with pytest.raises(ConfigError):
        adapter.send(LLMRequest(turns=[ask("x")]))


# ---- clients ----


async def test_borrowed_http_clients_are_not_closed() -> None:
    replay = Replay([reply(), reply()])
    async_client, sync_client = replay.async_client(), replay.sync_client()
    adapter = GoogleGenAIAdapter(
        GoogleGenAISettings(model=MODEL, api_key_env=KEY_ENV),
        CAPS,
        http_client=async_client,
        sync_http_client=sync_client,
    )
    try:
        await adapter.asend(LLMRequest(turns=[ask("x")]))
        adapter.send(LLMRequest(turns=[ask("x")]))
        assert not async_client.is_closed and not sync_client.is_closed
        del adapter
        gc.collect()
        assert not async_client.is_closed and not sync_client.is_closed
        assert len(replay.bodies) == 2
    finally:
        await async_client.aclose()
        sync_client.close()


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("server_disconnected", Transient),
        ("connector", Transient),
        ("server_timeout", CallTimeout),
        ("timeout", CallTimeout),
    ],
)
async def test_aiohttp_transport_failures_are_retryable(
    monkeypatch: pytest.MonkeyPatch, error: str, expected: type[ModelError]
) -> None:
    """Built without clients, the SDK's async calls go through aiohttp; its connection errors are retried."""
    aiohttp = pytest.importorskip("aiohttp")
    errors = {
        "server_disconnected": lambda: aiohttp.ServerDisconnectedError(),
        "connector": lambda: aiohttp.ClientConnectionError("connection reset"),
        "server_timeout": lambda: aiohttp.ServerTimeoutError("read timed out"),
        "timeout": lambda: TimeoutError(),
    }
    adapter = GoogleGenAIAdapter(GoogleGenAISettings(model=MODEL, api_key_env=KEY_ENV), CAPS)

    async def fail(*_: Any, **__: Any) -> Any:
        raise errors[error]()

    # the SDK client is built at the first request: patch its class
    monkeypatch.setattr(genai_models.AsyncModels, "generate_content", fail)
    with pytest.raises(expected) as caught:
        await adapter.asend(LLMRequest(turns=[ask("x")]))
    assert type(caught.value) is expected


async def test_connection_options_are_httpx2_clients() -> None:
    options = connection_options()
    try:
        assert set(options) == {"http_client", "sync_http_client"}
    finally:
        await options["http_client"].aclose()
        options["sync_http_client"].close()


def test_connection_settings_are_settings_and_include_the_credentials() -> None:
    """Each declared connection setting is a real setting, and the key and token variables are among them."""
    declared = GoogleGenAIAdapter.connection_settings
    assert set(declared) <= set(GoogleGenAISettings.model_fields)
    assert {"api_key_env", "access_token_env", "project", "location", "base_url"} <= set(declared)
