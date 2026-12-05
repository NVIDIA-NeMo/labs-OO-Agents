# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Request and response types of nooa.llm: construction, validation, round trips."""

from __future__ import annotations

import pytest
from pydantic import BaseModel, ValidationError
from pydantic_core import PydanticSerializationError

from nooa.llm import (
    CacheBoundary,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.media import Audio, File, Image, Media, Video

PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 8


class Point(BaseModel):
    x: int


def _uses_unknown_type(where: str, target: UnknownType) -> None:  # noqa: F821
    """Annotation that can't be resolved."""


def _tool(name: str = "lookup") -> Tool:
    class Args(BaseModel):
        query: str

    return Tool(name=name, description="Look something up", parameters_model=Args)


def _output() -> Output:
    return Output(
        parts=(
            Reasoning(text="", native={"signature": "abc", "blocks": [{"n": 1}]}),
            Text(text="Let me check.", native={"id": "msg_1"}),
            ToolCall(id="call_1", name="lookup", arguments='{"query":  "x" }'),
        )
    )


# ---- Output round trip ----


def test_output_json_round_trip_is_unchanged():
    output = _output()
    restored = Output.model_validate_json(output.model_dump_json())
    assert restored == output
    assert restored.parts[2].arguments == '{"query":  "x" }'  # exactly as written
    assert restored.model_dump()["parts"][0]["native"] == {"signature": "abc", "blocks": [{"n": 1}]}


def test_output_python_round_trip_and_part_types():
    output = _output()
    restored = Output.model_validate(output.model_dump())
    assert restored == output
    assert [type(part) for part in restored.parts] == [Reasoning, Text, ToolCall]


def test_output_back_in_history_is_the_same_object():
    output = _output()
    request = LLMRequest(turns=[Input(parts=["hi"]), output, Input(parts=["go on"])])
    assert request.turns[1] is output


def test_output_is_immutable():
    output = _output()
    with pytest.raises(ValidationError):
        output.parts = ()
    with pytest.raises(ValidationError):
        output.parts[1].text = "changed"
    with pytest.raises(TypeError):
        output.parts[0].native["signature"] = "forged"


def test_native_must_be_a_json_object():
    with pytest.raises(ValidationError):
        Text(text="x", native=["not", "an", "object"])
    with pytest.raises(TypeError, match="JSON values only"):
        Reasoning(native={"blob": object()})


def test_output_parts_keep_order_and_may_be_empty():
    parts = [Text(text="b"), Reasoning(text="a"), Text(text="c")]
    assert [part.text for part in Output(parts=parts).parts] == ["b", "a", "c"]
    assert Output(parts=()).parts == ()


def test_output_replay_scope_round_trips():
    assert _output().replay_scope is None
    output = Output(parts=_output().parts, replay_scope="adapter-x/model-y")
    restored = Output.model_validate_json(output.model_dump_json())
    assert restored == output
    assert restored.replay_scope == "adapter-x/model-y"
    assert restored != Output(parts=_output().parts, replay_scope="other")


def test_native_is_hidden_from_repr():
    assert "secret" not in repr(Reasoning(text="", native={"k": "secret"}))


def test_output_parts_accept_only_output_types():
    with pytest.raises(ValidationError):
        Output(parts=["plain string"])
    with pytest.raises(ValidationError):
        Output(parts=[ToolResult(tool_call_id="x", content="y")])


# ---- Request ----


def test_request_defaults():
    request = LLMRequest(turns=[Instructions(text="Be brief."), Input(parts=["hi"])])
    assert request.tools == ()
    assert request.tool_choice == "auto"
    assert request.output_type is None


def test_instructions_anywhere_and_cache_boundary():
    turns = [
        Instructions(text="a"),
        Input(parts=["q"]),
        CacheBoundary(),
        Instructions(text="b"),
        _output(),
        Input(parts=["r"]),
        Instructions(text="c"),
    ]
    request = LLMRequest(turns=turns)
    assert [type(turn) for turn in request.turns] == [type(turn) for turn in turns]


def test_media_content_in_input_and_tool_result():
    image = Image.from_bytes(PNG, media_type="image/png")
    audio = Audio.from_bytes(b"RIFF", media_type="audio/wav")
    video = Video.from_url("https://example.com/v.mp4")
    pdf = File.from_bytes(b"%PDF-1.4", media_type="application/pdf")
    result = ToolResult(tool_call_id="call_1", content=["see", image, pdf])
    turn = Input(parts=["look", image, audio, video, pdf, result])
    request = LLMRequest(turns=[turn])
    parts = request.turns[0].parts
    assert parts[1] is image and parts[2] is audio and parts[3] is video and parts[4] is pdf
    assert parts[5].content[1] is image


def test_sequences_are_tuples_and_text_requests_hash():
    result = ToolResult(tool_call_id="c", content=["a", "b"])
    request = LLMRequest(turns=[Input(parts=["hi", result])], tools=[_tool()])
    assert isinstance(request.turns, tuple) and isinstance(request.tools, tuple)
    assert isinstance(request.turns[0].parts, tuple) and result.content == ("a", "b")
    same = LLMRequest(turns=(Input(parts=("hi", result)),), tools=request.tools)
    assert hash(request) == hash(same) and request == same


def test_text_turns_round_trip_but_media_turns_do_not():
    turn = Input(parts=["hi", ToolResult(tool_call_id="c", content=["42"])])
    assert Input.model_validate_json(turn.model_dump_json()) == turn
    image = Image.from_bytes(PNG, media_type="image/png")
    with pytest.raises(PydanticSerializationError):
        Input(parts=["look", image]).model_dump_json()
    with pytest.raises(PydanticSerializationError):
        ToolResult(tool_call_id="c", content=[image]).model_dump_json()


def test_tool_result_content_may_be_a_string():
    assert ToolResult(tool_call_id="c", content="42").content == "42"


def test_input_rejects_other_objects():
    with pytest.raises(ValidationError):
        Input(parts=[Media("data:x/y;base64,AA==", "x/y")])  # only the four media kinds
    with pytest.raises(ValidationError):
        Input(parts=[42])
    with pytest.raises(ValidationError):
        Input(parts=[Text(text="model text belongs in Output")])


def test_ids_must_not_be_empty():
    with pytest.raises(ValidationError):
        ToolResult(tool_call_id="", content="x")
    with pytest.raises(ValidationError):
        ToolCall(id="", name="lookup", arguments="{}")
    with pytest.raises(ValidationError):
        ToolCall(id="c", name="", arguments="{}")


def test_turns_reject_unknown_values():
    with pytest.raises(ValidationError):
        LLMRequest(turns=["a bare string is not a turn"])
    with pytest.raises(ValidationError):
        LLMRequest(turns=[{"role": "user", "content": "hi"}])


@pytest.mark.parametrize("choice", ["auto", "none", "required", "lookup"])
def test_tool_choice_values(choice):
    request = LLMRequest(turns=[Input(parts=["hi"])], tools=[_tool()], tool_choice=choice)
    assert request.tool_choice == choice


def test_tool_choice_must_name_a_tool():
    with pytest.raises(ValidationError, match="not 'auto'"):
        LLMRequest(turns=[Input(parts=["hi"])], tools=[_tool()], tool_choice="missing")
    with pytest.raises(ValidationError):
        LLMRequest(turns=[Input(parts=["hi"])], tool_choice="lookup")


def test_tool_choice_required_needs_tools():
    with pytest.raises(ValidationError, match="at least one tool"):
        LLMRequest(turns=[Input(parts=["hi"])], tool_choice="required")
    assert LLMRequest(turns=[Input(parts=["hi"])], tool_choice="none").tool_choice == "none"


@pytest.mark.parametrize("name", ["auto", "required", "none"])
def test_tool_names_must_not_be_tool_choice_values(name):
    with pytest.raises(ValidationError, match="reserved"):
        LLMRequest(turns=[Input(parts=["hi"])], tools=[_tool(name)])


def test_tool_names_must_be_unique():
    with pytest.raises(ValidationError, match="unique"):
        LLMRequest(turns=[Input(parts=["hi"])], tools=[_tool(), _tool()])


def test_output_type_must_be_a_model_class():
    class Answer(BaseModel):
        value: int

    assert LLMRequest(turns=[], output_type=Answer).output_type is Answer
    with pytest.raises(ValidationError):
        LLMRequest(turns=[], output_type=dict)


def test_request_has_no_model_settings():
    with pytest.raises(ValidationError):
        LLMRequest(turns=[], temperature=0)
    with pytest.raises(ValidationError):
        LLMRequest(turns=[], model="gpt-5")


# ---- Tool ----


def test_tool_from_callable_builds_parameters_from_signature():
    def search(query: str, limit: int = 5, exact=False):
        """Search the index.

        Returns matching lines.
        """

    tool = Tool.from_callable(search)
    assert tool.name == "search"
    assert tool.description == "Search the index.\n\nReturns matching lines."
    schema = tool.parameters_model.model_json_schema()
    assert schema["required"] == ["query"]
    assert schema["properties"]["limit"]["type"] == "integer"
    assert schema["properties"]["limit"]["default"] == 5
    assert schema["properties"]["exact"]["type"] == "string"  # unannotated: str
    assert tool.parameters_model(query="x").limit == 5


def test_tool_from_callable_resolves_string_annotations():
    def move(to: Point, steps: list[int]) -> None:
        """Move."""

    tool = Tool.from_callable(move)
    args = tool.parameters_model(to={"x": 1}, steps=[1, 2])
    assert args.to == Point(x=1)


def test_tool_from_callable_rejects_unresolvable_annotations():
    with pytest.raises(TypeError, match="'_uses_unknown_type'.*'target'"):
        Tool.from_callable(_uses_unknown_type)


def test_tool_from_callable_without_docstring_or_parameters():
    def ping():
        pass

    tool = Tool.from_callable(ping)
    assert tool.description == "Call the ping function"
    assert tool.parameters_model.model_json_schema()["properties"] == {}


def test_tool_from_bound_method_skips_self():
    class Service:
        def fetch(self, key: str) -> str:
            """Fetch a key."""
            return key

    tool = Tool.from_callable(Service().fetch)
    assert list(tool.parameters_model.model_fields) == ["key"]


def test_tool_from_callable_overrides_and_given_model():
    class Args(BaseModel):
        n: int

    def f(*args):
        pass

    tool = Tool.from_callable(f, name="count", description="Count.", parameters_model=Args)
    assert (tool.name, tool.description, tool.parameters_model) == ("count", "Count.", Args)


def test_tool_from_callable_rejects_var_args():
    def f(*items: str):
        pass

    with pytest.raises(TypeError, match="parameters_model"):
        Tool.from_callable(f)


def test_tool_needs_name_and_model():
    with pytest.raises(ValidationError):
        Tool(name="", description="d", parameters_model=_tool().parameters_model)
    with pytest.raises(ValidationError):
        Tool(name="t", description="d", parameters_model=dict)


# ---- Response ----


def test_response_construction():
    class Answer(BaseModel):
        value: int

    response = LLMResponse(
        output=Output(parts=[Text(text='{"value": 3}')]),
        parsed=Answer(value=3),
        finish_reason="stop",
        usage=LLMUsage(input_tokens=10, output_tokens=2, cost_usd=0.001),
        model_name="gpt-5",
    )
    assert response.parsed == Answer(value=3)
    assert response.usage.cached_input_tokens == 0


def test_response_json_round_trip_drops_live_objects():
    class Answer(BaseModel):
        value: int

    raw = object()
    response = LLMResponse(
        output=_output(),
        parsed=Answer(value=3),
        raw_response=raw,
        finish_reason="tool_calls",
        model_name="m",
    )
    assert response.raw_response is raw
    assert "raw_response" not in repr(response) and "parsed" not in repr(response)
    restored = LLMResponse.model_validate_json(response.model_dump_json())
    assert restored.parsed is None and restored.raw_response is None
    assert restored.output == response.output
    assert restored.finish_reason == "tool_calls" and restored.model_name == "m"


def test_response_defaults_and_finish_reason():
    response = LLMResponse(output=Output(parts=()), finish_reason="length", model_name="m")
    assert response.parsed is None and response.usage is None
    for reason in ("stop", "tool_calls", "length", "error"):
        LLMResponse(output=Output(parts=()), finish_reason=reason, model_name="m")
    with pytest.raises(ValidationError):
        LLMResponse(output=Output(parts=()), finish_reason="content_filter", model_name="m")


def test_usage_defaults_and_validation():
    usage = LLMUsage()
    assert usage.model_dump() == {
        "input_tokens": 0,
        "output_tokens": 0,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 0,
        "reasoning_tokens": 0,
        "cost_usd": 0.0,
    }
    with pytest.raises(ValidationError):
        LLMUsage(input_tokens=-1)
    with pytest.raises(ValidationError):
        LLMUsage(total_tokens=3)
