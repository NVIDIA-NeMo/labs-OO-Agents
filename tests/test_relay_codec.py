# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed requests, live values and native Relay annotations round-trip."""

# ruff: noqa: E402
import pytest
from pydantic import BaseModel

relay = pytest.importorskip("nemo_relay")
from uuid import uuid4

from nooa._relay_codec import (
    LocalValues,
    NooaCodec,
    decode_execution,
    decode_request,
    decode_response,
    encode_execution,
    encode_request,
    encode_response,
)
from nooa.events import ExecutionResult
from nooa.llm.types import (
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
from nooa.nemo_relay_middleware import nemo_relay_llm_middleware
from nooa.runtime.middleware import LLMCallContext


class Arguments(BaseModel):
    value: int


class Answer(BaseModel):
    answer: str


@pytest.fixture(autouse=True)
def isolated_scope():
    with (
        relay.use_scope_stack(relay.create_scope_stack()),
        relay.scope.scope("codec-test", relay.ScopeType.Agent),
    ):
        yield


def request():
    return LLMRequest(
        turns=(
            Instructions(text="rules"),
            CacheBoundary(),
            Input(parts=("question", ToolResult(tool_call_id="c", content=("result",)))),
            Output(
                parts=(
                    Reasoning(text="summary", native={"signature": "opaque"}),
                    Text(text="answer"),
                    ToolCall(id="c", name="work", arguments='{"value":1}'),
                ),
                replay_scope="opaque-scope",
            ),
        ),
        tools=(Tool(name="work", description="Do work", parameters_model=Arguments),),
        output_type=Answer,
        cache_key="cache",
        tool_use="must_not",
    )


def test_request_roundtrip_preserves_typed_fields_and_native_data():
    original = request()
    with LocalValues() as values:
        wire = relay.LLMRequest({}, encode_request(original, values)).content
        assert "value" in wire["tools"][0]["schema"]["properties"]
        assert "answer" in wire["output_type"]["schema"]["properties"]
        restored = decode_request(wire, values)
    assert restored == original
    assert restored.output_type is Answer
    assert restored.tools[0].parameters_model is Arguments
    assert isinstance(restored.turns[1], CacheBoundary)
    assert restored.turns[-1].parts[0].native == original.turns[-1].parts[0].native


def test_response_live_values_and_unknown_usage_roundtrip():
    parsed, raw = object(), object()
    original = LLMResponse(
        output=request().turns[-1],
        usage=LLMUsage(output_tokens=0, cost_usd=0),
        model_name="model",
        parsed=parsed,
        raw_response=raw,
    )
    with LocalValues() as values:
        wire = relay.LLMRequest({}, encode_response(original, values)).content
        restored = decode_response(wire, values)
        annotated = NooaCodec().decode_response(wire)
    assert restored == original
    assert restored.parsed is parsed and restored.raw_response is raw
    assert restored.usage.input_tokens is None
    assert annotated.usage["cost"]["total"] == 0


def test_live_media_roundtrip_in_all_typed_positions():
    from nooa.media import Image

    image = Image.from_url("https://example.invalid/image.png")
    original = LLMRequest(
        turns=(
            Input(parts=(image, ToolResult(tool_call_id="image-call", content=(image,)))),
            Output(parts=(image,), replay_scope="opaque-media-scope"),
        )
    )
    with LocalValues() as values:
        wire = relay.LLMRequest({}, encode_request(original, values)).content
        restored = decode_request(wire, values)
        assert restored.turns[0].parts[0] is image
        assert restored.turns[0].parts[1].content[0] is image
        assert restored.turns[1].parts[0] is image
        response = LLMResponse(output=original.turns[1], model_name="media")
        decoded = decode_response(encode_response(response, values), values)
        assert decoded.output.parts[0] is image
        assert decoded.output.replay_scope == "opaque-media-scope"


@pytest.mark.parametrize("value", [10**100, float("inf"), "\udcff", object()])
def test_execution_live_value_identity_and_token_lifecycle(value):
    with LocalValues() as values:
        wire = relay.ToolExecutionResult(
            encode_execution(ExecutionResult(returned_value=value), values)
        ).result
        assert decode_execution(wire, values).returned_value is value
        reference = values.reference(value)
    with pytest.raises(KeyError):
        values.decode(reference)
    with pytest.raises(RuntimeError):
        values.reference(value)


@pytest.mark.asyncio
async def test_request_intercept_edits_reach_actual_typed_request():
    original = request()

    def edit(name, wire, annotated):
        data = wire.content
        data["request"]["turns"][0]["text"] = "changed"
        data["request"]["tools"][0]["description"] = "edited tool"
        data["request"]["cache_key"] = "new-cache"
        data["request"]["tool_use"] = "may"
        data["event_ids"] = ["kept"]
        return relay.LLMRequestInterceptOutcome(relay.LLMRequest({}, data))

    async def downstream(ctx):
        assert ctx.request.turns[0].text == "changed"
        assert ctx.request.tools[0].description == "edited tool"
        assert ctx.request.tools[0].parameters_model is Arguments
        assert ctx.request.output_type is Answer
        assert ctx.request.cache_key == "new-cache" and ctx.request.tool_use == "may"
        assert ctx.event_ids == frozenset({"kept"})
        return ctx.model_copy(
            update={
                "response": LLMResponse(
                    output=Output(parts=(Text(text="done"),)), model_name="model"
                )
            }
        )

    name = uuid4().hex
    with (
        relay.use_scope_stack(relay.create_scope_stack()),
        relay.scope.scope("codec", relay.ScopeType.Agent),
    ):
        relay.intercepts.register_llm_request(name, 1, False, edit)
        try:
            result = await nemo_relay_llm_middleware(LLMCallContext(request=original), downstream)
            assert result.response.output.parts[0].text == "done"
            assert original.turns[0].text == "rules"
        finally:
            relay.intercepts.deregister_llm_request(name)
            await relay.subscribers.flush_async()


from nooa._relay_codec import tool_payload
from nooa.nemo_relay_middleware import nemo_relay_tool_middleware as tool_middleware
from nooa.runtime.middleware import ExecutePythonContext
from nooa.strategies.codeact import _ReturnResultSignal

Values = LocalValues


async def test_code_timeout_and_other_execution_parameters_are_editable():
    checked = []

    def edit(name, args):
        args["code"] = "changed"
        args["params"]["timeout"] = Values.json(12)
        args["params"]["wrap_in_function"] = Values.json(False)
        return args

    async def downstream(ctx):
        checked.append((ctx.code, ctx.params["timeout"], ctx.params["wrap_in_function"]))
        ctx.result = ExecutionResult(stdout="done")
        return ctx

    name = uuid4().hex
    relay.intercepts.register_tool_request(name, 1, False, edit)
    try:
        await tool_middleware(
            ExecutePythonContext(code="original", params={"timeout": 1}), downstream
        )
        assert checked == [("changed", 12, False)]
    finally:
        relay.intercepts.deregister_tool_request(name)


@pytest.mark.parametrize("error", [ValueError("failed"), ValueError("bad\udcff")])
async def test_failed_cell_preserves_error_identity_and_marks_native_result(error):
    events = []
    name = uuid4().hex
    relay.subscribers.register(name, lambda event: events.append(event.to_dict()))

    async def downstream(ctx):
        ctx.result = ExecutionResult(stdout="before failure", error=error)
        return ctx

    try:
        result = await tool_middleware(ExecutePythonContext(code="raise error"), downstream)
        assert result.result.error is error
        assert result.result.stdout == "before failure"
        await relay.subscribers.flush_async()
        end = next(
            event
            for event in events
            if event["category"] == "tool" and event["scope_category"] == "end"
        )
        assert end["data"]["is_error"] is True
        assert end["data"]["result"]["error"]["kind"] == "python_ref"
    finally:
        relay.subscribers.deregister(name)


@pytest.mark.parametrize("field", ["returned_value", "stdout", "stderr"])
async def test_python_text_outside_native_unicode_domain_roundtrips(field):
    text = "filename-\udcff"

    async def downstream(ctx):
        ctx.result = ExecutionResult(**{field: text})
        return ctx

    result = await tool_middleware(ExecutePythonContext(code="pass"), downstream)
    assert getattr(result.result, field) == text


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", [False, True])
async def test_tool_can_replace_or_skip_result(skip):
    called = []

    async def downstream(ctx):
        called.append(ctx.code)
        ctx.result = ExecutionResult(stdout="original")
        return ctx

    async def replace(context, nxt):
        if skip:
            data = tool_payload(ExecutionResult(stdout="cached", returned_value=42), Values())
        else:
            result = await nxt(context.args)
            data = result.result
            data["result"]["stdout"] = Values.json("replacement")
        return relay.ToolExecutionInterceptOutcome(data)

    name = uuid4().hex
    relay.intercepts.register_tool_execution(name, 1, replace)
    try:
        result = await tool_middleware(ExecutePythonContext(code="print(1)"), downstream)
        assert result.result.stdout == ("cached" if skip else "replacement")
        assert called == ([] if skip else ["print(1)"])
        if skip:
            assert result.result.returned_value == 42
    finally:
        relay.intercepts.deregister_tool_execution(name)


def test_execution_signal_and_live_object_roundtrip():
    marker = object()
    values = Values()
    result = ExecutionResult(signal=_ReturnResultSignal({"result": marker}), returned_value=marker)
    encoded = encode_execution(result, values)
    encoded = relay.ToolExecutionResult(encoded).result
    restored = decode_execution(encoded, values)
    assert restored.returned_value is marker
    assert restored.signal.result["result"] is marker
    assert not decode_execution(encode_execution(ExecutionResult(), values), values).has_return
    assert decode_execution(
        encode_execution(ExecutionResult(returned_value=None), values), values
    ).has_return
