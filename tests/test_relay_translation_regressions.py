# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Native Relay regressions for lossless translation and continuation contexts."""
# ruff: noqa: E402

import asyncio
from uuid import uuid4

import pytest

relay = pytest.importorskip("nemo_relay")

from nooa._relay_codec import (
    LocalValues,
    NooaCodec,
    decode_request,
    decode_response,
    encode_request,
    encode_response,
)
from nooa.events import ExecutionResult
from nooa.llm.errors import Refused
from nooa.llm.types import CacheBoundary, LLMRequest, LLMResponse, LLMUsage, Output, Text


def response(text):
    return LLMResponse(output=Output(parts=(Text(text=text),)), model_name="synthetic")


from nooa.nemo_relay_middleware import nemo_relay_llm_middleware, nemo_relay_tool_middleware
from nooa.runtime.middleware import ExecutePythonContext, LLMCallContext


@pytest.fixture(autouse=True)
def isolated_scope():
    with (
        relay.use_scope_stack(relay.create_scope_stack()),
        relay.scope.scope("translation", relay.ScopeType.Agent),
    ):
        yield


@pytest.mark.asyncio
async def test_refusal_preserves_exception_and_partial_response():
    partial = response("blocked")
    failure = Refused("refused", partial=partial)

    async def downstream(ctx):
        raise failure

    with pytest.raises(Refused) as raised:
        await nemo_relay_llm_middleware(LLMCallContext(request=LLMRequest(turns=())), downstream)
    assert raised.value is failure
    assert raised.value.partial is partial


def test_cache_boundary_transport_preserves_typed_turn():
    request = LLMRequest(turns=(CacheBoundary(),))
    with LocalValues() as values:
        restored = decode_request(
            relay.LLMRequest({}, encode_request(request, values)).content, values
        )
    assert isinstance(restored.turns[0], CacheBoundary)


@pytest.mark.parametrize("reported", [0.0, 1.25])
def test_reported_cost_reaches_native_annotation(reported):
    response = LLMResponse(
        output=Output(parts=(Text(text="ok"),)),
        model_name="synthetic",
        usage=LLMUsage(input_tokens=3, output_tokens=2, cost_usd=reported),
    )
    with LocalValues() as values:
        annotation = NooaCodec().decode_response(encode_response(response, values))
    assert annotation.usage["cost"] == {
        "currency": "USD",
        "source": "provider_reported",
        "total": reported,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["llm", "tool"])
async def test_concurrent_continuations_forward_their_own_request(kind):
    entered = 0
    both_entered = asyncio.Event()
    seen = []
    local = object()

    async def downstream(ctx):
        nonlocal entered
        entered += 1
        if entered == 2:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), 5)
        label = ctx.request.turns[0].parts[0] if kind == "llm" else ctx.code
        assert (ctx.context_view if kind == "llm" else ctx.params["local"]) is local
        seen.append(label)
        return ctx.model_copy(
            update={"response": response(label)}
            if kind == "llm"
            else {"result": ExecutionResult(returned_value=label)}
        )

    async def choose_llm(name, request, context, nxt):
        def branch(label):
            content = request.content
            content["request"]["turns"] = [{"kind": "input", "parts": [label]}]
            return relay.LLMRequest(request.headers, content)

        first, _ = await asyncio.gather(nxt(branch("first")), nxt(branch("second")))
        return first

    async def choose_tool(context, nxt):
        first, _ = await asyncio.gather(
            nxt({**context.args, "code": "first"}), nxt({**context.args, "code": "second"})
        )
        return relay.ToolExecutionInterceptOutcome(first.result)

    name = uuid4().hex
    if kind == "llm":
        relay.intercepts.register_llm_execution(name, 1, choose_llm)
    else:
        relay.intercepts.register_tool_execution(name, 1, choose_tool)
    try:
        if kind == "llm":
            result = await nemo_relay_llm_middleware(
                LLMCallContext(request=LLMRequest(turns=()), context_view=local), downstream
            )
            assert result.response.output.parts[0].text == "first"
        else:
            result = await nemo_relay_tool_middleware(
                ExecutePythonContext(code="original", params={"local": local}), downstream
            )
            assert result.result.returned_value == "first"
        assert sorted(seen) == ["first", "second"]
    finally:
        (
            relay.intercepts.deregister_llm_execution
            if kind == "llm"
            else relay.intercepts.deregister_tool_execution
        )(name)


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["llm", "tool"])
async def test_selected_result_preserves_its_completed_context(kind):
    completed_contexts = {}

    async def downstream(ctx):
        label = ctx.request.turns[0].parts[0] if kind == "llm" else ctx.code
        if kind == "llm":
            completed = ctx.model_copy(
                update={
                    "event_ids": frozenset({label}),
                    "request": ctx.request.model_copy(update={"cache_key": label}),
                    "response": response(label),
                }
            )
        else:
            completed = ctx.model_copy(
                update={
                    "params": {"selected": label},
                    "result": ExecutionResult(returned_value=label),
                }
            )
        completed_contexts[label] = completed
        return completed

    async def choose_llm(name, request, context, nxt):
        results = []
        for label in ("first", "second"):
            content = request.content
            content["request"]["turns"] = [{"kind": "input", "parts": [label]}]
            results.append(await nxt(relay.LLMRequest(request.headers, content)))
        results[0]["output"]["parts"][0]["text"] = "edited"
        return results[0]

    async def choose_tool(context, nxt):
        first = await nxt({**context.args, "code": "first"})
        await nxt({**context.args, "code": "second"})
        payload = first.result
        payload["result"]["returned_value"] = LocalValues.json("edited")
        return relay.ToolExecutionInterceptOutcome(payload)

    name = uuid4().hex
    if kind == "llm":
        relay.intercepts.register_llm_execution(name, 1, choose_llm)
    else:
        relay.intercepts.register_tool_execution(name, 1, choose_tool)
    try:
        if kind == "llm":
            result = await nemo_relay_llm_middleware(
                LLMCallContext(request=LLMRequest(turns=())), downstream
            )
            assert result.event_ids == frozenset({"first"})
            assert result.response.output.parts[0].text == "edited"
        else:
            result = await nemo_relay_tool_middleware(
                ExecutePythonContext(code="original"), downstream
            )
            assert result.result.returned_value == "edited"
        assert result is completed_contexts["first"]
        assert (result.request.cache_key if kind == "llm" else result.params["selected"]) == "first"
    finally:
        (
            relay.intercepts.deregister_llm_execution
            if kind == "llm"
            else relay.intercepts.deregister_tool_execution
        )(name)


@pytest.mark.asyncio
async def test_tool_snapshot_cut_metadata_survives_native_annotation():
    events = []
    name = uuid4().hex
    relay.subscribers.register(name, lambda event: events.append(event.to_dict()))
    local = "readable-" * 2000

    async def downstream(ctx):
        return ctx.model_copy(update={"result": ExecutionResult(returned_value=local)})

    try:
        result = await nemo_relay_tool_middleware(ExecutePythonContext(code="value"), downstream)
        assert result.result.returned_value == local
        await relay.subscribers.flush_async()
        end = next(
            e for e in events if e.get("category") == "tool" and e.get("scope_category") == "end"
        )
        annotation = end["category_profile"]["tool_result_annotation"]
        assert annotation["nooa.output.preview.incomplete"] is True
        assert annotation["nooa.output.preview.reasons"]
        assert annotation["nooa.output.preview.paths"] == [""]
        assert end["data"]["nooa.output.preview.incomplete"] is True
        assert "readable-" in end["data"]["content"]
    finally:
        relay.subscribers.deregister(name)


@pytest.mark.parametrize("written", [None, 0, 3])
def test_v1_annotation_retains_reasoning_cache_write_counts_and_unknown_duration(written):
    from nooa.llm.types import Reasoning

    original = LLMResponse(
        output=Output(parts=(Reasoning(text="visible reasoning"), Text(text="answer"))),
        model_name="synthetic",
        usage=LLMUsage(
            input_tokens=10,
            output_tokens=5,
            cached_input_tokens=2,
            cache_write_input_tokens=written,
            cost_usd=0,
        ),
    )
    with LocalValues() as values:
        annotated = NooaCodec().decode_response(encode_response(original, values))
    assert annotated.reasoning_parts == [{"type": "text", "text": "visible reasoning"}]
    assert annotated.usage["cost"]["total"] == 0
    if written is None:
        assert "cache_write_tokens" not in annotated.usage
        assert "uncached_input_tokens" not in annotated.usage
    else:
        assert annotated.usage["cache_write_tokens"] == [{"count": written}]
        assert annotated.usage["uncached_input_tokens"] == 10 - 2 - written


@pytest.mark.parametrize("arguments", ['{"x":1}', "{malformed", "[1]", "null"])
@pytest.mark.parametrize(
    "usage",
    [
        None,
        LLMUsage(),
        LLMUsage(input_tokens=0, output_tokens=0, cost_usd=0),
        LLMUsage(
            input_tokens=10,
            output_tokens=5,
            cached_input_tokens=2,
            cache_write_input_tokens=3,
            cost_usd=1.25,
        ),
    ],
)
def test_direct_v1_codec_keeps_typed_meaning_without_provider_reencoding(arguments, usage):
    import json

    from nooa.llm.types import Reasoning, ToolCall

    original = LLMResponse(
        model_name="nooa-model",
        usage=usage,
        output=Output(
            parts=(
                Text(text="first", native={"opaque": "PRIVATE_NATIVE"}),
                Reasoning(text="one", native={"signature": "PRIVATE_SIGNATURE"}),
                Text(text="second"),
                Reasoning(text="two"),
                ToolCall(id="c1", name="work", arguments=arguments),
            ),
            replay_scope="PRIVATE_SCOPE",
        ),
    )
    with LocalValues() as values:
        wire = encode_response(original, values)
        annotated = NooaCodec().decode_response(wire)
        assert decode_response(wire, values) == original
    # Compare the useful common fields against the formerly used builtin codec.
    baseline = relay.codecs.OpenAIChatCodec().decode_response(
        {
            "model": original.model_name,
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "firstsecond",
                        "tool_calls": [
                            {
                                "id": "c1",
                                "type": "function",
                                "function": {"name": "work", "arguments": arguments},
                            }
                        ],
                    }
                }
            ],
        }
    )
    assert annotated.message == baseline.message == "firstsecond"
    assert annotated.model == baseline.model == "nooa-model"
    assert annotated.tool_calls[0]["id"] == baseline.tool_calls[0]["id"] == "c1"
    assert annotated.tool_calls[0]["name"] == baseline.tool_calls[0]["name"] == "work"
    # Relay owns normalized arguments; the authoritative wire remains exact.
    assert annotated.tool_calls == baseline.tool_calls
    assert annotated.reasoning_parts == [
        {"type": "text", "text": "one"},
        {"type": "text", "text": "two"},
    ]
    assert annotated.finish_reason is None
    assert annotated.api_specific is None
    assert "PRIVATE" not in json.dumps(
        {
            "message": annotated.message,
            "calls": annotated.tool_calls,
            "reasoning": annotated.reasoning_parts,
            "extra": annotated.extra,
        }
    )
    if usage is None:
        assert annotated.usage is None
    elif usage.input_tokens is None:
        assert annotated.usage == {}
    else:
        assert annotated.usage["prompt_tokens"] == usage.input_tokens
        assert annotated.usage["completion_tokens"] == usage.output_tokens
        assert annotated.usage["cost"]["total"] == usage.cost_usd
