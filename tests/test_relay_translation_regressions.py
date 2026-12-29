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
    decode_message,
    decode_response,
    encode_message,
    encode_response,
)
from nooa.events import ExecutionResult
from nooa.llm_types import CacheBoundary, LLMResponse, LLMUsage
from nooa.nemo_relay_middleware import nemo_relay_llm_middleware, nemo_relay_tool_middleware
from nooa.runtime.middleware import ExecutePythonContext, LLMCallContext


@pytest.fixture(autouse=True)
def isolated_scope():
    with (
        relay.use_scope_stack(relay.create_scope_stack()),
        relay.scope.scope("translation", relay.ScopeType.Agent),
    ):
        yield


@pytest.mark.parametrize("reason", [None, "content_filter", "refusal"])
def test_refusal_classification_survives_native_roundtrip(reason):
    response = LLMResponse(content="blocked", finish_reason="error", provider_finish_reason=reason)
    with LocalValues() as values:
        wire = relay.LLMRequest({}, encode_response(response, values)).content
        restored = decode_response(wire, values)
    assert restored.provider_finish_reason == reason
    assert restored.refused == response.refused
    history = decode_message(relay.LLMRequest({}, encode_message(response)).content)
    assert history.provider_finish_reason == reason
    assert history.refused == response.refused


def test_cache_boundary_transport_preserves_typed_and_plain_markers():
    boundary = CacheBoundary()
    for original in (boundary, dict(boundary)):
        wire = relay.LLMRequest({}, encode_message(original)).content
        restored = decode_message(wire)
        assert isinstance(restored, CacheBoundary) == isinstance(original, CacheBoundary)
        assert dict(restored) == dict(original)


@pytest.mark.parametrize("reported", [0.0, 1.25])
def test_reported_cost_reaches_native_annotation(reported):
    response = LLMResponse(
        content="ok",
        usage=LLMUsage(input_tokens=3, output_tokens=2, total_tokens=5, cost_usd=reported),
    )
    with LocalValues() as values:
        annotation = NooaCodec().decode_response(encode_response(response, values))
    if reported:
        assert annotation.usage["cost"] == {
            "currency": "USD",
            "source": "provider_reported",
            "total": reported,
        }
    else:
        assert "cost" not in annotation.usage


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
        label = ctx.messages[0]["content"] if kind == "llm" else ctx.code
        assert ctx.params["local"] is local
        seen.append(label)
        return ctx.model_copy(
            update={"response": LLMResponse(content=label)}
            if kind == "llm"
            else {"result": ExecutionResult(returned_value=label)}
        )

    async def choose_llm(name, request, context, nxt):
        def branch(label):
            content = request.content
            content["messages"] = [{"role": "user", "content": label}]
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
                LLMCallContext(messages=[], params={"local": local}), downstream
            )
            assert result.response.content == "first"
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
        label = ctx.messages[0]["content"] if kind == "llm" else ctx.code
        if kind == "llm":
            completed = ctx.model_copy(
                update={
                    "event_ids": frozenset({label}),
                    "params": {"selected": label},
                    "response": LLMResponse(content=label),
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
            content["messages"] = [{"role": "user", "content": label}]
            results.append(await nxt(relay.LLMRequest(request.headers, content)))
        results[0]["parts"][0]["text"] = "edited"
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
            result = await nemo_relay_llm_middleware(LLMCallContext(messages=[]), downstream)
            assert result.event_ids == frozenset({"first"})
            assert result.response.content == "edited"
        else:
            result = await nemo_relay_tool_middleware(
                ExecutePythonContext(code="original"), downstream
            )
            assert result.result.returned_value == "edited"
        assert result is completed_contexts["first"]
        assert result.params == {"selected": "first"}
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
