# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402
"""Native Relay checks; downstream callbacks here are deliberately synthetic."""

import asyncio
import copy
import math
from uuid import uuid4

import pytest

relay = pytest.importorskip("nemo_relay")

from nooa._relay_codec import (
    LocalValues as Values,
)
from nooa._relay_codec import (
    NooaCodec,
    decode_execution,
    decode_message,
    decode_response,
    encode_execution,
    encode_message,
    encode_response,
    tool_payload,
)
from nooa.events import ExecutionResult
from nooa.llm_types import AssistantReasoning, AssistantText, CacheBoundary, LLMResponse, ToolCall
from nooa.nemo_relay_middleware import nemo_relay_llm_middleware as llm_middleware
from nooa.nemo_relay_middleware import nemo_relay_tool_middleware as tool_middleware
from nooa.runtime.middleware import ExecutePythonContext, LLMCallContext
from nooa.strategies.codeact import _ReturnResultSignal
from nooa.unifiedllm.chat_parts import project_chat_turn
from nooa.unifiedllm.response_parts import project_turn


@pytest.mark.parametrize("change", ["replace", "delete"])
async def test_request_parameters_headers_routing_and_history_ids(change):
    import json

    from pydantic import BaseModel

    from nooa.unifiedllm import CompletionClient, Tool

    class Output(BaseModel):
        answer: int

    def work(value: int) -> int:
        return value

    tools = [Tool(name="work", description="Do work", callable=work)]
    client = CompletionClient("openai/default", api_key="local-client-key")
    ctx = LLMCallContext(
        client=client,
        messages=[{"role": "user", "content": "keep"}, {"role": "user", "content": "remove"}],
        event_ids=frozenset({"keep", "remove"}),
        params={
            "model": "openai/prior-override",
            "extra_headers": {"keep": "old", "remove": "gone"},
            "temperature": 0.2,
            "stop": ["STOP"],
            "tools": tools,
            "output_model": Output,
            "api_key": "operation-secret",
            "api_base": "local-base",
            "base_url": "local-url",
        },
    )

    def edit(name, request, annotated):
        assert annotated is None
        content = request.content
        assert content["model"] == "openai/prior-override"
        assert "operation-secret" not in json.dumps(content)
        assert content["schemas"]["tools"][0]["name"] == "work"
        assert "answer" in content["schemas"]["output"]["properties"]
        content["model"] = "openai/selected"
        content["messages"].pop()
        content["event_ids"] = ["keep"]
        content["params"]["stop"] = Values.json(["NEW"])
        if change == "delete":
            content["params"].pop("temperature")
        else:
            content["params"]["temperature"] = Values.json(0.9)
        return relay.LLMRequestInterceptOutcome(relay.LLMRequest({"keep": "changed"}, content))

    async def downstream(ctx):
        assert ctx.client is client
        assert ctx.params["model"] == "openai/selected"
        assert ctx.params["extra_headers"]["keep"] == "changed"
        assert "remove" not in ctx.params["extra_headers"]
        assert ctx.event_ids == frozenset({"keep"})
        assert ctx.messages == [{"role": "user", "content": "keep"}]
        assert ctx.params["api_key"] == "operation-secret"
        assert ctx.params["api_base"] == "local-base"
        assert ctx.params["base_url"] == "local-url"
        assert ctx.params["tools"] is tools
        assert ctx.params["output_model"] is Output
        assert ctx.params["stop"] == ["NEW"]
        assert ctx.params.get("temperature") == (None if change == "delete" else 0.9)
        ctx.response = LLMResponse(content="done", model_name="openai/selected")
        return ctx

    name = uuid4().hex
    relay.intercepts.register_llm_request(name, 1, False, edit)
    try:
        assert (await llm_middleware(ctx, downstream)).response.model_name == "openai/selected"
    finally:
        relay.intercepts.deregister_llm_request(name)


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


@pytest.fixture(autouse=True)
def isolated_scope():
    with (
        relay.use_scope_stack(relay.create_scope_stack()),
        relay.scope.scope("probe", relay.ScopeType.Agent),
    ):
        yield


@pytest.mark.parametrize("provider", ["anthropic", "gemini", "responses"])
def test_opaque_parts_roundtrip(provider):
    if provider == "anthropic":
        part = AssistantReasoning(
            text="consider",
            native={"thinking_blocks": {"type": "thinking", "signature": "synthetic"}},
        )
        scope = "chat:anthropic:test"
    elif provider == "gemini":
        part = ToolCall(
            id="call",
            name="execute_python",
            arguments='{"code":"1"}',
            native={"inline_thought_signature": "synthetic"},
        )
        scope = "chat:gemini:test"
    else:
        part = AssistantReasoning(
            text="summary",
            native={
                "type": "reasoning",
                "encrypted_content": "synthetic",
                "summary": [{"type": "summary_text", "_text_length": 7}],
            },
        )
        scope = "responses:openai:test"
    turn = LLMResponse(
        parts=(part, AssistantText(text="answer")), replay_scope=scope, finish_reason="tool_calls"
    )
    restored = decode_message(relay.LLMRequest({}, encode_message(turn)).content)
    projector = project_turn if provider == "responses" else project_chat_turn
    assert projector(restored, scope) == projector(turn, scope)
    assert restored is not turn
    assert restored.finish_reason == turn.finish_reason
    assert isinstance(decode_message(encode_message(CacheBoundary())), CacheBoundary)


@pytest.mark.asyncio
async def test_request_edits_reach_callback():
    turn = LLMResponse(parts=(AssistantText(text="old"),))
    ctx = LLMCallContext(messages=[turn])

    def edit(name, request, annotated):
        content = copy.deepcopy(request.content)
        content["messages"][0]["parts"][0]["text"] = "changed"
        content["messages"].insert(0, {"role": "system", "content": "injected"})
        return relay.LLMRequestInterceptOutcome(relay.LLMRequest(request.headers, content))

    async def downstream(ctx):
        assert ctx.messages[0]["content"] == "injected"
        assert ctx.messages[1].content == "changed"
        ctx.response = LLMResponse(content="done")
        return ctx

    name = uuid4().hex
    relay.intercepts.register_llm_request(name, 1, False, edit)
    try:
        assert (await llm_middleware(ctx, downstream)).response.content == "done"
    finally:
        relay.intercepts.deregister_llm_request(name)


@pytest.mark.asyncio
@pytest.mark.parametrize("skip", [False, True])
async def test_llm_relay_return_is_authoritative(skip):
    called = 0

    async def downstream(ctx):
        nonlocal called
        called += 1
        ctx.response = LLMResponse(content="original")
        return ctx

    async def replace(name, request, context, nxt):
        result = (
            {"parts": [{"kind": "text", "text": "replacement"}]} if skip else await nxt(request)
        )
        result["parts"][0]["text"] = "replacement"
        return result

    name = uuid4().hex
    relay.intercepts.register_llm_execution(name, 1, replace)
    try:
        result = await llm_middleware(LLMCallContext(messages=[]), downstream)
        assert result.response.content == "replacement"
        assert called == (0 if skip else 1)
    finally:
        relay.intercepts.deregister_llm_execution(name)


@pytest.mark.asyncio
async def test_relay_selects_first_result_without_undoing_effects():
    calls = []

    async def downstream(ctx):
        calls.append(len(calls) + 1)
        ctx.response = LLMResponse(content=str(calls[-1]))
        return ctx

    async def select_first(name, request, context, nxt):
        first = await nxt(request)
        await nxt(request)
        return first

    name = uuid4().hex
    relay.intercepts.register_llm_execution(name, 1, select_first)
    try:
        result = await llm_middleware(LLMCallContext(messages=[]), downstream)
        assert result.response.content == "1"
        assert calls == [1, 2]
    finally:
        relay.intercepts.deregister_llm_execution(name)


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


@pytest.mark.parametrize("value", [10**100, float("nan"), float("inf"), "\udcff"])
def test_nonportable_scalars_use_local_references(value):
    values = Values()
    payload = relay.ToolExecutionResult(
        encode_execution(ExecutionResult(returned_value=value), values)
    ).result
    restored = decode_execution(payload, values).returned_value
    assert restored is value
    if isinstance(value, float) and math.isnan(value):
        assert math.isnan(restored)


def test_response_runtime_values_and_generation_metadata_survive():
    values = Values()
    parsed = object()
    raw = object()
    response = LLMResponse(
        content="answer",
        parsed=parsed,
        raw_response=raw,
        generation_id="generation",
        dynamic_context="context",
    )
    restored = decode_response(
        relay.LLMRequest({}, encode_response(response, values)).content, values
    )
    assert restored.parsed is parsed
    assert restored.raw_response is raw
    assert restored.generation_id == "generation"
    assert restored.dynamic_context == "context"


@pytest.mark.asyncio
async def test_original_exception_type_visible_to_relay():
    async def downstream(ctx):
        raise FileNotFoundError("original")

    async def catch(name, request, context, nxt):
        try:
            await nxt(request)
        except FileNotFoundError:
            return {"parts": [{"kind": "text", "text": "handled"}]}
        pytest.fail("Expected the callback to fail")

    name = uuid4().hex
    relay.intercepts.register_llm_execution(name, 1, catch)
    try:
        result = await llm_middleware(LLMCallContext(messages=[]), downstream)
        assert result.response.content == "handled"
    finally:
        relay.intercepts.deregister_llm_execution(name)


@pytest.mark.asyncio
async def test_response_codec_uses_canonical_parts():
    events = []
    name = uuid4().hex
    relay.subscribers.register(name, lambda event: events.append(event.to_dict()))

    async def downstream(ctx):
        ctx.response = LLMResponse(
            content="visible",
            model_name="synthetic",
            tool_calls=[ToolCall(id="c1", name="execute_python", arguments='{"code":"1"}')],
        )
        return ctx

    try:
        await llm_middleware(LLMCallContext(messages=[]), downstream)
        await relay.subscribers.flush_async()
        end = next(
            event
            for event in events
            if event.get("category") == "llm" and event.get("scope_category") == "end"
        )
        assert "visible" in str(end["data"])
        assert "execute_python" in str(end["data"])
        assert end["category_profile"]["annotated_response"]["message"] == "visible"
        assert NooaCodec().decode_response(end["data"]) is not None
    finally:
        await relay.subscribers.flush_async()
        relay.subscribers.deregister(name)


@pytest.mark.asyncio
async def test_plain_cancellation_lifecycle():
    entered = asyncio.Event()
    finished = asyncio.Event()

    async def downstream(ctx):
        entered.set()
        try:
            await asyncio.Future()
        finally:
            finished.set()

    task = asyncio.create_task(llm_middleware(LLMCallContext(messages=[]), downstream))
    await asyncio.wait_for(entered.wait(), timeout=5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    await asyncio.wait_for(finished.wait(), timeout=5)
