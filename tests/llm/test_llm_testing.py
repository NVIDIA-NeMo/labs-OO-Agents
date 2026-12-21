# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for ``nooa.llm.testing``: the scripted fake adapter and ``fake_llm``."""

from __future__ import annotations

import pytest
from pydantic import BaseModel

from nooa.llm import (
    LLM,
    BadRequest,
    Capabilities,
    ContextExceeded,
    Input,
    InvalidOutput,
    LLMAdapter,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    OutputLimit,
    RateLimited,
    Reasoning,
    Refused,
    RetrySettings,
    Text,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.llm.testing import (
    FAKE_CAPABILITIES,
    FakeAdapter,
    FakeExhausted,
    fake_llm,
    reasoning_reply,
    tool_reply,
)
from nooa.media import Image

PNG = Image.from_bytes(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    ),
    media_type="image/png",
)


def ask(text: str = "hi", **kwargs) -> LLMRequest:
    return LLMRequest(turns=[Input(parts=[text])], **kwargs)


class Args(BaseModel):
    q: str


LOOKUP = Tool(name="lookup", description="Look up", parameters_model=Args)


@pytest.fixture(params=["async", "sync"])
def call(request):
    """Call an LLM through ``acall`` or ``call``."""

    async def run(llm: LLM, req: LLMRequest) -> LLMResponse:
        if request.param == "async":
            return await llm.acall(req)
        return llm.call(req)

    return run


def test_fake_adapter_is_an_adapter():
    assert isinstance(FakeAdapter(), LLMAdapter)
    llm = fake_llm()
    assert isinstance(llm, LLM)
    assert llm.model == "fake-model"
    assert llm.capabilities == FAKE_CAPABILITIES
    assert llm.max_output_tokens is None
    assert fake_llm(max_output_tokens=512).max_output_tokens == 512


async def test_text_and_output_items(call):
    calls = Output(parts=(ToolCall(id="c1", name="lookup", arguments='{"q": "x"}'),))
    llm = fake_llm("hello", calls)
    first = await call(llm, ask())
    assert first.output.parts == (Text(text="hello"),)
    assert first.output.replay_scope == "nooa.llm.testing.FakeAdapter|default|fake-model"
    assert first.model_name == "fake-model"
    second = await call(llm, ask(tools=[LOOKUP]))
    assert second.output.parts == calls.parts


async def test_records_each_request_after_the_history_rule(call):
    text_only = Capabilities()
    llm = fake_llm("a", "b", capabilities=text_only)
    await call(llm, ask("one"))
    await call(llm, LLMRequest(turns=[Input(parts=["look", PNG])]))
    assert len(llm.requests) == 2
    assert llm.requests[0].turns[0].parts == ("one",)
    # the image was masked for a text-only model before the adapter saw it
    assert not any(isinstance(p, Image) for p in llm.requests[1].turns[0].parts)
    assert llm.requests is llm.fake.requests


async def test_response_item_is_returned_with_the_llms_scope(call):
    response = LLMResponse(
        output=Output(
            parts=(Reasoning(text="think", native={"sig": "x"}), Text(text="ok")),
            replay_scope="another",
        ),
        usage=LLMUsage(input_tokens=3, output_tokens=1),
        model_name="other",
    )
    llm = fake_llm(response, endpoint="https://a.example/v1")
    got = await call(llm, ask())
    assert got.output.parts == response.output.parts
    assert got.output.replay_scope == "nooa.llm.testing.FakeAdapter|https://a.example/v1|fake-model"
    assert got.usage == response.usage


async def test_failures_are_raised_and_retried_without_waiting(call):
    llm = fake_llm(RateLimited("busy", retry_after=30), "done")
    got = await call(llm, ask())
    assert got.output.parts == (Text(text="done"),)
    assert len(llm.requests) == 2

    no_retry = fake_llm(ContextExceeded("too long"), "unused")
    with pytest.raises(ContextExceeded):
        await call(no_retry, ask())
    assert no_retry.fake.remaining == 1


async def test_output_limit_and_refused_are_raised_with_their_partial(call):
    partial = LLMResponse(output=Output(parts=(Text(text="half"),)), model_name="fake-model")
    llm = fake_llm(OutputLimit("cut off", partial=partial), Refused("no", reason="filter"), "x")
    with pytest.raises(OutputLimit) as cut:
        await call(llm, ask())
    assert cut.value.partial is not None
    assert cut.value.partial.output.parts == (Text(text="half"),)
    assert (
        cut.value.partial.output.replay_scope == "nooa.llm.testing.FakeAdapter|default|fake-model"
    )
    with pytest.raises(Refused, match="no"):
        await call(llm, ask())
    assert llm.fake.remaining == 1


async def test_retry_settings_are_respected(call):
    llm = fake_llm(
        RateLimited("busy"),
        "late",
        retry=RetrySettings(max_retries=0, rate_limit_extra_retries=0),
    )
    with pytest.raises(RateLimited):
        await call(llm, ask())


async def test_callable_item_sees_the_request(call):
    def echo(request: LLMRequest) -> str:
        return f"got {request.turns[-1].parts[0]}"

    llm = fake_llm(echo)
    got = await call(llm, ask("ping"))
    assert got.output.parts == (Text(text="got ping"),)


async def test_strict_exhaustion_raises(call):
    llm = fake_llm("only")
    await call(llm, ask())
    with pytest.raises(FakeExhausted, match="no scripted reply for call 2"):
        await call(llm, ask())
    assert isinstance(FakeExhausted("x"), BadRequest)


async def test_lenient_exhaustion_answers_empty_text(call):
    llm = fake_llm(strict=False)
    got = await call(llm, ask())
    assert got.output.parts == (Text(text=""),)


async def test_output_type_is_parsed(call):
    class Answer(BaseModel):
        value: int

    llm = fake_llm('{"value": 4}', "not json")
    got = await call(llm, ask(output_type=Answer))
    assert got.parsed == Answer(value=4)
    with pytest.raises(InvalidOutput, match="does not fit Answer") as caught:
        await call(llm, ask(output_type=Answer))
    partial = caught.value.partial
    assert partial is not None and partial.output.parts == (Text(text="not json"),)
    assert partial.parsed is None and caught.value.validation_error


async def test_tool_call_reply_is_not_parsed(call):
    class Answer(BaseModel):
        value: int

    reply = Output(parts=(ToolCall(id="c1", name="lookup", arguments="{}"),))
    llm = fake_llm(reply)
    got = await call(llm, ask(tools=[LOOKUP], output_type=Answer))
    assert got.parsed is None


async def test_tools_on_a_model_without_tools_fail_before_sending(call):
    llm = fake_llm("x", capabilities=Capabilities())
    with pytest.raises(BadRequest, match="can't use tools"):
        await call(llm, ask(tools=[LOOKUP]))
    assert llm.requests == []


async def test_usage(call):
    llm = fake_llm("x", usage=LLMUsage(input_tokens=5, output_tokens=2))
    got = await call(llm, ask())
    assert got.usage == LLMUsage(input_tokens=5, output_tokens=2)


async def test_extend_and_tool_results(call):
    llm = fake_llm()
    llm.fake.extend(["later"])
    request = LLMRequest(
        turns=[
            Input(parts=["go"]),
            Output(parts=(ToolCall(id="c1", name="lookup", arguments="{}"),)),
            Input(parts=[ToolResult(tool_call_id="c1", content="found")]),
        ],
        tools=[LOOKUP],
    )
    got = await call(llm, request)
    assert got.output.parts == (Text(text="later"),)
    assert llm.requests[0].turns[-1].parts[0].content == "found"


def test_bad_script_item():
    llm = fake_llm(42)  # type: ignore[arg-type]
    with pytest.raises(BadRequest, match="script item"):
        llm.call(ask())


async def test_stored_turn_is_answered_as_stored(call):
    from nooa.llm_types import LLMResponse as StoredTurn
    from nooa.llm_types import LLMUsage as StoredUsage

    class Answer(BaseModel):
        value: int

    raw = object()
    stored = StoredTurn(
        raw_response=raw,
        content="not json",
        parsed=Answer(value=7),
        usage=StoredUsage(input_tokens=3, output_tokens=1),
        model_name="stored-model",
    )
    llm = fake_llm(stored)
    got = await call(llm, ask(output_type=Answer))
    assert got.output.parts == (Text(text="not json"),)
    assert got.output.replay_scope == "nooa.llm.testing.FakeAdapter|default|fake-model"
    assert got.parsed == Answer(value=7)
    # The stored usage's counts are copied as stored (its defaults are 0).
    assert got.usage == LLMUsage(
        input_tokens=3,
        output_tokens=1,
        cached_input_tokens=0,
        cache_write_input_tokens=0,
        reasoning_tokens=0,
    )
    assert got.model_name == "stored-model"
    assert got.raw_response is raw


async def test_stored_turn_keeps_tool_calls(call):
    from nooa.llm_types import LLMResponse as StoredTurn

    stored = StoredTurn(
        raw_response=None,
        content="",
        tool_calls=[ToolCall(id="c1", name="lookup", arguments='{"q": "x"}')],
        finish_reason="tool_calls",
    )
    got = await call(fake_llm(stored), ask(tools=[LOOKUP]))
    calls = [part for part in got.output.parts if isinstance(part, ToolCall)]
    assert calls == [ToolCall(id="c1", name="lookup", arguments='{"q": "x"}')]
    assert got.model_name == "fake-model"


async def test_cut_off_stored_turn_raises_output_limit(call):
    from nooa.llm_types import LLMResponse as StoredTurn

    stored = StoredTurn(raw_response=None, content="half an ans", finish_reason="length")
    with pytest.raises(OutputLimit) as caught:
        await call(fake_llm(stored), ask())
    assert caught.value.partial is not None
    assert caught.value.partial.output.parts == (Text(text="half an ans"),)


async def test_tool_reply_and_reasoning_reply(call):
    llm = fake_llm(
        tool_reply("lookup", {"q": "x"}),
        tool_reply("lookup", '{"q": "y"}', text="checking", call_id="c9"),
        reasoning_reply("thinking", "answer"),
    )
    first = await call(llm, ask(tools=[LOOKUP]))
    assert first.output.parts == (
        ToolCall(id="call_fake_123", name="lookup", arguments='{"q": "x"}'),
    )
    second = await call(llm, ask(tools=[LOOKUP]))
    assert second.output.parts == (
        Text(text="checking"),
        ToolCall(id="c9", name="lookup", arguments='{"q": "y"}'),
    )
    third = await call(llm, ask())
    assert third.output.parts == (Reasoning(text="thinking"), Text(text="answer"))


def test_max_output_tokens_is_reported():
    assert fake_llm(max_output_tokens=321).max_output_tokens == 321
