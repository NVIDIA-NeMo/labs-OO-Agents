# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise CodeAct recovery through the real Chat Completions wire format."""

import pytest

pytest.importorskip("openai")

from nooa import Agent, return_text_as_result, strategy
from nooa.events import Feedback, LLMResponse, TextOnlyReply
from nooa.llm import (
    LLM,
    Capabilities,
    ContextExceeded,
    Output,
    OutputLimit,
    Text,
    counting_usage,
)
from nooa.llm import (
    LLMResponse as CoreLLMResponse,
)
from nooa.llm.adapters.openai_chat import OpenAIChatAdapter, OpenAIChatSettings
from nooa.llm.errors import PrefillRejected
from nooa.strategies.codeact import (
    LENGTH_CONTINUATION_NUDGE,
    OUTPUT_LIMIT_NUDGE,
    CodeActStrategy,
    TextOnlyResponseAction,
)
from tests.llm.adapters.openai_chat_test_helpers import ERRORS, Replay, completion, error

pytestmark = pytest.mark.asyncio


def _agent(*replies, handler=return_text_as_result, url="http://localhost:8000/v1", **options):
    replay = Replay(list(replies))
    settings = OpenAIChatSettings(
        model="local",
        base_url=url,
        api_key_env=None,
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        **options,
    )
    adapter = OpenAIChatAdapter(
        settings, Capabilities(tools=True), http_client=replay.async_client()
    )
    model = LLM(adapter, model=settings.model, endpoint=url)

    class TestAgent(Agent, llm=model):
        @strategy(CodeActStrategy(on_text_only=handler))
        async def task(self) -> str:
            """Answer the question."""
            ...

    return TestAgent(), replay


def _events(agent, kind):
    return [e for e in agent.event_manager.values() if isinstance(e, kind)]


def _ordinary(body):
    assert "continue_final_message" not in body
    assert "add_generation_prompt" not in body
    assert body["chat_template_kwargs"] == {"enable_thinking": False}


def _prefill(body, text):
    assert body["continue_final_message"] is True
    assert body["add_generation_prompt"] is False
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert body["messages"][-1] == {"role": "assistant", "content": text}
    assert LENGTH_CONTINUATION_NUDGE not in str(body["messages"])


async def test_consecutive_cutoffs_join_for_custom_handler_and_replay():
    parts = ["The account number is \n    ", "1234  ", "done."]
    seen = []

    def accept(context):
        seen.append((context.content, context.response.content))
        return TextOnlyResponseAction.return_result(context.content)

    agent, replay = _agent(
        completion(parts[0], finish_reason="length", prompt_tokens=10),
        completion(parts[1], finish_reason="length", prompt_tokens=20),
        completion(parts[2], prompt_tokens=30),
        completion("next"),
        handler=accept,
        assistant_prefill=True,
    )
    answer = "".join(parts)
    with counting_usage() as usage:
        assert await agent.task() == answer
    assert usage.as_dict() == {"input_tokens": 60, "output_tokens": 9}
    assert seen == [(answer, answer)]
    assert [e.content for e in _events(agent, LLMResponse)] == parts
    assert [e.content for e in _events(agent, TextOnlyReply)] == [answer]
    assert not _events(agent, Feedback)
    assert await agent.task() == "next"
    first, second, third, later = replay.bodies
    _ordinary(first)
    _prefill(second, parts[0])
    _prefill(third, parts[0] + parts[1])
    _ordinary(later)
    for body, expected in [(third, parts[0] + parts[1]), (later, answer)]:
        assert [
            m["content"] for m in body["messages"] if m["role"] == "assistant" and m.get("content")
        ] == [expected]


@pytest.mark.parametrize("status", [400, 422])
async def test_rejection_after_one_prefill_falls_back_and_disables_adapter(status):
    agent, replay = _agent(
        completion("A", finish_reason="length"),
        completion("B", finish_reason="length"),
        error(status, "unexpected continue_final_message"),
        completion(None, tool_calls=[_return_call()]),
        completion("D", finish_reason="length"),
        completion(None, tool_calls=[_return_call()]),
        assistant_prefill=True,
    )
    with counting_usage() as usage:
        assert await agent.task() == "ok"
        assert await agent.task() == "ok"
    assert usage.input_tokens == 5 * 19
    assert [e.content for e in _events(agent, Feedback)] == [LENGTH_CONTINUATION_NUDGE] * 2
    _prefill(replay.bodies[2], "AB")
    for body in replay.bodies[3:]:
        _ordinary(body)
    retry = replay.bodies[3]["messages"]
    assert [m["content"] for m in retry if m["role"] == "assistant" and m.get("content")] == ["AB"]
    assert any(
        m["role"] == "user" and LENGTH_CONTINUATION_NUDGE in m["content"][0]["text"] for m in retry
    )


def _return_call():
    return {
        "id": "call_1",
        "type": "function",
        "function": {"name": "return_result", "arguments": '{"result":"ok"}'},
    }


@pytest.mark.parametrize(
    "url",
    [
        "https://api.openai.com/v1",
        "https://openrouter.ai/api/v1",
        "https://integrate.api.nvidia.com/v1",
        "https://generativelanguage.googleapis.com/v1beta/openai",
        "https://api.anthropic.com/v1",
        "https://vllm.example/v1",
        "http://localhost:8000/v1",
    ],
)
async def test_no_implicit_opt_in(url):
    agent, replay = _agent(
        completion("partial", finish_reason="length"),
        completion(None, tool_calls=[_return_call()]),
        url=url,
    )
    assert await agent.task() == "ok"
    _ordinary(replay.bodies[1])
    assert [e.content for e in _events(agent, Feedback)] == [LENGTH_CONTINUATION_NUDGE]


@pytest.mark.parametrize("call", [True, False])
async def test_cut_off_call_or_reasoning_still_nudges(call):
    partial = (
        completion("partial", tool_calls=[_return_call()], finish_reason="length")
        if call
        else completion(None, reasoning_content="thinking", finish_reason="length")
    )
    agent, replay = _agent(partial, completion("done"), assistant_prefill=True)
    assert await agent.task() == "done"
    _ordinary(replay.bodies[1])
    assert [e.content for e in _events(agent, Feedback)] == [
        OUTPUT_LIMIT_NUDGE if call else LENGTH_CONTINUATION_NUDGE
    ]


async def test_context_overflow_does_not_disable_prefill():
    agent, replay = _agent(
        completion("first", finish_reason="length"),
        ERRORS[ContextExceeded],
        completion("second ", finish_reason="length"),
        completion("answer"),
        assistant_prefill=True,
    )
    with pytest.raises(ContextExceeded):
        await agent.task()
    _prefill(replay.bodies[1], "first")
    assert not _events(agent, Feedback)
    assert await agent.task() == "second answer"
    _prefill(replay.bodies[-1], "second ")


async def test_explicit_cache_keeps_the_open_turn_as_plain_text():
    agent, replay = _agent(
        completion("start  ", finish_reason="length"),
        completion("end"),
        assistant_prefill=True,
        prompt_cache_options={"mode": "explicit"},
    )
    assert await agent.task() == "start  end"
    _prefill(replay.bodies[1], "start  ")


async def test_short_circuited_middleware_response_is_not_marked_as_continuation():
    agent, replay = _agent(
        completion("part 1 ", finish_reason="length"),
        completion("next"),
        assistant_prefill=True,
    )

    async def short_circuit(ctx, nxt):
        if ctx.request.assistant_prefill:
            ctx.response = CoreLLMResponse(
                output=Output(parts=(Text(text="synthetic"),)), model_name="local"
            )
            return ctx
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", short_circuit)
    await agent.task()
    responses = _events(agent, LLMResponse)
    assert [r.content for r in responses] == ["part 1 ", "synthetic"]
    assert "continues_previous" not in responses[1].metadata

    assert await agent.task() == "next"
    assert len(replay.bodies) == 2
    assistant_texts = [
        m["content"]
        for m in replay.bodies[-1]["messages"]
        if m["role"] == "assistant" and m.get("content")
    ]
    assert assistant_texts == ["part 1 ", "synthetic"]


async def test_short_circuited_middleware_cutoff_is_not_marked_as_continuation():
    agent, replay = _agent(
        completion("part 1 ", finish_reason="length"),
        completion(None, tool_calls=[_return_call()]),
        assistant_prefill=True,
    )

    async def short_circuit_cutoff(ctx, nxt):
        if ctx.request.assistant_prefill:
            raise OutputLimit(
                "synthetic cut-off",
                partial=CoreLLMResponse(
                    output=Output(parts=(Text(text="synthetic partial"),)), model_name="local"
                ),
            )
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", short_circuit_cutoff)
    assert await agent.task() == "ok"
    responses = _events(agent, LLMResponse)
    assert [r.content for r in responses[:2]] == ["part 1 ", "synthetic partial"]
    assert "continues_previous" not in responses[1].metadata
    assert "continues_previous" not in responses[2].metadata
    assistant_texts = [
        m["content"]
        for m in replay.bodies[-1]["messages"]
        if m["role"] == "assistant" and m.get("content")
    ]
    assert assistant_texts == ["part 1 ", "synthetic partial"]


async def test_passthrough_middleware_marks_continuation_and_cutoff():
    agent, _ = _agent(
        completion("A", finish_reason="length"),
        completion("B", finish_reason="length"),
        completion("C"),
        assistant_prefill=True,
    )

    async def passthrough(ctx, nxt):
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", passthrough)
    assert await agent.task() == "ABC"
    responses = _events(agent, LLMResponse)
    assert [r.content for r in responses] == ["A", "B", "C"]
    assert "continues_previous" not in responses[0].metadata
    assert responses[1].metadata.get("continues_previous") is True
    assert responses[2].metadata.get("continues_previous") is True


async def test_middleware_catching_prefill_rejected_is_not_marked_as_continuation():
    agent, replay = _agent(
        completion("part 1 ", finish_reason="length"),
        error(400, "unexpected continue_final_message"),
        completion("next"),
        assistant_prefill=True,
    )

    async def catch_rejection(ctx, nxt):
        try:
            return await nxt(ctx)
        except PrefillRejected:
            ctx.response = CoreLLMResponse(
                output=Output(parts=(Text(text="fallback"),)), model_name="local"
            )
            return ctx

    agent.event_manager.intercept("llm_call", catch_rejection)
    await agent.task()
    responses = _events(agent, LLMResponse)
    assert [r.content for r in responses] == ["part 1 ", "fallback"]
    assert "continues_previous" not in responses[1].metadata

    assert await agent.task() == "next"
    assistant_texts = [
        m["content"]
        for m in replay.bodies[-1]["messages"]
        if m["role"] == "assistant" and m.get("content")
    ]
    assert assistant_texts == ["part 1 ", "fallback"]
