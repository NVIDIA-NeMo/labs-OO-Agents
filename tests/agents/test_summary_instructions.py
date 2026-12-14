# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``summary_instructions`` reaches both summary request paths and changes nothing else."""

import inspect
import json
import re
from unittest.mock import AsyncMock

import httpx
import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.agents.summarization import _summary_instruction
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import Message
from nooa.interactive import SummarizationConfig, apply_model_limits, install_summarizer
from nooa.runtime.middleware import LLMCallContext
from nooa.unifiedllm import (
    CompletionClient,
    FakeLLMClient,
    LLMResponse,
    LLMUsage,
    ResponsesClient,
    ToolCall,
)
from nooa.unifiedllm.unifiedllm import _ClientHttp
from tests.integration.test_cache_resume_live import _render

# The standalone path's task: TokenBudgetSummarizer.summarize's docstring, as Predict sends it.
BUILT_IN_STANDALONE_TASK = "# Your task\n" + re.sub(
    r"(?m)^ +", "", inspect.cleandoc(TokenBudgetSummarizer.summarize.__doc__ or "")
)
CUSTOM = "Keep every rule learned so far and every attempt that failed."
PARENT_MESSAGES = [{"role": "user", "content": "PARENT PROMPT"}]
PARENT_PARAMS = {"prompt_cache_key": "parent-shard", "temperature": 0.5}
PARENT_REPLY = LLMResponse(content="parent", usage=LLMUsage(input_tokens=1000))
TOOLS = [{"type": "function", "name": "python_cell"}]
WORK_CELL = LLMResponse(
    tool_calls=[ToolCall(id="c", name="python_cell", arguments=json.dumps({"code": "print(1)"}))]
)


def install(**config):
    agent = Agent(llm=FakeLLMClient())
    for i in range(4):
        agent.event_manager.add(Message(content=f"STORED FACT {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1, **config)
    )
    return agent, summarizer


async def run_summary(
    agent, client, *, cached, parent_calls_client=False, messages=None, params=PARENT_PARAMS
):
    """Send one over-budget parent request; the summary reuses it only when ``cached``."""
    ctx = LLMCallContext(
        agent=agent,
        runtime=agent.runtime,
        client=client,
        messages=list(PARENT_MESSAGES if messages is None else messages),
        params=dict(params),
        event_ids=(
            frozenset(event.id for event in agent.event_manager.values()) if cached else frozenset()
        ),
    )

    async def dispatch(request):
        if parent_calls_client:
            request.response = await request.client.acall(request.messages, **request.params)
        else:
            request.response = PARENT_REPLY
        return request

    await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
    summarizer = agent._summarizers[0]
    await summarizer._pending_task
    return summarizer


def reply(cached, text="summary"):
    """A summary reply as each path parses it: plain text, or Predict's JSON."""
    return LLMResponse(content=text if cached else f'{{"value":"{text}"}}')


def built_in_cached_instruction(summarizer, client, params=PARENT_PARAMS):
    """The built-in instruction of a reused request for events 1 to 3, with its token budget."""
    budget = summarizer._summary_budget_tokens(client, params)
    return _summary_instruction("1", "3", budget, summarizer.config.quote_max_chars)


def contents(messages):
    return [message["content"] for message in messages]


def schema(model):
    return None if model is None else model.model_json_schema()


def tool_schemas(tools):
    if tools is None:
        return None
    return [(tool.name, tool.description, schema(tool.parameters_model)) for tool in tools]


@pytest.mark.parametrize("config", [{}, {"summary_instructions": " \n "}])
async def test_default_cached_request_is_unchanged(config):
    agent, summarizer = install(**config)
    client = FakeLLMClient([reply(True)])
    client.acall = AsyncMock(wraps=client.acall)
    await run_summary(agent, client, cached=True)
    messages = client.acall.call_args.args[0]
    built_in = built_in_cached_instruction(summarizer, client)
    assert messages == [*PARENT_MESSAGES, {"role": "user", "content": built_in}]
    assert client.acall.call_args.kwargs == {**PARENT_PARAMS, "output_model": None}
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


async def test_default_standalone_request_is_the_built_in_one():
    agent, _ = install()
    client = FakeLLMClient([reply(False)])
    await run_summary(agent, client, cached=False)
    (call,) = client.calls
    # Python 3.12 keeps the docstring's indentation; 3.13 removes it.
    assert BUILT_IN_STANDALONE_TASK in re.sub(r"(?m)^ +", "", call.messages[1]["content"])
    assert call.messages[-1]["content"].startswith("[live context snapshot")
    await agent.aclose()


@pytest.mark.parametrize("text,added", [(CUSTOM, [CUSTOM]), (" \n ", [])])
async def test_standalone_request_only_adds_the_instructions(text, added):
    plain_agent, _ = install()
    plain = FakeLLMClient([reply(False)])
    await run_summary(plain_agent, plain, cached=False)
    custom_agent, summarizer = install(summary_instructions=text)
    custom = FakeLLMClient([reply(False)])
    await run_summary(custom_agent, custom, cached=False)
    (plain_call,), (custom_call,) = plain.calls, custom.calls
    extra = [{"role": "user", "content": item} for item in added]
    assert list(custom_call.messages) == [*plain_call.messages, *extra]
    assert tool_schemas(custom_call.tools) == tool_schemas(plain_call.tools)
    assert plain_call.output_model is not None
    assert schema(custom_call.output_model) == schema(plain_call.output_model)
    sent = {key: value for key, value in custom_call.kwargs.items() if key != "prompt_cache_key"}
    assert sent == {
        key: value for key, value in plain_call.kwargs.items() if key != "prompt_cache_key"
    }
    assert summarizer._pending_summary == "summary"
    await plain_agent.aclose()
    await custom_agent.aclose()


async def test_custom_instructions_follow_the_built_in_cached_instruction():
    agent, summarizer = install(summary_instructions=CUSTOM)
    client = FakeLLMClient([reply(True)])
    client.acall = AsyncMock(wraps=client.acall)
    await run_summary(agent, client, cached=True)
    assert client.acall.call_args.args[0] == [
        *PARENT_MESSAGES,
        {"role": "user", "content": built_in_cached_instruction(summarizer, client)},
        {"role": "user", "content": CUSTOM},
    ]
    assert client.acall.call_args.kwargs == {**PARENT_PARAMS, "output_model": None}
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


async def test_direct_summarize_call_gets_the_instructions():
    client = FakeLLMClient([reply(False)])
    agent = Agent(llm=client)
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(summary_instructions=CUSTOM)
    )
    assert await summarizer.summarize("History to compact", 100) == "summary"
    (call,) = client.calls
    assert contents(call.messages)[-1] == CUSTOM
    assert contents(call.messages).count(CUSTOM) == 1
    await agent.aclose()


async def test_instructions_are_sent_once_in_each_request_of_a_retry():
    """Predict asks again after a reply it cannot read; each request has the text once."""
    agent, summarizer = install(summary_instructions=CUSTOM)
    client = FakeLLMClient([LLMResponse(content="not json"), reply(False)])
    await run_summary(agent, client, cached=False)
    assert [contents(call.messages).count(CUSTOM) for call in client.calls] == [1, 1]
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


@pytest.mark.parametrize("tools_off", [False, True])
async def test_each_reused_request_of_a_summary_has_the_instructions_once(tools_off):
    """A work-cell answer is asked again with tool_choice "none"; once that kept the cache,
    summaries start with it. Every such request ends with the same two instructions."""
    agent, summarizer = install(summary_instructions=CUSTOM)
    summarizer._summary_tools_off = tools_off
    replies = [reply(True)] if tools_off else [WORK_CELL, reply(True)]
    client = FakeLLMClient()
    client.acall = AsyncMock(side_effect=replies)
    params = {**PARENT_PARAMS, "tools": TOOLS, "tool_choice": "auto"}
    await run_summary(agent, client, cached=True, params=params)
    expected = [
        *PARENT_MESSAGES,
        {"role": "user", "content": built_in_cached_instruction(summarizer, client, params)},
        {"role": "user", "content": CUSTOM},
    ]
    calls = client.acall.call_args_list
    assert [call.args[0] for call in calls] == [expected] * len(replies)
    assert [call.kwargs["tool_choice"] for call in calls] == (
        ["none"] if tools_off else ["auto", "none"]
    )
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


def text_of(content):
    """The text of one message's content: a string, or a list of text parts."""
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


def mock_transport(monkeypatch, respond):
    """Send the real clients' requests to ``respond``; no network."""
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(
        _ClientHttp, "_httpx_hardening", staticmethod(lambda: {"transport": transport})
    )

    def no_network(*args, **kwargs):
        raise AssertionError("Unexpected network")

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", no_network)


WIRE_REPLIES = {
    "openai": {
        "id": "resp",
        "created_at": 0,
        "model": "test-model",
        "status": "completed",
        "output": [
            {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [{"type": "output_text", "text": "summary", "annotations": []}],
            }
        ],
        "usage": {"input_tokens": 1000, "output_tokens": 5, "total_tokens": 1005},
    },
    "anthropic": {
        "id": "msg",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "summary"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 1000, "output_tokens": 5},
    },
    "chat": {
        "id": "chat",
        "object": "chat.completion",
        "created": 0,
        "model": "test-model",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "summary"},
                "finish_reason": "stop",
            }
        ],
        "usage": {"prompt_tokens": 1000, "completion_tokens": 5, "total_tokens": 1005},
    },
}


@pytest.mark.parametrize("family", ["openai", "anthropic", "chat"])
async def test_reused_request_on_the_wire_keeps_the_parent_prefix(family, monkeypatch):
    """The reused request adds the built-in and the custom instruction, and nothing else."""
    bodies = []

    def respond(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json=WIRE_REPLIES[family])

    mock_transport(monkeypatch, respond)
    if family == "openai":
        client = ResponsesClient(
            "openai/test-model",
            api_key="test",
            api_base="https://example.test/v1",
            cache_breakpoint="openai",
            max_tokens=8192,
        )
    elif family == "anthropic":
        client = CompletionClient(
            "anthropic/claude-sonnet-4-5",
            api_key="test",
            api_base="https://example.test",
            cache_breakpoint="anthropic",
            thinking={"type": "enabled", "budget_tokens": 1024},
            max_tokens=4096,
        )
    else:
        client = CompletionClient(
            "openai/test-model", api_key="test", api_base="https://example.test/v1", max_tokens=8192
        )
    async with client:
        agent, summarizer = install(summary_instructions=CUSTOM)
        messages = None
        if family != "chat":
            messages = _render(family, agent.event_manager.values(), "fixed rules", "live=1")
        await run_summary(agent, client, cached=True, parent_calls_client=True, messages=messages)
        assert summarizer._pending_summary == "summary"
        await agent.aclose()
    parent, summary = bodies
    key = "input" if family == "openai" else "messages"
    # Every other field, the reply limit, the cache key and the cache marks included, is the parent's.
    assert {k: v for k, v in summary.items() if k != key} == {
        k: v for k, v in parent.items() if k != key
    }
    sent = summary[key]
    if family == "anthropic":
        # Anthropic joins the two instructions to the parent's last user message.
        *rest, last = sent
        sent = [*rest, {**last, "content": last["content"][:-2]}]
        added = last["content"][-2:]
    else:
        sent, added = sent[:-2], sent[-2:]
    assert sent == parent[key]
    added_texts = [
        part["text"] if family == "anthropic" else text_of(part["content"]) for part in added
    ]
    assert added_texts == [built_in_cached_instruction(summarizer, client), CUSTOM]
    if family == "openai":
        assert summary["prompt_cache_key"] == "parent-shard"
    if family == "anthropic":
        assert "cache_control" in json.dumps(parent[key])


def test_field_defaults_to_unset_and_merges():
    assert TokenBudgetConfig().summary_instructions is None
    assert SummarizationConfig().summary_instructions is None
    merged = TokenBudgetConfig(target_chars=500).merge_with(
        TokenBudgetConfig(summary_instructions=CUSTOM)
    )
    assert (merged.target_chars, merged.summary_instructions) == (500, CUSTOM)


def test_install_summarizer_passes_the_field_through_model_limit_updates():
    agent = Agent(llm=FakeLLMClient())
    install_summarizer(SummarizationConfig(summary_instructions=CUSTOM), agent)
    apply_model_limits(agent)
    (summarizer,) = agent._summarizers
    assert summarizer.config.summary_instructions == CUSTOM

    default_agent = Agent(llm=FakeLLMClient())
    install_summarizer(SummarizationConfig(), default_agent)
    (default,) = default_agent._summarizers
    assert default.config.summary_instructions is None
