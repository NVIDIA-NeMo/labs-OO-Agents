# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``summary_instructions`` reaches both summary request paths and changes nothing else."""

import inspect
import json
import re

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.agents.summarization import _summary_instruction
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.events import Message
from nooa.interactive import SummarizationConfig, apply_model_limits, install_summarizer
from nooa.llm import (
    LLM,
    CacheBoundary,
    Capabilities,
    Input,
    Instructions,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Text,
    Tool,
    ToolCall,
)
from nooa.llm.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    AnthropicMessagesSettings,
    ThinkingSettings,
)
from nooa.llm.adapters.openai_chat import OpenAIChatAdapter, OpenAIChatSettings
from nooa.llm.adapters.openai_responses import OpenAIResponsesAdapter, OpenAIResponsesSettings
from nooa.llm.testing import fake_llm
from nooa.runtime.middleware import LLMCallContext
from tests.llm.adapters.anthropic_messages_test_helpers import Replay as AnthropicReplay
from tests.llm.adapters.openai_chat_test_helpers import Replay as ChatReplay
from tests.llm.adapters.openai_responses_test_helpers import Replay as OpenAIReplay

# The standalone path's task: TokenBudgetSummarizer.summarize's docstring, as Predict sends it.
BUILT_IN_STANDALONE_TASK = "# Your task\n" + re.sub(
    r"(?m)^ +", "", inspect.cleandoc(TokenBudgetSummarizer.summarize.__doc__ or "")
)
CUSTOM = "Keep every rule learned so far and every attempt that failed."
PARENT_TURNS = (Input(parts=("PARENT PROMPT",)),)


def python_cell(code: str) -> str:
    """Run code."""
    return code


TOOLS = (Tool.from_callable(python_cell),)
PARENT_REPLY = LLMResponse(
    output=Output(parts=(Text(text="parent"),)),
    usage=LLMUsage(input_tokens=1000, output_tokens=1),
    model_name="fake",
)
WORK_CELL = LLMResponse(
    output=Output(
        parts=(ToolCall(id="c", name="python_cell", arguments=json.dumps({"code": "print(1)"})),)
    ),
    usage=LLMUsage(input_tokens=1000, output_tokens=1),
    model_name="fake",
)


def install(**config):
    agent = Agent(llm=fake_llm())
    for i in range(4):
        agent.event_manager.add(Message(content=f"STORED FACT {i}"))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1, **config)
    )
    return agent, summarizer


async def run_summary(agent, client, *, cached, parent_calls_client=False, request=None):
    """Send one over-budget parent request; the summary reuses it only when ``cached``."""
    ctx = LLMCallContext(
        agent=agent,
        runtime=agent.runtime,
        client=client,
        request=LLMRequest(turns=PARENT_TURNS) if request is None else request,
        event_ids=(
            frozenset(event.id for event in agent.event_manager.values()) if cached else frozenset()
        ),
    )

    async def dispatch(call):
        if parent_calls_client:
            call.response = await call.client.acall(call.request)
        else:
            call.response = PARENT_REPLY
        return call

    await agent.event_manager.run_middleware("llm_call", ctx, dispatch)
    summarizer = agent._summarizers[0]
    await summarizer._pending_task
    return summarizer, ctx.request


def reply(cached, text="summary"):
    """A summary reply as each path parses it: plain text, or Predict's JSON."""
    return text if cached else f'{{"value":"{text}"}}'


def built_in_cached_instruction(summarizer, client):
    """The built-in instruction of a reused request for events 1 to 3, with its token budget."""
    budget = summarizer._summary_budget_tokens(client)
    return _summary_instruction("1", "3", budget, summarizer.config.quote_max_chars)


def text_of_turn(turn):
    """The text of one turn: its string or Text parts joined."""
    if isinstance(turn, Instructions):
        return turn.text
    return "".join(
        part if isinstance(part, str) else part.text
        for part in getattr(turn, "parts", ())
        if isinstance(part, str | Text)
    )


def contents(request):
    return [text_of_turn(turn) for turn in request.turns if not isinstance(turn, CacheBoundary)]


def schema(model):
    return None if model is None else model.model_json_schema()


def tool_schemas(tools):
    return [(tool.name, tool.description, schema(tool.parameters_model)) for tool in tools]


def without_turns(request):
    return request.model_copy(update={"turns": ()})


@pytest.mark.parametrize("config", [{}, {"summary_instructions": " \n "}])
async def test_default_cached_request_is_unchanged(config):
    agent, summarizer = install(**config)
    client = fake_llm(reply(True))
    _, parent = await run_summary(agent, client, cached=True)
    (sent,) = client.requests
    built_in = built_in_cached_instruction(summarizer, client)
    assert sent.turns == (*PARENT_TURNS, Input(parts=(built_in,)))
    assert without_turns(sent) == without_turns(parent)
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


async def test_default_standalone_request_is_the_built_in_one():
    agent, _ = install()
    client = fake_llm(reply(False))
    await run_summary(agent, client, cached=False)
    (sent,) = client.requests
    texts = contents(sent)
    # Python 3.12 keeps the docstring's indentation; 3.13 removes it.
    assert any(BUILT_IN_STANDALONE_TASK in re.sub(r"(?m)^ +", "", text) for text in texts)
    assert texts[-1].startswith("[live context snapshot")
    await agent.aclose()


@pytest.mark.parametrize("text,added", [(CUSTOM, [CUSTOM]), (" \n ", [])])
async def test_standalone_request_only_adds_the_instructions(text, added):
    plain_agent, _ = install()
    plain = fake_llm(reply(False))
    await run_summary(plain_agent, plain, cached=False)
    custom_agent, summarizer = install(summary_instructions=text)
    custom = fake_llm(reply(False))
    await run_summary(custom_agent, custom, cached=False)
    (plain_sent,), (custom_sent,) = plain.requests, custom.requests
    extra = tuple(Input(parts=(item,)) for item in added)
    assert custom_sent.turns == (*plain_sent.turns, *extra)
    assert tool_schemas(custom_sent.tools) == tool_schemas(plain_sent.tools)
    assert custom_sent.tool_use == plain_sent.tool_use
    assert plain_sent.output_type is not None
    assert schema(custom_sent.output_type) == schema(plain_sent.output_type)
    assert summarizer._pending_summary == "summary"
    await plain_agent.aclose()
    await custom_agent.aclose()


async def test_custom_instructions_follow_the_built_in_cached_instruction():
    agent, summarizer = install(summary_instructions=CUSTOM)
    client = fake_llm(reply(True))
    _, parent = await run_summary(agent, client, cached=True)
    (sent,) = client.requests
    assert sent.turns == (
        *PARENT_TURNS,
        Input(parts=(built_in_cached_instruction(summarizer, client),)),
        Input(parts=(CUSTOM,)),
    )
    assert without_turns(sent) == without_turns(parent)
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


async def test_direct_summarize_call_gets_the_instructions():
    client = fake_llm(reply(False))
    agent = Agent(llm=client)
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(summary_instructions=CUSTOM)
    )
    assert await summarizer.summarize("History to compact", 100) == "summary"
    (sent,) = client.requests
    assert contents(sent)[-1] == CUSTOM
    assert contents(sent).count(CUSTOM) == 1
    await agent.aclose()


async def test_instructions_are_sent_once_in_each_request_of_a_retry():
    """Predict asks again after a reply it cannot read; each request has the text once."""
    agent, summarizer = install(summary_instructions=CUSTOM)
    unreadable = LLMResponse(output=Output(parts=(Text(text="not json"),)), model_name="fake")
    client = fake_llm(unreadable, reply(False))
    await run_summary(agent, client, cached=False)
    assert [contents(sent).count(CUSTOM) for sent in client.requests] == [1, 1]
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


@pytest.mark.parametrize("tools_off", [False, True])
async def test_each_reused_request_of_a_summary_has_the_instructions_once(tools_off):
    """A work-cell answer is asked again with tool_use "must_not"; once that kept the cache,
    summaries start with it. Every such request ends with the same two instructions."""
    agent, summarizer = install(summary_instructions=CUSTOM)
    summarizer._summary_tools_off = tools_off
    replies = [reply(True)] if tools_off else [WORK_CELL, reply(True)]
    client = fake_llm(*replies)
    request = LLMRequest(turns=PARENT_TURNS, tools=TOOLS)
    await run_summary(agent, client, cached=True, request=request)
    expected = (
        *PARENT_TURNS,
        Input(parts=(built_in_cached_instruction(summarizer, client),)),
        Input(parts=(CUSTOM,)),
    )
    assert [sent.turns for sent in client.requests] == [expected] * len(replies)
    assert [sent.tool_use for sent in client.requests] == (
        ["must_not"] if tools_off else ["may", "must_not"]
    )
    assert summarizer._pending_summary == "summary"
    await agent.aclose()


def text_of(content):
    """The text of one message's content: a string, or a list of text parts."""
    return content if isinstance(content, str) else "".join(part["text"] for part in content)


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


def wire_llm(family, monkeypatch):
    """An LLM of ``family`` whose requests go to a replay; no network."""
    monkeypatch.setenv("NOOA_TEST_KEY", "test")
    recordings = [{"status": 200, "json": WIRE_REPLIES[family]}] * 2
    capabilities = Capabilities(tools=True)
    if family == "openai":
        replay = OpenAIReplay(recordings)
        adapter = OpenAIResponsesAdapter(
            OpenAIResponsesSettings(
                model="test-model",
                base_url="https://example.test/v1",
                api_key_env="NOOA_TEST_KEY",
                max_output_tokens=8192,
                prompt_cache_key="parent-shard",
            ),
            capabilities,
            http_client=replay.async_client(),
            sync_http_client=replay.sync_client(),
        )
    elif family == "anthropic":
        replay = AnthropicReplay(recordings)
        adapter = AnthropicMessagesAdapter(
            AnthropicMessagesSettings(
                model="claude-sonnet-4-5",
                base_url="https://example.test",
                api_key_env="NOOA_TEST_KEY",
                thinking=ThinkingSettings(type="enabled", budget_tokens=1024),
                max_output_tokens=4096,
            ),
            capabilities,
            http_client=replay.async_client(),
            sync_http_client=replay.sync_client(),
        )
    else:
        replay = ChatReplay(recordings)
        adapter = OpenAIChatAdapter(
            OpenAIChatSettings(
                model="test-model",
                base_url="https://example.test/v1",
                api_key_env="NOOA_TEST_KEY",
                max_output_tokens=8192,
            ),
            capabilities,
            http_client=replay.async_client(),
            sync_http_client=replay.sync_client(),
        )
    return LLM(adapter, model=adapter.settings.model), replay


@pytest.mark.parametrize("family", ["openai", "anthropic", "chat"])
async def test_reused_request_on_the_wire_keeps_the_parent_prefix(family, monkeypatch):
    """The reused request adds the built-in and the custom instruction, and nothing else."""
    llm, replay = wire_llm(family, monkeypatch)
    agent, summarizer = install(summary_instructions=CUSTOM)
    turns = PARENT_TURNS
    if family != "chat":
        turns = (
            Instructions(text="fixed rules"),
            Input(parts=("STORED FACT 0", "STORED FACT 1")),
            CacheBoundary(),
            Input(parts=("STORED FACT 2", "STORED FACT 3", "live=1")),
        )
    await run_summary(
        agent, llm, cached=True, parent_calls_client=True, request=LLMRequest(turns=turns)
    )
    assert summarizer._pending_summary == "summary"
    await agent.aclose()
    bodies = replay.bodies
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
    assert added_texts == [built_in_cached_instruction(summarizer, llm), CUSTOM]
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
    agent = Agent(llm=fake_llm())
    install_summarizer(SummarizationConfig(summary_instructions=CUSTOM), agent)
    apply_model_limits(agent)
    (summarizer,) = agent._summarizers
    assert summarizer.config.summary_instructions == CUSTOM

    default_agent = Agent(llm=fake_llm())
    install_summarizer(SummarizationConfig(), default_agent)
    (default,) = default_agent._summarizers
    assert default.config.summary_instructions is None
