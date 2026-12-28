# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Dedicated state summaries do not inherit the parent projection or tools."""

import json

import pytest

from nooa import Agent
from nooa.agents import TokenBudgetSummarizer
from nooa.config.summarizer_config import TokenBudgetConfig
from nooa.context_blocks.events import UserEvent
from nooa.llm import LLM, Capabilities, Input, Instructions, LLMRequest, Tool
from nooa.llm.adapters.anthropic_messages import (
    AnthropicMessagesAdapter,
    AnthropicMessagesSettings,
    ThinkingSettings,
)
from nooa.llm.adapters.openai_responses import OpenAIResponsesAdapter, OpenAIResponsesSettings
from nooa.runtime.middleware import LLMCallContext
from tests.llm.adapters.anthropic_messages_test_helpers import Replay as AnthropicReplay
from tests.llm.adapters.openai_responses_test_helpers import Replay as OpenAIReplay


def forbidden_tool(code: str) -> str:
    raise AssertionError("Summary must not execute tools")


@pytest.mark.asyncio
@pytest.mark.parametrize("family", ["openai", "anthropic"])
async def test_state_summary_wire_is_independent_of_parent(family, monkeypatch):
    def respond():
        if family == "openai":
            data = {
                "id": "resp",
                "created_at": 0,
                "model": "gpt-5.6",
                "status": "completed",
                "output": [
                    {
                        "id": "msg",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": '{"value":"summary"}',
                                "annotations": [],
                            }
                        ],
                    }
                ],
                "usage": {"input_tokens": 1000, "output_tokens": 5, "total_tokens": 1005},
            }
        else:
            data = {
                "id": "msg",
                "type": "message",
                "role": "assistant",
                "model": "claude-sonnet-4-5",
                "content": [{"type": "text", "text": '{"value":"summary"}'}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1000, "output_tokens": 5},
            }
        return data

    capabilities = Capabilities(tools=True, reasoning_levels=("medium",))
    if family == "openai":
        monkeypatch.setenv("NOOA_TEST_OPENAI_KEY", "test")
        replay = OpenAIReplay([{"status": 200, "json": respond()}] * 2)
        adapter = OpenAIResponsesAdapter(
            OpenAIResponsesSettings(
                model="gpt-5.6",
                base_url="https://example.test/v1",
                api_key_env="NOOA_TEST_OPENAI_KEY",
                reasoning_level="medium",
                text_format="json_schema",
            ),
            capabilities,
            http_client=replay.async_client(),
            sync_http_client=replay.sync_client(),
        )
    else:
        monkeypatch.setenv("NOOA_TEST_ANTHROPIC_KEY", "test")
        replay = AnthropicReplay([{"status": 200, "json": respond()}] * 2)
        adapter = AnthropicMessagesAdapter(
            AnthropicMessagesSettings(
                model="claude-sonnet-4-5",
                base_url="https://example.test",
                api_key_env="NOOA_TEST_ANTHROPIC_KEY",
                thinking=ThinkingSettings(type="enabled", budget_tokens=1024),
                max_output_tokens=2048,
                structured_outputs=True,
            ),
            capabilities,
            http_client=replay.async_client(),
            sync_http_client=replay.sync_client(),
        )
    client = LLM(adapter, model="gpt-5.6" if family == "openai" else "claude-sonnet-4-5")
    agent = Agent(llm=client)
    for text in ("stable facts", "more facts", "recent facts"):
        agent.event_manager.add(UserEvent(content=text))
    summarizer = TokenBudgetSummarizer.install(
        agent, config=TokenBudgetConfig(max_tokens=100, preserve_recent=1)
    )
    turns = (
        Instructions(text="fixed instructions"),
        Input(parts=("stable facts",)),
        Input(parts=("more facts",)),
        Input(parts=("recent facts", "live=1")),
    )
    ctx = LLMCallContext(
        client=client,
        agent=agent,
        runtime=agent.runtime,
        request=LLMRequest(
            turns=turns,
            tools=(Tool.from_callable(forbidden_tool, name="execute_python"),),
        ),
    )

    async def core(call):
        call.response = await call.client.acall(call.request)
        return call

    await agent.event_manager.run_middleware("llm_call", ctx, core)
    assert summarizer._pending_task is not None
    await summarizer._pending_task
    assert summarizer._pending_summary == "summary"
    summarizer._uninstall()
    bodies = replay.bodies
    assert len(bodies) == 2
    parent, summary = bodies
    key = "input" if family == "openai" else "messages"
    assert "stable facts" in json.dumps(summary[key])
    assert "more facts" in json.dumps(summary[key])
    assert "recent facts" not in json.dumps(summary[key])
    assert "live=1" not in json.dumps(summary)
    assert "fixed instructions" not in json.dumps(summary)
    assert not summary.get("tools")
