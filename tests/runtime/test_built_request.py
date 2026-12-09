# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A rebuilt request replaces everything the first build produced."""

import pytest

from nooa import Agent, Context
from nooa.context_blocks import DynamicLiveContext, RenderConfig
from nooa.events import Message
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.unifiedllm import FakeLLMClient, LLMResponse, LLMUsage


class ContextWindowExceededError(Exception):
    pass


@pytest.mark.parametrize("middleware", [False, True])
async def test_rebuild_after_archival_sends_one_consistent_request(middleware):
    llm = FakeLLMClient()
    llm.config["max_tokens"] = 4000

    class Builder(Agent, llm=llm):
        builds: int = 0

        def bump(self) -> int:
            self.builds += 1
            return self.builds

    agent = Builder(render_config=RenderConfig(live_context=DynamicLiveContext()))
    agent.context["build"] = Context(expr="self.bump()")
    for i in range(12):
        agent.event_manager.add(Message(content=f"m{i} " + "x" * 200))

    middleware_event_ids = []

    async def record(ctx, nxt):
        middleware_event_ids.append(ctx.event_ids)
        return await nxt(ctx)

    if middleware:
        agent.event_manager.intercept("llm_call", record)

    sent = []

    async def call(messages, **kwargs):
        sent.append(str(messages))
        if len(sent) == 1:
            raise ContextWindowExceededError("context window exceeded")
        return LLMResponse(content="ok", usage=LLMUsage(input_tokens=100, output_tokens=1))

    llm.acall = call

    async def answer():
        pass

    lt = _current_llm_var.set(llm)
    mt = _current_method_var.set(answer)
    try:
        response, _ = await agent.runtime.generate()
    finally:
        _current_llm_var.reset(lt)
        _current_method_var.reset(mt)

    # The retry carries the second build: its messages and its trailing context.
    assert len(sent) == 2
    second_build = '<build expr="self.bump()">\\n2\\n</build>'
    assert second_build in sent[1]
    assert response.dynamic_context.endswith(second_build.replace("\\n", "\n"))
    if middleware:
        # Archival replaced events with a summary; the middleware saw the new selection.
        first, retry = middleware_event_ids
        assert retry != first
        assert retry == agent.runtime._included_event_ids()
