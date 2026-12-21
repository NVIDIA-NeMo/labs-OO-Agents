# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A rebuilt request replaces everything the first build produced."""

import pytest

from nooa import Agent, Context
from nooa.context_blocks import DynamicLiveContext, RenderConfig
from nooa.events import Message
from nooa.llm import ContextExceeded, LLMUsage
from nooa.llm.testing import fake_llm
from nooa.runtime.actor import _current_llm_var, _current_method_var
from nooa.runtime.request_view import request_messages


@pytest.mark.parametrize("middleware", [False, True])
async def test_rebuild_after_compaction_sends_one_consistent_request(middleware):
    llm = fake_llm(
        usage=LLMUsage(input_tokens=100, output_tokens=1),
        max_output_tokens=4000,
    )

    class Builder(Agent, llm=llm):
        builds: int = 0

        def bump(self) -> int:
            self.builds += 1
            return self.builds

    agent = Builder(render_config=RenderConfig(live_context=DynamicLiveContext()))
    agent.context["build"] = Context(expr="self.bump()")
    for i in range(12):
        agent.event_manager.add(Message(content=f"m{i} " + "x" * 200))
    old = [key for key, _event in agent.event_manager.items()][:-2]

    class Summarizer:
        async def compact_now(self, *, drop_media=False):
            agent.event_manager.collapse(old[0], old[-1], "summary of the older messages")
            return True

    # The overflow recovery asks the installed summarizers to compact.
    agent._summarizers = [Summarizer()]

    middleware_event_ids = []

    async def record(ctx, nxt):
        middleware_event_ids.append(ctx.event_ids)
        return await nxt(ctx)

    if middleware:
        agent.event_manager.intercept("llm_call", record)

    sent = []

    def first(request):
        sent.append(str(request_messages(request.turns)))
        raise ContextExceeded("context window exceeded")

    def second(request):
        sent.append(str(request_messages(request.turns)))
        return "ok"

    llm.fake.extend([first, second])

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
        # Compaction replaced events with a summary; the middleware saw the new selection.
        first, retry = middleware_event_ids
        assert retry != first
        assert retry == agent.runtime._included_event_ids()


async def test_the_recorded_system_prompt_is_the_one_middleware_sends():
    from nooa.llm import Instructions, Output, Text
    from nooa.llm.testing import fake_llm

    llm = fake_llm(Output(parts=(Text(text="ok"),)))

    class Prompted(Agent, llm=llm):
        pass

    agent = Prompted()
    recorded = []
    agent.event_manager.on("SystemPrompt", lambda event: recorded.append(event.content))

    async def rewrite(ctx, nxt):
        first, *rest = ctx.request.turns
        assert isinstance(first, Instructions)
        turns = (Instructions(text="rewritten by middleware"), *rest)
        ctx.request = ctx.request.model_copy(update={"turns": turns})
        return await nxt(ctx)

    agent.event_manager.intercept("llm_call", rewrite)

    async def answer():
        pass

    lt = _current_llm_var.set(llm)
    mt = _current_method_var.set(answer)
    try:
        await agent.runtime.generate()
    finally:
        _current_llm_var.reset(lt)
        _current_method_var.reset(mt)
    assert recorded == ["rewritten by middleware"]
    assert llm.requests[-1].turns[0].text == "rewritten by middleware"
