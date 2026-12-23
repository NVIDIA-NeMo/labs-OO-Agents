# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Context consumers must budget against the request's actual reply settings."""

import pytest

from nooa import Agent, Context
from nooa.agents.summarization import context_budget
from nooa.context_blocks import DynamicLiveContext, RenderConfig
from nooa.events import Message
from nooa.interactive import SummarizationConfig, apply_model_limits, install_summarizer
from nooa.llm import Capabilities, Input, LLMRequest, LLMUsage, Output, Text
from nooa.llm import LLMResponse as CallResponse
from nooa.llm.testing import fake_llm
from nooa.runtime.actor import _current_llm_var
from nooa.runtime.context_limits import llm_context_limits
from nooa.runtime.middleware import LLMCallContext


def client(*script, window=128_000, ceiling=64_000, usage=None):
    return fake_llm(
        *script,
        capabilities=Capabilities(tools=True, context_window=window),
        max_output_tokens=ceiling,
        usage=usage,
        strict=False,
    )


@pytest.mark.parametrize("cap", [16_384, 24_576])
def test_large_valid_reply_cap_is_not_replaced_by_a_fallback(cap):
    llm = client(window=32_768, ceiling=cap)
    limits = llm_context_limits(llm, fallback_reserve=4096)
    assert limits.reserved_output_tokens == cap
    assert limits.usable_input_tokens == 32_768 - cap
    assert not limits.reserve_is_fallback
    assert context_budget(llm) == int((32_768 - cap) * 0.8)


def test_unknown_window_or_ceiling():
    assert llm_context_limits(client(window=None)).usable_input_tokens is None
    limits = llm_context_limits(client(window=2048, ceiling=None), fallback_reserve=4096)
    # An unknown reply ceiling is not a configured, invalid request.
    assert limits.reserve_is_fallback


@pytest.mark.asyncio
@pytest.mark.parametrize("ceiling", [64_000, 16_000])
async def test_rendered_context_and_stats_use_the_loaded_reply_ceiling(ceiling):
    llm = client(ceiling=ceiling)

    class A(Agent):
        async def answer(self) -> str:
            """Answer."""
            ...

    # The rendered live context is inspected per request: the dynamic policy.
    agent = A(llm=llm, render_config=RenderConfig(live_context=DynamicLiveContext()))
    agent.context["context_usage"] = Context(
        expr="self.context_stats.format() if self.context_stats else ''"
    )
    token = _current_llm_var.set(llm)
    try:
        await agent.runtime._build_messages(A.answer)
        agent.runtime._last_context_stats = agent.context_stats.model_copy(
            update={"prompt_tokens": 32_000}
        )
        messages = await agent.runtime._build_messages(A.answer)
    finally:
        _current_llm_var.reset(token)
    stats = agent.context_stats.model_copy(update={"prompt_tokens": 32_000})
    assert stats.reserved_output_tokens == ceiling
    assert stats.overall_utilization == 32_000 / (128_000 - ceiling)
    assert f"output reserve: {ceiling:,}" in str(messages)


def test_summarization_uses_usable_window_and_preserves_explicit_threshold():
    llm = client()
    assert context_budget(llm) == 51_200
    agent = Agent(llm=llm)
    install_summarizer(SummarizationConfig(max_tokens=12345, threshold_fraction=0.10), agent)
    apply_model_limits(agent)
    assert agent._summarizers[0].config.max_tokens == 12345
    agent._summarizers[0]._uninstall()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("threshold_fraction", "initial_threshold", "call_threshold"),
    [(0.75, 48_000, 24_000), (0.60, 38_400, 19_200)],
)
async def test_automatic_summary_threshold_tracks_actual_call_cap(
    threshold_fraction, initial_threshold, call_threshold
):
    agent = Agent(llm=client())
    install_summarizer(
        SummarizationConfig(preserve_recent=0, threshold_fraction=threshold_fraction), agent
    )
    summarizer = agent._summarizers[0]
    assert summarizer.config.max_tokens == initial_threshold
    agent.event_manager.add(Message(content="remember this"))
    # This call goes to a model with a larger reply ceiling.
    call_llm = client('{"value": "summary"}', ceiling=96_000)
    ctx = LLMCallContext(
        agent=agent,
        runtime=agent.runtime,
        client=call_llm,
        request=LLMRequest(turns=(Input(parts=("question",)),)),
    )

    async def core(request):
        request.response = CallResponse(
            output=Output(parts=(Text(text="answer"),)),
            usage=LLMUsage(input_tokens=30_000, output_tokens=1),
            model_name="fake",
        )
        return request

    try:
        await agent.event_manager.run_middleware("llm_call", ctx, core)
        assert summarizer.config.max_tokens == call_threshold
        assert summarizer._pending_task is not None
        await summarizer._pending_task
        assert len(call_llm.requests) == 1
    finally:
        await summarizer.aclose()


def test_unknown_reply_ceiling_is_labelled_a_planning_reserve():
    from nooa.context_blocks.models import ContextWindowStats

    limits = llm_context_limits(client(ceiling=None), fallback_reserve=4096)
    stats = ContextWindowStats(
        context_blocks_count=0,
        events_count=0,
        prompt_tokens=32000,
        model_context_window=limits.context_window,
        reserved_output_tokens=limits.reserved_output_tokens,
        output_reserve_is_fallback=limits.reserve_is_fallback,
    )
    assert "planning reserve: 4,096" in stats.format()
    assert "output reserve:" not in stats.format()


@pytest.mark.asyncio
@pytest.mark.parametrize("override_client", [True, False])
async def test_selected_client_drives_stats(override_client):
    from nooa.runtime.actor import _current_method_var

    usage = LLMUsage(input_tokens=32_000, output_tokens=1)
    original = client("answer", usage=usage)
    replacement = client("answer", window=256_000, usage=usage)
    agent = Agent(llm=original)
    selected = replacement if override_client else original
    unused = original if override_client else replacement

    async def route(ctx, nxt):
        assert ctx.client is selected
        return await nxt(ctx)

    async def answer():
        pass

    agent.event_manager.intercept("llm_call", route)
    lt = _current_llm_var.set(selected)
    mt = _current_method_var.set(answer)
    try:
        await agent.runtime.generate()
    finally:
        _current_llm_var.reset(lt)
        _current_method_var.reset(mt)
    assert len(selected.requests) == 1
    assert not unused.requests
    window = selected.capabilities.context_window
    assert agent.context_stats.model_context_window == window
    assert agent.context_stats.reserved_output_tokens == 64_000
    assert agent.context_stats.overall_utilization == 32_000 / (window - 64_000)
