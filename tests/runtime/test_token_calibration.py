# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for token calibration from API response usage stats.

After each LLM call, the runtime extracts response.usage.input_tokens and
uses that provider-reported actual for the headline context stat. Local estimates
remain fallback diagnostics and recovery inputs, not the primary token signal.
"""

import pytest

from nooa import Agent, CodeActStrategy, return_text_as_result, strategy
from nooa.context_blocks.events import ResultStatus, ToolCallEvent, ToolResult
from nooa.events import Message
from nooa.llm import LLMUsage
from nooa.llm.testing import fake_llm


def _llm_reporting(input_tokens: int | None):
    """A fake LLM answering "ok", with that provider usage (``None``: no usage)."""
    usage = None if input_tokens is None else LLMUsage(input_tokens=input_tokens, output_tokens=7)
    return fake_llm("ok", usage=usage)


class TestTokenCalibration:
    """Token calibration populates calibrated context stats without a per-actor cap ratio."""

    @pytest.mark.asyncio
    async def test_context_stats_populated_after_llm_call(self):
        """After a successful LLM call, _last_context_stats carries the
        provider-reported prompt tokens (the single source of truth) and the
        structural event count from the render pass."""
        llm = _llm_reporting(500)

        class A(Agent, llm=llm):
            @strategy(CodeActStrategy(on_text_only=return_text_as_result))
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        # Add some events so there's actual content to measure
        for i in range(10):
            tc_id = f"call_{i}"
            agent.event_manager.add(
                ToolCallEvent(
                    tool_call_id=tc_id,
                    name="execute_python",
                    arguments={"code": f"x = {i}"},
                    result=ToolResult(
                        tool_call_id=tc_id,
                        content=f"done_{i}",
                        result_status=ResultStatus.COMPLETE,
                    ),
                )
            )

        runtime = agent.runtime
        assert not hasattr(runtime, "_token_calibration_ratio")

        await agent.respond("hello")

        # Populated from provider usage, not a local estimate.
        assert runtime._last_context_stats is not None
        assert runtime._last_context_stats.total_tokens == 500
        assert runtime._last_context_stats.events_count >= 10

    @pytest.mark.asyncio
    async def test_headline_is_raw_provider_total_no_ratio(self):
        """The headline token count is the provider's input_tokens verbatim —
        no per-actor calibration ratio or 70%-style scaling is applied to it."""
        llm = _llm_reporting(150_000)

        class A(Agent, llm=llm):
            @strategy(CodeActStrategy(on_text_only=return_text_as_result))
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        runtime = agent.runtime
        assert not hasattr(runtime, "_token_calibration_ratio")

        agent.event_manager.add(Message(content="some event"))

        await agent.respond("test calibration")

        stats = runtime._last_context_stats
        assert stats is not None
        # Raw provider value, unscaled.
        assert stats.total_tokens == 150_000
        assert runtime._last_prompt_tokens_actual == 150_000
        assert not hasattr(runtime, "_token_calibration_ratio")

    @pytest.mark.asyncio
    async def test_provider_response_recalibrates_the_llm_estimate(self):
        """A provider response calibrates the LLM's token estimate, which the
        runtime uses: the first reply sets tokens per character to
        input_tokens / the request's characters, replacing the default."""
        import pytest as _pytest

        from nooa.llm import Input
        from nooa.llm.estimate import DEFAULT_TOKENS_PER_CHAR, default_estimate

        llm = _llm_reporting(5_000)
        probe = (Input(parts=("x" * 400,)),)

        class A(Agent, llm=llm):
            @strategy(CodeActStrategy(on_text_only=return_text_as_result))
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        agent.event_manager.add(Message(content="x" * 400))
        runtime = agent.runtime

        # Before any response: the default ratio.
        assert llm.estimate_tokens(probe) == round(400 * DEFAULT_TOKENS_PER_CHAR)
        assert not hasattr(runtime, "_tokens_per_char")

        await agent.respond("hi")

        chars = default_estimate(llm.requests[-1], 1.0)
        assert chars > 0
        # The ratio is input_tokens / the request's characters from this response...
        assert llm.estimate_tokens(probe) == _pytest.approx(400 * 5_000 / chars, abs=1)
        # ...and it actually moved off the default (small prompt → large ratio).
        assert llm.estimate_tokens(probe) != round(400 * DEFAULT_TOKENS_PER_CHAR)


class TestTokenCalibrationEdgeCases:
    """Edge cases for the calibration logic."""

    def test_ratio_not_set_when_usage_missing(self):
        """If response has no usage, ratio stays None."""
        llm = fake_llm()

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        runtime = agent.runtime
        assert not hasattr(runtime, "_token_calibration_ratio")

    def test_ratio_not_set_when_stats_missing(self):
        """If _last_context_stats is None (no prior render), ratio stays None."""
        llm = fake_llm()

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        runtime = agent.runtime
        assert runtime._last_context_stats is None
        assert not hasattr(runtime, "_token_calibration_ratio")


class TestActualTokenStats:
    """Provider usage is the authoritative headline token count."""

    @pytest.mark.asyncio
    async def test_response_usage_overwrites_context_stats_total_tokens(self):
        llm = _llm_reporting(12_345)

        class A(Agent, llm=llm):
            @strategy(CodeActStrategy(on_text_only=return_text_as_result))
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        agent.event_manager.add(Message(content="small event"))

        result = await agent.respond("hi")

        assert result == "ok"
        stats = agent.runtime._last_context_stats
        assert stats is not None
        assert stats.total_tokens == 12_345
        assert agent.runtime._last_prompt_tokens_actual == 12_345

    @pytest.mark.asyncio
    async def test_missing_usage_leaves_total_tokens_none(self):
        """No provider usage → no token count at all. There is no local
        estimate to fall back to: total_tokens stays None, but structural
        fields from the render pass are still populated."""
        llm = _llm_reporting(None)

        class A(Agent, llm=llm):
            @strategy(CodeActStrategy(on_text_only=return_text_as_result))
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        agent.event_manager.add(Message(content="small event"))

        result = await agent.respond("hi")

        assert result == "ok"
        stats = agent.runtime._last_context_stats
        assert stats is not None
        assert stats.total_tokens is None
        assert stats.context_blocks_tokens is None
        # Structural facts are still recorded.
        assert stats.events_count >= 1
        assert agent.runtime._last_prompt_tokens_actual is None
