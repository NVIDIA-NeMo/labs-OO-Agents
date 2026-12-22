# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for char_approximate_token_counter and chars→tokens estimation.

gl-89 history: an earlier revision raised a RuntimeError when token limits were
set but the LLM had no count_tokens. That requirement has since been removed:
the runtime now sizes eviction with the LLM's ``estimate_tokens`` (by default a
chars→tokens ratio the adapter calibrates from reported usage, starting at ~4
chars per token). No LLM token counter is required, and there is no RuntimeError.
``char_approximate_token_counter`` remains a public utility (the same 4-chars
heuristic).
"""

import pytest


class TestCharApproximateTokenCounter:
    """char_approximate_token_counter is a public explicit-opt-in utility."""

    def test_is_importable_from_nooa(self):
        from nooa import char_approximate_token_counter

        assert callable(char_approximate_token_counter)

    def test_is_importable_from_token_counter_module(self):
        from nooa.token_counter import char_approximate_token_counter

        assert callable(char_approximate_token_counter)

    def test_formula_is_len_div_4(self):
        from nooa import char_approximate_token_counter

        assert char_approximate_token_counter("") == 0
        assert char_approximate_token_counter("xxxx") == 1
        assert char_approximate_token_counter("x" * 100) == 25
        assert char_approximate_token_counter("x" * 1000) == 250

    def test_returns_non_negative_int(self):
        from nooa import char_approximate_token_counter

        for text in ["", "x", "hello world", "a" * 10_000]:
            result = char_approximate_token_counter(text)
            assert isinstance(result, int)
            assert result >= 0


class TestCalibratedFallback:
    """Runtime needs no LLM count_tokens: eviction is sized with the LLM's
    estimate_tokens (a calibrated chars→tokens ratio by default)."""

    def test_actor_has_no_get_token_counter(self):
        """_get_token_counter was removed long ago — no per-call counter lookup."""
        import nooa.runtime.actor as actor_mod

        assert not hasattr(actor_mod, "_get_token_counter")

    @pytest.mark.asyncio
    async def test_actor_sizes_blocks_with_the_llm_estimate(self):
        """The old RuntimeError demanding an LLM count_tokens is gone; the
        runtime sizes each block with the LLM's estimate_tokens instead."""
        from nooa import Agent
        from nooa.llm import Capabilities
        from nooa.llm.testing import fake_llm
        from nooa.runtime.actor import _current_llm_var

        llm = fake_llm(capabilities=Capabilities(tools=True, context_window=200_000))
        calls = []
        original = llm.estimate_tokens

        def recording(items):
            calls.append(items)
            return original(items)

        llm.estimate_tokens = recording

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        token = _current_llm_var.set(llm)
        try:
            await agent.runtime._build_messages(type(agent).respond, call_args=(agent, "hi"))
        finally:
            _current_llm_var.reset(token)
        # every block counted as one text part, then the whole request once
        assert any(len(items) == 1 and isinstance(items[0], str) for items in calls[:-1])
        assert agent.runtime.estimated_prompt_tokens == original(calls[-1])

    @pytest.mark.asyncio
    async def test_build_messages_without_llm_counter_does_not_raise(self):
        """An LLM that exposes a context_window but no usable token counter
        still builds messages — eviction uses the calibrated ratio."""
        from nooa import Agent
        from nooa.events import Message
        from nooa.llm import Capabilities
        from nooa.llm.testing import fake_llm
        from nooa.runtime.actor import _current_llm_var

        # An LLM has no token counter; the runtime must not need one.
        llm = fake_llm(capabilities=Capabilities(tools=True, context_window=200_000))

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        for _ in range(5):
            agent.event_manager.add(Message(content="hello"))

        method = type(agent).respond
        token = _current_llm_var.set(llm)
        try:
            messages = await agent.runtime._build_messages(
                method, call_args=(agent, "hi"), call_kwargs={}
            )
        finally:
            _current_llm_var.reset(token)
        assert messages is not None
