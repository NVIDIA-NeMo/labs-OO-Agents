# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Runtime-level safety net: final structured payload must fit the LLM window.

The pre-render safety net (clamping ``max_event_tokens`` against
``ctx_window``) only saw per-block CONTENT tokens — it missed:

- JSON message wrappers (role, content-array, tool_use, tool_result)
- ``<event_xxx>`` XML wrappers added by ``format_message_content``

Measured on a real session: 101K content tokens → 163K when litellm
counts the structured message list (+61%) → 207K when Bedrock actually
tokenizes (+27% further, likely tokenizer differences).

Fix: after ``render_context`` produces the full messages list, count
it with ``litellm.token_counter(messages=...)`` and drop oldest
non-system messages until the total fits under ``ctx_window × 0.70``.
The 30% margin covers the litellm→API tokenizer gap.
"""

import pytest

from nooa import Agent
from nooa.events import Message
from nooa.llm.testing import FAKE_CAPABILITIES, FakeAdapter, FakeLLM

# These tests inspect live blocks in the assembled request: the dynamic policy.
pytestmark = pytest.mark.usefixtures("dynamic_live_context")


class _FakeLLM(FakeLLM):
    """FakeLLM with a settable context_window for tests."""

    def __init__(
        self,
        context_window: int = 4096,
        *,
        model: str = "anthropic/claude-3-5-sonnet-20240620",
        max_output_tokens: int | None = None,
    ) -> None:
        capabilities = FAKE_CAPABILITIES.model_copy(update={"context_window": context_window})
        adapter = FakeAdapter(
            strict=False,
            capabilities=capabilities,
            model=model,
            max_output_tokens=max_output_tokens,
        )
        super().__init__(adapter)

    def count_tokens(self, text: str) -> int:
        # Lean on litellm's real tokenizer — tests assert against it.
        import litellm

        # Use a real model so litellm picks the right tokenizer.
        return litellm.token_counter(model="anthropic/claude-3-5-sonnet-20240620", text=text)


def _mk_llm(context_window: int) -> _FakeLLM:
    # A model litellm recognizes (matches _FakeLLM.count_tokens).
    return _FakeLLM(context_window, model="anthropic/claude-3-5-sonnet-20240620")


class TestStructuredPayloadSafetyNet:
    """The rendered messages + tools MUST fit under ``ctx_window × 0.70``
    when measured by ``litellm.token_counter`` — the same counter the API
    uses (approximately; Bedrock adds another 25% that we cover with
    margin).
    """

    @pytest.mark.asyncio
    @pytest.mark.asyncio
    async def test_small_session_is_not_truncated(self):
        """Session that already fits the window must be left alone —
        safety net only fires when the structured count exceeds budget."""
        import litellm

        llm = _mk_llm(200_000)

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        for _ in range(3):
            agent.event_manager.add(Message(content="small message"))

        method = type(agent).respond
        from nooa.runtime.actor import _current_llm_var

        token = _current_llm_var.set(agent._llm)
        try:
            try:
                messages = await agent.runtime._build_messages(
                    method, call_args=(agent, "hi"), call_kwargs={}
                )
            except Exception:
                messages = None
        finally:
            _current_llm_var.reset(token)

        assert messages is not None
        # No events dropped.
        stats = agent.runtime._last_context_stats
        assert stats is not None
        # Structured count is well under the window — nothing to prune.
        structured = litellm.token_counter(model=agent._llm.model, messages=messages)
        assert structured < int(agent._llm.capabilities.context_window * 0.70)

    @pytest.mark.asyncio
    @pytest.mark.asyncio
    @pytest.mark.asyncio
    async def test_llm_without_context_window_skips_clamp(self):
        """LLM with no context_window disables the safety net — we have no
        number to clamp against. Call proceeds; if it overflows, the API
        surfaces the error."""
        import litellm

        class NoWindowLLM(FakeLLM):
            def count_tokens(self, text: str) -> int:
                return litellm.token_counter(model=self.model, text=text)

        no_window = FAKE_CAPABILITIES.model_copy(
            update={"context_window": None}
        )  # explicitly missing
        llm = NoWindowLLM(
            FakeAdapter(
                strict=False,
                capabilities=no_window,
                model="anthropic/claude-3-5-sonnet-20240620",
            )
        )

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        for _ in range(10):
            agent.event_manager.add(Message(content="hi"))

        method = type(agent).respond
        from nooa.runtime.actor import _current_llm_var

        token = _current_llm_var.set(llm)
        try:
            try:
                messages = await agent.runtime._build_messages(
                    method, call_args=(agent, "hi"), call_kwargs={}
                )
            except Exception:
                messages = None
        finally:
            _current_llm_var.reset(token)

        # Doesn't crash; no assertion on cap (there isn't one).
        assert messages is not None


class TestTokenCounterRegression:
    """Regression tests for the two bugs root-caused in issue #133."""

    @pytest.mark.asyncio
    async def test_render_records_chars_not_a_token_estimate(self):
        """Issue #133 (revised): ``render_context`` must not produce a local
        token estimate at all. It records raw *character* sizes
        (``context_blocks_chars`` / ``events_chars``) and leaves every token
        figure ``None`` until the provider reports usage. This makes the
        chars-mistaken-for-tokens class of bug structurally impossible — the
        two are now distinct fields with distinct units.
        """
        llm = _mk_llm(200_000)

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        # A big-enough system-role block. (System-role blocks land in
        # ``context_blocks_chars``.)
        long_block = "the quick brown fox jumps over the lazy dog. " * 400
        agent.context_manager["prose"] = long_block

        method = type(agent).respond
        from nooa.runtime.actor import _current_llm_var

        token = _current_llm_var.set(agent._llm)
        try:
            await agent.runtime._build_messages(method, call_args=(agent, "hi"), call_kwargs={})
        finally:
            _current_llm_var.reset(token)

        stats = agent.runtime._last_context_stats
        assert stats is not None
        # No local token estimate exists before the provider reports usage.
        assert stats.prompt_tokens is None
        assert stats.total_tokens is None
        assert stats.context_blocks_tokens is None
        # Raw characters ARE recorded, and they are genuinely characters
        # (>= the block we put in), never silently divided to look like tokens.
        assert stats.context_blocks_chars >= len(long_block)

    @pytest.mark.asyncio
    async def test_default_unconfigured_budget_split_caps_context_to_half_window(self):
        """When both token limits are unset, runtime applies default split:

        - context_limit = usable window // 2, where usable = context_window
          minus the output-token reserve (response_reserve_tokens when the
          call sets no max_tokens)
        - over-budget context blocks are EVICTED before the prompt is sent
        """
        llm = _mk_llm(200_000)

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        # Intentionally large context block: should be capped to <= half-window.
        agent.context_manager["prose"] = "context block " * 120_000
        # Add events so event budget path is exercised.
        for _ in range(20):
            agent.event_manager.add(Message(content="event payload " * 2000))

        method = type(agent).respond
        from nooa.runtime.actor import _current_llm_var

        token = _current_llm_var.set(agent._llm)
        try:
            await agent.runtime._build_messages(method, call_args=(agent, "hi"), call_kwargs={})
        finally:
            _current_llm_var.reset(token)

        stats = agent.runtime._last_context_stats
        assert stats is not None
        # Requirement 1: default context budget = half the usable window
        # (window minus the default 4096-token output reserve).
        reserve = agent._truncation.response_reserve_tokens
        assert stats.max_context_tokens == (agent._llm.capabilities.context_window - reserve) // 2
        # Requirement 2: the over-budget context block was evicted to enforce
        # the cap (eviction counts tokens internally via the LLM counter).
        assert stats.context_blocks_dropped >= 1


class TestMaxOutputTokensBudget:
    """The input budget comes from the model's window and its reply reserve.

    The reply ceiling is fixed when the LLM is loaded, so a request carries
    no per-call ``max_output_tokens``.
    """

    @pytest.mark.asyncio
    async def test_none_max_output_tokens_falls_back(self):
        """Without a per-call reply cap the default budget is used, without a crash."""
        from nooa.events import Message

        llm = _mk_llm(200_000)

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        for _ in range(3):
            agent.event_manager.add(Message(content="test message"))

        method = type(agent).respond
        from nooa.runtime.actor import _current_llm_var

        token = _current_llm_var.set(agent._llm)
        try:
            messages = await agent.runtime._build_messages(
                method,
                call_args=(agent, "hi"),
                call_kwargs={},
            )
        finally:
            _current_llm_var.reset(token)

        assert messages is not None


class TestNonOverflowErrors:
    """Errors other than a context overflow propagate unchanged."""

    @pytest.mark.asyncio
    async def test_non_context_window_errors_still_propagate(self):
        """Errors that aren't ContextWindowExceeded must propagate normally."""
        from unittest.mock import patch

        from nooa.events import Message
        from nooa.runtime.actor import (
            _current_llm_var,
            _current_method_var,
        )

        llm = _mk_llm(200_000)

        class A(Agent, llm=llm):
            async def respond(self, prompt: str) -> str:
                """Respond to {prompt}."""
                ...

        agent = A()
        agent.event_manager.add(Message(content="hello"))

        async def mock_acall(request, **kw):
            raise RuntimeError("Some other API error")

        method = type(agent).respond
        llm_token = _current_llm_var.set(llm)
        method_token = _current_method_var.set(method)
        try:
            with patch.object(llm, "acall", side_effect=mock_acall):
                with pytest.raises(RuntimeError, match="Some other API error"):
                    await agent.runtime.generate(tools=[])
        finally:
            _current_llm_var.reset(llm_token)
            _current_method_var.reset(method_token)
