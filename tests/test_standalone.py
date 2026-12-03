# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for standalone generation functions (@strategy on module-level async functions).

Covers:
- PredictStrategy: str, Pydantic, int return types
- CodeActStrategy: single-shot, multi-iteration, default strategy
- LLM resolution: explicit llm=, parent-agent cascade, missing → RuntimeError
- History isolation: fresh EventManager per call (sequential + parallel)
- exec_globals: module constants, helper functions, Pydantic return types
- CodeAct calling module-level functions and other standalone functions
- ScopedContext: context blocks in system prompt, EventQuery filtering
- Wrapper metadata: _standalone, _plan_strategy, _plan_llm, __name__, __doc__
- Error cases: missing ellipsis, non-async function, stacked decorators, invalid context type
"""

from __future__ import annotations

import asyncio
import json
import linecache
from typing import Any

import pytest
from pydantic import BaseModel

from nooa import Agent, EventQuery, strategy
from nooa.context_blocks import ScopedContext
from nooa.strategies import CodeActStrategy, DecideStrategy, PredictStrategy
from nooa.unifiedllm import FakeLLMClient, LLMResponse, ToolCall

# ---------------------------------------------------------------------------
# Module-level symbols — accessible to generated code via exec_globals
# ---------------------------------------------------------------------------

MODULE_CONSTANT = "MODULE_CONSTANT_abc123"


def double(x: int) -> int:
    """Double x — callable from generated code."""
    return x * 2


class Category(BaseModel):
    name: str
    confidence: float


# Module-level inner standalone for the CodeAct→standalone delegation test.
# No llm= so it inherits the caller's LLM via _parent_agent_var cascade.
@strategy(PredictStrategy())
async def _inner_classify(text: str) -> str:
    """Classify {text} as positive or negative."""
    ...


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


class RecordingFakeLLM(FakeLLMClient):
    """FakeLLMClient that records every call, not just the last."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.all_calls: list[dict[str, Any]] = []

    async def acall(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        output_model: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.all_calls.append(
            {"messages": list(messages), "tools": tools, "output_model": output_model}
        )
        return await super().acall(messages, tools, output_model, **kwargs)


def _resp(content: str = "", tool_calls: list | None = None) -> LLMResponse:
    finish_reason = "tool_calls" if tool_calls else "stop"
    return LLMResponse(
        raw_response=None,
        content=content,
        tool_calls=tool_calls or [],
        finish_reason=finish_reason,
    )


def _exec(code: str, call_id: str = "call_exec") -> ToolCall:
    return ToolCall(id=call_id, name="execute_python", arguments=json.dumps({"code": code}))


def _ret(result: Any, call_id: str = "call_ret") -> ToolCall:
    return ToolCall(id=call_id, name="return_result", arguments=json.dumps({"result": result}))


def _get_system_prompt(call: dict[str, Any]) -> str:
    """Extract system prompt text from a recorded LLM call dict."""
    for msg in call["messages"]:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, list):
                return " ".join(part.get("text", "") for part in content if isinstance(part, dict))
            return content
    return ""


# ---------------------------------------------------------------------------
# Wrapper metadata / attribute tests (no LLM calls)
# ---------------------------------------------------------------------------


class TestStandaloneMetadata:
    """Wrapper attributes set by create_standalone_wrapper()."""

    def test_standalone_flag(self) -> None:
        @strategy(PredictStrategy(), llm=FakeLLMClient())
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        assert fn._standalone is True  # type: ignore[attr-defined]

    def test_needs_generation(self) -> None:
        @strategy(PredictStrategy(), llm=FakeLLMClient())
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        assert fn._needs_generation is True  # type: ignore[attr-defined]

    def test_plan_strategy_stored(self) -> None:
        strat = PredictStrategy()

        @strategy(strat, llm=FakeLLMClient())
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        assert fn._plan_strategy is strat  # type: ignore[attr-defined]

    def test_plan_llm_stored(self) -> None:
        llm = FakeLLMClient()

        @strategy(PredictStrategy(), llm=llm)
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        assert fn._plan_llm is llm  # type: ignore[attr-defined]

    def test_wraps_preserves_name(self) -> None:
        @strategy(PredictStrategy(), llm=FakeLLMClient())
        async def my_standalone_function(x: str) -> str:
            """Process {x}."""
            ...

        assert my_standalone_function.__name__ == "my_standalone_function"

    def test_wraps_preserves_doc(self) -> None:
        @strategy(PredictStrategy(), llm=FakeLLMClient())
        async def fn(x: str) -> str:
            """My custom docstring for {x}."""
            ...

        assert fn.__doc__ == "My custom docstring for {x}."

    def test_default_strategy_is_codeact(self) -> None:
        """No explicit strategy → CodeActStrategy (framework default)."""

        @strategy(llm=FakeLLMClient())
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        assert isinstance(fn._plan_strategy, CodeActStrategy)  # type: ignore[attr-defined]


# ---------------------------------------------------------------------------
# Validation / error-path tests
# ---------------------------------------------------------------------------


class TestStandaloneErrors:
    @pytest.mark.parametrize(
        "decorator",
        [
            strategy(),
            strategy(PredictStrategy()),
            strategy(llm=FakeLLMClient()),
            strategy(DecideStrategy(), decision_model="test-decisions"),
        ],
        ids=["default-strategy", "explicit-strategy", "explicit-llm", "decision-model"],
    )
    def test_no_ellipsis_raises_at_definition_time(self, decorator: Any) -> None:
        """A standalone @strategy function must declare generation with ``...``."""

        with pytest.raises(
            TypeError,
            match=r"standalone function 'fn'.*add '\.\.\.' as the function body or remove the decorator",
        ):

            @decorator
            async def fn(x: str) -> str:
                """Represent an implemented standalone function, not a generation stub."""
                return f"static: {x}"

    @pytest.mark.parametrize("body", ["return 1", "return None", "pass", '"Doc only."', "..."])
    def test_raw_exec_requires_source_verifiable_ellipsis(self, body: str) -> None:
        """Reject unknown source instead of silently guessing generation from bytecode."""
        code = f"@strategy()\nasync def fn():\n    {body}\n"
        with pytest.raises(TypeError, match="source-verifiable"):
            exec(compile(code, "<standalone-no-source>", "exec"), {"strategy": strategy})

    @pytest.mark.asyncio
    async def test_exec_with_registered_source_still_generates(self, monkeypatch) -> None:
        """A source-backed dynamic standalone function still reaches its configured LLM."""
        fake = FakeLLMClient(scripted_responses=[_resp('{"value": "dynamic"}')])
        code = '''\
@strategy(PredictStrategy(), llm=fake)
async def classify(text: str) -> str:
    """Classify the supplied text."""
    ...
'''
        filename = "<standalone-with-registered-source>"
        monkeypatch.setitem(
            linecache.cache, filename, (len(code), None, code.splitlines(True), filename)
        )
        namespace = {
            "__name__": __name__,
            "strategy": strategy,
            "PredictStrategy": PredictStrategy,
            "fake": fake,
        }
        exec(compile(code, filename, "exec"), namespace)

        assert await namespace["classify"]("input") == "dynamic"
        assert fake.call_count == 1

    def test_non_async_raises_typeerror(self) -> None:
        with pytest.raises(TypeError, match="must be async"):

            @strategy(PredictStrategy(), llm=FakeLLMClient())
            def sync_fn(x: str) -> str:  # type: ignore[arg-type]
                """Sync {x}."""
                ...

    @pytest.mark.asyncio
    async def test_no_llm_raises_runtimeerror(self) -> None:
        @strategy(PredictStrategy())
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        with pytest.raises(RuntimeError, match="No LLM client"):
            await fn("test")

    def test_stacked_decorators_raise_valueerror(self) -> None:
        with pytest.raises(ValueError, match="Cannot stack multiple @strategy"):

            @strategy(PredictStrategy())
            @strategy(PredictStrategy(), llm=FakeLLMClient())
            async def fn(x: str) -> str:
                """Double-decorated {x}."""
                ...

    def test_plain_dict_context_accepted(self) -> None:
        """@strategy(context=dict) is accepted (no longer requires ScopedContext)."""

        @strategy(context={"focus": "testing"})
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        assert fn._strategy_context == {"focus": "testing"}


# ---------------------------------------------------------------------------
# PredictStrategy execution
# ---------------------------------------------------------------------------


class TestStandalonePredictStrategy:
    @pytest.mark.asyncio
    async def test_str_return(self) -> None:
        fake_llm = FakeLLMClient(scripted_responses=[_resp('{"value": "positive"}')])

        @strategy(PredictStrategy(), llm=fake_llm)
        async def classify(text: str) -> str:
            """Classify the sentiment of {text}."""
            ...

        assert await classify("I love this!") == "positive"

    @pytest.mark.asyncio
    async def test_pydantic_return(self) -> None:
        fake_llm = FakeLLMClient(
            scripted_responses=[_resp('{"name": "billing", "confidence": 0.95}')]
        )

        @strategy(PredictStrategy(), llm=fake_llm)
        async def categorize(text: str) -> Category:
            """Categorize the support ticket: {text}."""
            ...

        result = await categorize("I was charged twice")
        assert isinstance(result, Category)
        assert result.name == "billing"
        assert result.confidence == pytest.approx(0.95)

    @pytest.mark.asyncio
    async def test_int_return(self) -> None:
        fake_llm = FakeLLMClient(scripted_responses=[_resp('{"value": 7}')])

        @strategy(PredictStrategy(), llm=fake_llm)
        async def count_words(text: str) -> int:
            """Count the words in {text}."""
            ...

        assert await count_words("one two three") == 7

    @pytest.mark.asyncio
    async def test_sequential_calls_use_independent_responses(self) -> None:
        fake_llm = FakeLLMClient(
            scripted_responses=[
                _resp('{"value": "alpha"}'),
                _resp('{"value": "beta"}'),
            ]
        )

        @strategy(PredictStrategy(), llm=fake_llm)
        async def label(x: str) -> str:
            """Label {x}."""
            ...

        r1 = await label("first")
        r2 = await label("second")
        assert r1 == "alpha"
        assert r2 == "beta"
        assert fake_llm.call_count == 2


# ---------------------------------------------------------------------------
# CodeActStrategy execution
# ---------------------------------------------------------------------------


class TestStandaloneCodeActStrategy:
    @pytest.mark.asyncio
    async def test_single_shot_return(self) -> None:
        fake_llm = FakeLLMClient(
            scripted_responses=[_resp(tool_calls=[_exec('return_result(result="done")')])]
        )

        @strategy(CodeActStrategy(), llm=fake_llm)
        async def process(data: str) -> str:
            """Process {data}."""
            ...

        assert await process("input") == "done"

    @pytest.mark.asyncio
    async def test_multi_iteration(self) -> None:
        """execute_python → observe output → return_result."""
        fake_llm = FakeLLMClient(
            scripted_responses=[
                _resp(tool_calls=[_exec("x = 3 + 4\nprint(x)")]),
                _resp(tool_calls=[_ret(7)]),
            ]
        )

        @strategy(CodeActStrategy(), llm=fake_llm)
        async def compute(expr: str) -> int:
            """Compute {expr} and return the result."""
            ...

        assert await compute("3+4") == 7

    @pytest.mark.asyncio
    async def test_generated_helper_without_ellipsis_reports_error_and_recovers(self) -> None:
        """CodeAct sees the definition error and can correct it on the next turn."""
        fake_llm = RecordingFakeLLM(
            scripted_responses=[
                _resp(
                    tool_calls=[
                        _exec(
                            "@strategy(PredictStrategy())\n"
                            "async def classify_one(text: str) -> str:\n"
                            '    """Classify the supplied text."""'
                        )
                    ]
                ),
                _resp(tool_calls=[_ret("recovered")]),
            ]
        )

        @strategy(CodeActStrategy(), llm=fake_llm)
        async def run_batch(texts: list[str]) -> str:
            """Classify the supplied texts."""
            ...

        assert await run_batch(["great", "bad"]) == "recovered"
        assert fake_llm.call_count == 2

        recovery_context = "\n".join(
            str(message.get("content", "")) if isinstance(message, dict) else str(message)
            for message in fake_llm.all_calls[1]["messages"]
        )
        assert "@strategy(...) on standalone function 'classify_one'" in recovery_context
        assert "add '...' as the function body or remove the decorator" in recovery_context

    @pytest.mark.asyncio
    async def test_default_strategy_executes(self) -> None:
        """@strategy() with no strategy arg uses CodeActStrategy."""
        fake_llm = FakeLLMClient(
            scripted_responses=[_resp(tool_calls=[_exec('return_result(result="default_ok")')])]
        )

        @strategy(llm=fake_llm)
        async def process(data: str) -> str:
            """Process {data}."""
            ...

        assert await process("x") == "default_ok"

    @pytest.mark.asyncio
    async def test_calls_module_level_function(self) -> None:
        """Generated code can call module-level functions via exec_globals."""
        fake_llm = FakeLLMClient(
            scripted_responses=[_resp(tool_calls=[_exec("return_result(result=double(5))")])]
        )

        @strategy(CodeActStrategy(), llm=fake_llm)
        async def compute(n: int) -> int:
            """Double {n} using the helper."""
            ...

        # double(5) == 10 — the module-level function runs inside execute_python
        assert await compute(5) == 10

    @pytest.mark.asyncio
    async def test_accesses_module_constant(self) -> None:
        """Generated code can read module-level constants via exec_globals."""
        fake_llm = FakeLLMClient(
            scripted_responses=[_resp(tool_calls=[_exec("return_result(result=MODULE_CONSTANT)")])]
        )

        @strategy(CodeActStrategy(), llm=fake_llm)
        async def get_const() -> str:
            """Return the module-level constant."""
            ...

        assert await get_const() == MODULE_CONSTANT

    @pytest.mark.asyncio
    async def test_pydantic_model_as_return_type(self) -> None:
        """Module-level Pydantic model resolves correctly as CodeAct return type."""
        fake_llm = FakeLLMClient(
            scripted_responses=[
                _resp(
                    tool_calls=[_exec('return_result(result={"name": "tech", "confidence": 0.9})')]
                )
            ]
        )

        @strategy(CodeActStrategy(), llm=fake_llm)
        async def categorize(text: str) -> Category:
            """Categorize {text}."""
            ...

        result = await categorize("AI research paper")
        assert isinstance(result, Category)
        assert result.name == "tech"

    @pytest.mark.asyncio
    async def test_calls_inner_standalone_function(self) -> None:
        """Generated code can call another standalone generation function.

        _inner_classify is defined at module level with no llm=.  When called
        from within CodeAct's execute_python, _parent_agent_var is the outer
        standalone's agent stub, so _inner_classify inherits its LLM via cascade.
        """
        fake_llm = FakeLLMClient(
            scripted_responses=[
                # CodeAct turn: call _inner_classify, then return its result
                _resp(
                    tool_calls=[
                        _exec(
                            'result = await _inner_classify("great service")\n'
                            "return_result(result=result)"
                        )
                    ]
                ),
                # PredictStrategy response for _inner_classify
                _resp('{"value": "positive"}'),
            ]
        )

        @strategy(CodeActStrategy(), llm=fake_llm)
        async def classify_outer(text: str) -> str:
            """Classify {text} by delegating to _inner_classify."""
            ...

        result = await classify_outer("great service")
        assert result == "positive"
        assert fake_llm.call_count == 2


# ---------------------------------------------------------------------------
# LLM resolution cascade
# ---------------------------------------------------------------------------


class TestStandaloneLLMCascade:
    @pytest.mark.asyncio
    async def test_explicit_llm_used(self) -> None:
        explicit_llm = FakeLLMClient(scripted_responses=[_resp('{"value": "explicit"}')])

        @strategy(PredictStrategy(), llm=explicit_llm)
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        assert await fn("test") == "explicit"
        assert explicit_llm.call_count == 1

    @pytest.mark.asyncio
    async def test_parent_agent_llm_inherited(self) -> None:
        """When llm= is absent, LLM is inherited from _parent_agent_var."""
        from nooa.runtime.context_vars import _parent_agent_var

        parent_llm = FakeLLMClient(scripted_responses=[_resp('{"value": "from_parent"}')])

        class _FakeAgent:
            _llm = parent_llm

        @strategy(PredictStrategy())
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        token = _parent_agent_var.set(_FakeAgent())  # type: ignore[arg-type]
        try:
            result = await fn("test")
        finally:
            _parent_agent_var.reset(token)

        assert result == "from_parent"
        assert parent_llm.call_count == 1

    @pytest.mark.asyncio
    async def test_explicit_llm_overrides_parent(self) -> None:
        """Explicit llm= takes priority over the parent-agent cascade."""
        from nooa.runtime.context_vars import _parent_agent_var

        explicit_llm = FakeLLMClient(scripted_responses=[_resp('{"value": "explicit"}')])
        parent_llm = FakeLLMClient(scripted_responses=[_resp('{"value": "parent"}')])

        class _FakeAgent:
            _llm = parent_llm

        @strategy(PredictStrategy(), llm=explicit_llm)
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        token = _parent_agent_var.set(_FakeAgent())  # type: ignore[arg-type]
        try:
            result = await fn("test")
        finally:
            _parent_agent_var.reset(token)

        assert result == "explicit"
        assert explicit_llm.call_count == 1
        assert parent_llm.call_count == 0

    @pytest.mark.asyncio
    async def test_no_llm_no_parent_raises(self) -> None:
        @strategy(PredictStrategy())
        async def fn(x: str) -> str:
            """Process {x}."""
            ...

        with pytest.raises(RuntimeError, match="No LLM client"):
            await fn("test")


# ---------------------------------------------------------------------------
# History isolation — fresh EventManager per call
# ---------------------------------------------------------------------------


class TestStandaloneHistoryIsolation:
    @pytest.mark.asyncio
    async def test_sequential_calls_no_cross_history(self) -> None:
        """Second call must not see Task events from the first call."""
        CALL1 = "HISTORY_ISO_FIRST_xq7z"
        CALL2 = "HISTORY_ISO_SECOND_m3w9"

        recording_llm = RecordingFakeLLM(
            scripted_responses=[
                _resp('{"value": "r1"}'),
                _resp('{"value": "r2"}'),
            ]
        )

        @strategy(PredictStrategy(), llm=recording_llm)
        async def fn(text: str) -> str:
            """Classify {text}."""
            ...

        await fn(CALL1)
        await fn(CALL2)

        assert len(recording_llm.all_calls) == 2
        # ``default=str``: the rendered request carries a CacheBoundary marker.
        call2_messages = json.dumps(recording_llm.all_calls[1]["messages"], default=str)
        # If EventManager were shared, CALL1 would appear in call 2's history.
        assert CALL1 not in call2_messages, (
            "First call's task text leaked into second call — EventManager not fresh per call."
        )
        assert CALL2 in call2_messages

    @pytest.mark.asyncio
    async def test_parallel_calls_each_get_own_result(self) -> None:
        """asyncio.gather: each concurrent call produces an independent result."""
        recording_llm = RecordingFakeLLM(
            scripted_responses=[
                _resp('{"value": "p1"}'),
                _resp('{"value": "p2"}'),
                _resp('{"value": "p3"}'),
            ]
        )

        @strategy(PredictStrategy(), llm=recording_llm)
        async def fn(text: str) -> str:
            """Classify {text}."""
            ...

        results = await asyncio.gather(fn("a"), fn("b"), fn("c"))
        assert sorted(results) == ["p1", "p2", "p3"]
        assert recording_llm.call_count == 3

    @pytest.mark.asyncio
    async def test_repeated_calls_correct_independent_results(self) -> None:
        """Each call gets a fresh agent stub — no state accumulation across calls."""
        fake_llm = FakeLLMClient(
            scripted_responses=[
                _resp('{"value": "x"}'),
                _resp('{"value": "y"}'),
                _resp('{"value": "z"}'),
            ]
        )

        @strategy(PredictStrategy(), llm=fake_llm)
        async def fn(text: str) -> str:
            """Process {text}."""
            ...

        assert await fn("first") == "x"
        assert await fn("second") == "y"
        assert await fn("third") == "z"


# ---------------------------------------------------------------------------
# ScopedContext: context blocks and event filtering
# ---------------------------------------------------------------------------


class TestStandaloneScopedContext:
    @pytest.mark.asyncio
    async def test_context_block_in_system_prompt(self) -> None:
        """ScopedContext(context={...}) injects the key/value into the system prompt."""
        MARKER = "CONTEXT_BLOCK_MARKER_u8v2k"
        recording_llm = RecordingFakeLLM(scripted_responses=[_resp('{"value": "ok"}')])

        @strategy(
            PredictStrategy(),
            ScopedContext(context={"role": MARKER}),
            llm=recording_llm,
        )
        async def fn(text: str) -> str:
            """Process {text}."""
            ...

        await fn("some input")

        assert len(recording_llm.all_calls) == 1
        system_prompt = _get_system_prompt(recording_llm.all_calls[0])
        assert MARKER in system_prompt, (
            f"Context marker '{MARKER}' missing from system prompt.\n"
            f"System prompt (first 400 chars): {system_prompt[:400]}"
        )

    @pytest.mark.asyncio
    async def test_context_block_present_on_every_call(self) -> None:
        """Decorator context blocks appear on each independent call."""
        MARKER = "PER_CALL_CONTEXT_n4f7"
        recording_llm = RecordingFakeLLM(
            scripted_responses=[
                _resp('{"value": "r1"}'),
                _resp('{"value": "r2"}'),
            ]
        )

        @strategy(
            PredictStrategy(),
            ScopedContext(context={"note": MARKER}),
            llm=recording_llm,
        )
        async def fn(text: str) -> str:
            """Process {text}."""
            ...

        await fn("first")
        await fn("second")

        assert len(recording_llm.all_calls) == 2
        for i, call in enumerate(recording_llm.all_calls):
            system_prompt = _get_system_prompt(call)
            assert MARKER in system_prompt, f"Call {i}: context marker missing from system prompt"

    @pytest.mark.asyncio
    async def test_event_query_current_call_executes(self) -> None:
        """ScopedContext(events=EventQuery.current_call()) runs without error."""
        fake_llm = FakeLLMClient(
            scripted_responses=[_resp(tool_calls=[_exec('return_result(result="ok")')])]
        )

        @strategy(
            CodeActStrategy(),
            ScopedContext(events=EventQuery.current_call()),
            llm=fake_llm,
        )
        async def fn(text: str) -> str:
            """Process {text}."""
            ...

        assert await fn("test") == "ok"

    @pytest.mark.asyncio
    async def test_context_and_events_together(self) -> None:
        """ScopedContext with both context and events works end-to-end."""
        CTX_MARKER = "COMBINED_CTX_MARKER_z3r1"
        fake_llm = FakeLLMClient(
            scripted_responses=[_resp(tool_calls=[_exec('return_result(result="combined")')])]
        )

        @strategy(
            CodeActStrategy(),
            ScopedContext(
                context={"hint": CTX_MARKER},
                events=EventQuery.current_call(),
            ),
            llm=fake_llm,
        )
        async def fn(text: str) -> str:
            """Process {text}."""
            ...

        assert await fn("input") == "combined"


# ---------------------------------------------------------------------------
# prompt_cache_key sharding for standalone functions
# ---------------------------------------------------------------------------


class _CaptureKwargsLLM(FakeLLMClient):
    """FakeLLMClient that records ``prompt_cache_key`` from each acall."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.prompt_cache_keys: list[str | None] = []

    async def acall(
        self,
        messages: list[dict[str, Any]],
        tools: Any = None,
        output_model: Any = None,
        **kwargs: Any,
    ) -> LLMResponse:
        self.prompt_cache_keys.append(kwargs.get("prompt_cache_key"))
        return await super().acall(messages, tools, output_model, **kwargs)


class _StandaloneLimits(BaseModel):
    """A package config model, for the standalone ``configs=`` override."""

    a: int = 10


def _standalone_seen() -> list[int]:
    """What a standalone function's generated code sees: the configs in force."""
    from nooa.config import TruncationConfig, effective

    return [effective(TruncationConfig).capture.max_stdout, effective(_StandaloneLimits).a]


class TestStandaloneConfigOverrides:
    @pytest.mark.asyncio
    async def test_truncation_and_configs_overrides_apply(self) -> None:
        # #580 review: _make_adapter did not copy _strategy_truncation /
        # _strategy_configs, so a standalone override was silently dropped.
        from nooa.config import CaptureConfig, TruncationConfig

        fake_llm = FakeLLMClient(
            scripted_responses=[_resp(tool_calls=[_exec("return_result(_standalone_seen())")])]
        )

        @strategy(
            CodeActStrategy(),
            llm=fake_llm,
            truncation=TruncationConfig(capture=CaptureConfig(max_stdout=333)),
            configs=[_StandaloneLimits(a=44)],
        )
        async def probe() -> list[int]:
            """Call _standalone_seen() and return its result."""
            ...

        assert await probe() == [333, 44]


class TestStandaloneAgentIdSharding:
    """`prompt_cache_key` sharding contract for standalone functions.

    Each standalone call creates a fresh agent stub. The stub's ``_agent_id``
    feeds the actor's default prompt-cache-key derivation.
    The id must satisfy three properties:

    1. Same function in the same process → same shard (fan-out cache hits).
    2. Different functions in the same process → different shards (no benefit
       to sharing because their cacheable prefixes already diverge).
    3. Same function in different processes → different shards (50 parallel
       benchmark trials shouldn't stack onto a single shard above the
       per-shard rate-limit ceiling).

    The wrapper derives the id from a per-process token blended with the
    decorated function's identity (module + qualname).
    """

    @pytest.mark.asyncio
    async def test_same_function_repeated_calls_share_cache_key(self) -> None:
        """Two calls to the same standalone function → identical prompt_cache_key."""
        fake_llm = _CaptureKwargsLLM(
            scripted_responses=[
                _resp('{"value": "first"}'),
                _resp('{"value": "second"}'),
            ]
        )

        @strategy(PredictStrategy(), llm=fake_llm)
        async def classify(text: str) -> str:
            """Classify {text}."""
            ...

        await classify("first")
        await classify("second")

        assert len(fake_llm.prompt_cache_keys) == 2
        assert fake_llm.prompt_cache_keys[0] == fake_llm.prompt_cache_keys[1]
        assert fake_llm.prompt_cache_keys[0] is not None

    @pytest.mark.asyncio
    async def test_different_functions_get_different_cache_keys(self) -> None:
        """Two different standalone functions → different prompt_cache_keys."""
        fake_llm = _CaptureKwargsLLM(
            scripted_responses=[
                _resp('{"value": "en"}'),
                _resp('{"value": "pos"}'),
            ]
        )

        @strategy(PredictStrategy(), llm=fake_llm)
        async def detect_language(text: str) -> str:
            """Detect the language of {text}."""
            ...

        @strategy(PredictStrategy(), llm=fake_llm)
        async def detect_sentiment(text: str) -> str:
            """Detect the sentiment of {text}."""
            ...

        await detect_language("hello")
        await detect_sentiment("hello")

        assert len(fake_llm.prompt_cache_keys) == 2
        assert fake_llm.prompt_cache_keys[0] != fake_llm.prompt_cache_keys[1]

    @pytest.mark.asyncio
    async def test_parallel_fanout_shares_cache_key(self) -> None:
        """asyncio.gather() over the same standalone function shares one shard.

        This is the load pattern the fresh-uuid behaviour broke most visibly —
        N parallel calls to ``summarise`` would have produced N different keys
        and lost all shared-prefix cache benefit.
        """
        fake_llm = _CaptureKwargsLLM(
            scripted_responses=[_resp(f'{{"value": "r{i}"}}') for i in range(5)]
        )

        @strategy(PredictStrategy(), llm=fake_llm)
        async def summarise(text: str) -> str:
            """Summarise {text} in one sentence."""
            ...

        await asyncio.gather(*(summarise(f"text-{i}") for i in range(5)))

        assert len(fake_llm.prompt_cache_keys) == 5
        assert len(set(fake_llm.prompt_cache_keys)) == 1, (
            f"Expected all 5 fan-out calls to share one prompt_cache_key, got "
            f"{set(fake_llm.prompt_cache_keys)!r}"
        )

    @pytest.mark.asyncio
    async def test_agent_id_carries_per_process_token(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Changing the module-level per-process token changes the shard.

        This is what spreads load when the same code is run as N separate
        Python processes — each gets a different ``_PROCESS_AGENT_ID`` at
        import time, so two trials of ``benchmark.py`` calling ``summarise``
        end up on different shards.
        """
        from nooa import standalone as standalone_mod

        fake_llm = _CaptureKwargsLLM(
            scripted_responses=[_resp('{"value": "x"}'), _resp('{"value": "y"}')]
        )

        def make_summarise():
            @strategy(PredictStrategy(), llm=fake_llm)
            async def summarise(text: str) -> str:
                """Summarise the input."""
                ...

            return summarise

        monkeypatch.setattr(standalone_mod, "_PROCESS_AGENT_ID", "process1")
        first = make_summarise()
        monkeypatch.setattr(standalone_mod, "_PROCESS_AGENT_ID", "process2")
        second = make_summarise()

        await first("input")
        await second("input")

        assert fake_llm.prompt_cache_keys[0] != fake_llm.prompt_cache_keys[1]

    @pytest.mark.asyncio
    async def test_long_standalone_identity_produces_bounded_cache_key(self) -> None:
        """Long package and qualified names cannot exceed the provider limit."""
        fake_llm = _CaptureKwargsLLM(scripted_responses=[_resp('{"value": "ok"}')])

        async def summarise_document(text: str) -> str:
            """Summarise the document."""
            ...

        summarise_document.__module__ = "myproject.agents.summarization.pipeline"
        summarise_document.__qualname__ = "DocumentSummarizer.summarise_document"
        wrapped = strategy(PredictStrategy(), llm=fake_llm)(summarise_document)

        await wrapped("input")

        key = fake_llm.prompt_cache_keys[0]
        assert key is not None
        assert key.startswith("nooa-")
        assert len(key) <= 64

    @pytest.mark.asyncio
    async def test_long_agent_strategy_name_produces_bounded_cache_key_with_middleware(
        self,
    ) -> None:
        """Long custom strategy names are bounded on the middleware path too."""

        class MultiStepResearchPlanningAndVerificationStrategy(PredictStrategy):
            pass

        fake_llm = _CaptureKwargsLLM(scripted_responses=[_resp('{"value": "ok"}')])

        class SummarizerAgent(Agent, llm=fake_llm):
            @strategy(MultiStepResearchPlanningAndVerificationStrategy())
            async def summarise(self, text: str) -> str:
                """Summarise the text."""
                ...

        observed_keys: list[str | None] = []

        async def passthrough(ctx, call_next):
            result = await call_next(ctx)
            observed_keys.append(ctx.params.get("prompt_cache_key"))
            return result

        agent = SummarizerAgent()
        agent.event_manager.intercept("llm_call", passthrough)
        await agent.summarise("input")

        key = fake_llm.prompt_cache_keys[0]
        assert key is not None
        assert key.startswith("nooa-")
        assert len(key) <= 64
        assert observed_keys == [key]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_middleware", [False, True])
    async def test_explicit_cache_key_is_preserved(self, with_middleware: bool) -> None:
        """Explicit request keys survive both runtime call paths unchanged."""
        explicit_key = "caller-selected-cache-key"

        class ExplicitKeyStrategy(PredictStrategy):
            def _build_sampling_kwargs(self) -> dict[str, Any]:
                return {**super()._build_sampling_kwargs(), "prompt_cache_key": explicit_key}

        fake_llm = _CaptureKwargsLLM(scripted_responses=[_resp('{"value": "ok"}')])

        class Summarizer(Agent, llm=fake_llm):
            @strategy(ExplicitKeyStrategy())
            async def summarise(self, text: str) -> str:
                """Summarise the input."""
                ...

        async def passthrough(ctx, call_next):
            return await call_next(ctx)

        agent = Summarizer()
        if with_middleware:
            agent.event_manager.intercept("llm_call", passthrough)
        await agent.summarise("input")

        assert fake_llm.prompt_cache_keys == [explicit_key]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_middleware", [False, True])
    async def test_same_agent_different_strategies_get_different_keys(
        self, with_middleware: bool
    ) -> None:
        """Strategy identity separates default keys within the same agent."""

        class AlternatePredictStrategy(PredictStrategy):
            pass

        fake_llm = _CaptureKwargsLLM(scripted_responses=[_resp('{"value": "ok"}')] * 3)

        class Summarizer(Agent, llm=fake_llm):
            @strategy(PredictStrategy())
            async def summarise(self, text: str) -> str:
                """Summarise the input."""
                ...

            @strategy(AlternatePredictStrategy())
            async def alternate(self, text: str) -> str:
                """Summarise the input."""
                ...

        async def passthrough(ctx, call_next):
            return await call_next(ctx)

        agent = Summarizer()
        if with_middleware:
            agent.event_manager.intercept("llm_call", passthrough)
        await agent.summarise("input")
        await agent.alternate("input")
        await agent.summarise("input")

        first, alternate, repeated = fake_llm.prompt_cache_keys
        assert first is not None
        assert alternate is not None
        assert first == repeated
        assert first != alternate
