# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``LLM.estimate_tokens``: the default estimate, its calibration and its callers."""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
from typing import Any, ClassVar

from pydantic import BaseModel

from nooa.llm import (
    LLM,
    CacheBoundary,
    Capabilities,
    Input,
    Instructions,
    LLMAdapterBase,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    Reasoning,
    Text,
    Tool,
    ToolCall,
    ToolResult,
)
from nooa.llm.estimate import (
    DEFAULT_TOKENS_PER_CHAR,
    MEDIA_CHARS,
    REASONING_CHARS,
    default_estimate,
    estimate_text_tokens,
)
from nooa.llm.testing import FAKE_CAPABILITIES, fake_llm
from nooa.media import Image


class Args(BaseModel):
    city: str


def _schema_chars(model: type[BaseModel]) -> int:
    return len(json.dumps(model.model_json_schema(), separators=(",", ":")))


class ScriptedAdapter(LLMAdapterBase):
    """An adapter on the default base, answering with the given input-token count."""

    connection_settings: ClassVar[tuple[str, ...]] = ()
    capabilities: Capabilities = FAKE_CAPABILITIES
    max_output_tokens: int | None = None

    def __init__(self, input_tokens: int | None) -> None:
        self.input_tokens = input_tokens

    def _reply(self) -> LLMResponse:
        usage = None if self.input_tokens is None else LLMUsage(input_tokens=self.input_tokens)
        return LLMResponse(output=Output(parts=(Text(text="ok"),)), usage=usage, model_name="m")

    def send(self, request: LLMRequest) -> LLMResponse:
        return self._reply()

    async def asend(self, request: LLMRequest) -> LLMResponse:
        await asyncio.sleep(0)
        return self._reply()


def _request(text: str) -> LLMRequest:
    return LLMRequest(turns=(Input(parts=(text,)),))


# ---- the default estimate ----


def test_estimate_tokens_is_synchronous():
    assert not inspect.iscoroutinefunction(LLM.estimate_tokens)
    assert not inspect.iscoroutinefunction(LLMAdapterBase.estimate_tokens)


def test_default_estimate_of_turns_counts_every_part():
    turns = (
        Instructions(text="i" * 40),
        Input(parts=("u" * 100, ToolResult(tool_call_id="c1", content="r" * 20))),
        Output(
            parts=(
                Reasoning(text="t" * 8),
                Text(text="a" * 12),
                ToolCall(id="c1", name="look", arguments='{"q": 1}'),
            )
        ),
        CacheBoundary(),
    )
    assert default_estimate(turns, 1.0) == 40 + 120 + 8 + 12 + len("look") + len('{"q": 1}')
    llm = fake_llm()
    expected = sum(
        round(default_estimate((turn,), 1.0) * DEFAULT_TOKENS_PER_CHAR) for turn in turns
    )
    assert llm.estimate_tokens(turns) == expected


def test_parts_count_on_their_own():
    parts = ("x" * 40, Text(text="y" * 20), ToolResult(tool_call_id="c", content="z" * 8))
    assert fake_llm().estimate_tokens(parts) == 10 + 5 + 2
    assert fake_llm().estimate_tokens((Input(parts=("x" * 40,)),)) == 10


def test_the_default_estimate_of_turns_and_parts_is_additive():
    llm = LLM(ScriptedAdapter(None), model="m")
    items = [
        Instructions(text="i" * 37),
        Input(parts=("u" * 101,)),
        "v" * 13,
        Text(text="w" * 7),
        Output(parts=(ToolCall(id="c", name="look", arguments="{}"),)),
    ]
    for i in range(len(items)):
        left, right = items[:i], items[i:]
        assert llm.estimate_tokens(items) == llm.estimate_tokens(left) + llm.estimate_tokens(right)
    assert llm.estimate_tokens([]) == 0


def test_default_estimate_of_a_request_adds_tools_and_output_type():
    tool = Tool(name="weather", description="Weather in a city.", parameters_model=Args)
    turns = (Input(parts=("x" * 400,)),)
    request = LLMRequest(turns=turns, tools=(tool,), output_type=Args)
    extra = len("weather") + len("Weather in a city.") + 2 * _schema_chars(Args)
    assert default_estimate(request, 1.0) == 400 + extra
    llm = LLM(ScriptedAdapter(None), model="m")
    assert llm.estimate_tokens(request) == llm.estimate_tokens(turns) + round(
        extra * DEFAULT_TOKENS_PER_CHAR
    )


def test_media_and_opaque_reasoning_count_an_allowance():
    image = Image.from_bytes(b"\x89PNG\r\n\x1a\n" + b"0" * 64, media_type="image/png")
    turns = (
        Input(parts=(image, ToolResult(tool_call_id="c", content=(image, "ab")))),
        Output(parts=(Reasoning(text="", native={"encrypted": "zzz"}), Reasoning(text=""))),
    )
    assert default_estimate(turns, 1.0) == 2 * MEDIA_CHARS + 2 + REASONING_CHARS


def test_estimate_text_tokens_without_a_model_uses_the_default_ratio():
    assert estimate_text_tokens(None, "") == 0
    assert estimate_text_tokens(object(), "x" * 100) == 25
    assert estimate_text_tokens(fake_llm(), "x" * 100) == 25


# ---- calibration ----


async def test_a_reply_calibrates_the_adapter_ratio():
    adapter = ScriptedAdapter(input_tokens=600)
    llm = LLM(adapter, model="m")
    request = _request("x" * 1_000)
    assert llm.estimate_tokens(request) == 250  # the default before any reply
    await llm.acall(request)
    assert llm.estimate_tokens(request) == 600
    # later replies move the ratio halfway towards theirs
    adapter.input_tokens = 200
    llm.call(request)
    assert llm.estimate_tokens(request) == 400


async def test_a_reply_without_input_tokens_leaves_the_ratio():
    llm = LLM(ScriptedAdapter(input_tokens=None), model="m")
    await llm.acall(_request("x" * 100))
    assert llm.estimate_tokens(_request("x" * 1_000)) == 250


async def test_the_ratio_belongs_to_the_adapter_instance():
    first, second = ScriptedAdapter(900), ScriptedAdapter(None)
    await LLM(first, model="m").acall(_request("x" * 1_000))
    assert first.estimate_tokens(_request("x" * 1_000)) == 900
    assert second.estimate_tokens(_request("x" * 1_000)) == 250
    # an LLM sharing the adapter shares its calibration
    assert LLM(first, model="m").estimate_tokens(_request("x" * 1_000)) == 900


async def test_concurrent_calls_keep_one_consistent_ratio():
    adapter = ScriptedAdapter(input_tokens=500)
    llm = LLM(adapter, model="m")
    requests = [_request("x" * 1_000) for _ in range(50)]

    async def estimate_soon(request: LLMRequest) -> int:
        await asyncio.sleep(0)
        return llm.estimate_tokens(request)

    results = await asyncio.gather(
        *(llm.acall(request) for request in requests),
        *(estimate_soon(request) for request in requests),
    )
    assert all(value in (250, 500) for value in results[50:])
    # every reply reports the same 0.5 tokens per char: the ratio is exactly that
    assert llm.estimate_tokens(requests[0]) == 500


def test_updates_from_threads_keep_the_ratio_in_range():
    adapter = ScriptedAdapter(None)
    request = _request("x" * 100)

    def observe(tokens: int) -> None:
        for _ in range(200):
            adapter.observe_usage(request, LLMUsage(input_tokens=tokens))

    threads = [threading.Thread(target=observe, args=(t,)) for t in (20, 40, 60, 80)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert 20 <= adapter.estimate_tokens(request) <= 80


async def test_an_adapter_may_override_the_estimate():
    class Exact(ScriptedAdapter):
        def estimate_tokens(self, items: object) -> int:
            return 7

    assert LLM(Exact(None), model="m").estimate_tokens(_request("x" * 1_000)) == 7


async def test_the_fake_llm_estimates_and_calibrates_without_changes():
    llm = fake_llm("ok", usage=LLMUsage(input_tokens=300))
    request = _request("x" * 1_000)
    assert llm.estimate_tokens(request) == 250
    await llm.acall(request)
    assert llm.estimate_tokens(request) == 300


# ---- callers ----


async def test_the_runtime_budgets_blocks_with_the_llm_estimate():
    """The actor counts each block, and the request, with the LLM's estimate."""
    from nooa import Agent
    from nooa.runtime.actor import _current_llm_var

    seen: list[Any] = []
    llm = fake_llm(capabilities=FAKE_CAPABILITIES.model_copy(update={"context_window": 8192}))
    original = llm.estimate_tokens

    def recording(items):
        seen.append(items)
        return original(items)

    llm.estimate_tokens = recording  # type: ignore[method-assign]

    class A(Agent, llm=llm):
        async def respond(self, prompt: str) -> str:
            """Respond."""
            ...

    agent = A()
    token = _current_llm_var.set(llm)
    try:
        await agent.runtime._build_messages(type(agent).respond, call_args=(agent, "hi"))
    finally:
        _current_llm_var.reset(token)
    blocks = seen[:-1]
    assert blocks  # each budgeted block was counted as one text part
    assert all(len(items) == 1 and isinstance(items[0], str) for items in blocks)
    # the estimate of the request's turns stands in before usage is reported
    assert agent.runtime.estimated_prompt_tokens == original(seen[-1])


def test_the_summarizer_caps_its_input_with_the_summary_llm_estimate():
    from nooa import Agent
    from nooa.agents import SummarizationAgent
    from nooa.events import Message

    llm = fake_llm(capabilities=FAKE_CAPABILITIES.model_copy(update={"context_window": 2000}))
    counted: list[object] = []
    original = llm.estimate_tokens

    def counting(items):
        counted.append(items)
        return original(items)

    llm.estimate_tokens = counting  # type: ignore[method-assign]

    class A(Agent, llm=llm):
        async def chat(self, m: str) -> str:
            """Chat."""
            ...

    agent = A()
    for i in range(10):
        agent.event_manager.add(Message(content=f"event {i}"))
    summarizer = SummarizationAgent(agent)
    tags = agent.event_manager.keys()
    summarizer._render_range_to_markdown(tags[0], tags[-1])
    assert len(counted) == 10
