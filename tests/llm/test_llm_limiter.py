# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Admission through a shared limiter: ConcurrencyLimiter and how LLM uses it."""

from __future__ import annotations

import asyncio

import pytest

from nooa.llm import (
    LLM,
    Capabilities,
    ConcurrencyLimiter,
    Input,
    Limiter,
    LLMFailure,
    LLMRateLimited,
    LLMRequest,
    LLMResponse,
    LLMTransient,
    Output,
    RetrySettings,
    Text,
)

SCOPE = "limited:m"
NO_JITTER = RetrySettings(jitter=0.0)


def answer() -> LLMResponse:
    return LLMResponse(
        output=Output(parts=(Text(text="ok"),), replay_scope=SCOPE),
        finish_reason="stop",
        model_name="m",
    )


def request() -> LLMRequest:
    return LLMRequest(turns=[Input(parts=["hi"])])


class FakeClock:
    """A clock that only moves when something sleeps on it; sleeps yield to the loop."""

    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    async def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds
        await asyncio.sleep(0)


class Gate:
    """Adapter whose sends block until released; counts how many run at once."""

    replay_scope = SCOPE

    def __init__(self, *script) -> None:
        self.capabilities = Capabilities()
        self.script = list(script)
        self.running = 0
        self.peak = 0
        self.calls = 0
        self.release = asyncio.Event()
        self.release.set()

    async def send(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        self.running += 1
        self.peak = max(self.peak, self.running)
        try:
            await self.release.wait()
            item = self.script.pop(0) if self.script else answer()
            if isinstance(item, BaseException):
                raise item
            return item
        finally:
            self.running -= 1

    def send_sync(self, request: LLMRequest) -> LLMResponse:
        self.calls += 1
        item = self.script.pop(0) if self.script else answer()
        if isinstance(item, BaseException):
            raise item
        return item


class RecordingLimiter:
    """A Limiter that records what the LLM asks of it."""

    def __init__(self) -> None:
        self.events: list[tuple[str, str, float | None]] = []

    def slot(self, key: str):
        limiter = self

        class _Slot:
            async def __aenter__(self) -> None:
                limiter.events.append(("enter", key, None))

            async def __aexit__(self, *exc) -> None:
                limiter.events.append(("exit", key, None))

        return _Slot()

    def cool_down(self, key: str, seconds: float) -> None:
        self.events.append(("cool_down", key, seconds))


def test_implementations_are_limiters():
    assert isinstance(ConcurrencyLimiter(1), Limiter)
    assert isinstance(RecordingLimiter(), Limiter)


def test_max_concurrent_must_be_positive():
    with pytest.raises(ValueError):
        ConcurrencyLimiter(0)


async def test_concurrency_is_capped_per_key():
    limiter = ConcurrencyLimiter(2)
    adapter = Gate()
    adapter.release.clear()
    llm = LLM(adapter, model="m", limiter=limiter, limiter_key="ep")
    tasks = [asyncio.create_task(llm.acall(request())) for _ in range(5)]
    for _ in range(5):
        await asyncio.sleep(0)
    assert adapter.running == 2
    adapter.release.set()
    await asyncio.gather(*tasks)
    assert adapter.peak == 2 and adapter.calls == 5


async def test_keys_are_limited_apart():
    limiter = ConcurrencyLimiter(1)
    adapter = Gate()
    adapter.release.clear()
    a = LLM(adapter, model="m", limiter=limiter, limiter_key="a")
    b = LLM(adapter, model="m", limiter=limiter, limiter_key="b")
    tasks = [asyncio.create_task(llm.acall(request())) for llm in (a, b)]
    for _ in range(5):
        await asyncio.sleep(0)
    assert adapter.running == 2
    adapter.release.set()
    await asyncio.gather(*tasks)


async def test_the_slot_is_held_per_attempt_and_released_before_the_backoff():
    limiter = RecordingLimiter()
    waits: list[float] = []

    async def sleep(seconds: float) -> None:
        limiter.events.append(("sleep", "", seconds))
        waits.append(seconds)

    adapter = Gate(LLMTransient("x"), answer())
    llm = LLM(adapter, model="m", retry=NO_JITTER, sleep=sleep, limiter=limiter, limiter_key="ep")
    await llm.acall(request())
    assert limiter.events == [
        ("enter", "ep", None),
        ("exit", "ep", None),
        ("sleep", "", 1.0),
        ("enter", "ep", None),
        ("exit", "ep", None),
    ]


async def test_a_backoff_does_not_block_other_calls():
    limiter = ConcurrencyLimiter(1)
    backing_off = asyncio.Event()
    resume = asyncio.Event()

    async def sleep(seconds: float) -> None:
        backing_off.set()
        await resume.wait()

    first = LLM(
        Gate(LLMTransient("x"), answer()),
        model="m",
        retry=NO_JITTER,
        sleep=sleep,
        limiter=limiter,
        limiter_key="ep",
    )
    second = LLM(Gate(), model="m", limiter=limiter, limiter_key="ep")
    task = asyncio.create_task(first.acall(request()))
    await backing_off.wait()
    await asyncio.wait_for(second.acall(request()), timeout=1)
    resume.set()
    await task


async def test_a_rate_limit_cools_down_the_key_with_retry_after():
    limiter = RecordingLimiter()

    async def sleep(seconds: float) -> None:
        pass

    adapter = Gate(LLMRateLimited("slow", retry_after=4.0), answer())
    llm = LLM(adapter, model="m", retry=NO_JITTER, sleep=sleep, limiter=limiter, limiter_key="ep")
    await llm.acall(request())
    assert ("cool_down", "ep", 4.0) in limiter.events


async def test_without_retry_after_the_cooldown_is_the_backoff():
    limiter = RecordingLimiter()

    async def sleep(seconds: float) -> None:
        pass

    adapter = Gate(LLMRateLimited("slow"), answer())
    llm = LLM(adapter, model="m", retry=NO_JITTER, sleep=sleep, limiter=limiter, limiter_key="ep")
    await llm.acall(request())
    assert ("cool_down", "ep", NO_JITTER.rate_limit_base_delay) in limiter.events


async def test_a_rate_limit_that_is_not_retried_still_cools_down():
    limiter = RecordingLimiter()
    adapter = Gate(LLMRateLimited("slow", retry_after=3600))
    llm = LLM(adapter, model="m", retry=NO_JITTER, limiter=limiter, limiter_key="ep")
    with pytest.raises(LLMRateLimited):
        await llm.acall(request())
    assert ("cool_down", "ep", 3600) in limiter.events


async def test_other_failures_do_not_cool_down():
    limiter = RecordingLimiter()

    async def sleep(seconds: float) -> None:
        pass

    adapter = Gate(LLMTransient("x"), answer())
    llm = LLM(adapter, model="m", retry=NO_JITTER, sleep=sleep, limiter=limiter, limiter_key="ep")
    await llm.acall(request())
    assert not [e for e in limiter.events if e[0] == "cool_down"]


async def test_a_cooldown_is_shared_by_every_llm_on_the_limiter():
    clock = FakeClock()
    limiter = ConcurrencyLimiter(4, clock=clock, sleep=clock.sleep)

    async def no_wait(seconds: float) -> None:
        pass

    hit = LLM(
        Gate(LLMRateLimited("slow", retry_after=5.0), answer()),
        model="m",
        retry=NO_JITTER,
        sleep=no_wait,
        limiter=limiter,
        limiter_key="ep",
    )
    other_adapter = Gate()
    other = LLM(other_adapter, model="m", limiter=limiter, limiter_key="ep")
    elsewhere = LLM(Gate(), model="m", limiter=limiter, limiter_key="another")
    await hit.acall(request())
    assert clock.now == 5.0  # the retry of ``hit`` waited out its own cooldown
    clock.sleeps.clear()
    limiter.cool_down("ep", 2.0)
    await other.acall(request())
    assert clock.sleeps == [2.0] and other_adapter.calls == 1
    clock.sleeps.clear()
    await elsewhere.acall(request())
    assert clock.sleeps == []


async def test_a_shorter_cooldown_does_not_end_a_longer_one():
    clock = FakeClock()
    limiter = ConcurrencyLimiter(1, clock=clock, sleep=clock.sleep)
    limiter.cool_down("ep", 10.0)
    limiter.cool_down("ep", 1.0)
    async with limiter.slot("ep"):
        pass
    assert clock.now == 10.0


async def test_a_cooldown_started_while_waiting_for_the_slot_is_waited_out():
    clock = FakeClock()
    limiter = ConcurrencyLimiter(1, clock=clock, sleep=clock.sleep)

    async def second() -> float:
        async with limiter.slot("ep"):
            return clock.now

    async with limiter.slot("ep"):
        task = asyncio.create_task(second())
        await asyncio.sleep(0)
        limiter.cool_down("ep", 3.0)
    assert await task == 3.0


async def test_no_limiter_keeps_calls_unlimited():
    adapter = Gate()
    adapter.release.clear()
    llm = LLM(adapter, model="m")
    tasks = [asyncio.create_task(llm.acall(request())) for _ in range(5)]
    for _ in range(5):
        await asyncio.sleep(0)
    assert adapter.running == 5
    adapter.release.set()
    await asyncio.gather(*tasks)


def test_sync_calls_bypass_the_limiter():
    limiter = RecordingLimiter()
    waits: list[float] = []
    adapter = Gate(LLMRateLimited("slow", retry_after=1.0), answer())
    llm = LLM(
        adapter,
        model="m",
        retry=NO_JITTER,
        sleep_sync=waits.append,
        limiter=limiter,
        limiter_key="ep",
    )
    llm.call(request())
    assert limiter.events == [] and waits == [1.0]


async def test_failures_are_unchanged_by_the_limiter():
    adapter = Gate(LLMTransient("x"))
    llm = LLM(
        adapter,
        model="m",
        retry=RetrySettings(max_retries=0),
        limiter=ConcurrencyLimiter(1),
        limiter_key="ep",
    )
    with pytest.raises(LLMFailure) as caught:
        await llm.acall(request())
    assert isinstance(caught.value, LLMTransient)
