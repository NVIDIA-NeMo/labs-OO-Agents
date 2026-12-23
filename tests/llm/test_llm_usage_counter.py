# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``LLM`` counts the token usage of its calls in a ``UsageCounter``.

The counter is the one the ``LLM`` was built with, else the current one set
with ``counting_usage``, else none.
"""

import asyncio

import pytest

from nooa.llm import (
    Input,
    LLMRequest,
    LLMResponse,
    LLMUsage,
    Output,
    OutputLimit,
    Refused,
    Text,
    UsageCounter,
    counting_usage,
)
from nooa.llm.testing import FakeAdapter, FakeLLM, fake_llm

REQUEST = LLMRequest(turns=(Input(parts=("hi",)),))


def _usage(input_tokens, output_tokens):
    return LLMUsage(input_tokens=input_tokens, output_tokens=output_tokens)


def _counted_llm(*script, usage, counter):
    """A fake ``LLM`` built with its own ``usage`` counter."""
    return FakeLLM(FakeAdapter(*script, usage=usage), usage=counter)


def test_a_counter_adds_usage_and_an_unknown_part_makes_the_total_unknown():
    counter = UsageCounter()
    assert counter.as_dict() == {"input_tokens": 0, "output_tokens": 0}
    counter.add(_usage(5, 2))
    counter.add(LLMUsage(output_tokens=1))
    assert counter.as_dict() == {"input_tokens": None, "output_tokens": 3}
    counter.add(_usage(1, 1))
    assert counter.as_dict() == {"input_tokens": None, "output_tokens": 4}
    counter.add(None)
    assert counter.as_dict() == {"input_tokens": None, "output_tokens": None}


@pytest.mark.asyncio
async def test_the_llm_counts_into_its_own_counter():
    counter = UsageCounter()
    llm = _counted_llm("a", "b", usage=_usage(10, 2), counter=counter)
    await llm.acall(REQUEST)
    await llm.acall(REQUEST)
    assert counter.as_dict() == {"input_tokens": 20, "output_tokens": 4}


def test_the_llm_counts_into_the_current_counter_and_an_inner_one_replaces_it():
    llm = fake_llm("a", "b", "c", usage=_usage(5, 1))
    llm.call(REQUEST)  # no counter: not counted anywhere
    outer = UsageCounter()
    with counting_usage(outer) as given:
        assert given is outer
        with counting_usage() as inner:
            llm.call(REQUEST)
        llm.call(REQUEST)  # the outer counter is current again
    assert inner.as_dict() == {"input_tokens": 5, "output_tokens": 1}
    assert outer.as_dict() == {"input_tokens": 5, "output_tokens": 1}


@pytest.mark.asyncio
async def test_the_llm_s_own_counter_wins_over_the_current_one():
    own = UsageCounter()
    llm = _counted_llm("a", usage=_usage(7, 3), counter=own)
    with counting_usage() as current:
        await llm.acall(REQUEST)
    assert own.as_dict() == {"input_tokens": 7, "output_tokens": 3}
    assert current.as_dict() == {"input_tokens": 0, "output_tokens": 0}


@pytest.mark.asyncio
@pytest.mark.parametrize("error_type", [OutputLimit, Refused])
async def test_the_partial_reply_of_a_cut_off_or_refused_call_is_counted(error_type):
    partial = LLMResponse(
        output=Output(parts=(Text(text="so far"),)), usage=_usage(100, 50), model_name="m"
    )
    with counting_usage() as counter:
        with pytest.raises(error_type):
            await fake_llm(error_type("stopped", partial=partial)).acall(REQUEST)
    assert counter.as_dict() == {"input_tokens": 100, "output_tokens": 50}

    with counting_usage() as counter:
        with pytest.raises(error_type):
            await fake_llm(error_type("stopped")).acall(REQUEST)  # no partial reply
    assert counter.as_dict() == {"input_tokens": 0, "output_tokens": 0}


@pytest.mark.asyncio
async def test_a_reply_without_usage_makes_both_totals_unknown():
    reply = LLMResponse(output=Output(parts=(Text(text="b"),)), usage=None, model_name="m")
    with counting_usage() as counter:
        await fake_llm("a", usage=_usage(5, 2)).acall(REQUEST)
        await fake_llm(reply).acall(REQUEST)
    assert counter.as_dict() == {"input_tokens": None, "output_tokens": None}


@pytest.mark.asyncio
async def test_concurrent_tasks_with_their_own_counters_stay_apart():
    async def run(n):
        llm = fake_llm(*["x"] * n, usage=_usage(10, 1))
        with counting_usage() as counter:
            for _ in range(n):
                await llm.acall(REQUEST)
                await asyncio.sleep(0)
        return counter.as_dict()

    results = await asyncio.gather(run(1), run(2), run(3))
    assert results == [
        {"input_tokens": 10, "output_tokens": 1},
        {"input_tokens": 20, "output_tokens": 2},
        {"input_tokens": 30, "output_tokens": 3},
    ]


@pytest.mark.asyncio
async def test_child_tasks_add_to_the_counter_of_the_code_that_started_them():
    llm = fake_llm("a", "b", usage=_usage(2, 1))
    with counting_usage() as counter:
        await asyncio.gather(
            asyncio.create_task(llm.acall(REQUEST)), asyncio.create_task(llm.acall(REQUEST))
        )
    assert counter.as_dict() == {"input_tokens": 4, "output_tokens": 2}


def test_threads_sharing_a_counter_lose_no_counts():
    from concurrent.futures import ThreadPoolExecutor

    counter = UsageCounter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(lambda _: counter.add(_usage(1, 2)), range(2000)))
    assert counter.as_dict() == {"input_tokens": 2000, "output_tokens": 4000}
