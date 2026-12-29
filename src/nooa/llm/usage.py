# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Counting the tokens that ``LLM`` calls use.

Each ``LLM.acall`` and ``LLM.call``, and each ``DecisionModel.adecide`` and
``DecisionModel.decide``, adds its reply's usage to every active
``UsageCounter``: the counters of all the ``counting_usage`` blocks it runs
in. Nested counters are inclusive: an outer counter also counts the calls
made inside an inner block. A counter active twice (the same object in two
nested blocks) counts each reply once. A reply that ends in ``OutputLimit``,
``Refused`` or ``InvalidOutput`` adds the usage of its partial response (it
was still paid for); another failure adds nothing. A call is counted once,
for its final reply, not for each retry.

The active counters live in a context variable: the asyncio tasks started
inside a block share them, and concurrent runs with their own block stay
apart. A plain thread (``threading.Thread``, ``loop.run_in_executor``) does
not copy the context, so its calls are not counted; use
``asyncio.to_thread`` or ``contextvars.copy_context().run`` to keep the
counters::

    with counting_usage() as usage:
        await llm.acall(request)
        with counting_usage() as inner:
            await llm.acall(request)
    usage.as_dict()  # both calls
    inner.as_dict()  # the second call only
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

from nooa.llm.types import LLMUsage

__all__ = ["UsageCounter", "counting_usage"]


class UsageCounter:
    """Running totals of input and output tokens, safe to share between threads.

    A total is ``None`` (unknown) once a reply did not report that count,
    never a smaller sum.
    """

    def __init__(self) -> None:
        self.input_tokens: int | None = 0
        self.output_tokens: int | None = 0
        self._lock = Lock()

    def add(self, usage: LLMUsage | None) -> None:
        """Add one reply's usage; ``None`` (no usage reported) makes both totals unknown."""
        given_in = None if usage is None else usage.input_tokens
        given_out = None if usage is None else usage.output_tokens
        with self._lock:
            self.input_tokens = _plus(self.input_tokens, given_in)
            self.output_tokens = _plus(self.output_tokens, given_out)

    def as_dict(self) -> dict[str, int | None]:
        """The totals now: ``{"input_tokens": ..., "output_tokens": ...}``."""
        with self._lock:
            return {"input_tokens": self.input_tokens, "output_tokens": self.output_tokens}

    def __repr__(self) -> str:
        return f"UsageCounter(input_tokens={self.input_tokens}, output_tokens={self.output_tokens})"


def _plus(total: int | None, value: int | None) -> int | None:
    """``total + value``, or ``None`` when either is unknown."""
    return None if total is None or value is None else total + value


_active: ContextVar[tuple[UsageCounter, ...]] = ContextVar("nooa_llm_usage_counters", default=())
# The counter of the deprecated ``nooa.runtime.token_usage.start_task_tokens``;
# it counts beside the active counters and is not reset by ``counting_usage``.
_task: ContextVar[UsageCounter | None] = ContextVar("nooa_task_usage_counter", default=None)


@contextmanager
def counting_usage(counter: UsageCounter | None = None) -> Iterator[UsageCounter]:
    """Add ``counter`` (default: a new one) to the active counters inside the ``with`` block and yield it.

    The enclosing blocks' counters stay active: they count the block's calls too.
    """
    counter = UsageCounter() if counter is None else counter
    token = _active.set((*_active.get(), counter))
    try:
        yield counter
    finally:
        _active.reset(token)


def add_usage(usage: LLMUsage | None) -> None:
    """Add one reply's usage to each active counter (and the task counter), once per counter object."""
    seen: set[int] = set()
    task = _task.get()
    for counter in (*_active.get(), *(() if task is None else (task,))):
        if id(counter) not in seen:
            seen.add(id(counter))
            counter.add(usage)
