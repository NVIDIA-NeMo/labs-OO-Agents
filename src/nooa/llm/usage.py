# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Counting the tokens that ``LLM`` calls use.

A ``UsageCounter`` adds up the input and output tokens of the replies it is
given. Each ``LLM.acall`` and ``LLM.call`` adds its reply's usage to one
counter: the ``usage`` counter the ``LLM`` was built with, else the current
counter of the running code (``counting_usage``), else none. One counter
gets each reply: a ``usage`` counter or an inner ``counting_usage`` block
replaces the outer counter for those calls, it does not add to it.

The current counter is kept in a context variable, so it is seen by the code
that set it and by the asyncio tasks that code starts (they copy the context
and share the same counter), while concurrent runs that each set their own
counter stay apart::

    with counting_usage() as counter:
        await llm.acall(request)
    counter.as_dict()  # {"input_tokens": 120, "output_tokens": 7}
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock

from nooa.llm.types import LLMUsage

__all__ = ["UsageCounter", "counting_usage", "current_usage_counter"]


class UsageCounter:
    """Running totals of input and output tokens.

    A total is ``None`` (unknown) once a reply did not report that count: a
    total with an unknown part is unknown, never a smaller sum. Safe to share
    between threads (blocking ``LLM.call`` may run in worker threads).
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


_current: ContextVar[UsageCounter | None] = ContextVar("nooa_llm_usage_counter", default=None)


def current_usage_counter() -> UsageCounter | None:
    """The counter ``LLM`` calls without their own ``usage`` counter add to; ``None`` if none is set."""
    return _current.get()


def set_usage_counter(counter: UsageCounter | None) -> None:
    """Make ``counter`` the current counter for the rest of this context (``None``: no counter)."""
    _current.set(counter)


@contextmanager
def counting_usage(counter: UsageCounter | None = None) -> Iterator[UsageCounter]:
    """Make ``counter`` (default: a new one) the current counter inside the ``with`` block and yield it.

    The previous current counter is restored when the block ends.
    """
    counter = UsageCounter() if counter is None else counter
    token = _current.set(counter)
    try:
        yield counter
    finally:
        _current.reset(token)
