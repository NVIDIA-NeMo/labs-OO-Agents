# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Deprecated task token totals; use ``nooa.llm.counting_usage``.

Replace::

    start_task_tokens()
    ...
    tokens = get_task_tokens()

with::

    with counting_usage() as usage:
        ...
    tokens = usage.as_dict()  # keys input_tokens / output_tokens
"""

from __future__ import annotations

from contextvars import ContextVar

from typing_extensions import deprecated

from nooa.llm.usage import UsageCounter, _active

__all__ = ["get_task_tokens", "start_task_tokens"]

_task_counter: ContextVar[UsageCounter | None] = ContextVar("nooa_task_usage_counter", default=None)


@deprecated("use nooa.llm.counting_usage")
def start_task_tokens() -> None:
    """Make a new task counter active for the rest of this context.

    It replaces the counter of an earlier ``start_task_tokens`` call; the
    ``counting_usage`` counters already active stay active.
    """
    previous = _task_counter.get()
    counter = UsageCounter()
    _active.set((*(c for c in _active.get() if c is not previous), counter))
    _task_counter.set(counter)


@deprecated("use nooa.llm.counting_usage")
def get_task_tokens() -> dict[str, int | None]:
    """The innermost active counter's totals as ``n_input_tokens`` / ``n_output_tokens`` (zeros when none is active)."""
    counters = _active.get()
    totals = counters[-1].as_dict() if counters else {"input_tokens": 0, "output_tokens": 0}
    return {"n_input_tokens": totals["input_tokens"], "n_output_tokens": totals["output_tokens"]}
