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

from typing_extensions import deprecated

from nooa.llm.usage import UsageCounter, _active, _task

__all__ = ["get_task_tokens", "start_task_tokens"]


@deprecated("use nooa.llm.counting_usage")
def start_task_tokens() -> None:
    """Start a new task counter for the rest of this context.

    It replaces the counter of an earlier ``start_task_tokens`` call and counts
    beside the ``counting_usage`` counters, which stay active.
    """
    _task.set(UsageCounter())


@deprecated("use nooa.llm.counting_usage")
def get_task_tokens() -> dict[str, int | None]:
    """The task counter's totals (else the innermost active counter's) as ``n_input_tokens`` / ``n_output_tokens``; zeros when there is none."""
    counter = _task.get()
    if counter is None and _active.get():
        counter = _active.get()[-1]
    totals = {"input_tokens": 0, "output_tokens": 0} if counter is None else counter.as_dict()
    return {"n_input_tokens": totals["input_tokens"], "n_output_tokens": totals["output_tokens"]}
