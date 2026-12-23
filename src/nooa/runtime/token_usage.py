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

from nooa.llm.usage import UsageCounter, _active

__all__ = ["get_task_tokens", "start_task_tokens"]


@deprecated("use nooa.llm.counting_usage")
def start_task_tokens() -> None:
    """Add a new counter to the active counters for the rest of this context.

    The counters already active stay active, as with ``counting_usage``.
    """
    _active.set((*_active.get(), UsageCounter()))


@deprecated("use nooa.llm.counting_usage")
def get_task_tokens() -> dict[str, int | None]:
    """The innermost active counter's totals as ``n_input_tokens`` / ``n_output_tokens`` (zeros when none is active)."""
    counters = _active.get()
    totals = counters[-1].as_dict() if counters else {"input_tokens": 0, "output_tokens": 0}
    return {"n_input_tokens": totals["input_tokens"], "n_output_tokens": totals["output_tokens"]}
