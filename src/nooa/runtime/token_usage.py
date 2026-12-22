# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-level token usage totals, for benchmark runners.

Tracks cumulative input and output token counts across all LLM calls made
during a single Harbor task evaluation. ``start_task_tokens`` makes a new
``nooa.llm.UsageCounter`` the current counter, which every ``LLM`` call
without its own counter adds to (see ``nooa.llm.counting_usage``). The
current counter is kept in a context variable, so concurrent runs do not mix
and the tasks a run starts add to its counter.

Usage (from runner.py)::

    from nooa.runtime.token_usage import start_task_tokens, get_task_tokens

    start_task_tokens()
    result = await agent._run_evaluation(...)
    tokens = get_task_tokens()
    # tokens == {"n_input_tokens": 1234, "n_output_tokens": 567}

A count is ``None`` once a call did not report it: a total with an unknown
part is unknown, never a smaller sum.
"""

from __future__ import annotations

from nooa.llm.types import LLMUsage
from nooa.llm.usage import UsageCounter, current_usage_counter, set_usage_counter


def start_task_tokens() -> None:
    """Start new totals for the current task.  Call once before _run_evaluation."""
    set_usage_counter(UsageCounter())


def accumulate_tokens(input_tokens: int | None, output_tokens: int | None) -> None:
    """Add token counts from one LLM call to the running task total.

    A count of ``None`` (not reported) makes that total ``None``.
    Safe to call even when no totals are being kept (e.g. in tests).
    """
    counter = current_usage_counter()
    if counter is not None:
        counter.add(LLMUsage(input_tokens=input_tokens, output_tokens=output_tokens))


def get_task_tokens() -> dict[str, int | None]:
    """Return a snapshot of the current task's token counts (zeros when none are kept)."""
    counter = current_usage_counter()
    if counter is None:
        return {"n_input_tokens": 0, "n_output_tokens": 0}
    totals = counter.as_dict()
    return {"n_input_tokens": totals["input_tokens"], "n_output_tokens": totals["output_tokens"]}
