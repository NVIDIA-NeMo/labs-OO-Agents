# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Task-level token usage accumulator.

Tracks cumulative input and output token counts across all LLM calls made
during a single Harbor task evaluation.  Uses a ContextVar so the accumulator
is isolated per asyncio task and does not leak between concurrent runs.

Usage (from runner.py)::

    from nooa.runtime.token_usage import start_task_tokens, get_task_tokens

    start_task_tokens()
    result = await agent._run_evaluation(...)
    tokens = get_task_tokens()
    # tokens == {"n_input_tokens": 1234, "n_output_tokens": 567}

Every ``LLM.acall`` the runtime makes goes through ``acall_counting()``,
which adds the reply's usage. A count is ``None`` once a call did not
report it: a total with an unknown part is unknown, never a smaller sum.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from nooa.llm import LLMRequest, LLMResponse

from contextvars import ContextVar

# Each task gets its own mutable dict so concurrent runs don't interfere.
# Value is None when no task is active (outside runner context).
_task_tokens_var: ContextVar[dict[str, int | None] | None] = ContextVar("task_tokens", default=None)


def start_task_tokens() -> None:
    """Initialize the accumulator for the current task.  Call once before _run_evaluation."""
    _task_tokens_var.set({"n_input_tokens": 0, "n_output_tokens": 0})


def accumulate_tokens(input_tokens: int | None, output_tokens: int | None) -> None:
    """Add token counts from one LLM call to the running task total.

    A count of ``None`` (not reported) makes that total ``None``.
    Safe to call even when no accumulator is active (e.g. in tests).
    """
    counter = _task_tokens_var.get()
    if counter is not None:
        for key, value in (("n_input_tokens", input_tokens), ("n_output_tokens", output_tokens)):
            total = counter[key]
            counter[key] = None if total is None or value is None else total + value


def get_task_tokens() -> dict[str, int | None]:
    """Return a snapshot of accumulated token counts for the current task."""
    counter = _task_tokens_var.get()
    return dict(counter) if counter else {"n_input_tokens": 0, "n_output_tokens": 0}


async def acall_counting(llm: Any, request: LLMRequest) -> LLMResponse:
    """``await llm.acall(request)``, adding the reply's token usage to the task total.

    The one place the runtime sends a request to an ``LLM`` (the actor's call,
    the summary fork and the chat-model decision adapter), so every call is counted once, a reply that ends
    in ``OutputLimit``, ``Refused`` or ``InvalidOutput`` with the usage of its partial response
    (the error is raised again). A reply without usage makes both totals
    unknown; an error without a partial response adds nothing.
    """
    from nooa.llm import InvalidOutput, OutputLimit, Refused

    try:
        response = await llm.acall(request)
    except (OutputLimit, Refused, InvalidOutput) as exc:
        # A cut-off, refused or invalid reply was still paid for: count its usage.
        if exc.partial is not None:
            _count(exc.partial)
        raise
    _count(response)
    return response


def call_counting(llm: Any, request: LLMRequest) -> LLMResponse:
    """``llm.call(request)``, counted as ``acall_counting`` counts ``acall``."""
    from nooa.llm import InvalidOutput, OutputLimit, Refused

    try:
        response = llm.call(request)
    except (OutputLimit, Refused, InvalidOutput) as exc:
        if exc.partial is not None:
            _count(exc.partial)
        raise
    _count(response)
    return response


def _count(response: LLMResponse) -> None:
    """Add a reply's usage; a reply without any makes both totals unknown."""
    usage = response.usage
    if usage is None:
        accumulate_tokens(input_tokens=None, output_tokens=None)
    else:
        accumulate_tokens(input_tokens=usage.input_tokens, output_tokens=usage.output_tokens)
