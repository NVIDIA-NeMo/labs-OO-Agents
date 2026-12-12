# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Model failures that end a strategy's call instead of being retried by the strategy.

A strategy does not retry a model failure (``nooa.llm.ModelError``): the
``LLM`` class already retried what can be retried (rate limits, transient
failures, timeouts), the runtime already tried its one compaction for a
context-window overflow (and its registered recoveries, such as the media
limit), and anything else (a rejected request, refused content, bad
credentials) fails the same way again. The failure propagates to the caller.

``OutputLimit`` is a ``ModelError`` too, so it ends a call unless a strategy
handles it first: the loop strategies keep the cut-off text in history and ask
the model to go on in smaller steps (see CodeAct).

A ``SummarizationError`` (a failed history summary, with the summarizer set to
raise) ends the call too: the caller asked to see it, and recovery is theirs.
"""

from nooa.errors import SummarizationError
from nooa.llm import ModelError
from nooa.runtime._legacy_llm import legacy_terminal_errors

__all__ = ["TERMINAL_LLM_ERRORS", "terminal_llm_errors"]

TERMINAL_LLM_ERRORS: tuple[type[BaseException], ...] = (ModelError, SummarizationError)
"""Failures a strategy does not retry: it ends the call and re-raises them."""


def terminal_llm_errors() -> tuple[type[BaseException], ...]:
    """``TERMINAL_LLM_ERRORS`` plus the old client's, if the old stack is loaded.

    TODO(remove-unifiedllm): drop this for ``TERMINAL_LLM_ERRORS`` once no agent can hold an
    old client (its reasoning-replay and admission errors are terminal too).
    Looked up at each use, so the runtime does not import the old stack itself.
    """
    return TERMINAL_LLM_ERRORS + legacy_terminal_errors()
