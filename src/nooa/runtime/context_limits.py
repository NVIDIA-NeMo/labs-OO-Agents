# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The context limits of the model a request goes to: its window and the reply reserve."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

__all__ = ["ContextLimits", "llm_context_limits"]


@dataclass(frozen=True)
class ContextLimits:
    """The selected model window minus the effective request's reply allowance.

    A fallback is a planning reserve, not a claim about the server's default.
    Unknown windows stay unknown; a reply ceiling is not a requested reply cap.
    """

    context_window: int | None
    reserved_output_tokens: int
    reserve_is_fallback: bool = False

    def __post_init__(self) -> None:
        if (
            not self.reserve_is_fallback
            and self.context_window is not None
            and self.reserved_output_tokens >= self.context_window
        ):
            raise ValueError(
                f"Configured reply cap ({self.reserved_output_tokens:,}) leaves no room for input "
                f"in the context window ({self.context_window:,}). Reduce the reply cap or "
                "correct the model's context_window before using context management."
            )

    @property
    def usable_input_tokens(self) -> int | None:
        """Remaining input capacity, or None when the window is unknown."""
        if self.context_window is None:
            return None
        return max(1, self.context_window - self.reserved_output_tokens)


def llm_context_limits(llm: Any, *, fallback_reserve: int = 0) -> ContextLimits:
    """The limits of ``llm``: ``capabilities.context_window`` and a reply reserve.

    The reserve is the reply ceiling the ``LLM`` was loaded with
    (``llm.max_output_tokens``) or ``fallback_reserve`` (a planning reserve),
    whichever is larger, capped so that at least one input token remains in a
    known window. TODO(remove-unifiedllm): an object with
    ``get_context_limits`` (the temporary bridge to the old clients) answers
    itself, and an old client that is not bridged reports its
    ``context_window`` attribute if it has one.
    """
    if callable(resolve := getattr(llm, "get_context_limits", None)):
        return resolve(None, fallback_reserve=fallback_reserve)
    capabilities = getattr(llm, "capabilities", None)
    window = getattr(capabilities, "context_window", None)
    if window is None:
        window = getattr(llm, "context_window", None)
    if not isinstance(window, int) or isinstance(window, bool) or window <= 0:
        window = None
    ceiling = getattr(llm, "max_output_tokens", None)
    if not isinstance(ceiling, int) or isinstance(ceiling, bool) or ceiling <= 0:
        ceiling = None
    reserve = max(ceiling or 0, fallback_reserve)
    if window is not None and reserve >= window:
        reserve = window - 1
    # Only the loaded ceiling, kept whole, is a configured reserve.
    configured = ceiling is not None and reserve == ceiling and ceiling >= fallback_reserve
    return ContextLimits(window, reserve, not configured)
