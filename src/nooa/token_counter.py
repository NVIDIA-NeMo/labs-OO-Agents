# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A fixed character-based token estimate, a public utility.

The framework itself does not use it: it estimates with ``LLM.estimate_tokens``
(the adapter's ratio, calibrated from reported usage, rounded up per part),
or ``nooa.llm.estimate.default_text_estimate`` where there is no model. This
utility keeps its own fixed rule, ``len(text) // 4``, so its results differ
slightly from those (they round up, it rounds down, and they calibrate).
"""


def char_approximate_token_counter(text: str) -> int:
    """Approximate token count using character length divided by 4.

    A rough heuristic: English text averages ~4 characters per token.
    Accurate enough for context-window budget decisions; not suitable
    for billing or fine-grained limits.

    Usage::

        from nooa import char_approximate_token_counter

        char_approximate_token_counter("hello world")  # 2

    Args:
        text: The text whose token count is approximated.

    Returns:
        Estimated number of tokens (``len(text) // 4``).
    """
    return len(text) // 4
