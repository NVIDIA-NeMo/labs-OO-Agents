# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Resolved request limits, shared by display and context management."""

from typing import Any

from nooa.runtime.context_limits import ContextLimits

__all__ = ["REPLY_CAP_KEYS", "ContextLimits", "context_limits_for", "reduced_reply_params"]

REPLY_CAP_KEYS = frozenset({"max_tokens", "max_completion_tokens", "max_output_tokens"})


def context_limits_for(
    client: Any, params: dict[str, Any] | None = None, *, fallback_reserve: int = 0
) -> ContextLimits:
    """Use UnifiedLLM's resolver, retaining support for legacy duck-typed clients.

    Custom clients can implement get_context_limits to expose their defaults;
    without it, only explicit per-call caps and the old window attributes are known.
    """
    if callable(resolve := getattr(client, "get_context_limits", None)):
        return resolve(params, fallback_reserve=fallback_reserve)
    window = getattr(client, "context_window", None) or getattr(client, "context_limit", None)
    if not isinstance(window, int) or window <= 0:
        window = None
    cap = next(
        ((params or {})[k] for k in REPLY_CAP_KEYS if (params or {}).get(k) is not None), None
    )
    return ContextLimits(window, cap if cap is not None else fallback_reserve, cap is None)


def reduced_reply_params(client: Any, params: dict[str, Any], limit: int) -> dict[str, Any]:
    """Keep custom clients usable during the runtime's one bounded recovery."""
    if callable(reduce := getattr(client, "_with_reduced_reply_limit", None)):
        return reduce(params, limit)
    key = next((k for k in REPLY_CAP_KEYS if k in params), "max_tokens")
    return {**{k: v for k, v in params.items() if k not in REPLY_CAP_KEYS}, key: limit}
