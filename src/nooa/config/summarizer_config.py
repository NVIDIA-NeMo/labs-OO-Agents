# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Summarizer configuration for TokenBudgetSummarizer and MethodSummarizer."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class TokenBudgetConfig(BaseModel):
    """Config for TokenBudgetSummarizer.

    Set via: TokenBudgetSummarizer.install(agent, config=TokenBudgetConfig(...))

    Request usage triggers compaction of a bounded stored-history prefix.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    max_tokens: int = 100_000
    preserve_recent: int = 10
    target_chars: int = 1000
    # Share of the usable input window one summary may use (#700).
    summary_window_fraction: float = Field(default=0.25, gt=0, le=1)
    # A quoted user message longer than this may be shortened in a summary.
    quote_max_chars: int = Field(default=4000, gt=0)
    on_failure: Literal["warn", "raise"] = "warn"
    """What a failed summary does. ``"warn"``: log it and keep the history unchanged
    (after two failures in a row summarizing pauses). ``"raise"``: also raise
    ``nooa.errors.SummarizationError`` from the agent's method call."""

    def merge_with(self, other: "TokenBudgetConfig") -> "TokenBudgetConfig":
        if not other.model_fields_set:
            raise ValueError(
                "merge_with() received a config with no model_fields_set. "
                "Was it constructed from model_dump() or model_validate()? "
                "Config objects must be freshly constructed: TokenBudgetConfig(field=value)."
            )
        return self.model_copy(update={k: getattr(other, k) for k in other.model_fields_set})


class MethodSummarizerConfig(BaseModel):
    """Config for MethodSummarizer.

    Set via: MethodSummarizer.install(agent, config=MethodSummarizerConfig(...))
    """

    model_config = ConfigDict(frozen=True)

    min_events: int = 3
    exclude_root: bool = True
    target_chars: int = 1000

    def merge_with(self, other: "MethodSummarizerConfig") -> "MethodSummarizerConfig":
        if not other.model_fields_set:
            raise ValueError(
                "merge_with() received a config with no model_fields_set. "
                "Was it constructed from model_dump() or model_validate()? "
                "Config objects must be freshly constructed: MethodSummarizerConfig(field=value)."
            )
        return self.model_copy(update={k: getattr(other, k) for k in other.model_fields_set})
