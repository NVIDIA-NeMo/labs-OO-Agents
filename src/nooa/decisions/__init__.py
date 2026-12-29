# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Typed decision declarations, request types and schema support.

Decision models are loaded with ``nooa.llm.load_decision_model`` (a
``nooa.llm.DecisionModel``); ``decisions_from_llm`` answers decision
questions with a chat model instead.
"""

from nooa.decisions.llm_adapter import decisions_from_llm
from nooa.decisions.media import DecisionAttachment
from nooa.decisions.requests import DecisionRequest, DecisionResponse
from nooa.decisions.types import (
    BooleanDecision,
    ChoiceDecision,
    Criteria,
    Decision,
    DecisionModelRequiredError,
    Instructions,
    ScoreDecision,
    Threshold,
)
from nooa.llm.decision_model import DecisionModel

__all__ = [
    "BooleanDecision",
    "ChoiceDecision",
    "Criteria",
    "Decision",
    "DecisionAttachment",
    "DecisionModel",
    "DecisionModelRequiredError",
    "DecisionRequest",
    "DecisionResponse",
    "Instructions",
    "ScoreDecision",
    "Threshold",
    "decisions_from_llm",
]
