# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The request and answer types of decision models.

A *decision model* answers typed questions about a state (boolean, choice or
score) and returns probabilities for the possible answers, instead of
generating free text. ``DecideStrategy`` builds a ``DecisionRequest``, passes
it to the decision model (``nooa.llm.DecisionModel``, from
``load_decision_model``) and turns the ``DecisionResponse`` back into the
method's declared return type. The types are the same for every decision API;
the decision adapters translate them to and from their wire format. In the
System One format a boolean question has the type ``"noul"``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import JsonValue

from nooa.decisions.media import DecisionAttachment
from nooa.decisions.types import Criterion

type DecisionState = str | dict[str, JsonValue] | list[JsonValue]


@dataclass(frozen=True, slots=True)
class BooleanQuestion:
    """A yes/no question, with optional criteria for the ``"true"``/``"false"`` keys."""

    instructions: Criterion
    criteria: dict[str, Criterion] | None = None
    type: Literal["noul"] = "noul"


@dataclass(frozen=True, slots=True)
class ChoiceQuestion:
    """A question whose answer is one option; ``criteria`` maps option IDs to descriptions."""

    instructions: Criterion
    criteria: dict[str, Criterion]
    type: Literal["choice"] = "choice"


@dataclass(frozen=True, slots=True)
class ScoreQuestion:
    """A question answered with a level; ``criteria`` describes levels 0, 1, ... in order."""

    instructions: Criterion
    criteria: list[Criterion]
    type: Literal["score"] = "score"


type DecisionQuestion = BooleanQuestion | ChoiceQuestion | ScoreQuestion


@dataclass(frozen=True, slots=True)
class DecisionRequest:
    """Provider-independent request passed to a decision model.

    ``state`` is the JSON state the questions are about, ``questions`` maps
    each answer name to its question, and ``attachments`` holds the images
    referenced from ``state["inputs"]`` by alias.
    """

    state: DecisionState
    questions: dict[str, DecisionQuestion]
    attachments: tuple[DecisionAttachment, ...] = ()


@dataclass(frozen=True, slots=True)
class BooleanAnswer:
    """Answer to a ``BooleanQuestion``: the probability that the answer is true."""

    probability_true: float


@dataclass(frozen=True, slots=True)
class ChoiceAnswer:
    """Answer to a ``ChoiceQuestion``: the selected option ID and per-option probabilities."""

    selected: str
    probabilities: dict[str, float]
    confidence: float


@dataclass(frozen=True, slots=True)
class ScoreAnswer:
    """Answer to a ``ScoreQuestion``: expected score, per-level probabilities and level legend."""

    score: float
    probabilities: dict[int, float]
    legend: dict[int, Criterion]
    confidence: float


type DecisionAnswer = BooleanAnswer | ChoiceAnswer | ScoreAnswer


@dataclass(frozen=True, slots=True)
class DecisionResponse:
    """Provider-independent answers to a ``DecisionRequest``, keyed by question name."""

    answers: dict[str, DecisionAnswer]
    model: str
    id: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    # The complete, read-only response body, when the adapter has one.
    raw: Mapping[str, Any] | None = None


__all__ = [
    "BooleanAnswer",
    "BooleanQuestion",
    "ChoiceAnswer",
    "ChoiceQuestion",
    "DecisionAnswer",
    "DecisionQuestion",
    "DecisionRequest",
    "DecisionResponse",
    "DecisionState",
    "ScoreAnswer",
    "ScoreQuestion",
]
