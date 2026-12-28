# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What the plugins of the decision adapters share: decision checks.

A decision check sends a ``DecisionRequest`` through
``load_decision_model`` and ``DecisionModel`` and judges the
``DecisionResponse``. The detect check asks one yes/no question; the
other checks ask a choice and a score question (they write nothing: a
decision entry has no capability for them, but a failure shows the
endpoint can't answer that kind) and, where the adapter sends images,
whether a small red image is red, one check per MIME type. Decision
entries have no context window, reply limit, tools or reasoning levels,
so nothing of the metadata is written.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from pydantic import JsonValue

from nooa.decisions.media import DecisionAttachment
from nooa.decisions.requests import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionRequest,
    DecisionResponse,
    ScoreAnswer,
    ScoreQuestion,
)
from nooa.llm.capabilities import Capabilities, MediaSupport
from nooa.llm.connect._fixtures import media_fixture
from nooa.llm.connect._types import Check, Finding

__all__ = ["DECIDE", "checks", "detect_check", "image_checks"]

DECIDE = "decision:yes_no"
"""The name of the detect check; every other decision check needs it."""

_STATE: dict[str, JsonValue] = {"ticket": "My invoice was charged twice and I want a refund today."}


def detect_check() -> Check:
    """One yes/no question about a short support ticket."""

    def judge(response: DecisionResponse) -> Finding:
        answer = response.answers.get("billing")
        if not isinstance(answer, BooleanAnswer):
            return Finding("failed", detail=f"no yes/no answer, got {answer!r}")
        if answer.probability_true < 0.5:
            return Finding(
                "unclear",
                detail=f"answered, but gave {answer.probability_true:.2f} for an obvious yes",
            )
        return Finding("passed", detail=f"answered yes with {answer.probability_true:.2f}")

    return Check(
        DECIDE,
        DecisionRequest(
            state=_STATE,
            questions={"billing": BooleanQuestion("Is this ticket about billing?")},
        ),
        judge,
        token_estimate=300,
    )


def _choice_check() -> Check:
    def judge(response: DecisionResponse) -> Finding:
        answer = response.answers.get("team")
        if not isinstance(answer, ChoiceAnswer):
            return Finding("failed", detail=f"no choice answer, got {answer!r}")
        if answer.selected != "billing":
            return Finding("unclear", detail=f"chose {answer.selected!r}, not billing")
        return Finding("passed", detail=f"chose billing with {answer.confidence:.2f}")

    return Check(
        "decision:choice",
        DecisionRequest(
            state=_STATE,
            questions={
                "team": ChoiceQuestion(
                    "Which team should handle this ticket?",
                    {"billing": "payments and invoices", "technical": "bugs and outages"},
                )
            },
        ),
        judge,
        token_estimate=300,
        needs=(DECIDE,),
    )


def _score_check() -> Check:
    def judge(response: DecisionResponse) -> Finding:
        answer = response.answers.get("urgency")
        if not isinstance(answer, ScoreAnswer):
            return Finding("failed", detail=f"no score answer, got {answer!r}")
        return Finding("passed", detail=f"scored {answer.score:.2f}")

    return Check(
        "decision:score",
        DecisionRequest(
            state=_STATE,
            questions={
                "urgency": ScoreQuestion(
                    "How urgent is this ticket?", ["not urgent", "urgent", "very urgent"]
                )
            },
        ),
        judge,
        token_estimate=300,
        needs=(DECIDE,),
    )


def image_checks(media_types: Sequence[str], *, url: bool = False) -> list[Check]:
    """One check per image type: is the attached (red) image red?

    A pass writes the MIME type as a key of ``media_input``, sent inline; ``url``
    is written as given (links are not checked).
    """
    checks = []
    for media_type in media_types:
        image = media_fixture("image", media_type)
        alias = "<decision-image-1>"
        patch: dict[str, Any] = {"media_input": {media_type: {"inline": True, "url": url}}}

        def judge(
            response: DecisionResponse, media_type: str = media_type, patch: Any = patch
        ) -> Finding:
            answer = response.answers.get("red")
            if not isinstance(answer, BooleanAnswer):
                return Finding("failed", detail=f"no yes/no answer, got {answer!r}")
            if answer.probability_true < 0.5:
                return Finding(
                    "unclear",
                    detail=f"{media_type} accepted, but the answer did not see a red image",
                )
            return Finding("passed", capabilities=patch, detail=f"read {media_type}")

        checks.append(
            Check(
                f"media:{media_type}",
                DecisionRequest(
                    state={"inputs": {"photo": alias}},
                    questions={"red": BooleanQuestion("Is the image in input photo red?")},
                    attachments=(
                        DecisionAttachment(
                            alias=alias,
                            input_names=("photo",),
                            image_url=image.data_url,
                            media_type=media_type,
                        ),
                    ),
                ),
                judge,
                trial=Capabilities(media_input={media_type: MediaSupport(inline=True)}),
                token_estimate=1_000,
                needs=(DECIDE,),
            )
        )
    return checks


def checks(image_types: Sequence[str] = ()) -> list[Check]:
    """The detect check, the choice and score checks, and one image check per type."""
    return [detect_check(), _choice_check(), _score_check(), *image_checks(image_types)]
