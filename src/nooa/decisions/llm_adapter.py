# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Answer decision questions with a chat model: ``decisions_from_llm``.

The chat model is asked for one structured reply that picks an answer for
every question. Because a chat model gives a single answer and no
probabilities, results that need probabilities (detailed decisions and
thresholds) are not available with this model.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pydantic import BaseModel, Field, ValidationError, create_model

from nooa.decisions.requests import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionRequest,
    DecisionResponse,
    ScoreAnswer,
)
from nooa.llm.capabilities import Capabilities
from nooa.llm.decision_model import DecisionModel
from nooa.llm.errors import BadRequest
from nooa.llm.llm import RetrySettings
from nooa.llm.types import Input, LLMRequest, LLMResponse
from nooa.llm.types import Instructions as ChatInstructions

if TYPE_CHECKING:
    from nooa.llm.llm import LLM

_SYSTEM_PROMPT = """You answer typed decision questions about a state.

You receive a JSON object with a "state" and "questions". Answer every question
using only the state and the question's instructions and criteria:
- "noul": answer true or false.
- "choice": answer with exactly one of the option IDs in "criteria".
- "score": answer with the index of the best-matching level in "criteria",
  counting from 0.

Return only the JSON object requested by the response schema."""


def decisions_from_llm(llm: LLM | str, *, max_attempts: int = 2) -> LLMDecisionModel:
    """Answer decision questions with a chat model.

    The chat model selects one option, boolean, or score level per
    question; it provides no probabilities. Methods returning detailed
    decision objects or using ``Threshold`` therefore raise
    ``DecisionModelRequiredError`` with this model, and requests with
    images fail with ``BadRequest``.

    Args:
        llm: A loaded ``nooa.llm.LLM``, or a model alias loaded with
            ``nooa.llm.load_llm``.
        max_attempts: Calls allowed per request when the reply does not
            match the answer schema.

    Returns:
        A decision model whose calls are recorded with
        ``decision_source="llm"``.
    """
    if isinstance(llm, str):
        from nooa.llm.loader import load_llm

        llm = load_llm(llm)
    return LLMDecisionModel(llm, max_attempts=max_attempts)


class LLMDecisionModel(DecisionModel):
    """A ``DecisionModel`` that asks a chat model for one structured reply.

    Each answer is a single selection, so it carries no probability evidence.
    It is returned as a one-hot distribution, with confidence 1.0, so that
    primitive results can be reconstructed. Records identify these calls with
    ``decision_source="llm"``. The chat model's own ``LLM`` retries transient
    failures, so this model doesn't retry them again; a reply that doesn't
    match the answer schema is asked again, up to ``max_attempts`` calls.
    """

    #: Whether answers carry real probability evidence.
    provides_probabilities: ClassVar[bool] = False
    #: Recorded as ``DecisionRecord.decision_source`` for this model's calls.
    decision_source: ClassVar[Literal["native", "llm"]] = "llm"

    def __init__(self, llm: LLM, *, max_attempts: int = 2) -> None:
        from nooa.llm.llm import LLM

        if not isinstance(llm, LLM):
            raise TypeError(f"decisions_from_llm needs a nooa.llm.LLM, got {type(llm).__name__}")
        super().__init__(
            _LLMDecisionAdapter(llm, max_attempts=max_attempts),
            model=llm.model,
            retry=RetrySettings(max_retries=0, rate_limit_extra_retries=0),
        )
        self.llm = llm


class _LLMDecisionAdapter:
    """The decision adapter behind ``LLMDecisionModel``: decisions as one chat call.

    Its capabilities list no media: images are not sent, whatever the chat
    model takes.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ()  # it calls a loaded LLM
    capabilities = Capabilities()

    def __init__(self, llm: LLM, *, max_attempts: int) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self._llm = llm
        self._max_attempts = max_attempts

    async def asend(self, request: DecisionRequest) -> DecisionResponse:
        chat = _chat_request(request)
        error: Exception | None = None
        for _ in range(self._max_attempts):
            try:
                response = await self._llm.acall(chat)
            except BadRequest as exc:
                if not _invalid_answer(exc):
                    raise
                error = exc
                continue
            try:
                return _decision_response(request, chat, response, self._llm.model)
            except (ValidationError, ValueError) as exc:
                error = exc
        raise _no_valid_answer(self._llm.model, self._max_attempts, error)

    def send(self, request: DecisionRequest) -> DecisionResponse:
        chat = _chat_request(request)
        error: Exception | None = None
        for _ in range(self._max_attempts):
            try:
                response = self._llm.call(chat)
            except BadRequest as exc:
                if not _invalid_answer(exc):
                    raise
                error = exc
                continue
            try:
                return _decision_response(request, chat, response, self._llm.model)
            except (ValidationError, ValueError) as exc:
                error = exc
        raise _no_valid_answer(self._llm.model, self._max_attempts, error)


def _chat_request(request: DecisionRequest) -> LLMRequest:
    """The chat request that asks for every answer of ``request`` in one reply."""
    payload = json.dumps(
        {
            "state": request.state,
            "questions": {name: asdict(question) for name, question in request.questions.items()},
        },
        ensure_ascii=False,
    )
    return LLMRequest(
        turns=(ChatInstructions(text=_SYSTEM_PROMPT), Input(parts=(payload,))),
        output_type=_answer_model(request),
    )


def _invalid_answer(exc: BadRequest) -> bool:
    """Whether ``exc`` says the reply didn't fit the answer schema.

    The adapters raise ``BadRequest`` from the ``ValidationError`` of the
    answer; any other ``BadRequest`` is not about the reply and is not
    asked again.
    """
    return isinstance(exc.__cause__, ValidationError)


def _no_valid_answer(model: str, attempts: int, error: Exception | None) -> BadRequest:
    return BadRequest(
        f"chat model {model!r} did not return valid decision answers "
        f"after {attempts} attempts: {error}"
    )


def _decision_response(
    request: DecisionRequest, chat: LLMRequest, response: LLMResponse, model: str
) -> DecisionResponse:
    """The decision answers in ``response``; ``ValueError`` or ``ValidationError`` if none."""
    output_type = chat.output_type
    assert output_type is not None
    parsed = response.parsed
    if not isinstance(parsed, output_type):
        if isinstance(parsed, BaseModel):
            parsed = output_type.model_validate(parsed.model_dump())
        else:
            raise ValueError("the chat model's reply is not an answer")
    usage = response.usage.model_dump() if response.usage is not None else {}
    return DecisionResponse(
        answers={
            name: _answer(question, getattr(parsed, name))
            for name, question in request.questions.items()
        },
        model=response.model_name or model,
        usage=usage,
    )


def _answer_model(request: DecisionRequest) -> type[BaseModel]:
    """Build a Pydantic model with one field per question, used as ``output_type``.

    Boolean questions become ``bool`` fields, choice questions a ``Literal`` of
    the option IDs, and score questions an ``int`` level index.
    """
    fields: dict[str, Any] = {}
    for name, question in request.questions.items():
        if isinstance(question, BooleanQuestion):
            annotation: Any = bool
        elif isinstance(question, ChoiceQuestion):
            annotation = Literal[tuple(question.criteria)]  # type: ignore[valid-type]
        else:
            annotation = Annotated[int, Field(ge=0, le=len(question.criteria) - 1)]
        fields[name] = (annotation, ...)
    return create_model("DecisionAnswers", **fields)


def _answer(question: Any, value: Any) -> DecisionAnswer:
    """Convert one selection into a one-hot normalized answer."""
    if isinstance(question, BooleanQuestion):
        return BooleanAnswer(probability_true=1.0 if value else 0.0)
    if isinstance(question, ChoiceQuestion):
        return ChoiceAnswer(
            selected=value,
            probabilities={key: 1.0 if key == value else 0.0 for key in question.criteria},
            confidence=1.0,
        )
    levels = range(len(question.criteria))
    return ScoreAnswer(
        score=float(value),
        probabilities={level: 1.0 if level == value else 0.0 for level in levels},
        legend=dict(enumerate(question.criteria)),
        confidence=1.0,
    )


__all__ = ["LLMDecisionModel", "decisions_from_llm"]
