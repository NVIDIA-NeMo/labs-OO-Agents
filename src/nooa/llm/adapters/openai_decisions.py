# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``openai-decisions`` adapter: OpenAI's Decisions API (``POST /v1/decisions``).

OpenAI calls a boolean question a *predicate*, takes only text
instructions and descriptions (structured criteria are sent as JSON text)
and returns the answers as a list in question order. Without images,
``input`` is the state as text; with images, it is one user message with the
state text followed by each image, preceded by its alias. A refused question
raises ``DecisionRefused``. Example entry::

    luna:
      adapter: openai-decisions
      model: gpt-6-luna
      base_url: https://api.openai.com/v1
      api_key_env: OPENAI_API_KEY
      capabilities:
        media:
          image/png: {inline: true, url: true}
          image/jpeg: {inline: true, url: true}
          image/webp: {inline: true, url: true}
          image/gif: {inline: true, url: true}
      # Optional preferences (defaults shown):
      # timeout: 60
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from typing import Any, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field

from nooa._immutable_json import freeze
from nooa.decisions.client import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionRequest,
    DecisionResponse,
    ScoreAnswer,
)
from nooa.decisions.types import Criterion
from nooa.llm.adapters._decisions import (
    HTTP_FAILURES,
    auth_headers,
    check_decision_capabilities,
    connection_options,
    json_body,
    raise_for_status,
    transport_failure,
)
from nooa.llm.adapters._shared import read_api_key
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import BadRequest, DecisionRefused

__all__ = ["OpenAIDecisionsAdapter", "OpenAIDecisionsSettings", "connection_options"]

_NAME = "openai-decisions"
_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")
_ANSWER_TYPES = {BooleanQuestion: "predicate", ChoiceQuestion: "choice"}


class OpenAIDecisionsSettings(BaseModel):
    """The config schema of ``openai-decisions`` entries.

    - ``model``: the decision model id sent with every request.
    - ``base_url``: the API root; requests go to ``{base_url}/decisions``.
    - ``api_key_env``: the variable holding the API key; none: no
      ``Authorization`` header.
    - ``timeout``: seconds per request.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    base_url: str = Field(default="https://api.openai.com/v1", min_length=1)
    api_key_env: str | None = Field(default=None, min_length=1)
    timeout: float = Field(default=60.0, gt=0)


class OpenAIDecisionsAdapter:
    """Sends decision requests to OpenAI's Decisions API; one HTTP call per ``send`` or ``asend``.

    ``http_client`` and ``sync_http_client`` are the shared clients the
    loader passes (see ``connection_options``); without them the adapter
    makes its own on first use. Images may be PNG, JPEG, WebP or GIF, inline
    or as URLs, with an optional ``detail`` hint.
    """

    def __init__(
        self,
        settings: OpenAIDecisionsSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        check_decision_capabilities(_NAME, capabilities, image_types=_IMAGE_TYPES, image_urls=True)
        self.settings = settings
        self.capabilities = capabilities
        self.url = settings.base_url.rstrip("/") + "/decisions"
        self._api_key = read_api_key(_NAME, settings.api_key_env)
        self._http_client = http_client
        self._sync_http_client = sync_http_client

    def send(self, request: DecisionRequest) -> DecisionResponse:
        """Send ``request`` once and return the answers; raises ``ModelError``."""
        call = self._build(request)
        if self._sync_http_client is None:
            self._sync_http_client = httpx.Client()
        try:
            response = self._sync_http_client.post(self.url, **call)
        except HTTP_FAILURES as exc:
            raise transport_failure(_NAME, exc) from exc
        return self._read(response, request)

    async def asend(self, request: DecisionRequest) -> DecisionResponse:
        """Async twin of ``send``."""
        call = self._build(request)
        if self._http_client is None:
            self._http_client = httpx.AsyncClient()
        try:
            response = await self._http_client.post(self.url, **call)
        except HTTP_FAILURES as exc:
            raise transport_failure(_NAME, exc) from exc
        return self._read(response, request)

    def _build(self, request: DecisionRequest) -> dict[str, Any]:
        """The keyword arguments of the ``post`` call for ``request``."""
        return {
            "json": _payload(self.settings.model, request),
            "headers": auth_headers(self._api_key),
            "timeout": self.settings.timeout,
        }

    def _read(self, response: httpx.Response, request: DecisionRequest) -> DecisionResponse:
        raise_for_status(_NAME, response, has_media=bool(request.attachments))
        data = json_body(_NAME, response)
        try:
            return _parse_response(data, request, request_id=response.headers.get("x-request-id"))
        except (AttributeError, ValueError, TypeError, KeyError) as exc:
            raise BadRequest(
                f"{_NAME}: invalid decision response (HTTP {response.status_code}): {exc}"
            ) from exc


# TODO(remove-unifiedllm): _payload, _parse_response, _text, _described and
# _number copy nooa.decisions._openai_wire, kept in step by
# tests/llm/test_decision_wire_parity.py. The old module is removed when the
# runtime switches to nooa.llm decision models; then drop the parity tests.
def _payload(model: str, request: DecisionRequest) -> dict[str, Any]:
    """The ``POST /v1/decisions`` body for ``request``.

    Predicates have no criteria field, so boolean criteria are appended to
    the instructions.
    """
    questions: list[dict[str, Any]] = []
    for name, question in request.questions.items():
        instructions = _text(question.instructions)
        if isinstance(question, BooleanQuestion):
            if question.criteria is not None:
                instructions = (
                    f"{instructions}\n\n"
                    f"True: {_text(question.criteria['true'])}\n"
                    f"False: {_text(question.criteria['false'])}"
                )
            questions.append({"type": "predicate", "name": name, "instructions": instructions})
        elif isinstance(question, ChoiceQuestion):
            questions.append(
                {
                    "type": "choice",
                    "name": name,
                    "instructions": instructions,
                    "choices": [
                        _described({"value": value}, criterion)
                        for value, criterion in question.criteria.items()
                    ],
                }
            )
        else:
            questions.append(
                {
                    "type": "score",
                    "name": name,
                    "instructions": instructions,
                    "levels": [
                        _described({"label": str(level)}, criterion)
                        for level, criterion in enumerate(question.criteria)
                    ],
                }
            )
    state = request.state
    text = state if isinstance(state, str) else json.dumps(state, ensure_ascii=False)
    input_value: Any = text
    if request.attachments:
        content: list[dict[str, Any]] = [{"type": "input_text", "text": text}]
        for attachment in request.attachments:
            # The text right before each image ties its alias to the named
            # references in the state, including repeated inputs.
            content.append({"type": "input_text", "text": attachment.alias})
            image: dict[str, Any] = {"type": "input_image", "image_url": attachment.image_url}
            if attachment.detail is not None:
                image["detail"] = attachment.detail
            content.append(image)
        input_value = [{"role": "user", "content": content}]
    return {"model": model, "input": input_value, "questions": questions}


def _parse_response(
    data: Any, request: DecisionRequest, *, request_id: str | None = None
) -> DecisionResponse:
    """Read an OpenAI ``Decision`` object, checked against the request.

    Answers are matched to the questions by position. Score legends are
    rebuilt from the request because OpenAI returns level labels rather than
    criteria. ``request_id`` (the ``x-request-id`` header) is the response id
    when the body has none. A refused question raises ``DecisionRefused``.
    """
    if not isinstance(data, dict) or not isinstance(data.get("answers"), list):
        raise TypeError("expected an object containing an answers array")
    raw_answers = data["answers"]
    if len(raw_answers) != len(request.questions):
        raise ValueError(
            f"expected {len(request.questions)} answers in question order, got {len(raw_answers)}"
        )
    raw = cast("Mapping[str, Any]", freeze(data))

    answers: dict[str, DecisionAnswer] = {}
    refused: list[str] = []
    for (name, question), answer in zip(request.questions.items(), raw_answers, strict=True):
        if not isinstance(answer, dict):
            raise TypeError(f"answer {name!r} must be an object")
        if answer.get("name") not in (None, name):
            raise ValueError(f"answer {answer.get('name')!r} is out of order; expected {name!r}")
        answer_type = answer.get("type")
        if answer_type == "refusal":
            refused.append(name)
            continue
        expected = _ANSWER_TYPES.get(type(question), "score")
        if answer_type != expected:
            raise ValueError(f"answer {name!r} has type {answer_type!r}; expected {expected!r}")
        if isinstance(question, BooleanQuestion):
            answers[name] = BooleanAnswer(probability_true=_number(answer["probability"]))
        elif isinstance(question, ChoiceQuestion):
            answers[name] = ChoiceAnswer(
                selected=str(answer["choice"]),
                probabilities={
                    str(item["value"]): _number(item["probability"])
                    for item in answer["probabilities"]
                },
                confidence=_number(answer["confidence"]),
            )
        else:
            answers[name] = ScoreAnswer(
                score=_number(answer["score"]),
                probabilities={
                    int(item["value"]): _number(item["probability"])
                    for item in answer["probabilities"]
                },
                legend=dict(enumerate(question.criteria)),
                confidence=_number(answer["confidence"]),
            )
    if refused:
        names = ", ".join(repr(name) for name in refused)
        raise DecisionRefused(
            f"{_NAME}: the decision model refused to answer {names}",
            questions=tuple(refused),
            raw=raw,
        )

    usage = data.get("usage") or {}
    if not isinstance(usage, dict):
        raise TypeError("usage must be an object")
    return DecisionResponse(
        answers=answers,
        model=str(data.get("model") or ""),
        id=str(data["id"]) if data.get("id") is not None else request_id,
        usage=usage,
        raw=raw,
    )


def _text(value: Criterion) -> str:
    """An instruction or criterion as the text OpenAI takes."""
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _described(item: dict[str, Any], criterion: Criterion) -> dict[str, Any]:
    """``item`` with a ``description`` when ``criterion`` is set."""
    if criterion is not None:
        item["description"] = _text(criterion)
    return item


def _number(value: Any) -> float:
    """A finite JSON number; booleans are rejected."""
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise TypeError(f"expected a finite number, got {value!r}")
    return float(value)
