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
        media_input:
          image/png: {inline: true, url: true}
          image/jpeg: {inline: true, url: true}
          image/webp: {inline: true, url: true}
          image/gif: {inline: true, url: true}
      # Optional preferences (defaults shown):
      # timeout: 60
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, ClassVar, cast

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
from nooa.llm.adapters._shared import read_api_key, retry_after, should_not_retry
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    DecisionRefused,
    MediaLimit,
    MediaRejected,
    ModelError,
    RateLimited,
    Transient,
)

__all__ = ["OpenAIDecisionsAdapter", "OpenAIDecisionsSettings", "connection_options"]

_NAME = "openai-decisions"
_IMAGE_TYPES = ("image/png", "image/jpeg", "image/webp", "image/gif")

_DETAIL_CHARS = 300
_HTTP_FAILURES = (httpx.HTTPError, httpx.InvalidURL)
"""The ``httpx`` exceptions a request can raise without a response."""


def connection_options() -> dict[str, Any]:
    """New HTTP clients for one endpoint: ``http_client`` and ``sync_http_client``.

    The loader caches them per adapter, endpoint and API key variable and
    closes them in ``close_llm_connections``. They carry no key and no
    timeout: each request sends its own.
    """
    return {"http_client": httpx.AsyncClient(), "sync_http_client": httpx.Client()}


class OpenAIDecisionsSettings(BaseModel):
    """The config schema of ``openai-decisions`` entries.

    - ``model``: the decision model id sent with every request.
    - ``base_url``: the API root; requests go to ``{base_url}/decisions``.
    - ``api_key_env``: the variable holding the API key; none: a
      placeholder key is sent.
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

    connection_settings: ClassVar[tuple[str, ...]] = ("api_key_env",)
    """Settings whose values give a load its own connections and limiter key."""

    def __init__(
        self,
        settings: OpenAIDecisionsSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        _check_capabilities(capabilities)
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
        except _HTTP_FAILURES as exc:
            raise _transport_failure(exc) from exc
        return self._read(response, request)

    async def asend(self, request: DecisionRequest) -> DecisionResponse:
        """Async twin of ``send``."""
        call = self._build(request)
        if self._http_client is None:
            self._http_client = httpx.AsyncClient()
        try:
            response = await self._http_client.post(self.url, **call)
        except _HTTP_FAILURES as exc:
            raise _transport_failure(exc) from exc
        return self._read(response, request)

    def _build(self, request: DecisionRequest) -> dict[str, Any]:
        """The keyword arguments of the ``post`` call for ``request``."""
        return {
            "json": _payload(self.settings.model, request),
            "headers": {"Authorization": f"Bearer {self._api_key or 'no-key'}"},
            "timeout": self.settings.timeout,
        }

    def _read(self, response: httpx.Response, request: DecisionRequest) -> DecisionResponse:
        _raise_for_status(response, has_media=bool(request.attachments))
        data = _json_body(response)
        try:
            return _parse_response(data, request, request_id=response.headers.get("x-request-id"))
        except (AttributeError, ValueError, TypeError, KeyError, OverflowError) as exc:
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
    """Read an OpenAI ``Decision`` object; answers are matched to the questions by position.

    Score legends are rebuilt from the request because OpenAI returns level
    labels rather than criteria. ``request_id`` (the ``x-request-id``
    header) is the response id when the body has none. A refused question
    raises ``DecisionRefused``.
    """
    raw = cast("Mapping[str, Any]", freeze(data))
    answers: dict[str, DecisionAnswer] = {}
    refused: list[str] = []
    for (name, question), answer in zip(request.questions.items(), data["answers"], strict=True):
        if answer.get("type") == "refusal":
            refused.append(name)
        elif isinstance(question, BooleanQuestion):
            answers[name] = BooleanAnswer(probability_true=float(answer["probability"]))
        elif isinstance(question, ChoiceQuestion):
            answers[name] = ChoiceAnswer(
                selected=str(answer["choice"]),
                probabilities={
                    str(item["value"]): float(item["probability"])
                    for item in answer["probabilities"]
                },
                confidence=float(answer["confidence"]),
            )
        else:
            answers[name] = ScoreAnswer(
                score=float(answer["score"]),
                probabilities={
                    int(item["value"]): float(item["probability"])
                    for item in answer["probabilities"]
                },
                legend=dict(enumerate(question.criteria)),
                confidence=float(answer["confidence"]),
            )
    if refused:
        names = ", ".join(repr(name) for name in refused)
        raise DecisionRefused(
            f"{_NAME}: the decision model refused to answer {names}",
            questions=tuple(refused),
            raw=raw,
        )
    return DecisionResponse(
        answers=answers,
        model=str(data.get("model") or ""),
        id=str(data["id"]) if data.get("id") is not None else request_id,
        usage=data.get("usage") or {},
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


def _check_capabilities(capabilities: Capabilities) -> None:
    """Raise ``ConfigError`` when ``capabilities`` lists what the adapter can't send.

    Decisions have no tools, reasoning levels, reply ceiling, context
    window (nothing would read one) or media output, and the adapter sends
    images only: every ``media_input`` key must be one of ``_IMAGE_TYPES``
    (``image/*`` is not enough: the adapter can't send every image type).
    """
    problems: list[str] = []
    if capabilities.tools:
        problems.append("tools")
    if capabilities.media_output:
        problems.append("media_output")
    if capabilities.reasoning_levels:
        problems.append("reasoning_levels")
    if capabilities.max_output_tokens is not None:
        problems.append("max_output_tokens")
    if capabilities.context_window is not None:
        problems.append("context_window")
    media = capabilities.media_input
    problems.extend(f"media_input {key}" for key in media if not key.startswith("image/"))
    if problems:
        raise ConfigError(
            f"{_NAME} can't send what the capabilities list: {', '.join(problems)}; "
            "decision models answer questions about a state, with images at most",
        )
    if not media:
        return
    # Keys are normalized like the history rule: lower case, image/jpg read as image/jpeg.
    unknown = sorted(key for key in media if key not in _IMAGE_TYPES)
    if unknown:
        raise ConfigError(
            f"{_NAME} can't send {', '.join(unknown)} images; list the types it can "
            f"send: {', '.join(sorted(_IMAGE_TYPES))}",
        )


# ---- HTTP ----


def _detail(response: httpx.Response) -> str:
    """A short text of what the error body says, or ``""``."""
    try:
        data = response.json()
    except ValueError:
        text = response.text.strip()
    else:
        error = data.get("error") if isinstance(data, Mapping) else None
        if isinstance(error, Mapping) and isinstance(error.get("message"), str):
            text = error["message"]
        elif isinstance(error, str):
            text = error
        elif isinstance(data, Mapping) and isinstance(data.get("message"), str):
            text = data["message"]
        else:
            text = json.dumps(data, ensure_ascii=False)
    text = " ".join(text.split())
    if len(text) > _DETAIL_CHARS:
        text = text[:_DETAIL_CHARS] + "..."
    return f": {text}" if text else ""


def _raise_for_status(response: httpx.Response, *, has_media: bool) -> None:
    """Raise the ``ModelError`` for a failed HTTP status; return on 2xx.

    401 and 403 are ``AuthError``; 429 ``RateLimited`` and 408, 409 and 5xx
    ``Transient`` (both with the Retry-After the server sent), unless the
    server says ``x-should-retry: false``, which makes 408, 409 and 5xx
    ``BadRequest``; 413 is ``MediaLimit`` when the request has images,
    else ``BadRequest``; 415 is ``MediaRejected`` when the request has
    images; any other status is ``BadRequest``.
    """
    status = response.status_code
    if 200 <= status < 300:
        return
    headers = response.headers
    message = f"{_NAME}: HTTP {status}{_detail(response)}"
    wait = retry_after(headers)
    failure: ModelError
    if status in (401, 403):
        failure = AuthError(message)
    elif status == 429:
        failure = RateLimited(message, retry_after=wait)
    elif (status in (408, 409) or status >= 500) and not should_not_retry(headers):
        failure = Transient(message, retry_after=wait)
    elif status == 413 and has_media:
        failure = MediaLimit(message)
    elif status == 415 and has_media:
        failure = MediaRejected(message)
    else:
        failure = BadRequest(message)
    raise failure


def _transport_failure(exc: httpx.HTTPError | httpx.InvalidURL) -> ModelError:
    """The ``ModelError`` for an ``httpx`` failure without a response.

    Timeouts are ``CallTimeout``; an address httpx can't use is
    ``ConfigError``; other transport failures (a dropped or refused
    connection) are ``Transient``; anything else is ``BadRequest``.
    """
    text = f"{_NAME}: {type(exc).__name__}: {exc}"
    if isinstance(exc, httpx.TimeoutException):
        return CallTimeout(text)
    if isinstance(exc, (httpx.UnsupportedProtocol, httpx.InvalidURL)):
        return ConfigError(text)
    if isinstance(exc, httpx.TransportError):
        return Transient(text)
    return BadRequest(text)


def _json_body(response: httpx.Response) -> Any:
    """The response's JSON body; a body that is not JSON is ``BadRequest``."""
    try:
        return response.json()
    except ValueError as exc:
        raise BadRequest(
            f"{_NAME}: the decision response (HTTP {response.status_code}) is not JSON: {exc}",
        ) from exc
