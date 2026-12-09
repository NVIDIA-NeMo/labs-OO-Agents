# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``systemone-decisions`` adapter: System One decision endpoints, such as TypeSafe's Jev.

One ``POST`` to the entry's ``endpoint`` per call, with the JSON body
``{"model", "state", "questions"}``; a boolean question has the type
``"noul"``. Answers come back as an object keyed by question name.

Images are sent only as a TypeSafe multipart request (``image_transport:
typesafe_multipart`` together with ``typesafe_danger_zone_images: true``,
for an approved direct TypeSafe connection): a ``request`` part with the
JSON body, whose ``assets`` maps each image alias to its part, then one part
per PNG or JPEG image. The JSON transport sends no images. Example entry::

    jev:
      adapter: systemone-decisions
      model: typesafe/jev-1.13
      endpoint: https://openrouter.ai/api/alpha/decisions
      api_key_env: OPENROUTER_API_KEY
      # Optional preferences (defaults shown):
      # timeout: 60
      # image_transport: json
      # typesafe_danger_zone_images: false

    jev-images:
      adapter: systemone-decisions
      model: typesafe/jev-1.13
      endpoint: https://typesafe.example/v1/decisions
      api_key_env: TYPESAFE_API_KEY
      image_transport: typesafe_multipart
      typesafe_danger_zone_images: true
      capabilities:
        media_input:
          image/png: {inline: true, url: false}
          image/jpeg: {inline: true, url: false}
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any, ClassVar, Literal, cast

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from nooa._immutable_json import freeze
from nooa.decisions.client import (
    BooleanAnswer,
    BooleanQuestion,
    ChoiceAnswer,
    ChoiceQuestion,
    DecisionAnswer,
    DecisionQuestion,
    DecisionRequest,
    DecisionResponse,
    ScoreAnswer,
)
from nooa.llm.adapters._shared import read_api_key, retry_after, should_not_retry
from nooa.llm.capabilities import Capabilities
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    MediaLimit,
    MediaRejected,
    ModelError,
    RateLimited,
    Transient,
)

__all__ = ["SystemOneDecisionsAdapter", "SystemOneDecisionsSettings", "connection_options"]

_NAME = "systemone-decisions"
_SIGNATURES = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}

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


class SystemOneDecisionsSettings(BaseModel):
    """The config schema of ``systemone-decisions`` entries.

    - ``model``: the decision model id sent with every request.
    - ``endpoint``: the complete decisions URL.
    - ``api_key_env``: the variable holding the bearer token; none: a
      placeholder token is sent.
    - ``timeout``: seconds per request.
    - ``image_transport``: ``json`` (no images) or ``typesafe_multipart``
      (PNG/JPEG bytes in a multipart request, for a direct TypeSafe
      connection; never derived from the endpoint's hostname).
    - ``typesafe_danger_zone_images``: the opt-in for TypeSafe's experimental
      image support; needs ``typesafe_multipart``.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = Field(min_length=1)
    endpoint: str = Field(min_length=1)
    api_key_env: str | None = Field(default=None, min_length=1)
    timeout: float = Field(default=60.0, gt=0)
    image_transport: Literal["json", "typesafe_multipart"] = "json"
    typesafe_danger_zone_images: StrictBool = False

    @model_validator(mode="after")
    def _check_images(self) -> SystemOneDecisionsSettings:
        if self.typesafe_danger_zone_images and self.image_transport != "typesafe_multipart":
            raise ValueError(
                "typesafe_danger_zone_images needs image_transport: typesafe_multipart"
            )
        return self


class SystemOneDecisionsAdapter:
    """Sends decision requests to a System One endpoint; one HTTP call per ``send`` or ``asend``.

    ``http_client`` and ``sync_http_client`` are the shared clients the
    loader passes (see ``connection_options``); without them the adapter
    makes its own on first use. Images (``image/png`` and ``image/jpeg``
    keys of ``capabilities.media_input``, no URLs) need the TypeSafe multipart
    settings.
    """

    connection_settings: ClassVar[tuple[str, ...]] = ("api_key_env",)
    """Settings whose values give a load its own connections and limiter key."""

    def __init__(
        self,
        settings: SystemOneDecisionsSettings,
        capabilities: Capabilities,
        *,
        http_client: httpx.AsyncClient | None = None,
        sync_http_client: httpx.Client | None = None,
    ) -> None:
        images = None
        if settings.image_transport != "typesafe_multipart":
            images = "image_transport json sends no images; use typesafe_multipart"
        elif not settings.typesafe_danger_zone_images:
            images = "TypeSafe images need typesafe_danger_zone_images: true"
        _check_capabilities(capabilities, images)
        self.settings = settings
        self.capabilities = capabilities
        self._api_key = read_api_key(_NAME, settings.api_key_env)
        self._http_client = http_client
        self._sync_http_client = sync_http_client

    def send(self, request: DecisionRequest) -> DecisionResponse:
        """Send ``request`` once and return the answers; raises ``ModelError``."""
        call = self._build(request)
        if self._sync_http_client is None:
            self._sync_http_client = httpx.Client()
        try:
            response = self._sync_http_client.post(self.settings.endpoint, **call)
        except _HTTP_FAILURES as exc:
            raise _transport_failure(exc) from exc
        return self._read(response, request)

    async def asend(self, request: DecisionRequest) -> DecisionResponse:
        """Async twin of ``send``."""
        call = self._build(request)
        if self._http_client is None:
            self._http_client = httpx.AsyncClient()
        try:
            response = await self._http_client.post(self.settings.endpoint, **call)
        except _HTTP_FAILURES as exc:
            raise _transport_failure(exc) from exc
        return self._read(response, request)

    # ---- request ----

    def _build(self, request: DecisionRequest) -> dict[str, Any]:
        """The keyword arguments of the ``post`` call for ``request``.

        The transport checks here (JSON transport, the danger-zone opt-in,
        local bytes rather than a URL, decodable data) are defensive:
        through ``DecisionModel`` they can't fail, because the loader refuses
        image capabilities without those settings or with ``url: true`` and
        ``DecisionModel`` checks the images first. They guard direct use of
        the adapter. The PNG/JPEG signature and ``detail`` checks are
        TypeSafe rules and can fail through ``DecisionModel`` too.
        """
        payload: dict[str, Any] = {
            "model": self.settings.model,
            "state": request.state,
            "questions": {
                name: _question_payload(question) for name, question in request.questions.items()
            },
        }
        headers = {"Authorization": f"Bearer {self._api_key or 'no-key'}"}
        timeout = self.settings.timeout
        if not request.attachments:
            return {"json": payload, "headers": headers, "timeout": timeout}
        if self.settings.image_transport != "typesafe_multipart":
            raise BadRequest(
                f"{_NAME}: the JSON transport sends no images; use "
                "image_transport: typesafe_multipart, or leave images off",
            )
        if not self.settings.typesafe_danger_zone_images:
            raise BadRequest(f"{_NAME}: TypeSafe images need typesafe_danger_zone_images: true")
        assets: dict[str, Any] = {}
        image_parts: list[tuple[str, Any]] = []
        for index, attachment in enumerate(request.attachments):
            try:
                data = attachment.decoded_bytes()
            except ValueError as exc:
                raise MediaRejected(f"{_NAME}: invalid image: {exc}") from exc
            if data is None:
                raise MediaRejected(
                    f"{_NAME}: TypeSafe multipart needs local image bytes; "
                    "remote image URLs are not fetched",
                )
            signature = _SIGNATURES.get(attachment.media_type)
            if signature is None or not data.startswith(signature):
                raise MediaRejected(
                    f"{_NAME}: TypeSafe multipart images must be PNG or JPEG, with a "
                    "matching MIME type and file signature",
                )
            if attachment.detail is not None:
                raise MediaRejected(
                    f"{_NAME}: TypeSafe multipart can't send an image detail setting; "
                    "leave detail unset",
                )
            part = f"asset-{index}"
            assets[attachment.alias] = {"type": "image", "part": part}
            image_parts.append((part, (part, data, attachment.media_type)))
        payload["assets"] = assets
        files = [
            (
                "request",
                (None, json.dumps(payload, ensure_ascii=False).encode(), "application/json"),
            ),
            *image_parts,
        ]
        # Encode the body once, with its own Content-Type (and boundary), so a
        # client default Content-Type can't replace it and a retry resends it.
        multipart = httpx.Request("POST", self.settings.endpoint, files=files)
        content = multipart.read()
        headers.update(
            {
                "Content-Type": multipart.headers["Content-Type"],
                "Content-Length": str(len(content)),
                "TypeSafe-Danger-Zone-Images": "true",
            }
        )
        return {"content": content, "headers": headers, "timeout": timeout}

    # ---- response ----

    def _read(self, response: httpx.Response, request: DecisionRequest) -> DecisionResponse:
        _raise_for_status(response, has_media=bool(request.attachments))
        data = _json_body(response)
        try:
            return _parse_response(data, request)
        except (AttributeError, ValueError, TypeError, KeyError, OverflowError) as exc:
            raise BadRequest(
                f"{_NAME}: invalid decision response (HTTP {response.status_code}): {exc}"
            ) from exc


# TODO(remove-unifiedllm): _question_payload and _parse_response copy
# DecisionClient's, kept in step by tests/llm/test_decision_wire_parity.py. The
# old client is removed when the runtime switches to nooa.llm decision models;
# then drop the parity tests.
def _question_payload(question: DecisionQuestion) -> dict[str, Any]:
    """One question in the System One format."""
    payload: dict[str, Any] = {"type": question.type, "instructions": question.instructions}
    if question.criteria is not None:
        payload["criteria"] = question.criteria
    return payload


def _parse_response(data: Any, request: DecisionRequest) -> DecisionResponse:
    """Read a System One body; answers are keyed by question name."""
    answers: dict[str, DecisionAnswer] = {}
    for name, question in request.questions.items():
        answer = data["answers"][name]
        if isinstance(question, BooleanQuestion):
            answers[name] = BooleanAnswer(probability_true=float(answer["noul"]))
        elif isinstance(question, ChoiceQuestion):
            answers[name] = ChoiceAnswer(
                selected=str(answer["choice"]),
                probabilities={str(k): float(v) for k, v in answer["probabilities"].items()},
                confidence=float(answer["confidence"]),
            )
        else:
            answers[name] = ScoreAnswer(
                score=float(answer["score"]),
                probabilities={int(k): float(v) for k, v in answer["probabilities"].items()},
                legend={int(k): v for k, v in answer["legend"].items()},
                confidence=float(answer["confidence"]),
            )
    return DecisionResponse(
        answers=answers,
        model=str(data.get("model") or ""),
        id=str(data["id"]) if data.get("id") is not None else None,
        usage=data.get("usage") or {},
        raw=cast("Mapping[str, Any]", freeze(data)),
    )


def _check_capabilities(capabilities: Capabilities, images: str | None) -> None:
    """Raise ``ConfigError`` when ``capabilities`` lists what the adapter can't send.

    Decisions have no tools, reasoning levels, reply ceiling, context
    window (nothing would read one) or media output, and the adapter sends
    PNG or JPEG images only, as bytes: every ``media_input`` key must be one
    of ``_SIGNATURES`` (``image/*`` is not enough) and ``url: true`` is
    refused. ``images`` is why the settings can't send images, or ``None``.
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
    if images is not None:
        raise ConfigError(f"{_NAME}: the capabilities list images, but {images}")
    # Keys are normalized like the history rule: lower case, image/jpg read as image/jpeg.
    unknown = sorted(key for key in media if key not in _SIGNATURES)
    if unknown:
        raise ConfigError(
            f"{_NAME} can't send {', '.join(unknown)} images; list the types it can "
            f"send: {', '.join(sorted(_SIGNATURES))}",
        )
    if any(support.url for support in media.values()):
        raise ConfigError(f"{_NAME} can't send images as URLs; set url: false")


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
