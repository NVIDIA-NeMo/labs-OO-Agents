# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers the two OpenAI adapters (``openai-chat`` and ``openai-responses``) share.

Only what is the same for both APIs and specific to the ``openai`` SDK lives
here, as plain functions: the SDK client options, the HTTP clients for a
shared pool, answer parsing, and the mapping of SDK and HTTP errors to
``ModelError`` subclasses. Helpers every adapter may call are in
``nooa.llm.adapters._shared``. What differs between the APIs (message shapes,
the name of the reply-ceiling field) stays in each adapter and is passed in
where needed.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal, Protocol

import httpx
import openai
from pydantic import BaseModel, ConfigDict, ValidationError

from nooa.llm.adapters._shared import (
    has_media,
    read_api_key,
    retry_after,
    should_not_retry,
    strip_fence,
)
from nooa.llm.errors import (
    AuthError,
    BadRequest,
    CallTimeout,
    ConfigError,
    ContextExceeded,
    MediaLimit,
    MediaRejected,
    ModelError,
    RateLimited,
    Transient,
)
from nooa.llm.types import LLMRequest

__all__ = [
    "CODE_FAILURES",
    "DEFAULT_BASE_URL",
    "PromptCacheOptions",
    "client_options",
    "connection_options",
    "failure",
    "parse_answer",
]

DEFAULT_BASE_URL = "https://api.openai.com/v1"


class PromptCacheOptions(BaseModel):
    """The request's ``prompt_cache_options``.

    ``mode`` ``explicit`` turns OpenAI's own (implicit) breakpoint off; the
    adapter then marks the end of the prompt before each ``CacheBoundary``.
    Fields left ``None`` are not sent.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    mode: Literal["implicit", "explicit"] | None = None
    ttl: Literal["30m"] | None = None


class _ClientSettings(Protocol):
    """The settings both adapters' config schemas have for the SDK client."""

    @property
    def api_key_env(self) -> str | None: ...
    @property
    def organization(self) -> str | None: ...
    @property
    def project(self) -> str | None: ...
    @property
    def base_url(self) -> str: ...
    @property
    def timeout(self) -> float: ...
    @property
    def default_headers(self) -> dict[str, str]: ...


# ---- client ----


def client_options(adapter: str, settings: _ClientSettings) -> dict[str, Any]:
    """The keyword arguments of ``openai.OpenAI`` / ``openai.AsyncOpenAI`` for ``settings``.

    The API key is read from ``settings.api_key_env`` here; a missing key
    raises ``ConfigError``. Without a key variable (servers
    without keys) the SDK gets a placeholder, and each request drops the
    header. SDK retries are off: the ``LLM`` class is the only retry owner.
    """
    return {
        "api_key": read_api_key(adapter, settings.api_key_env) or "no-key",
        "organization": settings.organization,
        "project": settings.project,
        "base_url": settings.base_url,
        "timeout": settings.timeout,
        "max_retries": 0,
        "default_headers": settings.default_headers or None,
    }


def connection_options() -> dict[str, Any]:
    """A new pair of the SDK's default HTTP clients, as adapter options.

    Adapters given the pair share its connection pool and never close it;
    whoever builds the pair closes it.
    """
    return {
        "http_client": openai.DefaultAsyncHttpxClient(),
        "sync_http_client": openai.DefaultHttpxClient(),
    }


# ---- response helpers ----


def parse_answer(adapter: str, output_type: type[BaseModel], text: str) -> BaseModel:
    """The answer validated into ``output_type``; ``BadRequest`` when it does not fit.

    Refusals and cut-off replies are raised before parsing (``Refused``,
    ``OutputLimit``), so a failure here means the model answered in another shape.
    """
    try:
        return output_type.model_validate_json(strip_fence(text))
    except ValidationError as exc:
        raise BadRequest(
            f"{adapter}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


# ---- errors ----

CODE_FAILURES: dict[str, type[ModelError]] = {
    "context_length_exceeded": ContextExceeded,
    "string_above_max_length": ContextExceeded,
    "model_not_found": ConfigError,
    "unsupported_parameter": ConfigError,
    "unsupported_value": ConfigError,
    "insufficient_quota": ConfigError,
    "billing_hard_limit_reached": ConfigError,
    "billing_not_active": ConfigError,
    "invalid_image": MediaRejected,
    "invalid_image_format": MediaRejected,
    "invalid_base64_image": MediaRejected,
    "invalid_image_url": MediaRejected,
    "invalid_image_mode": MediaRejected,
    "image_parse_error": MediaRejected,
    "image_too_small": MediaRejected,
    "empty_image_file": MediaRejected,
    "failed_to_download_image": MediaRejected,
    "image_file_not_found": MediaRejected,
    "unsupported_image_media_type": MediaRejected,
    "image_content_policy_violation": MediaRejected,
    "image_too_large": MediaLimit,
    "image_file_too_large": MediaLimit,
    "too_many_images": MediaLimit,
}
"""Error codes both APIs report (image codes included), and their failure classes."""

_CONTEXT_PHRASES = (
    "maximum context length",
    "context length",
    "context_length",
    "context window",
    "prompt is too long",
    "too many tokens",
)


def failure(
    exc: openai.OpenAIError | httpx.HTTPError,
    request: LLMRequest,
    *,
    adapter: str,
    code_failures: Mapping[str, type[ModelError]],
    ceiling_fields: Iterable[str],
) -> ModelError:
    """The ``ModelError`` that stands for an SDK or HTTP exception.

    Only those are mapped; any other exception is a bug and propagates (the
    ``LLM`` class reports it). ``code_failures`` maps error codes to failure classes, and
    ``ceiling_fields`` names the request fields of the reply ceiling, so an
    error saying one is too large is a ``ConfigError``.
    """
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        code, message = _error_details(exc.body)
        cls = _status_failure(status, code, message, request, code_failures, ceiling_fields)
        if cls in (Transient, CallTimeout) and should_not_retry(exc.response.headers):
            cls = BadRequest
        detail = f": {message}" if message else ""
        return cls(
            f"{adapter}: HTTP {status}{f' {code}' if code else ''}{detail}",
            retry_after=retry_after(exc.response.headers),
        )
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return CallTimeout(f"{adapter}: the request timed out")
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        cause = exc.__cause__ or exc
        return Transient(f"{adapter}: connection failed: {cause}")
    return BadRequest(f"{adapter}: the call failed: {type(exc).__name__}: {exc}")


def _error_details(body: object) -> tuple[str, str]:
    """The error code (or type) and message of an error body."""
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    if not isinstance(body, Mapping):
        return "", str(body or "")
    code = body.get("code") or body.get("type") or ""
    message = body.get("message") or ""
    return str(code), str(message)


def _status_failure(
    status: int,
    code: str,
    message: str,
    request: LLMRequest,
    code_failures: Mapping[str, type[ModelError]],
    ceiling_fields: Iterable[str],
) -> type[ModelError]:
    """The failure class of an HTTP error, from its error code, status and message."""
    if code in code_failures:
        return code_failures[code]
    if status == 429:
        return RateLimited
    if status == 408:
        return CallTimeout
    if status == 409 or status >= 500:
        return Transient
    if status in (401, 403):
        return AuthError
    if status == 404:
        return ConfigError
    if status == 413:
        return MediaLimit if has_media(request) else ContextExceeded
    text = message.lower()
    # The reply ceiling first: vLLM says "max_tokens is too large ... maximum
    # context length", which is about the ceiling set at load, not the prompt.
    if any(field in text for field in ceiling_fields) and (
        "too large" in text or "at most" in text or "exceed" in text
    ):
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return MediaLimit
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return MediaRejected
    return BadRequest
