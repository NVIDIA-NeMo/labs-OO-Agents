# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers that are the same for both LiteLLM adapters (``litellm-chat`` and ``litellm-responses``).

Plain functions, no shared class: each adapter calls the ones it needs and
passes its own name for the messages. What they cover:

- the call options that turn every retry under LiteLLM off (``no_retry_kwargs``);
- the check that ``litellm_params`` don't set what the adapter sets
  (``check_litellm_params``);
- tool-call ids (``wire_id``) and the answer of an output type (``parse_answer``);
- whether cache marks go to a model (``takes_cache_marks``) and whether
  LiteLLM's chat route takes a prompt cache key (``chat_takes_prompt_cache_key``);
- the cost (``cost``) and token counts (``count``);
- the error mapping from what LiteLLM raised an exception from (``failure``).

Helpers every adapter may call are in ``nooa.llm.adapters._shared``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Iterator, Mapping
from typing import Any

import httpx
import litellm
import openai
from litellm import exceptions as litellm_errors
from litellm.types.router import RetryPolicy
from pydantic import BaseModel, ValidationError

from nooa.llm.adapters._shared import has_media, retry_after, should_not_retry, strip_fence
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
    Refused,
    Transient,
)
from nooa.llm.types import LLMRequest

__all__ = [
    "CHAT_CEILING_FIELDS",
    "CODE_FAILURES",
    "LIBRARY_ERRORS",
    "REFUSAL_CODES",
    "chat_takes_prompt_cache_key",
    "check_litellm_params",
    "cost",
    "count",
    "failure",
    "no_retry_kwargs",
    "parse_answer",
    "takes_cache_marks",
    "wire_id",
]

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
# Providers whose LiteLLM path turns cache_control into Gemini context caching
# (extra calls that create a billed cache), so the adapters send no marks there.
_CONTEXT_CACHING_PREFIXES = frozenset({"gemini", "vertex_ai", "vertex_ai_beta"})


# ---- settings and call options ----


def no_retry_kwargs() -> dict[str, Any]:
    """Call options that leave retries to the ``LLM`` class, the only retry owner.

    ``num_retries`` and ``max_retries`` turn LiteLLM's and the provider SDK's
    retries off; the empty ``retry_policy`` makes blocking calls take their
    retry count from it instead of a process-wide ``litellm.num_retries``
    (it is not sent).
    """
    return {"num_retries": 0, "max_retries": 0, "retry_policy": RetryPolicy()}


def check_litellm_params(value: dict[str, Any], reserved: frozenset[str]) -> dict[str, Any]:
    """``value`` when it sets none of the ``reserved`` keyword arguments; else ``ValueError``."""
    taken = sorted(set(value) & reserved)
    if taken:
        raise ValueError(
            f"litellm_params can't set {', '.join(taken)}: the adapter sets "
            "them itself (use the settings of the same name, if any)"
        )
    return value


def takes_cache_marks(model: str) -> bool:
    """Whether ``CacheBoundary`` marks go to ``model``: always, except to Gemini and Vertex AI.

    There LiteLLM turns the marks into Gemini context caching: extra API
    calls that create a cache billed for its storage, while Gemini 2.5
    already caches on its own.
    """
    provider = model.split("/", 1)[0].lower()
    return provider not in _CONTEXT_CACHING_PREFIXES


def chat_takes_prompt_cache_key(
    model: str, custom_llm_provider: str | None, api_base: str | None
) -> bool:
    """Whether LiteLLM's chat route for ``model`` takes ``prompt_cache_key``.

    ``litellm.get_supported_openai_params`` lists it for OpenAI, Azure,
    DeepSeek, vLLM, OpenRouter, a LiteLLM proxy and others, not for Anthropic
    or Gemini, where LiteLLM fails the call with an unsupported parameter.
    The provider is found as ``litellm.completion`` finds it; a model LiteLLM
    can't route gets no key (its calls fail on their own).
    """
    try:
        name, provider, _, _ = litellm.get_llm_provider(
            model, custom_llm_provider=custom_llm_provider, api_base=api_base
        )
        supported = litellm.get_supported_openai_params(model=name, custom_llm_provider=provider)
    except litellm_errors.BadRequestError:
        return False
    return "prompt_cache_key" in (supported or ())


# ---- request helpers ----


def wire_id(tool_call_id: str) -> str:
    """The id sent for a tool call and its result: the id itself, or a stable hash of it.

    Ids with characters other than letters, digits, ``_`` and ``-`` (which
    Anthropic, Bedrock and others reject) become ``call_`` and 24 hex digits
    of their SHA-256, the same for a call and its result. LiteLLM's own
    rewrite of such ids can map two ids onto one, so it never gets to see one.
    """
    if _SAFE_ID.fullmatch(tool_call_id):
        return tool_call_id
    return "call_" + hashlib.sha256(tool_call_id.encode()).hexdigest()[:24]


# ---- response helpers ----


def parse_answer(adapter: str, output_type: type[BaseModel], content: str | None) -> BaseModel:
    """The answer validated into ``output_type``; an answer that does not fit is ``BadRequest``.

    Cut-off and refused replies never get here: the adapters raise
    ``OutputLimit`` and ``Refused`` for them first.
    """
    try:
        return output_type.model_validate_json(strip_fence(content or ""))
    except ValidationError as exc:
        raise BadRequest(
            f"{adapter}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def cost(response: Any) -> float | None:
    """LiteLLM's estimate of the response cost in USD, or ``None`` when it has none.

    The ``response_cost`` LiteLLM computed for the call (in the response's
    ``_hidden_params``) comes first; otherwise ``litellm.completion_cost``,
    which raises a plain ``Exception`` for a model its price table doesn't
    list, so any exception there means "no estimate".
    """
    hidden = getattr(response, "_hidden_params", None)
    value = hidden.get("response_cost") if isinstance(hidden, Mapping) else None
    if value is None:
        try:
            value = litellm.completion_cost(completion_response=response)
        except Exception:  # noqa: BLE001 - LiteLLM's "model not mapped" is a plain Exception
            return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None
    return float(value) if math.isfinite(value) and value >= 0 else None


# ---- errors ----

# LiteLLM raises its own exceptions, which subclass the openai SDK's; the
# budget error is the one that doesn't. Only these are mapped: any other
# exception is a bug and propagates (the LLM class reports it).
LIBRARY_ERRORS = (openai.OpenAIError, httpx.HTTPError, litellm_errors.BudgetExceededError)
# The request fields of the reply ceiling in the Chat Completions format.
CHAT_CEILING_FIELDS = ("max_tokens", "max_completion_tokens")

CODE_FAILURES: dict[str, type[ModelError]] = {
    "context_length_exceeded": ContextExceeded,
    "string_above_max_length": ContextExceeded,
    "model_not_found": ConfigError,
    "unsupported_parameter": ConfigError,
    "unsupported_value": ConfigError,
    "insufficient_quota": ConfigError,
    "billing_hard_limit_reached": ConfigError,
    "billing_not_active": ConfigError,
    "billing_error": ConfigError,
    "enforced_spend_limit_reached": ConfigError,
    "invalid_image": MediaRejected,
    "invalid_image_format": MediaRejected,
    "invalid_image_url": MediaRejected,
    "image_parse_error": MediaRejected,
    "unsupported_image_media_type": MediaRejected,
    "image_content_policy_violation": MediaRejected,
    "image_too_large": MediaLimit,
    "too_many_images": MediaLimit,
    "request_too_large": ContextExceeded,  # Anthropic's 413; MediaLimit with media
    "not_found_error": ConfigError,
    "authentication_error": AuthError,
    "permission_error": AuthError,
    "rate_limit_error": RateLimited,
    "overloaded_error": Transient,
}
# error codes of a request the provider's content filter declined
REFUSAL_CODES = frozenset({"content_filter", "content_policy_violation"})
_CONTEXT_PHRASES = (
    "maximum context length",
    "context length",
    "context_length",
    "context window",
    "prompt is too long",
    "too many tokens",
    "input is too long",
)
_BILLING_PHRASES = (
    "exceeded your current quota",
    "credit balance is too low",
    "billing",
    "insufficient_quota",
    "payment required",
)


def _chain(exc: BaseException) -> Iterator[BaseException]:
    """``exc`` and the exceptions it was raised from or while handling, outermost first."""
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        yield current
        current = current.__cause__ or current.__context__


def _is_library_class(exc: BaseException) -> bool:
    module = type(exc).__module__
    return module.split(".", 1)[0] in ("litellm", "openai", "httpx", "httpcore", "aiohttp")


def failure(
    exc: BaseException,
    request: LLMRequest,
    adapter: str,
    ceiling_fields: tuple[str, ...] = CHAT_CEILING_FIELDS,
) -> ModelError:
    """The ``ModelError`` that stands for a LiteLLM, openai SDK or HTTP exception.

    LiteLLM's exception classes and ``status_code`` don't always match what
    the provider said (some HTTP statuses become a ``BadRequestError`` or a
    500), so the mapping reads what LiteLLM raised the exception from: the
    HTTP response (its real status, headers and error body), or the
    transport failure (connection or timeout, without a status). A content
    policy violation is ``Refused``. A failure
    inside LiteLLM itself (it wraps those into its own classes) is
    ``BadRequest``, which is not retried. ``adapter`` names the adapter in
    the messages; ``ceiling_fields`` are the request fields of the reply
    ceiling, whose "too large" errors are ``ConfigError``.
    """
    chain = list(_chain(exc))
    response = next((e.response for e in chain if isinstance(e, httpx.HTTPStatusError)), None)
    if response is None:
        response = next(
            (
                e.response
                for e in chain
                if isinstance(e, openai.APIStatusError) and type(e).__module__.startswith("openai")
            ),
            None,
        )
    if response is not None:
        return _status_failure(exc, response, request, adapter, ceiling_fields)
    if isinstance(exc, litellm_errors.BudgetExceededError):
        return ConfigError(f"{adapter}: the LiteLLM budget is spent: {exc}")
    if any(isinstance(e, (httpx.TimeoutException, openai.APITimeoutError)) for e in chain):
        return CallTimeout(f"{adapter}: the request timed out")
    transport = next(
        (
            e
            for e in chain
            if isinstance(e, httpx.TransportError)
            or (
                isinstance(e, openai.APIConnectionError) and type(e).__module__.startswith("openai")
            )
        ),
        None,
    )
    if transport is not None:
        return Transient(f"{adapter}: connection failed: {transport}")
    message = _message(exc)
    inner = next((e for e in chain[1:] if not _is_library_class(e)), None)
    if inner is not None:
        return BadRequest(
            f"{adapter}: LiteLLM failed before or after the call: {type(inner).__name__}: {inner}",
        )
    cls = _no_response_class(exc, chain, message, request, ceiling_fields)
    return cls(f"{adapter}: {message}")


def _no_response_class(
    exc: BaseException,
    chain: list[BaseException],
    message: str,
    request: LLMRequest,
    ceiling_fields: tuple[str, ...],
) -> type[ModelError]:
    """The failure class of an error LiteLLM raised without an HTTP answer in its chain.

    The openai SDK's bare ``OpenAIError`` is its client-setup error (such as
    missing credentials), so it is ``ConfigError``. Otherwise the status code of
    the innermost LiteLLM exception decides, with the same table as for HTTP
    answers; LiteLLM's generic ``APIError`` with 500 is its own failure
    (such as a reply without choices), so it is ``BadRequest``.
    """
    if (
        any(type(e) is openai.OpenAIError for e in chain)
        or "missing credentials" in message.lower()
    ):
        return ConfigError
    if isinstance(exc, litellm_errors.ContextWindowExceededError):
        return ContextExceeded
    if isinstance(exc, litellm_errors.ContentPolicyViolationError):
        return Refused
    if isinstance(exc, litellm_errors.UnsupportedParamsError):
        return ConfigError
    origin = next(
        (e for e in reversed(chain) if isinstance(getattr(e, "status_code", None), int)), None
    )
    if origin is None:
        return BadRequest
    status: int = origin.status_code  # type: ignore[attr-defined]
    if type(origin) is litellm_errors.APIError and status == 500:
        return BadRequest
    return _status_class(status, "", message, request, ceiling_fields)


def _status_failure(
    exc: BaseException,
    response: httpx.Response,
    request: LLMRequest,
    adapter: str,
    ceiling_fields: tuple[str, ...],
) -> ModelError:
    status = response.status_code
    code, body_message = _error_details(response)
    message = body_message or _message(exc)
    if isinstance(exc, litellm_errors.ContextWindowExceededError):
        cls: type[ModelError] = ContextExceeded
    elif isinstance(exc, litellm_errors.ContentPolicyViolationError) or code in REFUSAL_CODES:
        cls = Refused
    elif isinstance(exc, litellm_errors.ImageFetchError):
        cls = MediaRejected
    else:
        cls = _status_class(status, code, message, request, ceiling_fields)
    if cls in (Transient, CallTimeout) and should_not_retry(response.headers):
        cls = BadRequest
    detail = f": {message}" if message else ""
    return cls(
        f"{adapter}: HTTP {status}{f' {code}' if code else ''}{detail}",
        retry_after=retry_after(response.headers),
    )


def _message(exc: BaseException) -> str:
    message = getattr(exc, "message", None)
    return str(message) if message else str(exc)


def _error_details(response: httpx.Response) -> tuple[str, str]:
    """The error code (or type) and message of an error response's JSON body."""
    try:
        body: object = json.loads(response.content or b"null")
    except (ValueError, httpx.HTTPError):  # not JSON, or the body can't be read
        return "", ""
    if isinstance(body, list) and body:
        body = body[0]  # some providers answer with a list of errors
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    if not isinstance(body, Mapping):
        return "", ""
    code = body.get("code") or body.get("type") or body.get("status") or ""
    message = body.get("message") or ""
    return str(code), str(message)


def _status_class(
    status: int, code: str, message: str, request: LLMRequest, ceiling_fields: tuple[str, ...]
) -> type[ModelError]:
    text = message.lower()
    billing = 400 <= status < 500 and status != 429
    if status == 402 or (billing and any(phrase in text for phrase in _BILLING_PHRASES)):
        # billing and quota: retrying can't help. A 429 is decided by its code
        # alone: Gemini's per-minute rate limits mention quota and billing too.
        # A 5xx stays a server failure even if its message mentions billing.
        return ConfigError
    if code in CODE_FAILURES:
        cls = CODE_FAILURES[code]
        if cls is ContextExceeded and status == 413 and has_media(request):
            return MediaLimit
        return cls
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
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return ContextExceeded
    if (any(field in text for field in ceiling_fields) or "output tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text or "maximum" in text
    ):
        return ConfigError  # the reply ceiling set at load is above what the model allows
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return MediaLimit
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return MediaRejected
    return BadRequest
