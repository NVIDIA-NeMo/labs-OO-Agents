# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers that are the same for both LiteLLM adapters (``litellm-chat`` and ``litellm-responses``).

Plain functions, no shared class: each adapter calls the ones it needs and
passes its own name for the messages. What they cover:

- the call options that turn every retry under LiteLLM off (``no_retry_kwargs``);
- the API key read from its variable once, at load (``read_api_key``);
- the check that ``litellm_params`` don't set what the adapter sets
  (``check_litellm_params``);
- tool-call ids (``wire_id``), tool names (``check_tool_name``), strict JSON
  schemas (``strict_schema``, ``schema_name``, ``json_instruction``) and the
  answer of an output type (``parse_answer``);
- the cache marks (``takes_cache_marks``, ``keep_last_breakpoints``);
- the cost (``cost``) and token counts (``count``);
- the error mapping from what LiteLLM raised an exception from (``failure``).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections.abc import Iterator, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

import httpx
import litellm
import openai
from litellm import exceptions as litellm_errors
from litellm.types.router import RetryPolicy
from pydantic import BaseModel, ValidationError

from nooa.llm.errors import FailureKind, LLMFailure
from nooa.llm.types import FinishReason, Input, LLMRequest, ToolResult
from nooa.media import Media

__all__ = [
    "CHAT_CEILING_FIELDS",
    "CODE_KINDS",
    "LIBRARY_ERRORS",
    "check_litellm_params",
    "check_tool_name",
    "cost",
    "count",
    "failure",
    "json_instruction",
    "keep_last_breakpoints",
    "no_retry_kwargs",
    "parse_answer",
    "plain",
    "read_api_key",
    "schema_name",
    "strict_schema",
    "takes_cache_marks",
    "wire_id",
]

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]+$")
_MAX_BREAKPOINTS = 4  # Anthropic's limit of cache_control marks per request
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


def read_api_key(adapter: str, api_key_env: str | None) -> str | None:
    """The key in the variable ``api_key_env``; ``None`` leaves the lookup to LiteLLM.

    A variable that is not set (or empty) is ``config``.
    """
    if api_key_env is None:
        return None
    key = os.environ.get(api_key_env, "")
    if not key:
        raise LLMFailure("config", f"{adapter}: the API key variable {api_key_env} is not set")
    return key


def check_litellm_params(value: dict[str, Any], reserved: frozenset[str]) -> dict[str, Any]:
    """``value`` when it sets none of the ``reserved`` keyword arguments; else ``ValueError``."""
    taken = sorted(set(value) & reserved)
    if taken:
        raise ValueError(
            f"litellm_params can't set {', '.join(taken)}: the adapter sets "
            "them itself (use the settings of the same name, if any)"
        )
    return value


def takes_cache_marks(model: str, enabled: bool) -> bool:
    """Whether ``CacheBoundary`` marks go to ``model``: when ``enabled``, except Gemini and Vertex AI.

    There LiteLLM turns the marks into Gemini context caching: extra API
    calls that create a cache billed for its storage, while Gemini 2.5
    already caches on its own.
    """
    provider = model.split("/", 1)[0].lower()
    return enabled and provider not in _CONTEXT_CACHING_PREFIXES


def keep_last_breakpoints(marks: list[dict[str, Any]]) -> None:
    """Take the mark off all but the last four of ``marks`` (in prompt order).

    Anthropic takes at most four ``cache_control`` breakpoints per request.
    """
    for part in marks[: max(0, len(marks) - _MAX_BREAKPOINTS)]:
        part.pop("cache_control", None)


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


def plain(value: Any) -> Any:
    """A fresh copy of a JSON value (such as frozen ``native`` data) as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


def check_tool_name(adapter: str, name: str) -> None:
    """Raise ``bad_request`` unless ``name`` is 1-64 letters, digits, ``_`` or ``-``."""
    if not _TOOL_NAME.fullmatch(name):
        raise LLMFailure(
            "bad_request",
            f"{adapter}: tool name {name!r} must be 1-64 letters, digits, '_' or '-'",
        )


def json_instruction(schema: dict[str, Any]) -> str:
    """The instruction that asks for an answer fitting ``schema``, for APIs without a schema format."""
    return (
        "Answer with only one JSON object that fits this JSON schema, "
        "with no other text:\n" + json.dumps(schema)
    )


class _NotStrict(Exception):
    """The schema can't be sent in strict mode."""


def strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` made fit for strict mode, or ``None`` when it can't be.

    Strict mode needs every object to list all its properties as required and
    to forbid others. The walk covers ``$defs``, ``properties``, ``items``,
    ``anyOf`` and ``allOf``: it sets ``additionalProperties: false`` on
    objects, drops ``null`` defaults and replaces a ``$ref`` that has other
    keys beside it with the schema it points to. A schema with optional
    fields or open objects (such as ``dict`` fields) is sent as it is,
    without strict mode, as making them required would change the type.
    Plain ``$ref`` nodes are kept, so recursive models stay strict.
    """
    root = json.loads(json.dumps(schema))  # a deep copy; the walk changes it in place
    try:
        return _strict_node(root, root, ())
    except _NotStrict:
        return None


def _strict_node(node: Any, root: dict[str, Any], expanding: tuple[str, ...]) -> dict[str, Any]:
    if not isinstance(node, dict):
        raise _NotStrict("a schema that is not an object")
    for keyword in ("$defs", "definitions"):
        defs = node.get(keyword)
        if isinstance(defs, dict):
            for name, sub in defs.items():
                defs[name] = _strict_node(sub, root, expanding)
    ref = node.get("$ref")
    if isinstance(ref, str) and len(node) > 1:
        if ref in expanding:
            raise _NotStrict(f"{ref} expands into itself")
        target = json.loads(json.dumps(_resolve_ref(root, ref)))
        rest = {key: value for key, value in node.items() if key != "$ref"}
        node.clear()
        node.update({**target, **rest})  # the node's own keys win
        return _strict_node(node, root, (*expanding, ref))
    if node.get("type") == "object":
        properties = node.get("properties", {})
        if not isinstance(properties, dict):
            raise _NotStrict("properties that are not an object")
        if set(node.get("required", ())) != set(properties):
            raise _NotStrict("an optional property")
        if node.get("additionalProperties", False) is not False:
            raise _NotStrict("an open object")
        node["additionalProperties"] = False
    properties = node.get("properties")
    if isinstance(properties, dict):
        for name, sub in properties.items():
            properties[name] = _strict_node(sub, root, expanding)
    items = node.get("items")
    if isinstance(items, dict):
        node["items"] = _strict_node(items, root, expanding)
    for keyword in ("anyOf", "allOf"):
        variants = node.get(keyword)
        if isinstance(variants, list):
            node[keyword] = [_strict_node(sub, root, expanding) for sub in variants]
    all_of = node.get("allOf")
    if isinstance(all_of, list) and len(all_of) == 1:
        node.pop("allOf")
        node.update(all_of[0])
    if "default" in node and node["default"] is None:
        node.pop("default")
    return node


def _resolve_ref(root: dict[str, Any], ref: str) -> dict[str, Any]:
    if not ref.startswith("#/"):
        raise _NotStrict(f"a $ref outside the schema: {ref}")
    target: Any = root
    for key in ref[2:].split("/"):
        if not isinstance(target, dict) or key not in target:
            raise _NotStrict(f"a $ref that points nowhere: {ref}")
        target = target[key]
    if not isinstance(target, dict):
        raise _NotStrict(f"a $ref to something that is not a schema: {ref}")
    return target


def schema_name(output_type: type[BaseModel]) -> str:
    name = re.sub(r"[^A-Za-z0-9_-]", "_", output_type.__name__)[:64]
    return name or "answer"


# ---- response helpers ----


def parse_answer(
    adapter: str,
    output_type: type[BaseModel],
    content: str | None,
    refusal: str | None,
    finish: FinishReason,
    filtered: bool,
) -> BaseModel:
    """The answer validated into ``output_type``, or the failure that explains why not."""
    if refusal and not content:
        raise LLMFailure("bad_request", f"{adapter}: the model refused: {refusal}")
    if not content and finish == "error" and not filtered:
        raise LLMFailure("bad_request", f"{adapter}: the reply holds no answer")
    text = _strip_fence(content or "")
    try:
        return output_type.model_validate_json(text)
    except ValidationError as exc:
        if finish == "length":
            raise LLMFailure(
                "output_limit",
                f"{adapter}: the answer was cut off at the reply ceiling "
                f"before it fit {output_type.__name__}",
            ) from exc
        if filtered:
            raise LLMFailure(
                "bad_request",
                f"{adapter}: the content filter stopped the answer "
                f"before it fit {output_type.__name__}",
            ) from exc
        raise LLMFailure(
            "bad_request",
            f"{adapter}: the answer does not fit {output_type.__name__}: "
            f"{exc.error_count()} validation error(s)",
        ) from exc


def _strip_fence(text: str) -> str:
    """The JSON inside a Markdown code fence, for answers without a response format."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*)\n\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text


def count(value: object) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else 0


def cost(response: Any) -> float:
    """LiteLLM's estimate of the response cost in USD, or 0 when it has none.

    ``litellm.completion_cost`` raises a plain ``Exception`` for a model its
    price table doesn't list, so any exception there means "no estimate".
    """
    try:
        value = litellm.completion_cost(completion_response=response)
    except Exception:  # noqa: BLE001 - LiteLLM's "model not mapped" is a plain Exception
        return 0.0
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value) if math.isfinite(value) and value >= 0 else 0.0


# ---- errors ----

# LiteLLM raises its own exceptions, which subclass the openai SDK's; the
# budget error is the one that doesn't. Only these are mapped: any other
# exception is a bug and propagates (the LLM class reports it).
LIBRARY_ERRORS = (openai.OpenAIError, httpx.HTTPError, litellm_errors.BudgetExceededError)
# The request fields of the reply ceiling in the Chat Completions format.
CHAT_CEILING_FIELDS = ("max_tokens", "max_completion_tokens")

CODE_KINDS: dict[str, FailureKind] = {
    "context_length_exceeded": "context_window",
    "string_above_max_length": "context_window",
    "model_not_found": "config",
    "unsupported_parameter": "config",
    "unsupported_value": "config",
    "insufficient_quota": "config",
    "billing_hard_limit_reached": "config",
    "billing_not_active": "config",
    "billing_error": "config",
    "enforced_spend_limit_reached": "config",
    "invalid_image": "media_rejected",
    "invalid_image_format": "media_rejected",
    "invalid_image_url": "media_rejected",
    "image_parse_error": "media_rejected",
    "unsupported_image_media_type": "media_rejected",
    "image_content_policy_violation": "media_rejected",
    "image_too_large": "media_limit",
    "too_many_images": "media_limit",
    "request_too_large": "context_window",  # Anthropic's 413; media_limit with media
    "not_found_error": "config",
    "authentication_error": "auth",
    "permission_error": "auth",
    "rate_limit_error": "rate_limit",
    "overloaded_error": "transient",
}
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
) -> LLMFailure:
    """The ``LLMFailure`` that stands for a LiteLLM, openai SDK or HTTP exception.

    LiteLLM's exception classes and ``status_code`` don't always match what
    the provider said (some HTTP statuses become a ``BadRequestError`` or a
    500), so the mapping reads what LiteLLM raised the exception from: the
    HTTP response (its real status, headers and error body), or the
    transport failure (connection or timeout, without a status). A failure
    inside LiteLLM itself (it wraps those into its own classes) is
    ``bad_request``, which is not retried. ``adapter`` names the adapter in
    the messages; ``ceiling_fields`` are the request fields of the reply
    ceiling, whose "too large" errors are ``config``.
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
        return LLMFailure("config", f"{adapter}: the LiteLLM budget is spent: {exc}")
    if any(isinstance(e, (httpx.TimeoutException, openai.APITimeoutError)) for e in chain):
        return LLMFailure("timeout", f"{adapter}: the request timed out")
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
        return LLMFailure("transient", f"{adapter}: connection failed: {transport}")
    message = _message(exc)
    inner = next((e for e in chain[1:] if not _is_library_class(e)), None)
    if inner is not None:
        return LLMFailure(
            "bad_request",
            f"{adapter}: LiteLLM failed before or after the call: {type(inner).__name__}: {inner}",
        )
    kind = _no_response_kind(exc, chain, message, request, ceiling_fields)
    return LLMFailure(kind, f"{adapter}: {message}")


def _no_response_kind(
    exc: BaseException,
    chain: list[BaseException],
    message: str,
    request: LLMRequest,
    ceiling_fields: tuple[str, ...],
) -> FailureKind:
    """The kind of an error LiteLLM raised without an HTTP answer in its chain.

    The openai SDK's bare ``OpenAIError`` is its client-setup error (such as
    missing credentials), so it is ``config``. Otherwise the status code of
    the innermost LiteLLM exception decides, with the same table as for HTTP
    answers; LiteLLM's generic ``APIError`` with 500 is its own failure
    (such as a reply without choices), so it is ``bad_request``.
    """
    if (
        any(type(e) is openai.OpenAIError for e in chain)
        or "missing credentials" in message.lower()
    ):
        return "config"
    if isinstance(exc, litellm_errors.ContextWindowExceededError):
        return "context_window"
    if isinstance(exc, litellm_errors.UnsupportedParamsError):
        return "config"
    origin = next(
        (e for e in reversed(chain) if isinstance(getattr(e, "status_code", None), int)), None
    )
    if origin is None:
        return "bad_request"
    status: int = origin.status_code  # type: ignore[attr-defined]
    if type(origin) is litellm_errors.APIError and status == 500:
        return "bad_request"
    return _status_kind(status, "", message, request, ceiling_fields)


def _status_failure(
    exc: BaseException,
    response: httpx.Response,
    request: LLMRequest,
    adapter: str,
    ceiling_fields: tuple[str, ...],
) -> LLMFailure:
    status = response.status_code
    code, body_message = _error_details(response)
    message = body_message or _message(exc)
    if isinstance(exc, litellm_errors.ContextWindowExceededError):
        kind: FailureKind = "context_window"
    elif isinstance(exc, litellm_errors.ImageFetchError):
        kind = "media_rejected"
    else:
        kind = _status_kind(status, code, message, request, ceiling_fields)
    if kind in ("transient", "timeout") and _should_not_retry(response.headers):
        kind = "bad_request"
    detail = f": {message}" if message else ""
    return LLMFailure(
        kind,
        f"{adapter}: HTTP {status}{f' {code}' if code else ''}{detail}",
        retry_after=_retry_after(response.headers),
        status_code=status,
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


def _status_kind(
    status: int, code: str, message: str, request: LLMRequest, ceiling_fields: tuple[str, ...]
) -> FailureKind:
    text = message.lower()
    if status == 402 or (status != 429 and any(phrase in text for phrase in _BILLING_PHRASES)):
        # billing and quota: retrying can't help. A 429 is decided by its code
        # alone: Gemini's per-minute rate limits mention quota and billing too
        return "config"
    if code in CODE_KINDS:
        kind = CODE_KINDS[code]
        if kind == "context_window" and status == 413 and _has_media(request):
            return "media_limit"
        return kind
    if status == 429:
        return "rate_limit"
    if status == 408:
        return "timeout"
    if status == 409 or status >= 500:
        return "transient"
    if status in (401, 403):
        return "auth"
    if status == 404:
        return "config"
    if status == 413:
        return "media_limit" if _has_media(request) else "context_window"
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return "context_window"
    if (any(field in text for field in ceiling_fields) or "output tokens" in text) and (
        "too large" in text or "at most" in text or "exceed" in text or "maximum" in text
    ):
        return "config"  # the reply ceiling set at load is above what the model allows
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return "media_limit"
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return "media_rejected"
    return "bad_request"


def _should_not_retry(headers: Mapping[str, str]) -> bool:
    """True when the server says, with ``x-should-retry: false``, that a retry can't help."""
    return headers.get("x-should-retry", "").strip().lower() == "false"


def _has_media(request: LLMRequest) -> bool:
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            content = part.content if isinstance(part, ToolResult) else (part,)
            if isinstance(content, tuple) and any(isinstance(c, Media) for c in content):
                return True
    return False


def _retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait from ``retry-after-ms`` or ``retry-after`` (seconds or a date)."""
    raw_ms = headers.get("retry-after-ms")
    if raw_ms is not None:
        try:
            value = float(raw_ms) / 1000
        except ValueError:
            value = math.nan
        if math.isfinite(value) and value >= 0:
            return value
    raw = headers.get("retry-after")
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        try:
            date = parsedate_to_datetime(raw)
        except (TypeError, ValueError):
            return None
        if date.tzinfo is None:
            return None
        value = max(0.0, (date - datetime.now(UTC)).total_seconds())
    return value if math.isfinite(value) and value >= 0 else None
