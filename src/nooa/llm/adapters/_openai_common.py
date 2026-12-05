# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Helpers the two OpenAI adapters (``openai-chat`` and ``openai-responses``) share.

Only what is the same for both APIs lives here, as plain functions: reading
the API key and the SDK client options, the strict-schema conversion, the
structured-output instruction and answer parsing, and the mapping of SDK and
HTTP errors to ``LLMFailure`` kinds. What differs between the APIs (message
shapes, image error codes, the name of the reply-ceiling field) stays in each
adapter and is passed in where needed.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Literal, Protocol

import httpx
import openai
from pydantic import BaseModel, ConfigDict, ValidationError

from nooa.llm.errors import FailureKind, LLMFailure
from nooa.llm.types import FinishReason, Input, LLMRequest, ToolResult
from nooa.media import Media

__all__ = [
    "CODE_KINDS",
    "DEFAULT_BASE_URL",
    "PromptCacheOptions",
    "check_tool_name",
    "client_options",
    "failure",
    "has_media",
    "json_instruction",
    "keep_last_breakpoints",
    "parse_answer",
    "plain",
    "retry_after",
    "schema_name",
    "should_not_retry",
    "status_kind",
    "strict_schema",
    "strip_fence",
]

DEFAULT_BASE_URL = "https://api.openai.com/v1"
_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_MAX_BREAKPOINTS = 4  # explicit prompt_cache_breakpoint marks the APIs take per request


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
    raises ``LLMFailure`` of kind ``config``. Without a key variable (servers
    without keys) the SDK gets a placeholder, and each request drops the
    header. SDK retries are off: the ``LLM`` class is the only retry owner.
    """
    api_key = "no-key"
    if settings.api_key_env is not None:
        api_key = os.environ.get(settings.api_key_env, "")
        if not api_key:
            raise LLMFailure(
                "config", f"{adapter}: the API key variable {settings.api_key_env} is not set"
            )
    return {
        "api_key": api_key,
        "organization": settings.organization,
        "project": settings.project,
        "base_url": settings.base_url,
        "timeout": settings.timeout,
        "max_retries": 0,
        "default_headers": settings.default_headers or None,
    }


# ---- request helpers ----


def check_tool_name(adapter: str, name: str) -> None:
    """Raise ``bad_request`` for a tool name the API does not take."""
    if not _TOOL_NAME.fullmatch(name):
        raise LLMFailure(
            "bad_request",
            f"{adapter}: tool name {name!r} must be 1-64 letters, digits, '_' or '-'",
        )


def json_instruction(schema: Mapping[str, Any]) -> str:
    """The last instruction that asks for an answer fitting ``schema``."""
    return (
        "Answer with only one JSON object that fits this JSON schema, "
        "with no other text:\n" + json.dumps(schema)
    )


def keep_last_breakpoints(marks: list[dict[str, Any]]) -> None:
    """Take the ``prompt_cache_breakpoint`` off all but the last four of ``marks``.

    ``marks`` are the marked content parts in prompt order. The APIs take at
    most four breakpoints per request; the last ones cover the longest
    prefixes, so they are the ones kept.
    """
    for part in marks[: max(0, len(marks) - _MAX_BREAKPOINTS)]:
        part.pop("prompt_cache_breakpoint", None)


def plain(value: Any) -> Any:
    """A JSON value of ``native`` data (kept frozen) as plain dicts and lists."""
    if isinstance(value, Mapping):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    return value


class _NotStrict(Exception):
    """The schema can't be sent in strict mode."""


def strict_schema(schema: dict[str, Any]) -> dict[str, Any] | None:
    """``schema`` made fit for strict mode, or ``None`` when it can't be.

    Strict mode needs every object to list all its properties as required and
    to forbid others. Like the openai SDK's own conversion, this walks only
    the schema's keywords (``$defs``, ``properties``, ``items``, ``anyOf``,
    ``allOf``), sets ``additionalProperties: false`` on nodes of type
    ``object``, drops ``null`` defaults and replaces a ``$ref`` that has other
    keys beside it (a nested model with a description, or the root of a
    recursive model) with the schema it points to. Unlike the SDK it does not
    make optional fields required, which would change the type: a schema with
    optional fields or open objects (such as ``dict`` fields), or a ``$ref``
    with other keys inside the schema it points to, is sent as it is,
    without strict mode. Plain ``$ref`` nodes are kept, so recursive models
    stay strict.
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
        target = json.loads(json.dumps(_resolve_ref(root, ref)))  # copied before node changes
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
    """The output type's name, cut to what the API takes as a schema name."""
    name = re.sub(r"[^A-Za-z0-9_-]", "_", output_type.__name__)[:64]
    return name or "answer"


# ---- response helpers ----


def parse_answer(
    adapter: str,
    output_type: type[BaseModel],
    text: str,
    refusal: str,
    finish: FinishReason,
    *,
    filtered: bool = False,
) -> BaseModel:
    """The answer validated into ``output_type``, or the failure that explains why not.

    ``filtered`` says the content filter stopped the reply, so an answer that
    does not fit says that instead.
    """
    if refusal and not text:
        raise LLMFailure("bad_request", f"{adapter}: the model refused: {refusal}")
    try:
        return output_type.model_validate_json(strip_fence(text))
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


def strip_fence(text: str) -> str:
    """The JSON inside a Markdown code fence, for answers without a response format."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*)\n\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text


# ---- errors ----

CODE_KINDS: dict[str, FailureKind] = {
    "context_length_exceeded": "context_window",
    "string_above_max_length": "context_window",
    "model_not_found": "config",
    "unsupported_parameter": "config",
    "unsupported_value": "config",
    "insufficient_quota": "config",
    "billing_hard_limit_reached": "config",
    "billing_not_active": "config",
}
"""Error codes both APIs report, and their kinds; each adapter adds its image codes."""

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
    code_kinds: Mapping[str, FailureKind],
    ceiling_fields: Iterable[str],
) -> LLMFailure:
    """The ``LLMFailure`` that stands for an SDK or HTTP exception.

    Only those are mapped; any other exception is a bug and propagates (the
    ``LLM`` class reports it). ``code_kinds`` maps error codes to kinds, and
    ``ceiling_fields`` names the request fields of the reply ceiling, so an
    error saying one is too large is a ``config`` failure.
    """
    if isinstance(exc, openai.APIStatusError):
        status = exc.status_code
        code, message = error_details(exc.body)
        kind = status_kind(status, code, message, request, code_kinds, ceiling_fields)
        if kind in ("transient", "timeout") and should_not_retry(exc.response.headers):
            kind = "bad_request"
        detail = f": {message}" if message else ""
        return LLMFailure(
            kind,
            f"{adapter}: HTTP {status}{f' {code}' if code else ''}{detail}",
            retry_after=retry_after(exc.response.headers),
            status_code=status,
        )
    if isinstance(exc, (openai.APITimeoutError, httpx.TimeoutException)):
        return LLMFailure("timeout", f"{adapter}: the request timed out")
    if isinstance(exc, (openai.APIConnectionError, httpx.TransportError)):
        cause = exc.__cause__ or exc
        return LLMFailure("transient", f"{adapter}: connection failed: {cause}")
    return LLMFailure("bad_request", f"{adapter}: the call failed: {type(exc).__name__}: {exc}")


def should_not_retry(headers: Mapping[str, str]) -> bool:
    """True when the server says, with ``x-should-retry: false``, that a retry can't help.

    The SDK honours that header in its own retry loop. A status that is
    otherwise transient (408, 409, 5xx) then maps to ``bad_request``, which
    the ``LLM`` class does not retry; 429 stays ``rate_limit``.
    """
    return headers.get("x-should-retry", "").strip().lower() == "false"


def error_details(body: object) -> tuple[str, str]:
    """The error code (or type) and message of an error body."""
    if isinstance(body, Mapping) and isinstance(body.get("error"), Mapping):
        body = body["error"]
    if not isinstance(body, Mapping):
        return "", str(body or "")
    code = body.get("code") or body.get("type") or ""
    message = body.get("message") or ""
    return str(code), str(message)


def status_kind(
    status: int,
    code: str,
    message: str,
    request: LLMRequest,
    code_kinds: Mapping[str, FailureKind],
    ceiling_fields: Iterable[str],
) -> FailureKind:
    """The kind of an HTTP error, from its error code, status and message."""
    if code in code_kinds:
        return code_kinds[code]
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
        return "media_limit" if has_media(request) else "context_window"
    text = message.lower()
    if any(phrase in text for phrase in _CONTEXT_PHRASES):
        return "context_window"
    if any(field in text for field in ceiling_fields) and (
        "too large" in text or "at most" in text or "exceed" in text
    ):
        return "config"  # the reply ceiling set at load is above what the model allows
    if "image" in text:
        if "too large" in text or "too many" in text or "exceed" in text:
            return "media_limit"
        if "invalid" in text or "unsupported" in text or "could not" in text:
            return "media_rejected"
    return "bad_request"


def has_media(request: LLMRequest) -> bool:
    """Whether any input of ``request`` holds media, in its parts or tool results."""
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            content = part.content if isinstance(part, ToolResult) else (part,)
            if isinstance(content, tuple) and any(isinstance(c, Media) for c in content):
                return True
    return False


def retry_after(headers: Mapping[str, str]) -> float | None:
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
