# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small helpers that several adapters share, as plain functions.

Adapters may call them; no adapter has to. Some carry a rule that comes from
one provider's API and that the other adapters' APIs follow too; each such
docstring names the API the rule comes from. What they cover: the API key
read from its variable (``read_api_key``), tool names (``check_tool_name``,
OpenAI's function-name rule), tool parameter schemas without Pydantic's
titles (``tool_schema``), the instruction that asks for a JSON answer
(``json_instruction``), extra request fields that would replace one the
adapter sets (``check_extra_fields``), answers in a Markdown fence
(``strip_fence``), token counts as ``LLMUsage`` fields (``token_count``,
``usage_counts``), cache marks (``keep_last_breakpoints``, with the limit of
the adapter's API) and what an HTTP error says (``retry_after`` with OpenAI's ``retry-after-ms``,
``should_not_retry`` with the OpenAI and Anthropic SDKs' ``x-should-retry``,
``has_media``, and ``stated_media_limit``, the image count an error message
states). OpenAI's strict JSON schema rules are in ``_openai_schema``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from nooa.llm.errors import BadRequest, ConfigError
from nooa.llm.types import Input, LLMRequest, Tool, ToolResult
from nooa.media import Media

__all__ = [
    "check_extra_fields",
    "check_tool_name",
    "has_media",
    "json_instruction",
    "keep_last_breakpoints",
    "read_api_key",
    "retry_after",
    "should_not_retry",
    "stated_media_limit",
    "strip_fence",
    "token_count",
    "tool_schema",
    "usage_counts",
]

_TOOL_NAME = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


# ---- settings ----


def read_api_key(adapter: str, api_key_env: str | None) -> str | None:
    """The key in the variable ``api_key_env``, or ``None`` without a variable.

    A variable that is not set (or empty) is ``ConfigError``.
    """
    if api_key_env is None:
        return None
    key = os.environ.get(api_key_env, "")
    if not key:
        raise ConfigError(f"{adapter}: the API key variable {api_key_env} is not set")
    return key


def check_extra_fields(
    adapter: str, setting: str, fields: Iterable[str], owned: Iterable[str]
) -> None:
    """Raise ``ConfigError`` when an extras setting names a field the adapter sets itself.

    ``fields`` are the names an entry's ``setting`` (such as ``extra_body``)
    adds to each request; ``owned`` are those the adapter sets from the
    request and its other settings. An extra of the same name would replace
    the adapter's value on the wire (the model, the messages, the tool
    policy, the storage instruction...), so it is refused when the adapter is
    built. Other names (such as ``top_k``) pass.
    """
    taken = sorted(set(fields) & set(owned))
    if taken:
        raise ConfigError(
            f"{adapter}: {setting} can't set {', '.join(taken)}: the adapter sets "
            "that request field itself; use the adapter's own setting for it"
        )


# ---- request helpers ----


def check_tool_name(adapter: str, name: str) -> None:
    """Raise ``BadRequest`` unless ``name`` is 1-64 letters, digits, ``_`` or ``-``.

    The rule is OpenAI's for function names; the other adapters check the
    same rule, so one set of tools works with every adapter.
    """
    if not _TOOL_NAME.fullmatch(name):
        raise BadRequest(
            f"{adapter}: tool name {name!r} must be 1-64 letters, digits, '_' or '-'",
        )


def tool_schema(tool: Tool) -> dict[str, Any]:
    """The JSON schema of ``tool``'s parameters, as every adapter sends it.

    It is the parameters model's ``model_json_schema()`` without the
    ``title`` keywords Pydantic generates from class and field names: they
    tell the model nothing the names don't and cost prompt space on every
    call. Only the keyword goes; a property named ``title`` stays, and so
    does data such as a ``default`` or ``enum`` value holding a ``title`` key.
    Output type schemas are not changed.
    """
    return _without_titles(tool.parameters_model.model_json_schema())


_SUBSCHEMA_MAPS = frozenset(
    {"properties", "$defs", "definitions", "patternProperties", "dependentSchemas"}
)
"""Keywords whose value maps names to schemas."""

_SUBSCHEMA_LISTS = frozenset({"anyOf", "oneOf", "allOf", "prefixItems", "items"})
"""Keywords whose value is a list of schemas (``items`` in its old tuple form)."""

_SUBSCHEMAS = frozenset(
    {
        "items",
        "additionalProperties",
        "additionalItems",
        "contains",
        "propertyNames",
        "not",
        "if",
        "then",
        "else",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
"""Keywords whose value is one schema."""


def _without_titles(node: Any) -> Any:
    if not isinstance(node, dict):
        return node
    cleaned: dict[str, Any] = {}
    for key, value in node.items():
        if key == "title" and isinstance(value, str):
            continue
        if key in _SUBSCHEMA_MAPS and isinstance(value, dict):
            value = {name: _without_titles(sub) for name, sub in value.items()}
        elif key in _SUBSCHEMA_LISTS and isinstance(value, list):
            value = [_without_titles(sub) for sub in value]
        elif key in _SUBSCHEMAS:
            value = _without_titles(value)
        cleaned[key] = value
    return cleaned


def keep_last_breakpoints(marks: list[dict[str, Any]], key: str, limit: int) -> None:
    """Take ``key`` off all but the last ``limit`` of ``marks``.

    ``marks`` are the marked content parts in prompt order; ``limit`` is the
    most cache breakpoints the adapter's API takes per request. The last
    marks cover the longest prefixes, so they are the ones kept.
    """
    for part in marks[: max(0, len(marks) - limit)]:
        part.pop(key, None)


def json_instruction(schema: Mapping[str, Any]) -> str:
    """The last instruction that asks for an answer fitting ``schema``."""
    return (
        "Answer with only one JSON value that fits this JSON schema, "
        "with no other text:\n" + json.dumps(schema)
    )


# ---- response helpers ----


def token_count(value: object) -> int | None:
    """``value`` as a reported token count: a non-negative ``int``, else ``None``.

    ``None`` stands for "not reported"; a value of another type (a string, a
    float, a bool) or a negative one says nothing reliable either.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def usage_counts(
    input_tokens: object,
    output_tokens: object,
    *,
    cached: object = None,
    cache_write: object = None,
    reasoning: object = None,
) -> dict[str, int | None]:
    """Token counts as ``LLMUsage`` fields, keeping its counting rule.

    Each count goes through ``token_count``: one the provider did not send,
    or sent as something other than a count, is ``None``. A part count above
    its total (cached or cache-written tokens above the input, reasoning
    above the output) can't be right, and no correct number can be known
    from it, so it is ``None`` too. When cached and cache-written tokens each
    fit but together exceed the input, both are ``None``: which one is wrong
    is unknown. The totals stay as reported.
    """
    total_in = token_count(input_tokens)
    total_out = token_count(output_tokens)
    cached_count = token_count(cached)
    write_count = token_count(cache_write)
    reasoning_count = token_count(reasoning)
    if total_in is not None:
        if cached_count is not None and cached_count > total_in:
            cached_count = None
        if write_count is not None and write_count > total_in:
            write_count = None
        if (
            cached_count is not None
            and write_count is not None
            and cached_count + write_count > total_in
        ):
            cached_count = write_count = None
    if total_out is not None and reasoning_count is not None and reasoning_count > total_out:
        reasoning_count = None
    return {
        "input_tokens": total_in,
        "output_tokens": total_out,
        "cached_input_tokens": cached_count,
        "cache_write_input_tokens": write_count,
        "reasoning_tokens": reasoning_count,
    }


def strip_fence(text: str) -> str:
    """The JSON inside a Markdown code fence, for answers without a response format."""
    match = re.fullmatch(r"\s*```(?:json)?\s*\n(.*)\n\s*```\s*", text, re.DOTALL)
    return match.group(1) if match else text


# ---- errors ----


def should_not_retry(headers: Mapping[str, str]) -> bool:
    """True when the server says, with ``x-should-retry: false``, that a retry can't help.

    The header is the one the OpenAI and Anthropic SDKs honour in their own
    retry loops (their servers send it). A status that is
    otherwise transient (408, 409, 5xx) then maps to ``BadRequest``, which
    the ``LLM`` class does not retry; 429 stays ``RateLimited``.
    """
    return headers.get("x-should-retry", "").strip().lower() == "false"


def has_media(request: LLMRequest) -> bool:
    """Whether any input of ``request`` holds media, in its parts or tool results.

    A 413 is then a media limit rather than a context overflow.
    """
    for turn in request.turns:
        if not isinstance(turn, Input):
            continue
        for part in turn.parts:
            content = part.content if isinstance(part, ToolResult) else (part,)
            if isinstance(content, tuple) and any(isinstance(c, Media) for c in content):
                return True
    return False


# Phrasings of a per-request image count limit, such as "Too many images: 7
# (max 5)", "too many images: 101 > 100", "at most 5 images", "image limit is 5", "exceeds the maximum of 5
# images" and "Exceeded maximum number of images (50) allowed". The number
# captured is the limit, unless a size unit follows it (_SIZE_UNIT: "image
# limit is 5 MB" is not a count).
_MEDIA_LIMIT_PHRASES = (
    re.compile(r"too many images\b.{0,40}?\b(?:max(?:imum)?|limit)\D{0,12}(\d+)"),
    re.compile(r"too many images\b\D{0,12}\d+\s*>\s*(\d+)"),  # "too many images: 101 > 100"
    re.compile(
        r"\b(?:at most|maximum of|max(?:imum)?(?: number of)?|up to|no more than|limit of)"
        r"\s*:?\s*(\d+)\s*(?:images?|image inputs?|image_url)\b"
    ),
    re.compile(
        r"\b(?:images?|image inputs?) (?:per request |count |number )?"
        r"(?:limit|maximum|max)\s*(?:is|of|=|:)?\s*(\d+)\b"
    ),
    re.compile(r"\bexceeds? the (?:maximum|max|limit) of (\d+) images?\b"),
    re.compile(r"\bmax(?:imum)?(?:\s+number\s+of)?\s+images?\s*\(\s*(\d+)\s*\)"),
)
_SIZE_UNIT = re.compile(r"\s*(?:[kmgt]i?b|bytes?|px|pixels?|tokens?)\b")


def stated_media_limit(*texts: str | None) -> int | None:
    """The per-request image count an error message states, else ``None``.

    For ``MediaLimit.limit``. No API reports the limit in a structured
    field, so this is generic phrase matching over the provider's error
    texts (the message, the body's error message): ``"Too many images: 7
    (max 5)"`` gives 5, ``"image limit is 5 MB"`` (a size) gives ``None``.
    The first text that states a count wins.
    """
    for text in texts:
        lowered = (text or "").lower()
        if "image" not in lowered:
            continue
        for pattern in _MEDIA_LIMIT_PHRASES:
            for match in pattern.finditer(lowered):
                if not _SIZE_UNIT.match(lowered, match.end(1)):
                    return int(match.group(1))
    return None


def retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds to wait from ``retry-after-ms`` or ``retry-after`` (seconds or a date).

    ``retry-after-ms`` is OpenAI's header (its SDK reads it first);
    ``retry-after`` is the HTTP standard one.
    """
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
