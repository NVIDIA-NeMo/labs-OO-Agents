# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Small helpers that several adapters share, as plain functions.

Adapters may call them; no adapter has to. Some carry a rule that comes from
one provider's API and that the other adapters' APIs follow too; each such
docstring names the API the rule comes from. What they cover: the API key
read from its variable (``read_api_key``), tool names (``check_tool_name``,
OpenAI's function-name rule), tool parameter schemas without Pydantic's
titles (``tool_schema``), the instruction that asks for a JSON answer
(``json_instruction``), answers in a Markdown fence (``strip_fence``), cache
marks (``keep_last_breakpoints``, with the limit of the adapter's API) and
what an HTTP error says (``retry_after`` with OpenAI's ``retry-after-ms``,
``should_not_retry`` with the OpenAI and Anthropic SDKs' ``x-should-retry``,
``has_media``). OpenAI's strict JSON schema rules are in ``_openai_schema``.
"""

from __future__ import annotations

import json
import math
import os
import re
from collections.abc import Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any

from nooa.llm.errors import BadRequest, ConfigError
from nooa.llm.types import Input, LLMRequest, Tool, ToolResult
from nooa.media import Media

__all__ = [
    "check_tool_name",
    "has_media",
    "json_instruction",
    "keep_last_breakpoints",
    "read_api_key",
    "retry_after",
    "should_not_retry",
    "strip_fence",
    "tool_schema",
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


def keep_last_breakpoints(marks: list[dict[str, Any]], key: str, limit: int) -> None:
    """Take ``key`` off all but the last ``limit`` of ``marks``.

    ``marks`` are the marked content parts in prompt order; ``limit`` is the
    most cache breakpoints the adapter's API takes per request. The last
    marks cover the longest prefixes, so they are the ones kept.
    """
    for part in marks[: max(0, len(marks) - limit)]:
        part.pop(key, None)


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


def json_instruction(schema: Mapping[str, Any]) -> str:
    """The last instruction that asks for an answer fitting ``schema``."""
    return (
        "Answer with only one JSON object that fits this JSON schema, "
        "with no other text:\n" + json.dumps(schema)
    )


# ---- response helpers ----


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
