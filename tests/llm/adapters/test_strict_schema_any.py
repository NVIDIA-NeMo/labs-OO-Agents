# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An unconstrained field (``Any``, schema ``{}``) keeps a schema out of strict mode.

OpenAI's strict mode needs a type on every schema; it rejects ``{}`` with an
HTTP 400, so such a schema is sent without strict mode.
"""

from __future__ import annotations

import importlib
from typing import Any

import pytest
from pydantic import BaseModel

ADAPTERS = ["openai_chat", "openai_responses", "litellm_chat", "litellm_responses"]


class _WithAny(BaseModel):
    name: str
    payload: Any


class _Typed(BaseModel):
    name: str
    count: int


def _strict_schema(adapter: str):
    try:
        module = importlib.import_module(f"nooa.llm.adapters.{adapter}")
    except ImportError as exc:  # the provider SDK is an optional extra
        pytest.skip(f"{adapter}: {exc}")
    return module._strict_schema


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_any_field_is_not_sent_strict(adapter: str) -> None:
    assert _strict_schema(adapter)(_WithAny.model_json_schema()) is None


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_any_item_is_not_sent_strict(adapter: str) -> None:
    schema = {
        "type": "object",
        "properties": {"items": {"type": "array", "items": {}}},
        "required": ["items"],
    }
    assert _strict_schema(adapter)(schema) is None


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_typed_fields_stay_strict(adapter: str) -> None:
    strict = _strict_schema(adapter)(_Typed.model_json_schema())
    assert strict is not None
    assert strict["additionalProperties"] is False


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_enum_const_anyof_and_refs_count_as_typed(adapter: str) -> None:
    schema = {
        "type": "object",
        "properties": {
            "color": {"enum": ["red", "green"]},
            "kind": {"const": "x"},
            "maybe": {"anyOf": [{"type": "string"}, {"type": "null"}]},
            "child": {"$ref": "#/$defs/Child"},
        },
        "required": ["color", "kind", "maybe", "child"],
        "$defs": {
            "Child": {
                "type": "object",
                "properties": {"n": {"type": "integer"}},
                "required": ["n"],
            }
        },
    }
    assert _strict_schema(adapter)(schema) is not None


def _wrapped(field: dict[str, Any]) -> dict[str, Any]:
    return {"type": "object", "properties": {"f": field}, "required": ["f"]}


@pytest.mark.parametrize("adapter", ADAPTERS)
@pytest.mark.parametrize(
    "field",
    [
        {"anyOf": [{"type": "string"}, {}]},  # Optional[Any]-like: a variant without a type
        {"allOf": [{}]},  # an allOf with nothing typed beside it
        {"type": "array", "items": True},  # unconstrained items, like items: {}
    ],
)
def test_untyped_variants_are_not_sent_strict(adapter: str, field: dict[str, Any]) -> None:
    assert _strict_schema(adapter)(_wrapped(field)) is None


@pytest.mark.parametrize("adapter", ADAPTERS)
def test_an_allof_branch_merged_into_a_typed_node_stays_strict(adapter: str) -> None:
    strict = _strict_schema(adapter)(_wrapped({"type": "string", "allOf": [{"maxLength": 5}]}))
    assert strict is not None
    assert strict["properties"]["f"] == {"type": "string", "maxLength": 5}
