# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helpers every adapter may call (``nooa.llm.adapters._shared``)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Annotated, Literal

import pytest
from pydantic import BaseModel, Field

from nooa.llm import BadRequest, ConfigError, Input, LLMRequest, LLMUsage, Tool, ToolResult
from nooa.llm.adapters._openai_schema import schema_name, strict_schema
from nooa.llm.adapters._shared import (
    check_extra_fields,
    check_tool_name,
    has_media,
    json_instruction,
    keep_last_breakpoints,
    read_api_key,
    retry_after,
    should_not_retry,
    stated_media_limit,
    strip_fence,
    token_count,
    tool_schema,
    usage_counts,
)
from nooa.media import Image

PNG = Image.from_bytes(b"\x89PNG\r\n\x1a\n", media_type="image/png")


def test_read_api_key(monkeypatch):
    monkeypatch.setenv("SHARED_TEST_KEY", "sk-1")
    assert read_api_key("a", "SHARED_TEST_KEY") == "sk-1"
    assert read_api_key("a", None) is None
    monkeypatch.setenv("SHARED_TEST_KEY", "")
    with pytest.raises(ConfigError, match="a: the API key variable SHARED_TEST_KEY"):
        read_api_key("a", "SHARED_TEST_KEY")


@pytest.mark.parametrize("name", ["lookup", "a-b_9", "x" * 64])
def test_tool_names_the_apis_take(name):
    check_tool_name("a", name)


@pytest.mark.parametrize("name", ["", "has space", "x" * 65, "dot.ted"])
def test_tool_names_the_apis_reject(name):
    with pytest.raises(BadRequest, match="tool name"):
        check_tool_name("a", name)


def test_keep_last_breakpoints_keeps_the_last_ones_up_to_the_limit():
    marks = [{"n": n, "mark": True} for n in range(6)]
    keep_last_breakpoints(marks, "mark", 4)
    assert [m["n"] for m in marks if "mark" in m] == [2, 3, 4, 5]
    keep_last_breakpoints(marks, "mark", 1)
    assert [m["n"] for m in marks if "mark" in m] == [5]


def test_schema_helpers():
    class Answer(BaseModel):
        city: str
        population: int

    schema = Answer.model_json_schema()
    strict = strict_schema(schema)
    assert strict is not None and strict["additionalProperties"] is False
    assert "additionalProperties" not in schema  # the input is not changed
    assert schema_name(Answer) == "Answer"
    assert json_instruction({"type": "object"}).endswith('{"type": "object"}')
    # a list schema (a RootModel of a list) asks for a value, not an object
    assert "one JSON value" in json_instruction({"type": "array", "items": {"type": "string"}})


def test_optional_fields_and_open_objects_are_not_strict():
    class Optional_(BaseModel):
        note: str | None = None

    class Open(BaseModel):
        extra: dict[str, int]

    assert strict_schema(Optional_.model_json_schema()) is None
    assert strict_schema(Open.model_json_schema()) is None


def test_schemas_with_keywords_the_walk_does_not_visit_are_not_strict():
    class Cat(BaseModel):
        kind: Literal["cat"]
        lives: int

    class Dog(BaseModel):
        kind: Literal["dog"]
        extra: dict[str, int]  # an open object, only reachable through oneOf

    class Pet(BaseModel):
        pet: Annotated[Cat | Dog, Field(discriminator="kind")]

    class Pair(BaseModel):
        pair: tuple[int, str]

    pet_schema = Pet.model_json_schema()
    assert "oneOf" in json.dumps(pet_schema)  # the discriminated union
    assert strict_schema(pet_schema) is None
    pair_schema = Pair.model_json_schema()
    assert "prefixItems" in json.dumps(pair_schema)  # the tuple
    assert strict_schema(pair_schema) is None
    for keyword in ("not", "if", "patternProperties"):
        schema = {"type": "object", "properties": {}, "required": [], keyword: {}}
        assert strict_schema(schema) is None, keyword


def test_strict_schema_needs_an_object_root():
    from pydantic import RootModel

    assert RootModel[list[str]].model_json_schema()["type"] == "array"
    assert strict_schema(RootModel[list[str]].model_json_schema()) is None
    union = {"anyOf": [{"type": "string"}, {"type": "integer"}]}
    assert strict_schema(union) is None
    nested = {
        "type": "object",
        "properties": {"tags": {"type": "array", "items": {"type": "string"}}, "v": union},
        "required": ["tags", "v"],
    }
    assert strict_schema(nested) == {**nested, "additionalProperties": False}


def test_strict_schema_allof():
    def wrapped(field):
        return {"type": "object", "properties": {"f": field}, "required": ["f"]}

    two = {"type": "string", "allOf": [{"minLength": 1}, {"maxLength": 5}]}
    assert strict_schema(wrapped(two)) is None  # strict mode has no allOf
    tighter_beside = {"type": "string", "maxLength": 2, "allOf": [{"maxLength": 5}]}
    assert strict_schema(wrapped(tighter_beside)) is None  # flattening would loosen it
    one = {"type": "string", "description": "d", "allOf": [{"maxLength": 5}]}
    strict = strict_schema(wrapped(one))
    assert strict is not None
    assert strict["properties"]["f"] == {"type": "string", "description": "d", "maxLength": 5}


class _Author(BaseModel):
    name: str


class _Book(BaseModel):
    """A book."""

    title: str = Field(description="The book's title")
    authors: list[_Author]
    editor: _Author | None = None
    kind: Literal["novel", "essay"] = "novel"
    meta: dict[str, str] = Field(default={"title": "kept"})


def _keywords(node, found):
    """Every keyword in a schema, not the property names under ``properties``."""
    if isinstance(node, dict):
        for key, value in node.items():
            found.add(key)
            if key in ("properties", "$defs"):
                for sub in value.values():
                    _keywords(sub, found)
            elif key not in ("default", "enum", "const"):
                _keywords(value, found)
    elif isinstance(node, list):
        for sub in node:
            _keywords(sub, found)
    return found


def test_tool_schema_drops_pydantic_titles():
    raw = _Book.model_json_schema()
    assert "title" in _keywords(raw, set())  # Pydantic makes them ...
    schema = tool_schema(Tool(name="t", description="x", parameters_model=_Book))
    assert "title" not in _keywords(schema, set())  # ... the tool schema has none
    # a field named title is a property, not a keyword: it stays
    assert schema["properties"]["title"] == {"description": "The book's title", "type": "string"}
    assert schema["required"] == ["title", "authors"]
    assert schema["description"] == "A book."
    assert schema["$defs"]["_Author"] == {
        "properties": {"name": {"type": "string"}},
        "required": ["name"],
        "type": "object",
    }
    # data is not schema: a default holding a title key stays
    assert schema["properties"]["meta"]["default"] == {"title": "kept"}
    assert schema["properties"]["kind"] == {
        "default": "novel",
        "enum": ["novel", "essay"],
        "type": "string",
    }

    # only the titles go
    def without_titles(node):
        if isinstance(node, dict):
            return {
                key: without_titles(value) if key not in ("default", "enum") else value
                for key, value in node.items()
                if not (key == "title" and isinstance(value, str))
            }
        if isinstance(node, list):
            return [without_titles(sub) for sub in node]
        return node

    assert json.dumps(schema, sort_keys=True) == json.dumps(without_titles(raw), sort_keys=True)
    assert _Book.model_json_schema() == raw  # the model's own schema is not changed


def test_tool_schema_without_titles_stays_strict():
    class Lookup(BaseModel):
        title: str
        page: int

    schema = tool_schema(Tool(name="t", description="x", parameters_model=Lookup))
    assert schema == {
        "properties": {"title": {"type": "string"}, "page": {"type": "integer"}},
        "required": ["title", "page"],
        "type": "object",
    }
    assert strict_schema(schema) == {**schema, "additionalProperties": False}


def test_strip_fence():
    assert strip_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_fence('{"a": 1}') == '{"a": 1}'


def test_retry_after_reads_ms_seconds_and_dates():
    assert retry_after({"retry-after-ms": "1500", "retry-after": "9"}) == 1.5
    assert retry_after({"retry-after": "7"}) == 7.0
    date = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    assert 0 < retry_after({"retry-after": date}) <= 30
    assert retry_after({"retry-after": "soon"}) is None
    assert retry_after({"retry-after": "-1"}) is None
    assert retry_after({}) is None


def test_should_not_retry():
    assert should_not_retry({"x-should-retry": " False "})
    assert not should_not_retry({"x-should-retry": "true"})
    assert not should_not_retry({})


def test_has_media_looks_in_parts_and_tool_results():
    assert not has_media(LLMRequest(turns=[Input(parts=["hi"])]))
    assert has_media(LLMRequest(turns=[Input(parts=["see", PNG])]))
    result = ToolResult(tool_call_id="c1", content=("shot", PNG))
    assert has_media(LLMRequest(turns=[Input(parts=[result])]))


@pytest.mark.parametrize(
    ("text", "limit"),
    [
        ("Too many images: 7 (max 5)", 5),
        ("messages.0.content.0: too many images: 101 > 100", 100),
        ("You can send at most 4 images per request.", 4),
        ("Image limit is 10", 10),
        ("The request exceeds the maximum of 8 images.", 8),
        ("Exceeded maximum number of images (50) allowed in the request.", 50),
        ("Image limit is 5 MB", None),
        ("images must be at most 2048 px wide", None),
        ("the prompt is too long", None),
        ("", None),
    ],
)
def test_stated_media_limit(text, limit):
    assert stated_media_limit(text) == limit


def test_stated_media_limit_reads_each_text_in_turn():
    assert stated_media_limit(None, "Bad request", "Too many images: 3 (max 2)") == 2
    assert stated_media_limit() is None


def test_check_extra_fields_refuses_fields_the_adapter_sets():
    owned = frozenset({"model", "messages", "tool_choice", "store"})
    check_extra_fields("a", "extra_body", {"top_k": 5}, owned)
    with pytest.raises(
        ConfigError, match=r"a: extra_body can't set model, tool_choice: .*own setting"
    ):
        check_extra_fields(
            "a", "extra_body", {"tool_choice": "auto", "model": "x", "top_k": 1}, owned
        )


@pytest.mark.parametrize(
    ("value", "count"),
    [(0, 0), (12, 12), (None, None), ("12", None), (12.0, None), (True, None), (-1, None)],
)
def test_token_count(value, count):
    assert token_count(value) == count


def test_usage_counts_sets_only_what_was_reported():
    assert usage_counts(10, 2) == {
        "input_tokens": 10,
        "output_tokens": 2,
        "cached_input_tokens": None,
        "cache_write_input_tokens": None,
        "reasoning_tokens": None,
    }
    counts = usage_counts(10, 2, cached=0, cache_write=4, reasoning=1)
    assert counts == {
        "input_tokens": 10,
        "output_tokens": 2,
        "cached_input_tokens": 0,
        "cache_write_input_tokens": 4,
        "reasoning_tokens": 1,
    }
    assert LLMUsage(**counts).cached_input_tokens == 0


def test_usage_counts_drops_counts_that_are_not_counts():
    # a compatible server may send a count as a string: no TypeError, not reported
    counts = usage_counts(10, "2", cached="3", cache_write=None, reasoning=1.5)
    assert counts["input_tokens"] == 10
    assert counts["output_tokens"] is None
    assert counts["cached_input_tokens"] is None
    assert counts["reasoning_tokens"] is None
    assert usage_counts(None, None, cached=5, reasoning=9)["cached_input_tokens"] == 5


def test_usage_counts_drops_parts_that_contradict_their_total():
    counts = usage_counts(10, 2, cached=11, cache_write=3, reasoning=3)
    assert counts["cached_input_tokens"] is None
    assert counts["cache_write_input_tokens"] == 3
    assert counts["reasoning_tokens"] is None
    both = usage_counts(10, 2, cached=6, cache_write=6)
    assert both["cached_input_tokens"] is None and both["cache_write_input_tokens"] is None
    assert both["input_tokens"] == 10
