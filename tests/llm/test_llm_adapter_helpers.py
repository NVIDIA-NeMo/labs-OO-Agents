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

from nooa.llm import BadRequest, ConfigError, Input, LLMRequest, Tool, ToolResult
from nooa.llm.adapters._openai_schema import schema_name, strict_schema
from nooa.llm.adapters._shared import (
    check_tool_name,
    has_media,
    json_instruction,
    keep_last_breakpoints,
    read_api_key,
    retry_after,
    should_not_retry,
    strip_fence,
    tool_schema,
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
