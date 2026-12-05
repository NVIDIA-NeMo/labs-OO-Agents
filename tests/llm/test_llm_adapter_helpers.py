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

from nooa.llm import BadRequest, ConfigError, Input, LLMRequest, ToolResult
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
