# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The helpers every adapter may call (``nooa.llm.adapters._shared``)."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime
from typing import Literal

import httpx
import pytest
from pydantic import BaseModel, ConfigDict, Field, model_validator

from nooa.llm import (
    BadRequest,
    Capabilities,
    ConfigError,
    Input,
    LLMRequest,
    MediaRejected,
    Tool,
    ToolResult,
)
from nooa.llm.adapters._shared import (
    RejectedMedia,
    StandardSettings,
    add_input_text,
    add_user_text,
    check_extra_fields,
    check_standard_settings,
    check_tool_name,
    context_exceeded,
    effective_settings,
    has_media,
    healed_media_rejections,
    http_error_detail,
    json_instruction,
    keep_last_breakpoints,
    merge_fields,
    read_api_key,
    request_fields,
    retry_after,
    should_not_retry,
    stated_context_window,
    stated_media_limit,
    stated_prompt_tokens,
    strip_fence,
    tool_schema,
    usage_count,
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


def test_add_user_text_joins_a_last_user_message_or_adds_one():
    messages: list[dict] = [{"role": "system", "content": "S"}]
    add_user_text(messages, "A")
    assert messages[-1] == {"role": "user", "content": "A"}
    add_user_text(messages, "B")
    assert messages[-1] == {"role": "user", "content": "A\n\nB"}
    messages.append({"role": "user", "content": [{"type": "text", "text": "Q"}]})
    add_user_text(messages, "C")
    assert messages[-1]["content"][-1] == {"type": "text", "text": "C"}
    messages.append({"role": "tool", "tool_call_id": "1", "content": "r"})
    add_user_text(messages, "D")
    assert messages[-1] == {"role": "user", "content": "D"}
    assert [m["role"] for m in messages] == ["system", "user", "user", "tool", "user"]


def test_add_input_text_joins_a_last_user_message_or_adds_one():
    items: list[dict] = [{"type": "message", "role": "developer", "content": "S"}]
    add_input_text(items, "A")
    assert items[-1] == {"type": "message", "role": "user", "content": "A"}
    add_input_text(items, "B")
    assert items[-1] == {"type": "message", "role": "user", "content": "A\n\nB"}
    image = {"type": "input_image", "image_url": "data:image/png;base64,AA=="}
    items.append({"type": "message", "role": "user", "content": [image]})
    add_input_text(items, "C")
    assert items[-1]["content"] == [image, {"type": "input_text", "text": "C"}]
    items.append({"type": "function_call_output", "call_id": "1", "output": "r"})
    add_input_text(items, "D")
    assert items[-1] == {"type": "message", "role": "user", "content": "D"}
    kinds = [(i["type"], i.get("role")) for i in items]
    assert kinds == [
        ("message", "developer"),
        ("message", "user"),
        ("message", "user"),
        ("function_call_output", None),
        ("message", "user"),
    ]


def test_json_instruction():
    assert json_instruction({"type": "object"}).endswith('{"type": "object"}')
    # a list schema (a RootModel of a list) asks for a value, not an object
    assert "one JSON value" in json_instruction({"type": "array", "items": {"type": "string"}})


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


def test_strip_fence():
    assert strip_fence('```json\n{"a": 1}\n```') == '{"a": 1}'
    assert strip_fence('{"a": 1}') == '{"a": 1}'


def test_http_error_detail_is_short_and_says_it_was_cut():
    detail = http_error_detail(httpx.Response(400, json={"error": {"message": "x" * 1000}}))
    assert detail.startswith(": " + "x" * 300 + " [... 700 chars omitted")
    assert "\n" not in detail and len(detail) < 360
    assert (
        http_error_detail(httpx.Response(400, json={"message": " short  text "})) == ": short text"
    )
    assert http_error_detail(httpx.Response(500, content=b"")) == ""


def test_usage_count_keeps_counts_only():
    assert usage_count(0) == 0
    assert usage_count(42) == 42
    for broken in ("abc", "12", -1, 1.5, True, None, [3]):
        assert usage_count(broken) is None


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
        ("Too many images: 1500 (max 1,000)", 1000),
        ("too many images: 1,500 > 1,000", 1000),
        ("At most 1,000 images are allowed.", 1000),
        ("Image limit is 1,000.", 1000),
        ("The request exceeds the maximum of 1,000 images.", 1000),
        ("Exceeded maximum number of images (1,000) allowed in the request.", 1000),
        ("Image limit is 4.5 MB", None),
        ("Image limit is 12.5 MB", None),
        ("Too many images. Max size 4.5 MB", None),
        ("Image limit is 5 megabytes", None),
        ("Image limit is 36 megapixels", None),
        ("Image limit is 20 million pixels", None),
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


@pytest.mark.parametrize(
    ("text", "prompt", "window"),
    [
        pytest.param(
            "This model's maximum context length is 128000 tokens. However, your messages "
            "resulted in 130000 tokens. Please reduce the length of the messages.",
            130_000,
            128_000,
            id="openai-resulted-in",
        ),
        pytest.param(
            "This model's maximum context length is 32768 tokens. However, you requested "
            "33000 tokens (32000 in the messages, 1000 in the completion).",
            32_000,
            32_768,
            id="openai-requested-with-breakdown",
        ),
        pytest.param(
            "This model's maximum context length is 8192 tokens, however you requested "
            "9000 tokens. Please reduce your prompt.",
            9_000,
            8_192,
            id="openai-requested",
        ),
        pytest.param(
            "This model's maximum context length is 262144 tokens. However, your request "
            "has 270000 input tokens. Please reduce the length of the input messages.",
            270_000,
            262_144,
            id="vllm-request-has-input-tokens",
        ),
        pytest.param("Your prompt (270,000 tokens) is too long.", 270_000, None, id="prompt-paren"),
        pytest.param(
            "The decoder prompt (length 300000) is longer than the maximum model length of 262144.",
            300_000,
            262_144,
            id="vllm-decoder-prompt-length",
        ),
        pytest.param(
            "prompt is too long: 210000 tokens > 200000 maximum",
            210_000,
            200_000,
            id="anthropic",
        ),
        pytest.param(
            "The input token count (1200000) exceeds the maximum number of tokens allowed "
            "(1048576).",
            1_200_000,
            None,
            id="gemini",
        ),
        pytest.param("Input validation error: prompt is too long.", None, None, id="no-number"),
        pytest.param("Request entity too large.", None, None, id="no-sizes"),
        pytest.param("", None, None, id="empty"),
    ],
)
def test_stated_prompt_tokens_and_window(text, prompt, window):
    assert stated_prompt_tokens(text) == prompt
    assert stated_context_window(text) == window


def test_stated_sizes_read_each_text_in_turn():
    assert stated_prompt_tokens(None, "too long", "prompt is too long: 5 tokens > 4 maximum") == 5
    assert stated_prompt_tokens() is None
    assert stated_context_window() is None


def test_context_exceeded_carries_the_stated_sizes():
    failure = context_exceeded(
        "a: HTTP 400: too long", "prompt is too long: 210000 tokens > 200000 maximum", retry_after=1
    )
    assert (failure.message, failure.prompt_tokens, failure.context_window) == (
        "a: HTTP 400: too long",
        210_000,
        200_000,
    )
    assert failure.retry_after == 1
    assert context_exceeded("a: too long", None).prompt_tokens is None


def test_check_extra_fields_refuses_fields_the_adapter_sets():
    owned = frozenset({"model", "messages", "tool_choice", "store"})
    check_extra_fields("a", "extra_body", {"top_k": 5}, owned)
    with pytest.raises(
        ConfigError, match=r"a: extra_body can't set model, tool_choice: .*own setting"
    ):
        check_extra_fields(
            "a", "extra_body", {"tool_choice": "auto", "model": "x", "top_k": 1}, owned
        )


class _Thinking(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    type: Literal["enabled", "disabled", "adaptive"]
    budget_tokens: int | None = None

    @model_validator(mode="after")
    def _budget_only_when_enabled(self) -> _Thinking:
        if (self.type == "enabled") != (self.budget_tokens is not None):
            raise ValueError("budget_tokens goes with type enabled only")
        return self


class _Fields(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    temperature: float | None = None
    text: dict[str, str] | None = None
    thinking: _Thinking | None = None
    store: bool = False


class _Settings(StandardSettings, _Fields):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str = "m"
    reasoning_settings: dict[str, _Fields] = {}

    @model_validator(mode="after")
    def _no_temperature_while_thinking(self) -> _Settings:
        if self.temperature is not None and self.thinking and self.thinking.type == "enabled":
            raise ValueError("temperature can't be set while thinking")
        return self


def test_request_fields_dumps_the_set_request_fields_only():
    settings = _Settings(temperature=0.2, text={"verbosity": "low"})
    assert request_fields(settings, _Fields) == {
        "temperature": 0.2,
        "text": {"verbosity": "low"},
        "store": False,
    }
    assert request_fields(_Settings(), _Fields) == {"store": False}


def test_request_fields_does_not_apply_the_level_itself():
    settings = _Settings(reasoning_level="on", reasoning_settings={"on": {"temperature": 1.0}})
    assert request_fields(settings, _Fields) == {"store": False}


def test_effective_settings_without_a_level_entry_are_the_settings():
    settings = _Settings(reasoning_level="high", reasoning_settings={"on": {"temperature": 1.0}})
    assert effective_settings("a", settings) is settings
    plain = _Settings(temperature=0.5)
    assert effective_settings("a", plain) is plain


def test_a_levels_fields_replace_whole_top_level_fields():
    entry = {"thinking": {"type": "enabled", "budget_tokens": 2048}, "text": {"verbosity": "low"}}
    levels = {
        "off": {"thinking": {"type": "disabled"}},
        "auto": {"thinking": {"type": "adaptive"}, "text": {"format": "x"}},
        "on": {},
    }
    off = effective_settings(
        "a", _Settings(**entry, reasoning_level="off", reasoning_settings=levels)
    )
    assert request_fields(off, _Fields) == {
        "thinking": {"type": "disabled"},  # not merged with the entry's budget_tokens
        "text": {"verbosity": "low"},
        "store": False,
    }
    auto = effective_settings(
        "a", _Settings(**entry, reasoning_level="auto", reasoning_settings=levels)
    )
    assert request_fields(auto, _Fields) == {
        "thinking": {"type": "adaptive"},
        "text": {"format": "x"},  # the whole field is replaced
        "store": False,
    }
    on = effective_settings(
        "a", _Settings(**entry, reasoning_level="on", reasoning_settings=levels)
    )
    assert request_fields(on, _Fields) == {**request_fields(_Settings(**entry), _Fields)}


def test_effective_settings_keep_the_standard_settings_and_the_entry_fields():
    settings = _Settings(
        model="x",
        store=True,
        max_output_tokens=50,
        reasoning_level="off",
        reasoning_settings={"off": {"temperature": 0.0}},
    )
    effective = effective_settings("a", settings)
    assert isinstance(effective, _Settings)
    assert (effective.model, effective.store, effective.temperature) == ("x", True, 0.0)
    assert (effective.max_output_tokens, effective.reasoning_level) == (50, "off")
    assert effective.reasoning_settings == settings.reasoning_settings
    # only what the level sets: its store default does not replace the entry's
    assert request_fields(effective, _Fields)["store"] is True


def test_effective_settings_are_checked_as_a_whole():
    # each part is valid alone; together the settings model refuses them
    settings = _Settings(
        temperature=0.2,
        reasoning_level="think",
        reasoning_settings={"think": {"thinking": {"type": "enabled", "budget_tokens": 10}}},
    )
    with pytest.raises(
        ConfigError, match=r"a: reasoning_settings\['think'\] .*while thinking"
    ) as caught:
        effective_settings("a", settings)
    assert "budget_tokens" not in str(caught.value)  # the input is not repeated


def test_merge_fields_merges_mappings_and_skips_none():
    body = {"text": {"verbosity": "low"}, "a": 1}
    merge_fields(body, {"text": {"format": "f"}, "a": 2, "b": None})
    assert body == {"text": {"verbosity": "low", "format": "f"}, "a": 2}


def test_check_standard_settings():
    caps = Capabilities(reasoning_levels=("low", "high"), max_output_tokens=100)
    check_standard_settings("a", _Settings(reasoning_level="low", max_output_tokens=100), caps)
    with pytest.raises(ConfigError, match=r"a: reasoning_level 'mid' is not one of low, high"):
        check_standard_settings("a", _Settings(reasoning_level="mid"), caps)
    with pytest.raises(ConfigError, match=r"reasoning_level 'low' is not one of none"):
        check_standard_settings("a", _Settings(reasoning_level="low"), Capabilities())
    with pytest.raises(ConfigError, match=r"max_output_tokens 101 is above the model's 100"):
        check_standard_settings("a", _Settings(max_output_tokens=101), caps)


def test_reasoning_settings_may_only_name_listed_levels():
    caps = Capabilities(reasoning_levels=("low", "high"))
    listed = _Settings(reasoning_settings={"low": {}, "high": {"temperature": 1.0}})
    check_standard_settings("a", listed, caps)
    # a misspelled level would otherwise be ignored and sent as the reasoning field
    misspelled = _Settings(reasoning_level="high", reasoning_settings={"hihg": {}})
    with pytest.raises(
        ConfigError, match=r"a: reasoning_settings has 'hihg', which is not one of low, high"
    ):
        check_standard_settings("a", misspelled, caps)
    with pytest.raises(ConfigError, match=r"'low', which is not one of none"):
        check_standard_settings("a", _Settings(reasoning_settings={"low": {}}), Capabilities())


# ---- rejected attachments ----

_OTHER_PNG = Image.from_bytes(b"\x89PNG\r\n\x1a\nother", media_type="image/png")
_LINK = Image.from_url("https://example.com/cat.png")
_NOTE = "[image/png not shown: the provider could not read it earlier]"


def _with_media(*media: Image) -> LLMRequest:
    result = ToolResult(tool_call_id="c1", content=("shot", *media))
    return LLMRequest(turns=[Input(parts=["see", *media, result])])


def test_rejected_media_key_is_the_sha256_of_the_data_url():
    import hashlib

    assert RejectedMedia.key(PNG) == hashlib.sha256(PNG.data_url.encode()).hexdigest()
    same = Image.from_bytes(b"\x89PNG\r\n\x1a\n", media_type="image/png")
    assert RejectedMedia.key(same) == RejectedMedia.key(PNG)
    assert RejectedMedia.key(_OTHER_PNG) != RejectedMedia.key(PNG)
    assert RejectedMedia.key(_LINK) == hashlib.sha256(_LINK.data_url.encode()).hexdigest()


def test_rejected_media_masks_remembered_media_in_parts_and_tool_results():
    rejected = RejectedMedia()
    request = _with_media(PNG)
    assert rejected.mask(request) is request  # nothing remembered yet
    assert rejected.remember(request) is True
    masked = rejected.mask(_with_media(PNG, _OTHER_PNG))
    (turn,) = masked.turns
    assert turn.parts[:3] == ("see", _NOTE, _OTHER_PNG)
    assert turn.parts[3].content == ("shot", _NOTE, _OTHER_PNG)
    assert request.turns[0].parts[1] is PNG  # the request given is unchanged


def test_rejected_media_remember_says_whether_there_were_attachments():
    rejected = RejectedMedia()
    assert rejected.remember(LLMRequest(turns=[Input(parts=["hi"])])) is False
    assert rejected.remember(_with_media(_LINK)) is True
    assert not has_media(rejected.mask(_with_media(_LINK)))


def test_rejected_media_send_retries_once_without_the_refused_media():
    rejected = RejectedMedia()
    sent: list[LLMRequest] = []

    def reject_media(request: LLMRequest) -> str:
        sent.append(request)
        if has_media(request):
            raise MediaRejected("invalid image")
        return "ok"

    assert rejected.send(_with_media(PNG), reject_media) == "ok"
    assert len(sent) == 2 and not has_media(sent[1])
    # a later request is masked before it goes out: one call
    assert rejected.send(_with_media(PNG), reject_media) == "ok"
    assert len(sent) == 3


def test_rejected_media_send_propagates_a_second_rejection_and_one_without_media():
    rejected = RejectedMedia()
    calls: list[LLMRequest] = []

    def always(request: LLMRequest) -> str:
        calls.append(request)
        raise MediaRejected("invalid image")

    with pytest.raises(MediaRejected):
        rejected.send(_with_media(PNG), always)
    assert len(calls) == 2
    with pytest.raises(MediaRejected):
        rejected.send(LLMRequest(turns=[Input(parts=["hi"])]), always)
    assert len(calls) == 3


async def test_rejected_media_asend_behaves_like_send():
    rejected = RejectedMedia()
    sent: list[LLMRequest] = []

    async def reject_media(request: LLMRequest) -> str:
        sent.append(request)
        if has_media(request):
            raise MediaRejected("invalid image")
        return "ok"

    assert await rejected.asend(_with_media(PNG), reject_media) == "ok"
    assert len(sent) == 2 and not has_media(sent[1])
    with pytest.raises(MediaRejected):
        await rejected.asend(_with_media(PNG), lambda _r: _raise())


async def _raise() -> str:
    raise MediaRejected("still invalid")


def test_healed_media_rejections_lists_the_rejections_a_retry_answered():
    rejected = RejectedMedia()

    def reject_media(request: LLMRequest) -> str:
        if has_media(request):
            raise MediaRejected("invalid image")
        return "ok"

    rejected.send(_with_media(PNG), reject_media)  # outside a block: nothing kept
    with healed_media_rejections() as healed:
        assert rejected.send(_with_media(_OTHER_PNG), reject_media) == "ok"
        assert rejected.send(_with_media(PNG), reject_media) == "ok"  # masked: no rejection
    assert [str(exc) for exc in healed] == ["invalid image"]
