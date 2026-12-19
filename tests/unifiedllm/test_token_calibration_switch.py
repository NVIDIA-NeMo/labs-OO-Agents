# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``token_calibration`` client setting.

With the default (``True``) every response that reports usage is counted again
with the local tokenizer to update the calibration ratio that ``count_tokens``
applies. With ``False`` the tokenizer is not run after a response and
``count_tokens`` returns the uncalibrated count.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from litellm.types.utils import Choices, Message, ModelResponse, Usage
from pydantic import ValidationError

from nooa.config import ModelConfig
from nooa.unifiedllm import CompletionClient, ResponsesClient, Tool
from nooa.unifiedllm.registry import client_from_config
from nooa.unifiedllm.unifiedllm import _llm_metrics_callback, _token_calibration

COMPLETION_MODEL = "openai/test-calibration-model"
RESPONSES_MODEL = "openai/test-calibration-responses-model"


def lookup(key: str) -> str:
    """Look up a key."""
    return key


TOOL = Tool(name="lookup", description="Look up a key.", callable=lookup)


@pytest.fixture(autouse=True)
def _isolated_calibration():
    """Each test starts with no learned ratio and leaves none behind."""
    saved = dict(_token_calibration._ratios)
    _token_calibration._ratios.clear()
    yield
    _token_calibration._ratios.clear()
    _token_calibration._ratios.update(saved)


@pytest.fixture
def counter_calls(monkeypatch):
    """Patch litellm.token_counter; record each call and return 10 tokens."""
    calls: list[dict] = []

    def fake_token_counter(**kwargs):
        calls.append(kwargs)
        return 10

    monkeypatch.setattr("litellm.token_counter", fake_token_counter)
    return calls


def _chat_response() -> ModelResponse:
    return ModelResponse(
        choices=[Choices(message=Message(content="ok"))],
        usage=Usage(prompt_tokens=25, completion_tokens=1, total_tokens=26),
    )


def _patch_completion(monkeypatch, sent: list[dict]) -> None:
    def fake_completion(**params):
        sent.append(params)
        return _chat_response()

    async def fake_acompletion(**params):
        sent.append(params)
        return _chat_response()

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.acompletion", fake_acompletion)


def _patch_responses(monkeypatch, sent: list[dict]) -> None:
    response = SimpleNamespace(
        output=[
            {
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "ok"}],
            }
        ],
        model="test",
        status="completed",
        usage={"input_tokens": 25, "output_tokens": 1},
    )

    def fake_responses(**params):
        sent.append(params)
        return response

    async def fake_aresponses(**params):
        sent.append(params)
        return response

    monkeypatch.setattr("litellm.responses", fake_responses)
    monkeypatch.setattr("litellm.aresponses", fake_aresponses)


def tool_name(schema: dict) -> str:
    """Name of a Completion or Responses tool schema."""
    return schema.get("function", schema)["name"]


async def _call(client, is_async: bool) -> list[tuple[str, object]]:
    """Make one call with a tool; return the metric events it recorded."""
    messages = [{"role": "user", "content": "hello"}]
    # Tools make the default path count twice (bare messages and with tools).
    extra = {"tools": [TOOL]}
    events: list[tuple[str, object]] = []
    token = _llm_metrics_callback.set(lambda event, detail: events.append((event, detail)))
    try:
        result = (
            await client.acall(messages, **extra) if is_async else client.call(messages, **extra)
        )
    finally:
        _llm_metrics_callback.reset(token)
    assert result.content == "ok"
    # Provider usage reaches the caller with either setting.
    assert result.usage is not None
    assert (result.usage.input_tokens, result.usage.output_tokens) == (25, 1)
    return events


def _client(kind: str, **kwargs):
    if kind == "completion":
        return CompletionClient(COMPLETION_MODEL, api_key="test", **kwargs)
    return ResponsesClient(RESPONSES_MODEL, api_key="test", **kwargs)


def _patch(kind: str, monkeypatch) -> list[dict]:
    """Replace the provider entry points; return the list of sent requests."""
    sent: list[dict] = []
    if kind == "completion":
        _patch_completion(monkeypatch, sent)
    else:
        _patch_responses(monkeypatch, sent)
    return sent


@pytest.mark.parametrize("kind", ["completion", "responses"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_default_counts_the_request_after_each_response(
    monkeypatch, counter_calls, kind, is_async
):
    _patch(kind, monkeypatch)
    async with _client(kind) as client:
        assert client.token_calibration is True
        await _call(client, is_async)

    # Messages alone, then messages with the tool definitions.
    assert len(counter_calls) == 2
    assert "tools" not in counter_calls[0]
    assert [tool_name(schema) for schema in counter_calls[1]["tools"]] == ["lookup"]
    assert _token_calibration.ratio(client.model) == pytest.approx(25 / 10)


@pytest.mark.parametrize("kind", ["completion", "responses"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_off_runs_no_tokenizer_after_a_response(monkeypatch, counter_calls, kind, is_async):
    sent = _patch(kind, monkeypatch)
    async with _client(kind, token_calibration=False) as client:
        assert client.token_calibration is False
        events = await _call(client, is_async)

    assert counter_calls == []
    assert client.model not in _token_calibration._ratios
    # A client setting: kept out of the litellm config and the request.
    assert "token_calibration" not in client.config
    assert len(sent) == 1
    assert "token_calibration" not in sent[0]
    if kind == "completion":
        # The usage metric is recorded as before.
        assert [event for event, _ in events] == ["token_usage"]


@pytest.mark.parametrize("kind", ["completion", "responses"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize("placement", ["call", "extra_body"])
@pytest.mark.asyncio
async def test_per_call_setting_is_rejected(monkeypatch, counter_calls, kind, is_async, placement):
    sent = _patch(kind, monkeypatch)
    kwargs = (
        {"token_calibration": False}
        if placement == "call"
        else {"extra_body": {"token_calibration": False}}
    )
    messages = [{"role": "user", "content": "hello"}]
    async with _client(kind) as client:
        with pytest.raises(ValueError, match="token_calibration"):
            if is_async:
                await client.acall(messages, **kwargs)
            else:
                client.call(messages, **kwargs)
    assert sent == []
    assert counter_calls == []


@pytest.mark.parametrize("kind", ["completion", "responses"])
def test_count_tokens_applies_the_ratio_by_default(counter_calls, kind):
    with _client(kind) as client:
        _token_calibration._ratios[client.model] = 2.0
        assert client.count_tokens("some text") == 20


@pytest.mark.parametrize("kind", ["completion", "responses"])
def test_count_tokens_off_returns_the_uncalibrated_count(counter_calls, kind):
    """The ratio is shared by every client of a model; an off client ignores it."""
    with _client(kind, token_calibration=False) as client:
        _token_calibration._ratios[client.model] = 2.0
        assert client.count_tokens("some text") == 10
    assert counter_calls == [{"model": client.model, "text": "some text"}]


@pytest.mark.parametrize("kind", ["completion", "responses"])
@pytest.mark.parametrize("value", ["false", None, 0, 1])
def test_non_bool_is_rejected(kind, value):
    with pytest.raises(TypeError, match="token_calibration"):
        _client(kind, token_calibration=value)


@pytest.mark.parametrize("client_type", ["completion", "responses"])
def test_registry_entry_sets_the_switch(client_type):
    entry = {"model_name": COMPLETION_MODEL, "client_type": client_type, "media_inputs": []}

    off = {**entry, "token_calibration": False}
    cases = [
        (entry, {}, True),
        (off, {}, False),
        # Call-site overrides win over the entry.
        (off, {"token_calibration": True}, True),
        (entry, {"token_calibration": False}, False),
    ]
    for config, overrides, expected in cases:
        with client_from_config("alias", config, api_key="test", **overrides) as client:
            assert client.token_calibration is expected
            assert "token_calibration" not in client.config


def test_model_config_types_the_setting():
    assert ModelConfig(model_name="m").token_calibration is True
    assert ModelConfig(model_name="m", token_calibration=False).token_calibration is False
    with pytest.raises(ValidationError):
        ModelConfig(model_name="m", token_calibration="false")
    entry = {"model_name": "m", "token_calibration": False}
    assert ModelConfig.from_registry("alias", entry).token_calibration is False
