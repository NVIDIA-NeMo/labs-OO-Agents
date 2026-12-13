# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The ``token_calibration`` client setting.

With the default (``True``) every response that reports usage is counted again
with the local tokenizer to update the calibration ratio that ``count_tokens``
applies. With ``False`` the tokenizer is not run after a response and
``count_tokens`` returns the uncalibrated count.
"""

from __future__ import annotations

import pytest
from litellm.types.utils import Choices, Message, ModelResponse, Usage
from pydantic import ValidationError

from nooa.config import ModelConfig
from nooa.llm_types import LLMUsage
from nooa.unifiedllm import CompletionClient, ResponsesClient, Tool
from nooa.unifiedllm.registry import client_from_config
from nooa.unifiedllm.unifiedllm import _token_calibration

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


def _patch_completion(monkeypatch) -> None:
    def fake_completion(**params):
        return _chat_response()

    async def fake_acompletion(**params):
        return _chat_response()

    monkeypatch.setattr("litellm.completion", fake_completion)
    monkeypatch.setattr("litellm.acompletion", fake_acompletion)


def _patch_responses(monkeypatch) -> None:
    from types import SimpleNamespace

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
    )

    def fake_responses(**params):
        return response

    async def fake_aresponses(**params):
        return response

    monkeypatch.setattr("litellm.responses", fake_responses)
    monkeypatch.setattr("litellm.aresponses", fake_aresponses)
    monkeypatch.setattr(
        "nooa.unifiedllm.unifiedllm._extract_usage",
        lambda _: LLMUsage(input_tokens=25, output_tokens=1),
    )


def tool_name(schema: dict) -> str:
    """Name of a Completion or Responses tool schema."""
    return schema.get("function", schema)["name"]


async def _call(client, is_async: bool) -> None:
    messages = [{"role": "user", "content": "hello"}]
    # Tools make the default path count twice (bare messages and with tools).
    extra = {"tools": [TOOL]}
    result = await client.acall(messages, **extra) if is_async else client.call(messages, **extra)
    assert result.content == "ok"


def _client(kind: str, **kwargs):
    if kind == "completion":
        return CompletionClient(COMPLETION_MODEL, api_key="test", **kwargs)
    return ResponsesClient(RESPONSES_MODEL, api_key="test", **kwargs)


def _patch(kind: str, monkeypatch) -> None:
    if kind == "completion":
        _patch_completion(monkeypatch)
    else:
        _patch_responses(monkeypatch)


@pytest.mark.parametrize("kind", ["completion", "responses"])
@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.asyncio
async def test_default_counts_the_request_after_each_response(
    monkeypatch, counter_calls, kind, is_async
):
    _patch(kind, monkeypatch)
    client = _client(kind)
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
    _patch(kind, monkeypatch)
    client = _client(kind, token_calibration=False)
    assert client.token_calibration is False

    await _call(client, is_async)

    assert counter_calls == []
    assert client.model not in _token_calibration._ratios


def test_count_tokens_applies_the_ratio_by_default(counter_calls):
    client = _client("completion")
    _token_calibration._ratios[client.model] = 2.0

    assert client.count_tokens("some text") == 20


def test_count_tokens_off_returns_the_uncalibrated_count(counter_calls):
    """The ratio is shared by every client of a model; an off client ignores it."""
    client = _client("completion", token_calibration=False)
    _token_calibration._ratios[client.model] = 2.0

    assert client.count_tokens("some text") == 10
    assert counter_calls == [{"model": client.model, "text": "some text"}]


@pytest.mark.parametrize("kind", ["completion", "responses"])
def test_non_bool_is_rejected(kind):
    with pytest.raises(TypeError, match="token_calibration"):
        _client(kind, token_calibration="false")


@pytest.mark.parametrize("client_type", ["completion", "responses"])
def test_registry_entry_sets_the_switch(client_type):
    entry = {"model_name": COMPLETION_MODEL, "client_type": client_type, "media_inputs": []}

    assert client_from_config("alias", entry, api_key="test").token_calibration is True
    off = {**entry, "token_calibration": False}
    assert client_from_config("alias", off, api_key="test").token_calibration is False
    # Call-site overrides win over the entry.
    assert (
        client_from_config("alias", off, api_key="test", token_calibration=True).token_calibration
        is True
    )
    assert (
        client_from_config(
            "alias", entry, api_key="test", token_calibration=False
        ).token_calibration
        is False
    )


def test_model_config_types_the_setting():
    assert ModelConfig(model_name="m").token_calibration is True
    assert ModelConfig(model_name="m", token_calibration=False).token_calibration is False
    with pytest.raises(ValidationError):
        ModelConfig(model_name="m", token_calibration="false")
