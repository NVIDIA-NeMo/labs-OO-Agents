# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Input measurement at the assembled-call boundary, independent of dispatch."""

import copy
import subprocess
import sys
from dataclasses import FrozenInstanceError
from types import SimpleNamespace

import pytest
from pydantic import BaseModel, Field

from nooa import TokenMeasurement, count_context_tokens
from nooa.llm_types import CacheBoundary, LLMResponse, LLMUsage
from nooa.media import Audio, File, Image, Video


def call(messages=(), *, client_model="model-a", valid=True, defaults=None, **params):
    return SimpleNamespace(
        messages=list(messages),
        params=params,
        client=SimpleNamespace(model=client_model, config=defaults or {}),
        token_anchor_valid=valid,
    )


def response(text="answer", *, model="model-a", tokens=500, finish_reason="stop"):
    return LLMResponse(
        content=text,
        model_name=model,
        finish_reason=finish_reason,
        usage=LLMUsage(
            input_tokens=tokens,
            output_tokens=123,
            cached_input_tokens=200,
            cache_write_input_tokens=100,
            total_tokens=tokens + 123,
        ),
    )


def test_anchor_uses_input_only_and_estimates_its_own_response():
    anchor = response()
    context = call([{"role": "user", "content": "earlier input"}, anchor])
    result = count_context_tokens(context)

    assert result.source == "anchored_estimate"
    assert result.anchor_response_id == anchor.id
    assert result.anchor_tokens == 500  # Neither cached input nor output is added again.
    assert result.tokens == 500 + result.estimated_tokens
    assert result.estimated_tokens > 0  # The assistant response follows the measured INPUT.

    longer = response("answer" + "x" * 400)
    context.messages[-1] = longer
    assert count_context_tokens(context).tokens == result.tokens + 100


def test_only_appended_content_is_estimated_when_anchor_is_valid():
    anchor = response()
    context = call([{"role": "user", "content": "x" * 100_000}, anchor])
    baseline = count_context_tokens(context)
    assert baseline.tokens < 1000

    context.messages.append({"role": "tool", "content": "x" * 400})
    first = count_context_tokens(context)
    context.messages[-1]["content"] += "x" * 400
    assert count_context_tokens(context).tokens == first.tokens + 100
    assert count_context_tokens(context).anchor_tokens == baseline.anchor_tokens


def test_latest_measurement_replaces_older_anchor():
    latest = response(tokens=2000)
    result = count_context_tokens(call([response(tokens=100_000), latest]))
    assert result.anchor_response_id == latest.id
    assert result.anchor_tokens == 2000
    assert result.tokens < 2100


@pytest.mark.parametrize("invalid_usage", [None, LLMUsage(), LLMUsage(input_tokens=-1)])
def test_missing_or_nonpositive_usage_does_not_replace_anchor(invalid_usage):
    anchor = response()
    later = LLMResponse(content="unmeasured output", usage=invalid_usage)
    result = count_context_tokens(call([anchor, later]))
    assert result.anchor_response_id == anchor.id
    assert result.tokens > count_context_tokens(call([anchor])).tokens


def test_error_usage_is_skipped_but_length_usage_is_usable():
    anchor = response()
    result = count_context_tokens(call([anchor, response(tokens=10_000, finish_reason="error")]))
    assert result.anchor_response_id == anchor.id
    assert count_context_tokens(call([response(finish_reason="length")])).anchor_tokens == 500


def test_explicit_invalidation_estimates_revised_whole_input():
    context = call([{"role": "user", "content": "old input"}, response()])
    assert count_context_tokens(context).source == "anchored_estimate"
    context.messages[0]["content"] = "x" * 8000
    context.token_anchor_valid = False
    result = count_context_tokens(context)
    assert result.source == "estimate"
    assert result.anchor_response_id is None
    assert result.anchor_tokens == 0
    assert result.tokens == result.estimated_tokens
    assert result.tokens >= 2000


def test_fresh_measurement_can_establish_an_anchor_after_invalidation():
    context = call([response(), {"role": "user", "content": "revised input"}], valid=False)
    assert count_context_tokens(context).source == "estimate"
    fresh = response(tokens=900)
    context.messages.append(fresh)
    context.token_anchor_valid = True
    assert count_context_tokens(context).anchor_response_id == fresh.id
    assert count_context_tokens(context).anchor_tokens == 900


@pytest.mark.parametrize("model", ["model-b", "", None])
def test_different_or_unknown_model_falls_back_to_full_estimate(model):
    context = call([{"role": "user", "content": "x" * 4000}, response()], client_model=model)
    assert count_context_tokens(context).source == "estimate"
    assert count_context_tokens(context).tokens >= 1000


def test_model_override_is_used_and_does_not_search_past_newer_model():
    context = call([response(), response(model="model-b")], client_model="model-b", model="model-a")
    assert count_context_tokens(context).source == "estimate"
    context.params["model"] = "model-b"
    assert count_context_tokens(context).source == "anchored_estimate"


def test_anchor_metadata_and_cache_boundary_are_not_input():
    anchor = response()
    context = call([anchor, CacheBoundary()])
    before = count_context_tokens(context)
    anchor.metadata["debug"] = "x" * 100_000
    anchor.dynamic_context = "x" * 100_000
    assert count_context_tokens(context) == before
    assert count_context_tokens(call([anchor])) == before


def test_full_estimate_includes_messages_instructions_tools_and_output_schema():
    class Result(BaseModel):
        explanation: str = Field(description="x" * 400)

    context = call([{"role": "user", "content": "hello"}])
    baseline = count_context_tokens(context).tokens
    for key in ("instructions", "tools", "response_format", "text"):
        context.params = {key: "x" * 400}
        assert count_context_tokens(context).tokens >= baseline + 100
    context.params = {"output_model": Result}
    assert count_context_tokens(context).tokens >= baseline + 100


def test_native_function_call_arguments_and_outputs_are_counted():
    for message in (
        {"type": "function_call", "name": "read", "arguments": "x" * 400},
        {"type": "function_call_output", "output": "x" * 400},
        {"role": "user", "content": [{"type": "input_text", "text": "x" * 400}]},
    ):
        assert count_context_tokens(call([message])).tokens >= 100


def test_json_schema_union_type_is_not_mistaken_for_media():
    schema = {
        "type": "object",
        "properties": {"value": {"type": ["string", "null"], "description": "x" * 400}},
    }
    assert count_context_tokens(call(response_format=schema)).tokens >= 100


def test_public_tool_schema_protocol_without_a_unifiedllm_tool():
    class Tool:
        name = "read"
        description = "x" * 400

        def get_parameter_schema(self):
            return {"type": "object", "properties": {"path": {"type": "string"}}}

    context = call(tools=[Tool()])
    assert count_context_tokens(context).tokens >= 100


def test_client_defaults_and_explicit_overrides():
    context = call(defaults={"instructions": "x" * 400, "tools": [{"name": "read"}]})
    baseline = count_context_tokens(context).tokens
    context.params["instructions"] = "x" * 800
    assert count_context_tokens(context).tokens == baseline + 100
    context.params["tools"] = None
    assert count_context_tokens(context).tokens < baseline + 100


def test_reply_reservations_and_transport_options_are_not_input():
    context = call([{"role": "user", "content": "hello"}])
    before = count_context_tokens(context)
    context.params.update(
        max_tokens=100_000,
        max_output_tokens=200_000,
        max_completion_tokens=300_000,
        api_key="x" * 100_000,
        api_base="https://provider.invalid",
        temperature=0.7,
        timeout=123,
    )
    assert count_context_tokens(context) == before


@pytest.mark.parametrize(
    "kind",
    ["image_url", "input_image", "input_audio", "video_url", "file", "input_file", "document"],
)
def test_media_cost_does_not_depend_on_encoding_or_fetch_urls(kind):
    def measure(payload):
        return count_context_tokens(
            call([{"role": "user", "content": [{"type": kind, "data": payload}]}]),
            media_tokens=1200,
        )

    assert measure("https://does-not-exist.invalid/media") == measure("x" * 1_000_000)
    assert measure("short").tokens >= 1200


@pytest.mark.parametrize("media_type", [Image, Audio, Video, File])
def test_framework_media_and_configurable_allowance(media_type):
    context = call([{"role": "user", "content": [media_type.from_url("https://invalid/media")]}])
    assert (
        count_context_tokens(context, media_tokens=2000).tokens
        - count_context_tokens(context, media_tokens=1200).tokens
    ) == 800


@pytest.mark.parametrize("value", [-1, True, 1.5])
def test_invalid_media_allowance_is_rejected(value):
    with pytest.raises(ValueError, match="media_tokens"):
        count_context_tokens(call(), media_tokens=value)


def test_unknown_input_is_not_silently_dropped_or_repr_counted():
    with pytest.raises(TypeError, match="Unsupported token-counting input"):
        count_context_tokens(call(tools=[object()]))


def test_measurement_does_not_mutate_call_or_inspect_response_field():
    from nooa.runtime.middleware import LLMCallContext

    anchor = response()
    context = LLMCallContext(
        messages=[anchor],
        params={"model": "model-a", "instructions": "unchanged"},
        response=response(tokens=999_999),
    )
    before = copy.deepcopy(context.model_dump())
    result = count_context_tokens(context)
    assert result.anchor_tokens == 500
    assert context.model_dump() == before
    assert context.messages[0] is anchor
    assert isinstance(result, TokenMeasurement)
    with pytest.raises(FrozenInstanceError):
        result.tokens = 0


async def test_counter_can_measure_consecutive_runtime_calls_in_middleware():
    from nooa import Agent
    from nooa.runtime.actor import _current_llm_var, _current_method_var
    from nooa.unifiedllm import FakeLLMClient

    client = FakeLLMClient(
        scripted_responses=[response(model="fake-model"), response(model="fake-model", tokens=900)]
    )
    agent = Agent(llm=client)
    measured = []

    async def measure(ctx, nxt):
        measured.append(count_context_tokens(ctx))
        return await nxt(ctx)

    async def answer():
        pass

    agent.event_manager.intercept("llm_call", measure)
    lt = _current_llm_var.set(client)
    mt = _current_method_var.set(answer)
    try:
        first, _ = await agent.runtime.generate()
        second, _ = await agent.runtime.generate()
    finally:
        _current_method_var.reset(mt)
        _current_llm_var.reset(lt)

    assert measured[0].source == "estimate"
    assert measured[1].anchor_response_id == first.id
    assert measured[1].anchor_tokens == 500
    assert measured[1].estimated_tokens > 0
    assert second.usage.input_tokens == 900


def test_importing_counter_does_not_load_dispatch_or_runtime():
    code = (
        "from nooa import count_context_tokens, TokenMeasurement\n"
        "import sys\n"
        "assert not any(name in sys.modules for name in "
        "('litellm', 'nooa.unifiedllm', 'nooa.runtime.middleware', 'nooa.agent'))\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
